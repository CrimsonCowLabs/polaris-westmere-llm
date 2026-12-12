"""KL gate between two llama.cpp builds, for kernel changes: score a candidate
build's logits against the stock build's and exit non-zero if it fails.

    python3 tools/kl_gate.py --stock build/llama-stock --candidate build/llama-patched

--stock/--candidate take a build dir (or its bin/) or a llama-perplexity binary.
The stock reference logits are made once and cached under --cache, keyed by the
model file, the stock build's commit, the corpus and the shared args; a later
run with the same key reuses them. The candidate's log goes to --out/NAME.log.

The corpus, context, chunk count and flags are Phase 1's (docs/bench/phase1.md,
"KV cache type"): llama.cpp's src/*.cpp + src/*.h in `git ls-files` order, built
from --corpus-src (default: the third_party/llama.cpp submodule) unless --corpus
names a file. The gate is tools/kld_report.py's GATE (docs/plan.md Decisions).

--candidate-args adds llama-perplexity args to the candidate run only, e.g. a
runtime switch for a kernel, or `-ctk q8_0 -ctv q8_0` (with --candidate set to
the stock build) as a known-bad candidate.

The run takes the GPU: stop the llama-server service first (the model doesn't
fit beside it), as the Phase 1 bench scripts do.

Exit 0 if the candidate passes the gate, 1 if it fails it, 2 on an error.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from kld_report import GATE, gate_failures, parse_kld_log, render_header, render_row

REPO = Path(__file__).resolve().parent.parent
MODEL = "/srv/models/gpt-oss-20b-MXFP4.gguf"

# Phase 1's gate setup (docs/bench/phase1.md, "KV cache type: KL divergence vs
# f16 KV"): 8k context, 10 chunks, the service's offload and thread flags. Both
# sides run with these; the candidate's own extra args come after them.
DEFAULT_ARGS = ["-c", "8192", "--chunks", "10", "-b", "2048", "-ub", "512", "-ngl", "99",
                "--n-cpu-moe", "16", "-t", "12", "-C", "0xfff", "--cpu-strict", "1",
                "--load-mode", "none"]


def report(name, r):
    """The KL report for one candidate and the exit code: 0 pass, 1 fail."""
    fails = gate_failures(r)
    limits = (f"mean KLD ≤ {GATE['kld_mean_max']}, same top p ≥ {GATE['top_p_same_min']}%, "
              f"PPL ratio ≤ {GATE['ppl_ratio_max']}")
    text = "\n".join([render_header("candidate vs stock"), render_row(name, r), "",
                      f"KL gate: {'FAIL' if fails else 'PASS'} ({limits})"])
    return text, 1 if fails else 0


def model_identity(model):
    """The model file by resolved path, size and mtime (hashing 12 GB on every
    run would cost more than the gate run itself)."""
    model = Path(model).resolve()
    st = model.stat()
    return [str(model), st.st_size, st.st_mtime_ns]


def cache_key(model, stock_commit, corpus_sha256, args):
    """Directory name for the stock reference logits.

    The reference depends on the model, the stock build, the corpus and the
    llama-perplexity args both sides share; any change to them is a new key.
    The stock build is identified by its commit alone, so a rebuild of the
    same commit (e.g. after a `make clean`) reuses the reference.
    """
    ident = {"model": model_identity(model), "stock_commit": stock_commit,
             "corpus_sha256": corpus_sha256, "args": list(args)}
    digest = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    return f"{Path(model).resolve().stem}-{stock_commit}-{digest}"


def base_cmd(binary, model, corpus, ref, args):
    """Stock run: save the reference logits to `ref`."""
    return [str(binary), "-m", str(model), "-f", str(corpus), *args,
            "--kl-divergence-base", str(ref)]


def candidate_cmd(binary, model, corpus, ref, args, extra=()):
    """Candidate run: score against the reference logits in `ref`."""
    return [str(binary), "-m", str(model), "-f", str(corpus), *args, *extra,
            "--kl-divergence-base", str(ref), "--kl-divergence"]


def parse_commit(version_text):
    """The llama.cpp commit in `llama-perplexity --version` output."""
    m = re.search(r"version:.*\((?:build \d+, commit )?([0-9a-f]{7,40})\)", version_text)
    if m is None:
        raise ValueError(f"no commit in the version output: {version_text.strip()!r}")
    return m.group(1)


def resolve_perplexity(path):
    """llama-perplexity in a build dir (or its bin/), or the binary itself."""
    path = Path(path)
    for p in (path / "bin" / "llama-perplexity", path / "llama-perplexity", path):
        if p.is_file() and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError(f"no llama-perplexity in {path}")


def build_corpus(src):
    """The gate corpus: llama.cpp's src/*.cpp and src/*.h (src/models/ too) as
    committed at HEAD, concatenated in `git ls-files` order; 5 253 279 bytes
    at 0bc838c. Committed, so a patch on the submodule's working tree doesn't
    change the corpus."""
    git = ["git", "-C", str(src)]
    names = subprocess.run([*git, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", "src"],
                           check=True, capture_output=True).stdout.split(b"\0")
    names = [n for n in names if n.endswith((b".cpp", b".h"))]
    blobs = subprocess.run([*git, "cat-file", "--batch"], check=True, capture_output=True,
                           input=b"".join(b"HEAD:" + n + b"\n" for n in names)).stdout
    out, pos = [], 0
    for _ in names:  # "<sha> blob <size>\n<content>\n" per file
        eol = blobs.index(b"\n", pos)
        size = int(blobs[pos:eol].split()[2])
        out.append(blobs[eol + 1:eol + 1 + size])
        pos = eol + 1 + size + 1
    return b"".join(out)


def _corpus(args):
    if args.corpus:
        path = Path(args.corpus)
        return path, hashlib.sha256(path.read_bytes()).hexdigest()
    data = build_corpus(args.corpus_src)
    sha = hashlib.sha256(data).hexdigest()
    path = Path(args.cache, f"corpus-{sha[:12]}.txt")
    if not path.is_file():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path, sha


def _run(cmd, log):
    """Run cmd with its output in `log`; raise if it fails."""
    print("+ " + shlex.join(cmd), file=sys.stderr, flush=True)
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"{cmd[0]} exited {rc}; see {log}")


def reference(stock, model, corpus, corpus_sha, shared, cache):
    """The cached stock logits for this key, made first if they aren't there."""
    version = subprocess.run([str(stock), "--version"], capture_output=True, text=True)
    commit = parse_commit(version.stdout + version.stderr)
    key = cache_key(model, commit, corpus_sha, shared)
    ref_dir = Path(cache, key)
    ref = ref_dir / "ref.kld"
    if ref.is_file():
        print(f"reusing the stock reference logits in {ref_dir}", file=sys.stderr)
        return ref
    ref_dir.mkdir(parents=True, exist_ok=True)
    print(f"making the stock reference logits in {ref_dir} (stock {commit})", file=sys.stderr)
    tmp = ref_dir / f"ref.kld.{os.getpid()}.tmp"
    _run(base_cmd(stock, model, corpus, tmp, shared), ref_dir / "base.log")
    (ref_dir / "key.json").write_text(json.dumps(
        {"model": model_identity(model), "stock": str(stock), "stock_commit": commit,
         "corpus": str(corpus), "corpus_sha256": corpus_sha, "args": shared}, indent=2) + "\n")
    os.replace(tmp, ref)  # last, so a run that died leaves no reference behind
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stock", required=True, help="stock build dir or llama-perplexity")
    ap.add_argument("--candidate", required=True, help="candidate build dir or llama-perplexity")
    ap.add_argument("--candidate-args", default="",
                    help="extra llama-perplexity args for the candidate run only")
    ap.add_argument("--name", default="candidate", help="row name and log name")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--corpus", help="corpus file (default: built from --corpus-src)")
    ap.add_argument("--corpus-src", default=REPO / "third_party" / "llama.cpp",
                    help="llama.cpp git checkout to build the corpus from")
    ap.add_argument("--args", default=shlex.join(DEFAULT_ARGS),
                    help="llama-perplexity args for both runs (default: Phase 1's)")
    ap.add_argument("--cache", default=REPO / "bench-results" / "kl-gate" / "ref",
                    help="reference logits cache dir")
    ap.add_argument("--out", default=REPO / "bench-results" / "kl-gate",
                    help="dir for the candidate's log")
    args = ap.parse_args(argv)
    shared = shlex.split(args.args)
    try:
        stock = resolve_perplexity(args.stock)
        candidate = resolve_perplexity(args.candidate)
        Path(args.cache).mkdir(parents=True, exist_ok=True)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        corpus, corpus_sha = _corpus(args)
        ref = reference(stock, args.model, corpus, corpus_sha, shared, args.cache)
        log = Path(args.out, f"{args.name}.log")
        _run(candidate_cmd(candidate, args.model, corpus, ref, shared,
                           shlex.split(args.candidate_args)), log)
        r = parse_kld_log(log.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"kl_gate: {e}", file=sys.stderr)
        return 2
    text, code = report(args.name, r)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
