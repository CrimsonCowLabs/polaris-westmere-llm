import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kl_gate import (DEFAULT_ARGS, base_cmd, build_corpus, cache_key, candidate_cmd, main,
                     parse_commit, report, resolve_perplexity)
from test_kld_report import LOG, stats


class Verdict(unittest.TestCase):
    def test_a_candidate_within_the_gate_passes_and_exits_0(self):
        text, code = report("stock-vs-stock", stats(kld_mean=0.0, top_p_same=100.0, ppl_ratio=1.0))
        self.assertEqual(code, 0)
        self.assertTrue(text.splitlines()[-1].startswith("KL gate: PASS"))

    def test_a_candidate_past_any_limit_fails_and_exits_1(self):
        for bad in (dict(kld_mean=0.0342), dict(top_p_same=97.03), dict(ppl_ratio=1.0135)):
            text, code = report("q8_0", stats(**bad))
            self.assertEqual(code, 1, bad)
            self.assertIn("FAIL", text.splitlines()[-1])

    def test_the_report_is_a_table_row_with_the_reasons(self):
        text, _ = report("q8_0", stats(kld_mean=0.0342))
        lines = text.splitlines()
        self.assertEqual(lines[0], "| candidate vs stock | mean KLD | 99% KLD | max KLD "
                                   "| same top p | PPL(Q)/PPL(base) | gate |")
        self.assertTrue(lines[2].startswith("| q8_0 | 0.034200 ± 0.000000 |"))
        self.assertIn("mean KLD 0.034200 > 0.01", lines[2])
        self.assertEqual(lines[-1], "KL gate: FAIL (mean KLD ≤ 0.01, same top p ≥ 98.0%, "
                                    "PPL ratio ≤ 1.005)")


class CacheKey(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.model = Path(self.dir.name, "gpt-oss-20b-MXFP4.gguf")
        self.model.write_bytes(b"GGUF" + bytes(100))
        self.key = lambda **kw: cache_key(**{"model": self.model, "stock_commit": "0bc838c75",
                                             "corpus_sha256": "ab" * 32,
                                             "args": ["-c", "8192"], **kw})

    def tearDown(self):
        self.dir.cleanup()

    def test_is_stable_while_model_and_stock_commit_are_unchanged(self):
        self.assertEqual(self.key(), self.key())

    def test_names_the_model_and_the_stock_commit(self):
        self.assertTrue(self.key().startswith("gpt-oss-20b-MXFP4-0bc838c75-"), self.key())

    def test_a_new_stock_commit_is_a_new_key(self):
        self.assertNotEqual(self.key(), self.key(stock_commit="1234567aa"))

    def test_a_changed_model_file_is_a_new_key(self):
        before = self.key()
        self.model.write_bytes(b"GGUF" + bytes(101))
        self.assertNotEqual(before, self.key())
        st = self.model.stat()
        after_size = self.key()
        os.utime(self.model, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        self.assertNotEqual(after_size, self.key())

    def test_the_same_model_by_another_path_is_the_same_key(self):
        link = Path(self.dir.name, "link.gguf")
        link.symlink_to(self.model)
        self.assertEqual(self.key(), self.key(model=link))

    def test_a_different_corpus_or_reference_args_is_a_new_key(self):
        self.assertNotEqual(self.key(), self.key(corpus_sha256="cd" * 32))
        self.assertNotEqual(self.key(), self.key(args=["-c", "4096"]))


class Commands(unittest.TestCase):
    def test_the_default_args_are_phase_1s_gate_setup(self):
        # docs/bench/phase1.md, "KV cache type: KL divergence vs f16 KV"
        self.assertEqual(" ".join(DEFAULT_ARGS),
                         "-c 8192 --chunks 10 -b 2048 -ub 512 -ngl 99 --n-cpu-moe 16 -t 12 "
                         "-C 0xfff --cpu-strict 1 --load-mode none")

    def test_the_stock_run_saves_the_reference_logits(self):
        self.assertEqual(base_cmd("/s/llama-perplexity", "m.gguf", "code.txt", "ref.kld", ["-c", "8"]),
                         ["/s/llama-perplexity", "-m", "m.gguf", "-f", "code.txt", "-c", "8",
                          "--kl-divergence-base", "ref.kld"])

    def test_the_candidate_run_scores_against_them_with_its_extra_args_last(self):
        self.assertEqual(candidate_cmd("/c/llama-perplexity", "m.gguf", "code.txt", "ref.kld",
                                       ["-c", "8"], ["-ctk", "q8_0"]),
                         ["/c/llama-perplexity", "-m", "m.gguf", "-f", "code.txt", "-c", "8",
                          "-ctk", "q8_0", "--kl-divergence-base", "ref.kld", "--kl-divergence"])


class Builds(unittest.TestCase):
    def test_reads_the_commit_from_either_version_format(self):
        self.assertEqual(parse_commit("version: 1.1.1-dev (build 13150, commit 0bc838c75)\n"
                                      "built with GNU 15.2.0 for Linux x86_64\n"), "0bc838c75")
        self.assertEqual(parse_commit("version: 4567 (a1b2c3d4)\nbuilt with cc\n"), "a1b2c3d4")

    def test_a_version_without_a_commit_is_an_error(self):
        with self.assertRaises(ValueError):
            parse_commit("version: 0 (unknown)\n")

    def test_a_build_dir_or_a_binary_names_llama_perplexity(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d, "bin", "llama-perplexity")
            exe.parent.mkdir()
            exe.write_text("#!/bin/sh\n")
            exe.chmod(0o755)
            self.assertEqual(resolve_perplexity(d), exe)
            self.assertEqual(resolve_perplexity(exe.parent), exe)
            self.assertEqual(resolve_perplexity(exe), exe)
            with self.assertRaises(FileNotFoundError):
                resolve_perplexity(Path(d, "nope"))


class Corpus(unittest.TestCase):
    def make_repo(self, d, files):
        for name, text in files.items():
            Path(d, name).parent.mkdir(parents=True, exist_ok=True)
            Path(d, name).write_text(text)
        git = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t",
               "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", d], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "c"], check=True)

    def test_is_llama_cpp_src_cpp_and_h_in_git_ls_files_order(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_repo(d, {"src/b.cpp": "B", "src/a.h": "A", "src/models/m.cpp": "M",
                               "src/x.py": "X", "README.md": "R"})
            self.assertEqual(build_corpus(d), b"ABM")

    def test_is_the_committed_source_not_a_patched_working_tree(self):
        # a Phase 2 patch on the submodule must not change the gate corpus
        with tempfile.TemporaryDirectory() as d:
            self.make_repo(d, {"src/a.cpp": "A\n", "src/b.h": "B\n"})
            Path(d, "src/a.cpp").write_text("patched\n")
            Path(d, "src/new.cpp").write_text("new\n")
            self.assertEqual(build_corpus(d), b"A\nB\n")

def fake_perplexity(build, commit, kld="0.000000", top="100.000", fail=False):
    """A llama-perplexity stand-in: --version, a reference run that writes the
    logits file (or, with fail, part of it and then exits 1), and a
    --kl-divergence run that prints a summary. Every call is logged to
    <build>/calls."""
    exe = Path(build, "bin", "llama-perplexity")
    exe.parent.mkdir(parents=True)
    log = LOG.replace("0.002345 ±", f"{kld} ±").replace("98.123 ±", f"{top} ±")
    exe.write_text(f"""#!{sys.executable}
import sys
a = sys.argv[1:]
open({str(Path(build, "calls"))!r}, "a").write(" ".join(a) + "\\n")
if a == ["--version"]:
    print("version: 1.1.1-dev (build 1, commit {commit})", file=sys.stderr)
elif "--kl-divergence" in a:
    print({log!r})
else:
    open(a[a.index("--kl-divergence-base") + 1], "w").write("logits")
    sys.exit({int(fail)})
""")
    exe.chmod(0o755)
    return Path(build)


class Gate(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        self.model = d / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.corpus = d / "code.txt"
        self.corpus.write_text("int main() {}\n")
        self.cache, self.out = d / "cache", d / "out"

    def tearDown(self):
        self.dir.cleanup()

    def gate(self, stock, candidate, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--stock", str(stock), "--candidate", str(candidate),
                         "--model", str(self.model), "--corpus", str(self.corpus),
                         "--cache", str(self.cache), "--out", str(self.out), *extra])
        return code, out.getvalue(), err.getvalue()

    def calls(self, build):
        return Path(build, "calls").read_text().splitlines()

    def reference_runs(self, build):
        return [c for c in self.calls(build)
                if "--kl-divergence-base" in c.split() and "--kl-divergence" not in c.split()]

    def test_stock_vs_stock_passes(self):
        stock = fake_perplexity(Path(self.dir.name, "stock"), "0bc838c75")
        code, out, _ = self.gate(stock, stock)
        self.assertEqual(code, 0)
        self.assertIn("KL gate: PASS", out)
        self.assertEqual(len(self.reference_runs(stock)), 1)

    def test_the_reference_is_reused_while_model_and_stock_commit_are_unchanged(self):
        stock = fake_perplexity(Path(self.dir.name, "stock"), "0bc838c75")
        self.gate(stock, stock)
        _, _, err = self.gate(stock, stock)
        self.assertEqual(len(self.reference_runs(stock)), 1)
        self.assertIn("reusing", err)

    def test_a_new_stock_commit_makes_a_new_reference(self):
        old = fake_perplexity(Path(self.dir.name, "old"), "0bc838c75")
        new = fake_perplexity(Path(self.dir.name, "new"), "1234567ab")
        self.gate(old, old)
        self.gate(new, new)
        self.assertEqual(len(self.reference_runs(new)), 1)

    def test_a_candidate_that_moves_the_logits_fails(self):
        stock = fake_perplexity(Path(self.dir.name, "stock"), "0bc838c75")
        bad = fake_perplexity(Path(self.dir.name, "bad"), "deadbeef0", kld="0.034200",
                              top="97.030")
        code, out, _ = self.gate(stock, bad)
        self.assertEqual(code, 1)
        self.assertIn("KL gate: FAIL", out)
        self.assertIn("mean KLD 0.034200 > 0.01", out)
        self.assertEqual(self.reference_runs(bad), [])  # the reference is always stock's

    def test_candidate_args_reach_the_candidate_run_only(self):
        stock = fake_perplexity(Path(self.dir.name, "stock"), "0bc838c75")
        self.gate(stock, stock, "--candidate-args", "-ctk q8_0 -ctv q8_0", "--name", "q8_0")
        base, = self.reference_runs(stock)
        scored, = [c for c in self.calls(stock) if c.endswith("--kl-divergence")]
        self.assertNotIn("q8_0", base)
        self.assertIn("-ctk q8_0 -ctv q8_0 --kl-divergence-base", scored)
        self.assertTrue(Path(self.out, "q8_0.log").is_file())

    def test_a_failed_reference_run_is_an_error_and_leaves_no_cache(self):
        stock = fake_perplexity(Path(self.dir.name, "stock"), "0bc838c75", fail=True)
        code, _, err = self.gate(stock, stock)
        self.assertEqual(code, 2)
        self.assertIn("base.log", err)
        self.assertFalse(list(self.cache.rglob("ref.kld")))
        self.assertTrue(list(self.cache.rglob("ref.kld.*.tmp")))  # the partial logits
        code, _, _ = self.gate(stock, stock)  # and the next run tries again
        self.assertEqual(len(self.reference_runs(stock)), 2)


if __name__ == "__main__":
    unittest.main()
