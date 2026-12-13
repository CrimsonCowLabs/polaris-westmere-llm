"""Summarize bench/phase1/prefill-sweep.sh output: prefill t/s per batch size
(rows) for each offload setting (columns, one llama-bench JSONL file each).

    python3 tools/prefill_sweep.py bench-results/prefill-sweep
"""

import argparse
import json
import sys
from pathlib import Path


def parse_bench(lines):
    """{n_prompt: (avg t/s, stddev t/s)} from llama-bench -o jsonl prompt tests
    (pN at depth 0; generation and -d tests are skipped)."""
    out = {}
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("n_gen") or r.get("n_depth") or not r.get("n_prompt"):
            continue
        out[r["n_prompt"]] = (r["avg_ts"], r["stddev_ts"])
    return out


def crossover(cpu, gpu):
    """Smallest batch size from which the GPU is at least as fast as the CPU at
    every larger measured size (sizes measured in both only), or None."""
    sizes = sorted(set(cpu) & set(gpu))
    best = None
    for n in reversed(sizes):
        if gpu[n][0] < cpu[n][0]:
            break
        best = n
    return best


def render(table, seconds=False):
    """Markdown table: one row per batch size, one column per setting
    ({setting: parse_bench() result}), t/s ± stddev, the fastest in bold.
    With `seconds`, each cell is the time for the batch (size / mean t/s), with
    no spread (read it from the t/s table)."""
    names = list(table)
    sizes = sorted({n for runs in table.values() for n in runs})
    heads = [f"{k} (s)" for k in names] if seconds else names
    out = ["| batch | " + " | ".join(heads) + " |", "|--:|" + "--:|" * len(names)]
    for n in sizes:
        rates = {k: table[k][n][0] for k in names if n in table[k]}
        best = max(rates, key=rates.get)
        cells = []
        for k in names:
            if n not in table[k]:
                cells.append("–")
                continue
            ts, sd = table[k][n]
            if seconds and ts <= 0:  # a failed size: no time to show
                cells.append("–")
                continue
            cell = f"{n / ts:.2f}" if seconds else f"{ts:.1f} ± {sd:.1f}"
            cells.append(f"**{cell}**" if k == best else cell)
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", help="prefill-sweep.sh output directory (one NAME.jsonl per setting)")
    ap.add_argument("--cpu", default="no-op-offload", help="setting that keeps experts on the CPU")
    ap.add_argument("--gpu", default="offload-default", help="setting that offloads them")
    ap.add_argument("--seconds", action="store_true",
                    help="print the time per batch (s) instead of t/s")
    a = ap.parse_args(argv)
    table = {}
    for p in sorted(Path(a.dir).glob("*.jsonl")):
        runs = parse_bench(p.read_text().splitlines())
        if runs:
            table[p.stem] = runs
    if not table:
        sys.exit(f"no llama-bench results in {a.dir}")
    print(render(table, a.seconds), end="")
    if a.cpu in table and a.gpu in table:
        n = crossover(table[a.cpu], table[a.gpu])
        print(f"\ncrossover ({a.gpu} at least as fast as {a.cpu} from here up): "
              + (f"batch {n}" if n is not None else "none measured"))


if __name__ == "__main__":
    main()
