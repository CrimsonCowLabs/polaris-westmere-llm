"""Compare two kernel-microbenchmark results files, per kernel.

    python3 tools/bench_compare.py OLD.json NEW.json

The files come from `cargo bench -p pwl-difftest --bench kernels` (README, "Kernel
crate"). For each (kernel, implementation, working set) it prints the old and new
median ns per block, the speed-up (old / new, so above 1 is faster) and whether the
two runs' ranges of per-process medians overlap ("within spread": no change the runs
can tell apart; a run's processes differ by more than one process's IQR). Exit 0, or 2
if a file can't be read or isn't a results file.
"""

import argparse
import json
import sys

SCHEMA = "pwl-kernel-bench/1"


def _key(r):
    return (r["kernel"], r["impl"], r["working_set"])


def compare(old, new):
    """One entry per (kernel, impl, working set) in either file, old file's order first:
    old and new median ns/block, the speed-up (old / new) and whether the two runs'
    process-median ranges overlap. A row in one file only has None for the other side."""
    olds = {_key(r): r for r in old["results"]}
    news = {_key(r): r for r in new["results"]}
    keys = list(olds) + [k for k in news if k not in olds]
    out = []
    for k in keys:
        o, n = olds.get(k), news.get(k)
        c = {"key": k, "old": o and o["ns_per_block"]["median"],
             "new": n and n["ns_per_block"]["median"], "speedup": None, "within_spread": None}
        if o and n:
            c["speedup"] = c["old"] / c["new"]
            op, np_ = o["process_medians"], n["process_medians"]
            c["within_spread"] = op["min"] <= np_["max"] and np_["min"] <= op["max"]
        out.append(c)
    return out


def load(path):
    """A results file, checked for everything compare() reads."""
    with open(path) as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} results file")
    for i, r in enumerate(doc.get("results", ())):
        try:
            _key(r)
            stats = [r["ns_per_block"]["median"], r["process_medians"]["min"],
                     r["process_medians"]["max"]]
            if not all(isinstance(x, (int, float)) for x in stats):
                raise TypeError("a non-numeric statistic")
        except (KeyError, TypeError) as e:
            raise ValueError(f"result {i}: missing or bad {e} (needs kernel, impl, working_set, "
                             f"ns_per_block median and process_medians min/max)") from None
    return doc


def _describe(doc):
    return " ".join(f"{k}={doc[k]}" for k in ("git_sha", "date", "host", "cpu") if k in doc)


def _num(x, fmt):
    return "-" if x is None else format(x, fmt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", help="the earlier results file (the baseline)")
    ap.add_argument("new", help="the later results file")
    args = ap.parse_args(argv)
    argv = [args.old, args.new]
    docs = []
    for path in argv:
        try:
            docs.append(load(path))
        except (OSError, ValueError) as e:  # JSONDecodeError is a ValueError
            print(f"ERROR: {path}: {e}", file=sys.stderr)
            return 2
    old, new = docs
    print(f"old: {argv[0]} ({_describe(old)})")
    print(f"new: {argv[1]} ({_describe(new)})")
    print(f"{'kernel':<14}{'impl':<6}{'working set':<13}{'old ns/blk':>11}{'new ns/blk':>11}"
          f"{'speed-up':>10}  within spread")
    for c in compare(old, new):
        kernel, impl, ws = c["key"]
        spread = {None: "-", True: "yes", False: "no"}[c["within_spread"]]
        speedup = "-" if c["speedup"] is None else f"{c['speedup']:.3f}x"
        print(f"{kernel:<14}{impl:<6}{ws:<13}{_num(c['old'], '.2f'):>11}{_num(c['new'], '.2f'):>11}"
              f"{speedup:>10}  {spread}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
