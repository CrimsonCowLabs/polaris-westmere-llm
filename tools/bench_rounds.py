"""Summarize interleaved llama-bench rounds: stock vs patched, per round and pooled.

Reads the `bench-<build>-<round>.jsonl` files that `bench/phase2/patched-vs-stock.sh`
writes (`llama-bench -o jsonl`, one row per test) and prints two Markdown tables:
each round's mean ± sd and the mean ± sd and range over every rep, then, per test,
stock vs patched with a verdict. "Beyond spread" means every patched rep is faster
(or slower) than every stock rep; overlapping ranges are "within spread".

    python3 tools/bench_rounds.py OUT_DIR

Exits 0 after printing, 2 if OUT_DIR has no bench files or they don't add up: an
empty or unreadable file, a round missing a test, or builds with different rounds.
"""

import json
import re
import statistics
import sys
from pathlib import Path

FILE = re.compile(r"^bench-(?P<build>.+)-(?P<round>\d+)\.jsonl$")


def test_name(row):
    """llama-bench's name for a row: pp<n>, tg<n> or pp<n>+tg<n>."""
    parts = [f"pp{row['n_prompt']}"] if row["n_prompt"] else []
    parts += [f"tg{row['n_gen']}"] if row["n_gen"] else []
    return "+".join(parts)


def load_rounds(directory):
    """{build: [(round, [row, ...]), ...]}, rounds in numeric order.
    An empty or unparseable round file is an error, not a missing round."""
    out = {}
    for path in Path(directory).iterdir():
        m = FILE.match(path.name)
        if not m:
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"{path.name} has no results (did that llama-bench run fail?)")
        out.setdefault(m["build"], []).append((int(m["round"]), rows))
    for rounds in out.values():
        rounds.sort(key=lambda x: x[0])
    return out


def _sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def summarize(rounds):
    """{test: {build: {rounds, round_sds, mean, sd, min, max, n}}} in tok/s.
    Every build must have the same rounds, and every round every test: a round
    that is missing a test (a llama-bench that died part-way) is an error."""
    numbers = {build: [r for r, _ in build_rounds] for build, build_rounds in rounds.items()}
    if len({tuple(n) for n in numbers.values()}) > 1:
        raise ValueError(f"the builds have different rounds: {numbers}")
    tests = {test_name(row) for build_rounds in rounds.values()
             for _, rows in build_rounds for row in rows}
    reps = {}
    for build, build_rounds in rounds.items():
        for r, rows in build_rounds:
            names = {test_name(row) for row in rows}
            for test in sorted(tests - names):
                raise ValueError(f"{test} is missing from {build} round {r}")
            for row in rows:
                reps.setdefault(test_name(row), {}).setdefault(build, []).append(
                    row["samples_ts"])
    out = {}
    for test, builds in reps.items():
        for build, per_round in builds.items():
            pooled = [x for r in per_round for x in r]
            out.setdefault(test, {})[build] = {
                "rounds": [statistics.fmean(r) for r in per_round],
                "round_sds": [_sd(r) for r in per_round],
                "mean": statistics.fmean(pooled), "sd": _sd(pooled),
                "min": min(pooled), "max": max(pooled), "n": len(pooled)}
    return out


def verdict(stock, patched):
    if patched["min"] > stock["max"]:
        return "faster, beyond spread"
    if patched["max"] < stock["min"]:
        return "slower, beyond spread"
    return "within spread"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        rounds = load_rounds(argv[0])
        if not rounds:
            print(f"no bench-<build>-<round>.jsonl files in {argv[0]}", file=sys.stderr)
            return 2
        s = summarize(rounds)
    except (OSError, ValueError, KeyError) as e:  # JSONDecodeError is a ValueError
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print("| test | build | rounds (mean ± sd) | all reps (mean ± sd, range) | reps |")
    print("|---|---|---|--:|--:|")
    for test, builds in s.items():
        for build, b in builds.items():
            per = " / ".join(f"{m:.2f} ± {sd:.2f}" for m, sd in zip(b["rounds"], b["round_sds"]))
            print(f"| {test} | {build} | {per} | {b['mean']:.2f} ± {b['sd']:.2f} "
                  f"({b['min']:.2f}–{b['max']:.2f}) | {b['n']} |")
    print()
    print("| test | stock | patched | stock range | patched range | patched/stock | verdict |")
    print("|---|--:|--:|--:|--:|--:|---|")
    for test, builds in s.items():
        if "stock" not in builds or "patched" not in builds:
            continue
        st, pa = builds["stock"], builds["patched"]
        print(f"| {test} | {st['mean']:.2f} | {pa['mean']:.2f} | {st['min']:.2f}–{st['max']:.2f} "
              f"| {pa['min']:.2f}–{pa['max']:.2f} | {pa['mean'] / st['mean']:.3f}x "
              f"| {verdict(st, pa)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
