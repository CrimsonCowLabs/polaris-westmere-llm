import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench_rounds import load_rounds, main, summarize


def bench_row(samples, n_prompt=0, n_gen=64):
    """One llama-bench jsonl row, as `llama-bench -o jsonl` writes it (fields used here)."""
    mean = sum(samples) / len(samples)
    return {"n_prompt": n_prompt, "n_gen": n_gen, "avg_ts": mean, "stddev_ts": 0.0,
            "samples_ts": list(samples)}


def write_rounds(directory, rounds):
    """rounds: {(build, round): [row, ...]} -> bench-<build>-<round>.jsonl files."""
    for (build, r), rows in rounds.items():
        Path(directory, f"bench-{build}-{r}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in rows))


class Summarize(unittest.TestCase):
    def test_rounds_and_pooled_reps_per_build_and_test(self):
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, {
                ("stock", 1): [bench_row([4.0, 4.2])],
                ("stock", 2): [bench_row([4.4, 4.6])],
                ("patched", 1): [bench_row([5.0, 5.0])],
                ("patched", 2): [bench_row([5.2, 5.4])],
            })
            s = summarize(load_rounds(d))
        stock = s["tg64"]["stock"]
        for got, want in zip(stock["rounds"], [4.1, 4.5], strict=True):
            self.assertAlmostEqual(got, want)
        self.assertAlmostEqual(stock["mean"], 4.3)
        # sample sd of 4.0, 4.2, 4.4, 4.6
        self.assertAlmostEqual(stock["sd"], 0.2581988897, places=9)
        self.assertEqual((stock["min"], stock["max"]), (4.0, 4.6))
        self.assertEqual(stock["n"], 4)
        for got, want in zip(s["tg64"]["patched"]["rounds"], [5.0, 5.3], strict=True):
            self.assertAlmostEqual(got, want)

    def test_tests_are_named_like_llama_bench(self):
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, {("stock", 1): [bench_row([7.0], n_prompt=4, n_gen=0),
                                            bench_row([2.7], n_gen=32)]})
            s = summarize(load_rounds(d))
        self.assertEqual(set(s), {"pp4", "tg32"})

    def test_rounds_sort_numerically_not_as_text(self):
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, {("stock", r): [bench_row([float(r)])] for r in (1, 2, 10)})
            s = summarize(load_rounds(d))
        self.assertEqual(s["tg64"]["stock"]["rounds"], [1.0, 2.0, 10.0])

    def test_an_empty_round_file_is_an_error(self):
        # A failed llama-bench leaves an empty jsonl: a round silently missing
        # would make the A/B look like it had the rounds it asked for.
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, {("stock", 1): [bench_row([4.0])], ("stock", 2): []})
            with self.assertRaisesRegex(ValueError, "bench-stock-2.jsonl"):
                load_rounds(d)

    def test_a_test_missing_from_one_round_is_an_error(self):
        # llama-bench died after pp4 in stock round 2: tg64 would have 1 round
        # against patched's 2, and the per-round columns would not line up.
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, {
                ("stock", 1): [bench_row([7.0], n_prompt=4, n_gen=0), bench_row([4.0])],
                ("stock", 2): [bench_row([7.0], n_prompt=4, n_gen=0)],
                ("patched", 1): [bench_row([7.0], n_prompt=4, n_gen=0), bench_row([5.0])],
                ("patched", 2): [bench_row([7.0], n_prompt=4, n_gen=0), bench_row([5.0])],
            })
            with self.assertRaisesRegex(ValueError, "tg64.*stock.*round 2"):
                summarize(load_rounds(d))

    def test_builds_with_different_rounds_are_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, {("stock", 1): [bench_row([4.0])], ("stock", 2): [bench_row([4.0])],
                             ("patched", 1): [bench_row([5.0])]})
            with self.assertRaisesRegex(ValueError, "rounds"):
                summarize(load_rounds(d))


class Verdict(unittest.TestCase):
    def run_main(self, rounds):
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, rounds)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main([d])
        return rc, out.getvalue()

    def test_patched_faster_than_every_stock_rep_is_beyond_spread(self):
        rc, out = self.run_main({("stock", 1): [bench_row([4.4, 4.6])],
                                 ("patched", 1): [bench_row([4.7, 4.9])]})
        self.assertEqual(rc, 0)
        self.assertIn("| tg64 | 4.50 | 4.80 | 4.40–4.60 | 4.70–4.90 | 1.067x | faster, beyond spread |",
                      out)

    def test_overlapping_ranges_are_within_spread(self):
        rc, out = self.run_main({("stock", 1): [bench_row([4.4, 4.8])],
                                 ("patched", 1): [bench_row([4.7, 4.9])]})
        self.assertIn("| within spread |", out)

    def test_patched_slower_than_every_stock_rep_is_slower(self):
        rc, out = self.run_main({("stock", 1): [bench_row([4.4, 4.6])],
                                 ("patched", 1): [bench_row([4.0, 4.2])]})
        self.assertIn("| slower, beyond spread |", out)

    def test_per_round_table_lists_each_round(self):
        rc, out = self.run_main({("stock", 1): [bench_row([4.0, 4.2])],
                                 ("stock", 2): [bench_row([4.4, 4.6])],
                                 ("patched", 1): [bench_row([5.0])],
                                 ("patched", 2): [bench_row([5.2])]})
        self.assertIn("| tg64 | stock | 4.10 ± 0.14 / 4.50 ± 0.14 | 4.30 ± 0.26 (4.00–4.60) | 4 |", out)

    def test_a_bad_round_exits_2_with_the_reason(self):
        with tempfile.TemporaryDirectory() as d:
            write_rounds(d, {("stock", 1): [bench_row([4.0])], ("stock", 2): []})
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = main([d])
        self.assertEqual(rc, 2)
        self.assertIn("ERROR: bench-stock-2.jsonl", err.getvalue())

    def test_no_bench_files_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = main([d])
        self.assertEqual(rc, 2)
        self.assertIn("no bench-", err.getvalue())


if __name__ == "__main__":
    unittest.main()
