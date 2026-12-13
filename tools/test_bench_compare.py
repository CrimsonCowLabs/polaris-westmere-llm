import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench_compare import compare, load, main


def row(impl="rust", ws="streamed", median=40.0, q1=39.9, q3=40.1, kernel="mxfp4_q8_0",
        processes=(39.0, 41.0)):
    return {"kernel": kernel, "impl": impl, "working_set": ws,
            "ns_per_block": {"median": median, "q1": q1, "q3": q3,
                             "min": q1 - 1, "max": q3 + 1},
            "process_medians": {"min": processes[0], "max": processes[1]}}


def results(*rows, sha="abc"):
    return {"schema": "pwl-kernel-bench/1", "git_sha": sha, "results": list(rows)}


class Compare(unittest.TestCase):
    def test_speedup_is_old_time_over_new_time(self):
        [c] = compare(results(row(median=40.0)), results(row(median=20.0)))
        self.assertEqual(c["key"], ("mxfp4_q8_0", "rust", "streamed"))
        self.assertEqual((c["old"], c["new"], c["speedup"]), (40.0, 20.0, 2.0))

    def test_overlapping_process_median_ranges_are_within_spread(self):
        # The IQRs (one process's noise) are disjoint; what decides is how far the
        # median moves between processes.
        old = results(row(median=40.0, q1=39.9, q3=40.1, processes=(39.0, 41.0)))
        new = results(row(median=40.8, q1=40.7, q3=40.9, processes=(40.5, 42.0)))
        [c] = compare(old, new)
        self.assertTrue(c["within_spread"])

    def test_disjoint_process_median_ranges_are_a_real_change(self):
        old = results(row(median=40.0, processes=(39.0, 41.0)))
        [c] = compare(old, results(row(median=42.0, processes=(41.5, 43.0))))
        self.assertFalse(c["within_spread"])
        [c] = compare(old, results(row(median=37.0, processes=(36.0, 38.5))))
        self.assertFalse(c["within_spread"])

    def test_a_row_in_one_file_only_is_listed_without_a_ratio(self):
        old = results(row(kernel="gone"), row())
        new = results(row(), row(kernel="added"))
        by_kernel = {c["key"][0]: c for c in compare(old, new)}
        self.assertEqual(set(by_kernel), {"gone", "mxfp4_q8_0", "added"})
        self.assertEqual((by_kernel["gone"]["new"], by_kernel["gone"]["speedup"]), (None, None))
        self.assertEqual((by_kernel["added"]["old"], by_kernel["added"]["speedup"]), (None, None))


class Baseline(unittest.TestCase):
    """The committed Phase 2 baseline, written by the Rust harness, reads back here."""

    PATH = Path(__file__).resolve().parent.parent / "docs" / "bench" / "phase2-kernels.json"

    def test_the_baseline_compares_with_itself(self):
        doc = load(self.PATH)
        rows = compare(doc, doc)
        self.assertEqual({c["key"] for c in rows},
                         {("mxfp4_q8_0", i, w) for i in ("rust", "ggml")
                          for w in ("in-cache", "streamed")})
        self.assertTrue(all(c["speedup"] == 1.0 and c["within_spread"] for c in rows))

    def test_the_phase3_baseline_has_the_ssse3_kernel_beside_the_scalar_port_and_ggml(self):
        new = load(self.PATH.with_name("phase3-kernels.json"))
        rows = {c["key"]: c for c in compare(load(self.PATH), new)}
        self.assertEqual(set(rows), {("mxfp4_q8_0", i, w) for i in ("rust", "scalar", "ggml")
                                     for w in ("in-cache", "streamed")})
        # The export ("rust") is the SSSE3 kernel now: faster than Phase 2's scalar export
        # outside the spread, on both working sets.
        for ws in ("in-cache", "streamed"):
            c = rows[("mxfp4_q8_0", "rust", ws)]
            self.assertGreater(c["speedup"], 1.0)
            self.assertFalse(c["within_spread"])


class Main(unittest.TestCase):
    def run_main(self, *docs):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, doc in enumerate(docs):
                p = Path(d) / f"{i}.json"
                p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
                paths.append(str(p))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(paths)
            return code, out.getvalue(), err.getvalue()

    def test_prints_the_speedup_per_row(self):
        code, out, _ = self.run_main(results(row(median=40.0), sha="old1"),
                                     results(row(median=20.0), sha="new2"))
        self.assertEqual(code, 0)
        self.assertIn("old1", out)
        self.assertIn("new2", out)
        [line] = [l for l in out.splitlines() if l.startswith("mxfp4_q8_0")]
        self.assertEqual(line.split()[:6], ["mxfp4_q8_0", "rust", "streamed", "40.00", "20.00", "2.000x"])

    def test_a_long_implementation_name_keeps_its_columns_apart(self):
        # Phase 3 times the scalar port beside the export ("rust") and ggml.
        code, out, _ = self.run_main(results(row(impl="scalar", median=40.0)),
                                     results(row(impl="scalar", median=40.0)))
        self.assertEqual(code, 0)
        [line] = [l for l in out.splitlines() if l.startswith("mxfp4_q8_0")]
        self.assertEqual(line.split()[:3], ["mxfp4_q8_0", "scalar", "streamed"])

    def test_a_file_that_is_not_a_results_file_exits_2(self):
        code, _, err = self.run_main({"results": []}, results(row()))
        self.assertEqual(code, 2)
        self.assertIn("pwl-kernel-bench", err)
        code, _, err = self.run_main("{not json", results(row()))
        self.assertEqual(code, 2)

    def test_a_row_missing_its_statistics_exits_2(self):
        broken = results({"kernel": "mxfp4_q8_0", "impl": "rust", "working_set": "streamed"})
        code, _, err = self.run_main(broken, results(row()))
        self.assertEqual(code, 2)
        self.assertIn("ns_per_block", err)
        no_spread = row()
        del no_spread["process_medians"]
        code, _, err = self.run_main(results(no_spread), results(row()))
        self.assertEqual(code, 2)
        self.assertIn("process_medians", err)

    def test_needs_exactly_two_files(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            main(["one.json"])
        self.assertEqual(e.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
