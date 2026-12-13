import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from prefill_sweep import crossover, main, parse_bench, render


def bench_line(n_prompt, avg_ts, stddev_ts, n_gen=0):
    # Trimmed llama-bench -o jsonl record (the fields the summary reads).
    return json.dumps({"n_prompt": n_prompt, "n_gen": n_gen, "n_depth": 0,
                       "avg_ts": avg_ts, "stddev_ts": stddev_ts})


class ParseBench(unittest.TestCase):
    def test_maps_prompt_size_to_rate_and_spread(self):
        lines = [bench_line(8, 5.649111, 0.004279), bench_line(128, 40.7, 0.2)]
        self.assertEqual(parse_bench(lines), {8: (5.649111, 0.004279), 128: (40.7, 0.2)})

    def test_generation_and_deep_tests_are_not_prefill_rows(self):
        deep = json.loads(bench_line(128, 30.0, 0.1))
        deep["n_depth"] = 16384
        lines = [bench_line(128, 40.7, 0.2), bench_line(0, 4.5, 0.1, n_gen=64),
                 bench_line(128, 20.0, 0.1, n_gen=64), json.dumps(deep)]
        self.assertEqual(parse_bench(lines), {128: (40.7, 0.2)})


class Crossover(unittest.TestCase):
    CPU = {8: (5.6, 0), 16: (5.7, 0), 32: (5.7, 0), 64: (5.8, 0)}

    def test_smallest_batch_where_the_gpu_is_at_least_as_fast(self):
        gpu = {8: (1.5, 0), 16: (3.0, 0), 32: (13.1, 0), 64: (23.1, 0)}
        self.assertEqual(crossover(self.CPU, gpu), 32)

    def test_none_when_the_gpu_never_catches_up(self):
        self.assertIsNone(crossover(self.CPU, {8: (1.0, 0), 64: (5.0, 0)}))

    def test_a_later_dip_below_the_cpu_moves_the_crossover_past_it(self):
        gpu = {8: (6.0, 0), 16: (5.0, 0), 32: (13.1, 0), 64: (23.1, 0)}
        self.assertEqual(crossover(self.CPU, gpu), 32)

    def test_only_sizes_measured_in_both(self):
        self.assertEqual(crossover(self.CPU, {16: (5.0, 0), 64: (9.0, 0), 512: (99, 0)}), 64)


class Render(unittest.TestCase):
    def test_one_row_per_batch_size_fastest_setting_in_bold(self):
        md = render({"offload-default": {8: (5.64, 0.01), 64: (23.1, 0.8)},
                     "no-op-offload": {8: (5.71, 0.02), 64: (5.8, 0.04)}})
        self.assertEqual(md.splitlines(), [
            "| batch | offload-default | no-op-offload |",
            "|--:|--:|--:|",
            "| 8 | 5.6 ± 0.0 | **5.7 ± 0.0** |",
            "| 64 | **23.1 ± 0.8** | 5.8 ± 0.0 |",
        ])

    def test_size_missing_from_a_setting_is_a_dash(self):
        md = render({"a": {8: (5.0, 0.1), 16: (6.0, 0.1)}, "b": {16: (7.0, 0.1)}})
        self.assertIn("| 8 | **5.0 ± 0.1** | – |", md.splitlines())

    def test_seconds_per_batch_with_the_quickest_in_bold(self):
        # 8 tokens at 5 t/s take 1.6 s; 64 at 32 t/s take 2 s.
        md = render({"gpu": {8: (8.0, 0.4), 64: (32.0, 0.8)},
                     "cpu": {8: (5.0, 0.1), 64: (16.0, 0.1)}}, seconds=True)
        self.assertEqual(md.splitlines(), [
            "| batch | gpu (s) | cpu (s) |",
            "|--:|--:|--:|",
            "| 8 | **1.00** | 1.60 |",
            "| 64 | **2.00** | 4.00 |",
        ])

    def test_seconds_for_a_zero_rate_is_a_dash(self):
        md = render({"gpu": {8: (0.0, 0.0)}, "cpu": {8: (4.0, 0.1)}}, seconds=True)
        self.assertIn("| 8 | – | **2.00** |", md.splitlines())


class Main(unittest.TestCase):
    def test_table_from_each_setting_file_then_the_crossover(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "offload-default.jsonl").write_text("\n".join(
                [bench_line(16, 5.7, 0.0), bench_line(32, 13.1, 0.6)]) + "\n")
            Path(d, "no-op-offload.jsonl").write_text("\n".join(
                [bench_line(16, 5.8, 0.0), bench_line(32, 6.0, 0.0)]) + "\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main([d])
        lines = buf.getvalue().splitlines()
        self.assertEqual(lines[0], "| batch | no-op-offload | offload-default |")
        self.assertIn("| 32 | 6.0 ± 0.0 | **13.1 ± 0.6** |", lines)
        self.assertEqual(lines[-1], "crossover (offload-default at least as fast as "
                                    "no-op-offload from here up): batch 32")

    def test_seconds_flag_prints_time_per_batch(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "offload-default.jsonl").write_text(bench_line(32, 16.0, 0.5) + "\n")
            Path(d, "no-op-offload.jsonl").write_text(bench_line(32, 20.0, 0.1) + "\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main([d, "--seconds"])
        self.assertIn("| 32 | **1.60** | 2.00 |", buf.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main()
