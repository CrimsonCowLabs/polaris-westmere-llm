import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from kld_report import GATE, gate_failures, main, parse_kld_log

# Tail of a `llama-perplexity --kl-divergence` log (format strings at 0bc838c,
# tools/perplexity/perplexity.cpp kl_divergence()), trimmed.
LOG = """\
0.09.364.551 I kl_divergence: computing over 12 chunks, n_ctx=8192, batch_size=2048, n_seq=1
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1     12.3456 ±    0.4321       0.00123 ±    0.00045       0.00210 ±    0.00011     1.234 ±  0.050 %    98.765 ±  0.172 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  14.123456 ±   0.123456
Mean PPL(base)                :  14.100000 ±   0.120000
Cor(ln(PPL(Q)), ln(PPL(base))):  99.95%
Mean ln(PPL(Q)/PPL(base))     :   0.001662 ±   0.000312
Mean PPL(Q)/PPL(base)         :   1.001664 ±   0.000312
Mean PPL(Q)-PPL(base)         :   0.023456 ±   0.004400

====== KL divergence statistics ======
Mean    KLD:   0.002345 ±   0.000034
Maximum KLD:   0.912345
99.9%   KLD:   0.123456
99.0%   KLD:   0.023456
95.0%   KLD:   0.008765
Median  KLD:   0.000987

====== Token probability statistics ======
Mean    Δp: -0.012 ± 0.006 %
RMS Δp    :  1.234 ± 0.021 %
Same top p: 98.123 ± 0.061 %
"""


class Parse(unittest.TestCase):
    def test_reads_the_summary_statistics(self):
        r = parse_kld_log(LOG)
        self.assertEqual(r, {"ppl_q": 14.123456, "ppl_base": 14.1,
                             "ppl_ratio": 1.001664, "ppl_ratio_err": 0.000312,
                             "kld_mean": 0.002345, "kld_mean_err": 0.000034,
                             "kld_p99": 0.023456, "kld_max": 0.912345,
                             "top_p_same": 98.123, "top_p_same_err": 0.061})

    def test_a_log_without_kld_statistics_is_an_error(self):
        # e.g. the --kl-divergence-base run, or a run that died
        with self.assertRaises(ValueError):
            parse_kld_log("Final estimate: PPL = 14.1000 +/- 0.12000\n")


def stats(**kw):
    r = {"ppl_q": 14.1, "ppl_base": 14.1, "ppl_ratio": 1.0, "ppl_ratio_err": 0.0,
         "kld_mean": 0.001, "kld_mean_err": 0.0, "kld_p99": 0.01, "kld_max": 0.5,
         "top_p_same": 99.0, "top_p_same_err": 0.1}
    r.update(kw)
    return r


class Gate(unittest.TestCase):
    def test_the_gate_is_mean_kld_top_p_and_ppl_ratio(self):
        self.assertEqual(GATE, {"kld_mean_max": 0.01, "top_p_same_min": 98.0,
                                "ppl_ratio_max": 1.005})

    def test_within_every_limit_passes(self):
        self.assertEqual(gate_failures(stats()), [])

    def test_limits_are_inclusive(self):
        self.assertEqual(gate_failures(stats(kld_mean=0.01, top_p_same=98.0,
                                             ppl_ratio=1.005)), [])

    def test_each_limit_fails_on_its_own(self):
        self.assertEqual(gate_failures(stats(kld_mean=0.0101)),
                         ["mean KLD 0.010100 > 0.01"])
        self.assertEqual(gate_failures(stats(top_p_same=97.9)),
                         ["same top p 97.90% < 98.0%"])
        self.assertEqual(gate_failures(stats(ppl_ratio=1.0061)),
                         ["PPL(Q)/PPL(base) 1.0061 > 1.005"])

    def test_a_lower_perplexity_is_not_a_failure(self):
        self.assertEqual(gate_failures(stats(ppl_ratio=0.99)), [])


class Cli(unittest.TestCase):
    def test_prints_one_row_per_named_log_with_its_verdict(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = Path(d, "q8_0.log"), Path(d, "q4_0.log")
            good.write_text(LOG)
            bad.write_text(LOG.replace("Mean    KLD:   0.002345", "Mean    KLD:   0.012345"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([f"q8_0={good}", f"q4_0={bad}"])
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "| KV vs f16 | mean KLD | 99% KLD | max KLD | same top p "
                                   "| PPL(Q)/PPL(base) | gate |")
        self.assertEqual(lines[2], "| q8_0 | 0.002345 ± 0.000034 | 0.0235 | 0.912 "
                                   "| 98.12 ± 0.06% | 1.0017 ± 0.0003 | pass |")
        self.assertEqual(lines[3], "| q4_0 | 0.012345 ± 0.000034 | 0.0235 | 0.912 "
                                   "| 98.12 ± 0.06% | 1.0017 ± 0.0003 "
                                   "| **FAIL**: mean KLD 0.012345 > 0.01 |")
        self.assertEqual(code, 1)  # any failure fails the run

    def test_an_unreadable_log_is_an_error_not_a_gate_failure(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d, "base.log")
            base.write_text("Final estimate: PPL = 14.1000 +/- 0.12000\n")
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(main([f"base={base}"]), 2)
                self.assertEqual(main([f"x={d}/missing.log"]), 2)
        self.assertIn("base.log", err.getvalue())

    def test_an_unnamed_path_may_contain_an_equals_sign(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "ctk=q8_0.log")
            log.write_text(LOG)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main([str(log)]), 0)
        self.assertIn(f"| {log} | 0.002345", out.getvalue())


if __name__ == "__main__":
    unittest.main()
