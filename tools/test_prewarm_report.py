import io
import json
import unittest
from contextlib import redirect_stdout

from prewarm_report import main, parse_journal, parse_since, report


def ev(event, ts=1000.0, **fields):
    return {"event": event, "ts": ts, **fields}


class Report(unittest.TestCase):
    def test_each_terminal_prewarm_event_is_one_turn_boundary(self):
        r = report([ev("prewarm_done"), ev("prewarm_failed"), ev("prewarm_cancelled"),
                    ev("prewarm_skipped"), ev("prewarm_done")])
        self.assertEqual(r["turn_boundaries"], 5)
        self.assertEqual(r["counts"], {"prewarm_done": 2, "prewarm_failed": 1,
                                       "prewarm_cancelled": 1, "prewarm_skipped": 1,
                                       "prewarm_reused_unfinished": 0})

    def test_reuse_events_are_not_boundaries_of_their_own(self):
        r = report([ev("prewarm_done"), ev("prewarm_reused_unfinished", wait_s=30.0),
                    ev("prewarm_done"), ev("prewarm_done"), ev("prewarm_done")])
        self.assertEqual(r["turn_boundaries"], 4)
        self.assertEqual(r["reused_unfinished"], 1)
        self.assertEqual(r["reused_share"], 0.25)

    def test_median_wait_is_over_the_turns_that_reused_an_unfinished_prewarm(self):
        events = [ev("prewarm_done"), ev("prewarm_reused_unfinished", wait_s=10.0),
                  ev("prewarm_done"), ev("prewarm_reused_unfinished", wait_s=40.0),
                  ev("prewarm_done"), ev("prewarm_reused_unfinished", wait_s=70.0),
                  ev("prewarm_skipped")]
        self.assertEqual(report(events)["median_wait_s"], 40.0)

    def test_fast_replies_are_reused_unfinished_plus_skipped(self):
        events = ([ev("prewarm_done"), ev("prewarm_reused_unfinished", wait_s=5.0)]
                  + [ev("prewarm_skipped")] * 2 + [ev("prewarm_cancelled"),
                                                   ev("prewarm_failed")]
                  + [ev("prewarm_done")] * 4)
        r = report(events)
        self.assertEqual(r["turn_boundaries"], 9)
        self.assertEqual(r["skipped"], 2)
        self.assertEqual(r["fast_replies"], 3)
        self.assertAlmostEqual(r["fast_reply_share"], 3 / 9)
        self.assertAlmostEqual(r["reused_share"], 1 / 9)

    def test_no_events_gives_no_shares(self):
        r = report([])
        self.assertEqual(r["turn_boundaries"], 0)
        self.assertIsNone(r["reused_share"])
        self.assertIsNone(r["fast_reply_share"])
        self.assertIsNone(r["median_wait_s"])
        self.assertIsNone(r["first_ts"])

    def test_the_period_spans_the_first_and_last_event(self):
        r = report([ev("prewarm_done", ts=200.0), ev("prewarm_skipped", ts=100.0),
                    ev("prewarm_done", ts=900.0)])
        self.assertEqual((r["first_ts"], r["last_ts"]), (100.0, 900.0))

    def test_since_leaves_out_earlier_events(self):
        r = report([ev("prewarm_skipped", ts=100.0), ev("prewarm_done", ts=500.0)],
                   since=500.0)
        self.assertEqual(r["turn_boundaries"], 1)
        self.assertEqual(r["fast_replies"], 0)


class ParseJournal(unittest.TestCase):
    def test_keeps_event_lines_and_ignores_the_rest(self):
        lines = ["pre-warming 100.1.2.3:8081 -> http://100.1.2.3:8080",
                 json.dumps(ev("prewarm_done", elapsed_s=79.0)),
                 "Traceback (most recent call last):",
                 '{"not": "an event"}',
                 "[1, 2]",
                 "{broken json",
                 json.dumps(ev("prewarm_reused_unfinished", wait_s=3.5)) + "\n"]
        self.assertEqual([e["event"] for e in parse_journal(lines)],
                         ["prewarm_done", "prewarm_reused_unfinished"])


class ParseSince(unittest.TestCase):
    def test_an_iso_utc_timestamp(self):
        self.assertEqual(parse_since("2026-12-13T12:00:00Z"), 1797163200.0)

    def test_a_timestamp_without_a_zone_is_utc(self):
        self.assertEqual(parse_since("2026-12-13 12:00:00"), 1797163200.0)

    def test_epoch_seconds(self):
        self.assertEqual(parse_since("1797163200"), 1797163200.0)


JOURNAL = "\n".join([
    "pre-warming 100.1.2.3:8081 -> http://100.1.2.3:8080",
    json.dumps(ev("prewarm_done", ts=1797163100.0)),  # before --since
    json.dumps(ev("prewarm_done", ts=1797163300.0)),
    json.dumps(ev("prewarm_reused_unfinished", ts=1797163301.0, wait_s=24.0)),
    json.dumps(ev("prewarm_skipped", ts=1797163400.0)),
    json.dumps(ev("prewarm_done", ts=1797163500.0)),
    json.dumps(ev("prewarm_done", ts=1797163600.0)),
]) + "\n"


class Cli(unittest.TestCase):
    def run_main(self, argv, stdin):
        out = io.StringIO()
        with redirect_stdout(out):
            main(argv, stdin=io.StringIO(stdin))
        return out.getvalue()

    def test_reads_a_journal_from_stdin_and_prints_the_trigger_figures(self):
        out = self.run_main(["--since", "2026-12-13T12:00:00Z"], JOURNAL)
        self.assertIn("turn boundaries: 4", out)
        self.assertIn("reused an unfinished pre-warm: 1 (25.0%), median wait 24.0 s", out)
        self.assertIn("skipped (replied before the pre-warm was sent): 1", out)
        self.assertIn("fast replies (reused unfinished + skipped): 2 (50.0%)", out)
        self.assertIn("2026-12-13 12:01:40 UTC", out)  # first event counted
        self.assertIn("fast-reply share", out)  # says which share #36 uses

    def test_reads_a_journal_file(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".log") as f:
            f.write(JOURNAL)
            f.flush()
            out = self.run_main([f.name], "")
        self.assertIn("turn boundaries: 5", out)

    def test_an_empty_journal_says_so(self):
        self.assertIn("turn boundaries: 0", self.run_main([], ""))

    def test_json_output(self):
        out = self.run_main(["--json"], JOURNAL)
        self.assertEqual(json.loads(out)["turn_boundaries"], 5)


if __name__ == "__main__":
    unittest.main()
