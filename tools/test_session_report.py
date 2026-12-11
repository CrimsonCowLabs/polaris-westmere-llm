import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from session_report import first_turn, history_rewrites, main, warm_turns


def rec(ttft_ms, prompt_ms, tools=True):
    request = {"messages": [{"role": "user", "content": "x"}]}
    if tools:
        request["tools"] = [{"type": "function", "function": {"name": "bash"}}]
    return {"path": "/v1/chat/completions", "request": request,
            "metrics": {"ttft_ms": ttft_ms,
                        "server_timings": {"prompt_ms": prompt_ms,
                                               "predicted_per_second": 4.5}}}


# Phase 0's recorded session: OpenCode's title request (no tools) went first,
# and the agent turn queued behind it on the single slot.
TITLE = rec(12284.0, 11617.0, tools=False)
PHASE0_FIRST_TURN = rec(128623.0, 66057.0)


class FirstTurn(unittest.TestCase):
    def test_skips_the_title_request_and_reports_the_agent_turn(self):
        ft = first_turn([TITLE, PHASE0_FIRST_TURN, rec(14576.0, 13862.0)])
        self.assertEqual(ft["index"], 2)
        self.assertAlmostEqual(ft["ttft_s"], 128.623)
        self.assertAlmostEqual(ft["prompt_s"], 66.057)

    def test_wait_is_ttft_beyond_prefill_as_a_share_of_prefill(self):
        ft = first_turn([TITLE, PHASE0_FIRST_TURN])
        self.assertAlmostEqual(ft["wait_s"], 62.566)
        self.assertAlmostEqual(ft["wait_share"], 0.94715, places=5)

    def test_unqueued_turn_has_almost_no_wait(self):
        ft = first_turn([rec(67000.0, 66000.0), TITLE])
        self.assertEqual(ft["index"], 1)
        self.assertAlmostEqual(ft["wait_share"], 1 / 66, places=4)

    def test_a_failed_agent_request_is_not_the_first_turn(self):
        failed = dict(rec(None, None), status=500)
        ok = dict(PHASE0_FIRST_TURN, status=200)
        self.assertEqual(first_turn([TITLE, failed, ok])["index"], 3)

    def test_an_agent_request_the_client_aborted_is_not_the_first_turn(self):
        aborted = dict(rec(None, None), status=200, client_aborted=True)
        self.assertEqual(first_turn([TITLE, aborted, PHASE0_FIRST_TURN])["index"], 3)

    def test_no_agent_turn_means_no_answer(self):
        self.assertIsNone(first_turn([TITLE]))

    def test_missing_ttft_or_timings_leave_wait_unknown(self):
        no_token = rec(None, 66000.0)
        ft = first_turn([no_token])
        self.assertIsNone(ft["ttft_s"])
        self.assertIsNone(ft["wait_share"])
        no_timings = {"path": "/v1/chat/completions",
                      "request": {"tools": [{}]}, "metrics": {"ttft_ms": 5000.0}}
        ft = first_turn([no_timings])
        self.assertIsNone(ft["prompt_s"])
        self.assertIsNone(ft["wait_s"])


def turn(*messages, tools=True):
    request = {"messages": [{"role": r, "content": c} for r, c in messages]}
    if tools:
        request["tools"] = [{"type": "function", "function": {"name": "bash"}}]
    return {"path": "/v1/chat/completions", "request": request, "metrics": {}}


SYS = ("system", "You are opencode.")


class HistoryRewrites(unittest.TestCase):
    def test_a_session_that_only_appends_has_no_rewrites(self):
        self.assertEqual(history_rewrites([
            turn(SYS, ("user", "add --since")),
            turn(SYS, ("user", "add --since"), ("assistant", "ok"), ("tool", "ran")),
        ]), [])

    def test_a_summary_replacing_earlier_turns_is_a_rewrite(self):
        before = turn(SYS, ("user", "add --since"), ("assistant", "ok"), ("tool", "ran"))
        compacted = turn(SYS, ("user", "Summary: added --since"), ("user", "continue"))
        self.assertEqual(history_rewrites([before, compacted]),
                         [{"index": 2, "shared": 1, "previous": 4}])

    def test_side_requests_without_tools_are_not_part_of_the_conversation(self):
        # OpenCode's title and compaction-summary requests carry no tools and
        # their own system prompt; the agent conversation resumes after them.
        title = turn(("system", "Generate a title."), ("user", "add --since"), tools=False)
        first = turn(SYS, ("user", "add --since"))
        before = turn(SYS, ("user", "add --since"), ("assistant", "ok"), ("tool", "ran"))
        summarize = turn(("system", "You are a context summarization agent."),
                         ("user", "Here is the conversation so far: ..."), tools=False)
        compacted = turn(SYS, ("user", "What did we do so far?"), ("assistant", "## Objective"),
                         ("user", "Continue if you have next steps"))
        self.assertEqual(history_rewrites([title, first, before, summarize, compacted]),
                         [{"index": 5, "shared": 1, "previous": 4}])

    def test_an_aborted_turn_resent_with_the_same_history_is_not_a_rewrite(self):
        # The agent turn went out with a partial assistant reply appended by the
        # client, the client hung up, then resent from the last good history.
        first = turn(SYS, ("user", "add --since"))
        interrupted = dict(turn(SYS, ("user", "add --since"), ("assistant", "ok"),
                                ("tool", "ran")), status=200, client_aborted=True)
        resent = turn(SYS, ("user", "add --since"), ("assistant", "ok, retrying"))
        self.assertEqual(history_rewrites([first, interrupted, resent]), [])

    def test_a_request_that_did_not_complete_is_never_a_rewrite(self):
        before = turn(SYS, ("user", "add --since"), ("assistant", "ok"), ("tool", "ran"))
        for extra in ({"status": 500}, {"status": 200, "client_aborted": True},
                      {"status": 200, "upstream_failed": True}):
            with self.subTest(**extra):
                broken = dict(turn(SYS, ("user", "Summary"), ("user", "continue")), **extra)
                self.assertEqual(history_rewrites([before, broken]), [])

    def test_a_compaction_after_an_aborted_turn_is_measured_against_the_last_completed_one(self):
        before = turn(SYS, ("user", "add --since"), ("assistant", "ok"), ("tool", "ran"))
        aborted = dict(turn(SYS, ("user", "add --since"), ("assistant", "ok"), ("tool", "ran"),
                            ("assistant", "partial")), status=200, client_aborted=True)
        compacted = turn(SYS, ("user", "Summary: added --since"), ("user", "continue"))
        self.assertEqual(history_rewrites([before, aborted, compacted]),
                         [{"index": 3, "shared": 1, "previous": 4}])


def row(ttft_s, cache_n, prompt_n, pp_tps):
    return {"ttft_s": ttft_s, "cache_n": cache_n, "prompt_n": prompt_n, "pp_tps": pp_tps,
            "tg_n": None, "tg_tps": None}


class WarmTurns(unittest.TestCase):
    # Phase 0 rows 2, 6, 8, 9 and 10: a cold prefill, then four warm turns.
    ROWS = [row(128.6, 0, 11625, 176), row(10.0, 13725, 119, 13), row(5.9, 17530, 125, 26),
            row(5.6, 17669, 120, 25), row(8.8, 17844, 590, 73)]

    def test_turns_that_reuse_a_cached_prefix(self):
        w = warm_turns(self.ROWS)
        self.assertEqual((w["requests"], w["new_median"], w["pp_tps_median"]), (4, 122.5, 25.5))
        self.assertAlmostEqual(w["ttft_median"], 7.35)
        self.assertAlmostEqual(w["ttft_total"], 30.3)

    def test_a_warm_turn_without_a_first_token_is_left_out_of_ttft(self):
        w = warm_turns([row(None, 13633, 92, 21), row(6.0, 25055, 130, 25)])
        self.assertEqual((w["requests"], w["ttft_median"], w["ttft_total"]), (2, 6.0, 6.0))

    def test_none_without_warm_turns(self):
        self.assertIsNone(warm_turns([row(128.6, 0, 11625, 176)]))


def warm_rec(ttft_ms, cache_n, prompt_n, pps):
    r = rec(ttft_ms, 1000.0)
    r["metrics"]["server_timings"].update(cache_n=cache_n, prompt_n=prompt_n,
                                          prompt_per_second=pps)
    return r


class Report(unittest.TestCase):
    def report(self, records):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "s.jsonl")
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(str(path))
            return out.getvalue()

    def test_names_the_first_turn_its_prefill_and_its_wait(self):
        out = self.report([TITLE, PHASE0_FIRST_TURN])
        self.assertIn("\n\nfirst turn #2: TTFT 128.6 s, prefill 66.1 s, wait 62.6 s (+95%)\n",
                      out)

    def test_lists_each_history_rewrite(self):
        before = turn(SYS, ("user", "add --since"), ("assistant", "ok"), ("tool", "ran"))
        compacted = turn(SYS, ("user", "Summary: added --since"), ("user", "continue"))
        self.assertIn("\nhistory rewrites: #2 (keeps 1 of 4 messages)\n",
                      self.report([before, compacted]))

    def test_says_when_the_session_only_appends(self):
        self.assertIn("\nhistory rewrites: none\n",
                      self.report([turn(SYS), turn(SYS, ("user", "hi"))]))

    def test_an_aborted_turn_that_is_resent_is_not_a_history_rewrite(self):
        first = turn(SYS, ("user", "add --since"))
        aborted = dict(turn(SYS, ("user", "add --since"), ("assistant", "partial")),
                       status=200, client_aborted=True)
        resent = turn(SYS, ("user", "add --since"))
        self.assertIn("\nhistory rewrites: none\n", self.report([first, aborted, resent]))

    def test_summarizes_the_warm_turns(self):
        out = self.report([warm_rec(128623.0, 0, 11625, 176.0),
                           warm_rec(5900.0, 17530, 125, 26.0),
                           warm_rec(5600.0, 17669, 120, 25.0)])
        self.assertIn("\nwarm turns 2: TTFT median 5.8 s, total 11.5 s · "
                      "new tokens median 122 · prefill median 25.5 t/s\n", out)

    def test_warm_turns_leave_out_requests_that_did_not_complete(self):
        failed = dict(warm_rec(1000.0, 17000, 50, 99.0), status=500)
        aborted = dict(warm_rec(2000.0, 17100, 60, 98.0), status=200, client_aborted=True)
        out = self.report([warm_rec(128623.0, 0, 11625, 176.0),
                           warm_rec(5900.0, 17530, 125, 26.0), failed, aborted,
                           warm_rec(5600.0, 17669, 120, 25.0)])
        self.assertIn("\nwarm turns 2: TTFT median 5.8 s, total 11.5 s · "
                      "new tokens median 122 · prefill median 25.5 t/s\n", out)

    def test_no_first_turn_line_without_an_agent_turn(self):
        self.assertNotIn("first turn", self.report([TITLE]))

    def test_a_session_without_decode_timings_reports_decode_as_unknown(self):
        # Every request capped before decode produced a rate (or every one failed).
        def no_decode(ttft_ms, **extra):
            r = dict(rec(ttft_ms, 1000.0), **extra)
            del r["metrics"]["server_timings"]["predicted_per_second"]
            return r
        out = self.report([no_decode(5000.0), no_decode(None, status=500)])
        self.assertIn("\nrequests 1 (1 excluded: 1 HTTP error) · TTFT median 5.0 s, "
                      "max 5.0 s, total 5 s · "
                      "decode median - tok/s\n", out)

    def test_summary_leaves_out_requests_that_did_not_complete_and_says_why(self):
        ok = rec(5000.0, 1000.0)
        failed = dict(rec(1000.0, 1000.0), status=500)
        aborted = dict(rec(2000.0, 1000.0), status=200, client_aborted=True)
        cut = dict(rec(3000.0, 1000.0), status=200, upstream_failed=True)
        out = self.report([ok, failed, aborted, cut, rec(7000.0, 1000.0)])
        self.assertIn("\nrequests 2 (3 excluded: 1 HTTP error, 1 client abort, "
                      "1 upstream failure) · TTFT median 6.0 s, max 7.0 s, total 12 s · "
                      "decode median 4.50 tok/s\n", out)

    def test_summary_of_a_session_where_every_request_completed_is_unchanged(self):
        out = self.report([rec(5000.0, 1000.0), rec(7000.0, 1000.0)])
        self.assertIn("\nrequests 2 · TTFT median 6.0 s, max 7.0 s, total 12 s · "
                      "decode median 4.50 tok/s\n", out)

    def test_a_ttft_of_zero_counts_in_the_ttft_stats(self):
        out = self.report([rec(0.0, 0.0), rec(4000.0, 1000.0), rec(5000.0, 1000.0)])
        self.assertIn("\nrequests 3 · TTFT median 4.0 s, max 5.0 s, total 9 s · ", out)

    def test_a_session_where_every_request_failed_still_reports(self):
        failed = {"path": "/v1/chat/completions", "status": 500,
                  "request": {"messages": []}, "metrics": {}}
        out = self.report([failed, failed])
        self.assertIn("\nrequests 0 (2 excluded: 2 HTTP errors) · TTFT median - s, "
                      "max - s, total - s · "
                      "decode median - tok/s\n", out)
        self.assertIn("\nhistory rewrites: none\n", out)


if __name__ == "__main__":
    unittest.main()
