import contextlib
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from replay import replay_cap, replay_one, replay_record, turn_ends, with_answer


@contextlib.contextmanager
def fake_llama_server(default_tokens=5, token_delay=0.0, stream=None):
    """A local stand-in for llama-server's streaming chat endpoint. Each POST
    streams `max_tokens` content chunks (or `default_tokens` without a cap),
    `token_delay` seconds apart, then a final chunk with timings and [DONE];
    or, given `stream`, exactly those lines.
    Yields (url, requests): each request is {"path", "body", "arrived", "tokens"}."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen = {"path": self.path, "body": body, "arrived": time.monotonic(),
                    "tokens": 0}
            requests.append(seen)
            n = body.get("max_tokens", default_tokens)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if stream is not None:
                for line in stream:
                    self.wfile.write(line)
                return
            for _ in range(n):
                time.sleep(token_delay)
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                self.wfile.flush()
                seen["tokens"] += 1
            self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"length"}],'
                             b'"timings":{"predicted_n":%d}}\n\n' % n)
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def record(chunks=3, **flags):
    """A recproxy record whose client received `chunks` token chunks."""
    return {"path": "/v1/chat/completions", "status": 200,
            "request": {"messages": [{"role": "user", "content": "hi"}]},
            "metrics": {"ttft_ms": 100.0, "completion_chunks": chunks,
                        "decode_tps": None, "server_timings": None}, **flags}


class AbortedCap(unittest.TestCase):
    def sent(self, rec, max_tokens=None):
        with fake_llama_server() as (url, requests):
            replay_one(url, rec, max_tokens)
        return requests[0]["body"]

    def test_aborted_request_is_capped_at_the_tokens_the_client_received(self):
        self.assertEqual(self.sent(record(3, client_aborted=True))["max_tokens"], 3)

    def test_aborted_request_uses_the_smaller_of_its_cap_and_the_global_cap(self):
        self.assertEqual(self.sent(record(3, client_aborted=True), 8)["max_tokens"], 3)
        self.assertEqual(self.sent(record(40, client_aborted=True), 8)["max_tokens"], 8)

    def test_aborted_before_any_token_is_capped_at_one_not_zero(self):
        self.assertEqual(self.sent(record(0, client_aborted=True))["max_tokens"], 1)

    def test_aborted_request_is_capped_at_the_chunks_delivered_to_the_client(self):
        # recproxy counted a 4th chunk it got from upstream but failed to send.
        rec = record(4, client_aborted=True)
        rec["metrics"]["delivered_chunks"] = 3
        self.assertEqual(replay_cap(rec), (3, True))
        self.assertEqual(self.sent(rec)["max_tokens"], 3)

    def test_nothing_delivered_is_still_capped_at_one_not_zero(self):
        rec = record(1, client_aborted=True)
        rec["metrics"]["delivered_chunks"] = 0
        self.assertEqual(replay_cap(rec), (1, True))

    def test_delivered_cap_against_the_global_cap(self):
        rec = record(4, client_aborted=True)
        rec["metrics"]["delivered_chunks"] = 3
        self.assertEqual(replay_cap(rec, 3), (3, False))
        self.assertEqual(replay_cap(rec, 4), (3, True))

    def test_older_aborted_records_still_cap_at_the_chunks_received(self):
        # Recorded before delivered_chunks existed.
        self.assertEqual(replay_cap(record(4, client_aborted=True)), (4, True))

    def test_completed_request_is_sent_as_before(self):
        self.assertNotIn("max_tokens", self.sent(record(3)))
        self.assertEqual(self.sent(record(3), 8)["max_tokens"], 8)

    def test_upstream_failure_is_not_capped(self):
        self.assertNotIn("max_tokens", self.sent(record(3, upstream_failed=True)))
        self.assertEqual(self.sent(record(3, upstream_failed=True), 8)["max_tokens"], 8)

    def test_upstream_failure_before_the_response_is_replayed_in_full(self):
        # recproxy's record when llama-server never answered: no status, no chunks.
        rec = dict(record(0, upstream_failed=True), metrics={
            "ttft_ms": None, "completion_chunks": 0, "decode_tps": None,
            "server_timings": None})
        del rec["status"]
        self.assertNotIn("max_tokens", self.sent(rec))
        with fake_llama_server() as (url, _):
            out = replay_record(url, rec)
        self.assertEqual(out["metrics"]["completion_chunks"], 5)
        self.assertNotIn("abort_capped", out)

    def test_request_body_is_otherwise_the_recorded_one_streamed(self):
        body = self.sent(record(3, client_aborted=True))
        self.assertEqual(body, {"messages": [{"role": "user", "content": "hi"}],
                                "stream": True, "max_tokens": 3})


class ReplayOutput(unittest.TestCase):
    def replayed(self, rec, max_tokens=None):
        with fake_llama_server() as (url, _):
            return replay_record(url, rec, max_tokens)

    def test_marks_a_request_capped_because_it_was_aborted(self):
        out = self.replayed(record(3, client_aborted=True))
        self.assertIs(out["abort_capped"], True)
        self.assertEqual(out["metrics"]["completion_chunks"], 3)

    def test_marks_it_when_the_abort_cap_is_below_the_global_cap(self):
        self.assertIs(self.replayed(record(3, client_aborted=True), 8)["abort_capped"], True)

    def test_no_mark_when_the_global_cap_is_the_smaller(self):
        self.assertNotIn("abort_capped", self.replayed(record(40, client_aborted=True), 8))

    def test_no_mark_when_both_caps_are_equal(self):
        # The global cap alone would have replayed it the same way.
        self.assertNotIn("abort_capped", self.replayed(record(8, client_aborted=True), 8))

    def test_completed_request_output_is_unchanged(self):
        rec = record(3)
        out = self.replayed(rec)
        self.assertEqual(set(out), {"path", "request", "metrics"})
        self.assertEqual((out["path"], out["request"]), (rec["path"], rec["request"]))
        self.assertEqual(out["metrics"]["completion_chunks"], 5)


def chat(*messages, tools=True):
    req = {"model": "m", "messages": list(messages)}
    if tools:
        req["tools"] = [{"type": "function", "function": {"name": "read"}}]
    return {"path": "/v1/chat/completions", "status": 200, "request": req,
            "metrics": {"ttft_ms": 1.0, "completion_chunks": 1, "decode_tps": None,
                        "server_timings": None}}


SYS = {"role": "system", "content": "sys"}
U1 = {"role": "user", "content": "add a flag"}
CALL = {"role": "assistant", "content": "", "reasoning_content": "r",
        "tool_calls": [{"id": "c", "type": "function",
                        "function": {"name": "read", "arguments": "{}"}}]}
RESULT = {"role": "tool", "tool_call_id": "c", "content": "file"}
ANSWER = {"role": "assistant", "content": "Done."}
U2 = {"role": "user", "content": "now docs"}
CALL2 = dict(CALL, reasoning_content="r2")


def two_turns():
    """Turn 1 is records 0-1 (1 ends it with ANSWER), turn 2 is records 2-3."""
    return [chat(SYS, U1), chat(SYS, U1, CALL, RESULT),
            chat(SYS, U1, CALL, RESULT, ANSWER, U2),
            chat(SYS, U1, CALL, RESULT, ANSWER, U2, CALL2, RESULT)]


class TurnEnds(unittest.TestCase):
    def test_the_request_whose_answer_the_next_turn_resends_ends_a_turn(self):
        self.assertEqual(turn_ends(two_turns()), {1: 4})

    def test_a_tool_call_step_does_not(self):
        self.assertEqual(turn_ends(two_turns()[:2]), {})

    def test_the_last_request_does_not(self):
        self.assertNotIn(3, turn_ends(two_turns()))
        self.assertEqual(turn_ends(two_turns()[:3]), {1: 4})

    def test_a_rewritten_history_does_not(self):
        recs = two_turns()[:2] + [chat(SYS, {"role": "user", "content": "summary"}, U2)]
        self.assertEqual(turn_ends(recs), {})

    def test_a_non_chat_record_is_skipped(self):
        recs = two_turns()
        recs[0] = {"path": "/completion", "request": "text", "metrics": {}}
        self.assertEqual(turn_ends(recs), {1: 4})


class WithAnswer(unittest.TestCase):
    def test_later_requests_resend_the_new_answer(self):
        recs = two_turns()
        out = with_answer(recs, 1, 4, "Done, differently.\n")
        for j in (2, 3):
            self.assertEqual(out[j]["request"]["messages"][4],
                             {"role": "assistant", "content": "Done, differently.\n"})
            self.assertEqual(out[j]["request"]["messages"][:4], recs[j]["request"]["messages"][:4])
            self.assertEqual(out[j]["request"]["messages"][5:], recs[j]["request"]["messages"][5:])
        self.assertEqual(out[:2], recs[:2])

    def test_other_fields_of_the_resent_answer_are_kept(self):
        recs = two_turns()
        for rec in recs[2:]:
            rec["request"]["messages"][4] = dict(ANSWER, name="build")
        out = with_answer(recs, 1, 4, "x")
        self.assertEqual(out[2]["request"]["messages"][4],
                         {"role": "assistant", "content": "x", "name": "build"})

    def test_the_recording_is_not_modified(self):
        recs = two_turns()
        before = json.dumps(recs)
        with_answer(recs, 1, 4, "x")
        self.assertEqual(json.dumps(recs), before)

    def test_a_later_request_that_no_longer_carries_the_answer_is_left_alone(self):
        compacted = chat(SYS, {"role": "user", "content": "summary"}, U2, CALL2, RESULT)
        recs = two_turns() + [compacted]
        self.assertEqual(with_answer(recs, 1, 4, "x")[4], compacted)


def answering_server(content_lines):
    """A fake llama-server that streams a final answer made of content_lines."""
    return fake_llama_server(stream=[
        b'data: ' + json.dumps({"choices": [{"delta": {"content": c}}]}).encode() + b"\n\n"
        for c in content_lines] + [
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n', b"data: [DONE]\n\n"])


class TurnEndReplay(unittest.TestCase):
    def test_a_turn_end_line_carries_the_answer_as_streamed(self):
        with answering_server(["Done", ".\n"]) as (url, _):
            out = replay_record(url, two_turns()[1], turn_end=True)
        self.assertEqual(out["turn_answer"], "Done.\n")

    def test_a_turn_end_that_called_a_tool_has_no_answer(self):
        with fake_llama_server() as (url, _):  # stops at "length"
            out = replay_record(url, two_turns()[1], turn_end=True)
        self.assertIsNone(out["turn_answer"])

    def test_a_seed_is_sent_when_given(self):
        with fake_llama_server() as (url, served):
            replay_record(url, two_turns()[1], seed=37)
            replay_record(url, two_turns()[1])
        self.assertEqual(served[0]["body"]["seed"], 37)
        self.assertNotIn("seed", served[1]["body"])


if __name__ == "__main__":
    unittest.main()
