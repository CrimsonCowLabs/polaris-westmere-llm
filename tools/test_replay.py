import contextlib
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from replay import replay_cap, replay_one, replay_record


@contextlib.contextmanager
def fake_llama_server(default_tokens=5, token_delay=0.0):
    """A local stand-in for llama-server's streaming chat endpoint. Each POST
    streams `max_tokens` content chunks (or `default_tokens` without a cap),
    `token_delay` seconds apart, then a final chunk with timings and [DONE].
    Yields (url, requests): each request is {"body", "arrived", "tokens"}."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen = {"body": body, "arrived": time.monotonic(), "tokens": 0}
            requests.append(seen)
            n = body.get("max_tokens", default_tokens)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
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


if __name__ == "__main__":
    unittest.main()
