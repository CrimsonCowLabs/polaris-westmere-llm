import contextlib
import io
import json
import socket
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from recproxy import make_proxy, measure_stream


def sse(obj_json: str) -> bytes:
    return b"data: " + obj_json.encode() + b"\n"


ROLE = sse('{"choices":[{"delta":{"role":"assistant","content":null}}]}')


def tok(text: str, field: str = "content") -> bytes:
    return sse('{"choices":[{"delta":{"%s":"%s"}}]}' % (field, text))


class MeasureStream(unittest.TestCase):
    def test_ttft_is_first_token_not_role_chunk(self):
        events = [(10.10, ROLE), (10.75, tok("Hi")), (10.85, tok("!"))]
        m = measure_stream(events, t_request=10.0)
        self.assertAlmostEqual(m["ttft_ms"], 750.0)

    def test_reasoning_tokens_count_as_first_token(self):
        events = [(5.0, ROLE), (5.4, tok("think", "reasoning_content")), (5.9, tok("A"))]
        m = measure_stream(events, t_request=5.0)
        self.assertAlmostEqual(m["ttft_ms"], 400.0)

    def test_tool_call_deltas_count_as_tokens(self):
        call = sse('{"choices":[{"delta":{"tool_calls":[{"index":0,"function":'
                   '{"arguments":"{\\"path\\""}}]}}]}')
        events = [(0.1, ROLE), (2.5, call), (2.7, call)]
        m = measure_stream(events, t_request=0.0)
        self.assertAlmostEqual(m["ttft_ms"], 2500.0)
        self.assertEqual(m["completion_chunks"], 2)

    def test_decode_rate_counts_intervals_between_token_chunks(self):
        times = [1.0, 1.1, 1.2, 1.3, 1.5]
        events = [(0.9, ROLE)] + [(t, tok("x")) for t in times]
        m = measure_stream(events, t_request=0.0)
        self.assertEqual(m["completion_chunks"], 5)
        self.assertAlmostEqual(m["decode_tps"], 8.0)

    def test_keeps_llama_server_timings_from_final_chunk(self):
        final = sse('{"choices":[{"delta":{},"finish_reason":"stop"}],'
                    '"timings":{"cache_n":4000,"prompt_n":96,"prompt_ms":812.5,'
                    '"predicted_n":2,"predicted_per_second":11.2}}')
        events = [(0.1, ROLE), (0.9, tok("a")), (1.0, tok("b")), (1.01, final),
                  (1.02, b"data: [DONE]\n")]
        m = measure_stream(events, t_request=0.0)
        self.assertEqual(m["server_timings"]["cache_n"], 4000)
        self.assertEqual(m["server_timings"]["prompt_ms"], 812.5)
        self.assertEqual(m["completion_chunks"], 2)

    def test_stream_with_no_tokens_reports_no_ttft(self):
        events = [(0.1, ROLE), (0.2, b"data: [DONE]\n")]
        m = measure_stream(events, t_request=0.0)
        self.assertIsNone(m["ttft_ms"])
        self.assertIsNone(m["decode_tps"])



UPSTREAM_BODY = (
    b'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"cache_n":7}}\n\n'
    b"data: [DONE]\n\n"
)


class FakeLlamaServer(BaseHTTPRequestHandler):
    received = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        FakeLlamaServer.received.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part in UPSTREAM_BODY.split(b"\n\n")[:-1]:
            self.wfile.write(part + b"\n\n")
            self.wfile.flush()

    def do_GET(self):
        body = b'{"data":[{"id":"gpt-oss-20b"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Proxy(unittest.TestCase):
    def setUp(self):
        FakeLlamaServer.received = []
        self.upstream = serve(ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaServer))
        self.record = Path(tempfile.mkdtemp()) / "session.jsonl"
        up = "http://127.0.0.1:%d" % self.upstream.server_port
        self.proxy = serve(make_proxy(("127.0.0.1", 0), up, self.record))
        self.base = "http://127.0.0.1:%d" % self.proxy.server_port

    def tearDown(self):
        for s in (self.proxy, self.upstream):
            s.shutdown()
            s.server_close()

    def post(self, path, payload):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as resp:
            return resp.read()

    def test_streamed_completion_passes_through_and_is_recorded(self):
        request = {"model": "gpt-oss-20b", "stream": True,
                   "messages": [{"role": "user", "content": "hi"}]}
        body = self.post("/v1/chat/completions", request)

        self.assertEqual(body, UPSTREAM_BODY)
        self.assertEqual(FakeLlamaServer.received,
                         [("/v1/chat/completions", json.dumps(request).encode())])
        records = [json.loads(l) for l in self.record.read_text().splitlines()]
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["path"], "/v1/chat/completions")
        self.assertEqual(rec["request"], request)
        self.assertEqual(rec["status"], 200)
        self.assertEqual(rec["metrics"]["completion_chunks"], 2)
        self.assertEqual(rec["metrics"]["server_timings"], {"cache_n": 7})
        self.assertGreater(rec["metrics"]["ttft_ms"], 0)
        self.assertNotIn("client_aborted", rec)

    def test_get_passes_through_without_recording(self):
        with urllib.request.urlopen(self.base + "/v1/models") as resp:
            self.assertEqual(json.loads(resp.read()), {"data": [{"id": "gpt-oss-20b"}]})
        self.assertFalse(self.record.exists() and self.record.read_text())


SLOW_CHUNKS = 200  # at 20 ms each: ~4 s if the proxy kept reading after the client left


class SlowLlamaServer(BaseHTTPRequestHandler):
    """Streams tokens slowly, like decode; notes how far it got before the
    proxy hung up on it."""
    sent = 0
    done = threading.Event()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            self.wfile.write(ROLE + b"\n")
            for _ in range(SLOW_CHUNKS):
                self.wfile.write(tok("x") + b"\n")
                self.wfile.flush()
                SlowLlamaServer.sent += 1
                time.sleep(0.02)
        except OSError:
            pass
        finally:
            SlowLlamaServer.done.set()

    def log_message(self, *args):
        pass


class ClientAbort(unittest.TestCase):
    """OpenCode aborts its title request mid-stream: the proxy must still
    record what it saw, and stop reading the upstream stream."""

    def setUp(self):
        SlowLlamaServer.sent = 0
        SlowLlamaServer.done = threading.Event()
        self.upstream = serve(ThreadingHTTPServer(("127.0.0.1", 0), SlowLlamaServer))
        self.record = Path(tempfile.mkdtemp()) / "session.jsonl"
        up = "http://127.0.0.1:%d" % self.upstream.server_port
        self.proxy = serve(make_proxy(("127.0.0.1", 0), up, self.record))

    def tearDown(self):
        for s in (self.proxy, self.upstream):
            s.shutdown()
            s.server_close()

    def test_a_client_that_hangs_up_mid_stream_is_recorded_as_aborted(self):
        request = {"model": "gpt-oss-20b", "stream": True,
                   "messages": [{"role": "user", "content": "title?"}]}
        body = json.dumps(request).encode()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            client = socket.create_connection(("127.0.0.1", self.proxy.server_port),
                                              timeout=5)
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                           b"Content-Type: application/json\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body) + body)
            got = b""
            while b'"content":"x"' not in got:
                data = client.recv(4096)
                self.assertTrue(data, "proxy closed before forwarding a token")
                got += data
            client.close()

            deadline = time.monotonic() + 2.0
            while not (self.record.exists() and self.record.read_text()):
                self.assertLess(time.monotonic(), deadline, "no record written")
                time.sleep(0.02)
            # The proxy closed the upstream connection instead of draining it.
            self.assertTrue(SlowLlamaServer.done.wait(2.0))

        self.assertLess(SlowLlamaServer.sent, SLOW_CHUNKS)
        records = [json.loads(l) for l in self.record.read_text().splitlines()]
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertTrue(rec["client_aborted"])
        self.assertEqual(rec["request"], request)
        self.assertEqual(rec["status"], 200)
        self.assertGreaterEqual(rec["metrics"]["completion_chunks"], 1)
        self.assertGreater(rec["metrics"]["ttft_ms"], 0)
        self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
