import contextlib
import io
import json
import socket
import struct
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import session_report
from recproxy import (INCOMPLETE_REASONS, completed, incomplete_reason,
                      make_proxy, measure_stream)
from replay import replay_cap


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


class Completed(unittest.TestCase):
    def test_a_normal_record_is_completed(self):
        self.assertTrue(completed({"status": 200}))

    def test_a_replay_record_without_status_is_completed(self):
        self.assertTrue(completed({}))

    def test_an_http_error_is_not_completed(self):
        self.assertFalse(completed({"status": 500}))

    def test_a_client_aborted_record_is_not_completed(self):
        self.assertFalse(completed({"status": 200, "client_aborted": True}))

    def test_an_upstream_failed_record_is_not_completed(self):
        self.assertFalse(completed({"status": 200, "upstream_failed": True}))


# Every record shape recproxy and replay write, and why it didn't complete.
RECORD_SHAPES = [
    ("normal", {"status": 200}, None),
    ("replay, no status", {}, None),
    ("HTTP error", {"status": 500}, "http_error"),
    ("client aborted", {"status": 200, "client_aborted": True}, "client_aborted"),
    ("upstream failed mid-stream", {"status": 200, "upstream_failed": True},
     "upstream_failed"),
    ("upstream failed before the response", {"upstream_failed": True},
     "upstream_failed"),
]


class IncompleteReason(unittest.TestCase):
    def test_gives_the_reason_for_every_record_shape(self):
        for name, rec, reason in RECORD_SHAPES:
            with self.subTest(name):
                self.assertEqual(incomplete_reason(rec), reason)

    def test_completed_exactly_when_there_is_no_reason(self):
        for name, rec, reason in RECORD_SHAPES:
            with self.subTest(name):
                self.assertEqual(completed(rec), reason is None)

    def test_an_http_error_outranks_an_abort_or_upstream_failure(self):
        self.assertEqual(incomplete_reason(
            {"status": 502, "client_aborted": True, "upstream_failed": True}),
            "http_error")

    def test_a_client_abort_outranks_an_upstream_failure(self):
        self.assertEqual(incomplete_reason(
            {"status": 200, "client_aborted": True, "upstream_failed": True}),
            "client_aborted")

    def test_every_reason_has_a_record_shape(self):
        self.assertEqual({r for _, _, r in RECORD_SHAPES if r},
                         set(INCOMPLETE_REASONS))

    def test_the_session_report_has_a_label_for_every_reason(self):
        self.assertEqual(set(session_report.EXCLUDED), set(INCOMPLETE_REASONS))


UPSTREAM_BODY = (
    b'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"cache_n":7}}\n\n'
    b"data: [DONE]\n\n"
)


METRIC_KEYS = {"ttft_ms", "completion_chunks", "decode_tps", "server_timings"}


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
        self.assertEqual(set(rec), {"ts", "path", "status", "request", "metrics"})
        self.assertEqual(set(rec["metrics"]), METRIC_KEYS)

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
        # A plain close lets writes land in the kernel's buffer for a while, and
        # the failed one may be a blank line rather than a token, so only the
        # bounds are fixed here; ClientResetOnAToken pins the count.
        self.assertGreaterEqual(rec["metrics"]["delivered_chunks"], 1)
        self.assertLessEqual(rec["metrics"]["delivered_chunks"],
                             rec["metrics"]["completion_chunks"])
        self.assertGreater(rec["metrics"]["ttft_ms"], 0)
        self.assertNotIn("Traceback", stderr.getvalue())


DELIVERED = 3


class GatedLlamaServer(BaseHTTPRequestHandler):
    """Streams DELIVERED token chunks, waits until told to go on, then streams
    token lines with no blank lines between them (so every line the proxy
    relays from then on is a token chunk) until the proxy hangs up."""
    go_on = threading.Event()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            self.wfile.write(ROLE + b"\n")
            for _ in range(DELIVERED):
                self.wfile.write(tok("x") + b"\n")
            self.wfile.flush()
            GatedLlamaServer.go_on.wait(5.0)
            for _ in range(500):
                self.wfile.write(tok("y"))
                self.wfile.flush()
                time.sleep(0.005)
        except OSError:
            pass

    def log_message(self, *args):
        pass


class ClientResetOnAToken(unittest.TestCase):
    """The client is gone (it reset the connection) when the proxy tries to
    send it a token chunk: that chunk was received from upstream but never
    delivered, so the record counts it in `completion_chunks` but not in
    `delivered_chunks`.

    No timing assumptions: the client resets (SO_LINGER 0, so an RST rather
    than a FIN) only after reading every byte of DELIVERED whole token chunks,
    and only then does the upstream go on, sending nothing but token lines.
    However long the RST takes to reach the proxy's socket (writes before it
    lands still succeed), the send that fails is therefore a token chunk, so
    delivered is exactly received - 1, and at least DELIVERED."""

    REQUEST = {"model": "gpt-oss-20b", "stream": True,
               "messages": [{"role": "user", "content": "title?"}]}

    def setUp(self):
        GatedLlamaServer.go_on = threading.Event()
        self.upstream = serve(ThreadingHTTPServer(("127.0.0.1", 0), GatedLlamaServer))
        self.record = Path(tempfile.mkdtemp()) / "session.jsonl"
        up = "http://127.0.0.1:%d" % self.upstream.server_port
        self.proxy = serve(make_proxy(("127.0.0.1", 0), up, self.record))

    def tearDown(self):
        GatedLlamaServer.go_on.set()
        for s in (self.proxy, self.upstream):
            s.shutdown()
            s.server_close()

    def test_the_token_chunk_whose_send_failed_is_not_counted_as_delivered(self):
        body = json.dumps(self.REQUEST).encode()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            client = socket.create_connection(("127.0.0.1", self.proxy.server_port),
                                              timeout=5)
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                           b"Content-Type: application/json\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body) + body)
            got = b""
            while got.count(tok("x") + b"\n") < DELIVERED:
                data = client.recv(4096)
                self.assertTrue(data, "proxy closed before forwarding the tokens")
                got += data
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            client.close()
            GatedLlamaServer.go_on.set()

            deadline = time.monotonic() + 2.0
            while not (self.record.exists() and self.record.read_text()):
                self.assertLess(time.monotonic(), deadline, "no record written")
                time.sleep(0.02)

        records = [json.loads(l) for l in self.record.read_text().splitlines()]
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertTrue(rec["client_aborted"])
        self.assertEqual(set(rec["metrics"]), METRIC_KEYS | {"delivered_chunks"})
        delivered = rec["metrics"]["delivered_chunks"]
        self.assertGreaterEqual(delivered, DELIVERED)
        self.assertEqual(rec["metrics"]["completion_chunks"], delivered + 1)
        # Replay caps this very record at what was delivered.
        self.assertEqual(replay_cap(rec), (delivered, True))
        self.assertNotIn("Traceback", stderr.getvalue())


UPSTREAM_CHUNKS = 3


class FailingLlamaServer(BaseHTTPRequestHandler):
    """Streams a few tokens, waits until told to go on, then ends the stream
    the way `ending` says:
      "reset"         RST, not a clean close (llama-server killed mid-decode)
      "chunked_drop"  chunked stream, clean close before the last chunk
      "chunked_end"   chunked stream, ended properly (the control case)
    """
    ending = "reset"
    go_on = threading.Event()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        chunked = self.ending.startswith("chunked")
        frame = (lambda d: b"%x\r\n%s\r\n" % (len(d), d)) if chunked else (lambda d: d)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(frame(ROLE + b"\n"))
        for _ in range(UPSTREAM_CHUNKS):
            self.wfile.write(frame(tok("x") + b"\n"))
        self.wfile.flush()
        FailingLlamaServer.go_on.wait(5.0)
        if self.ending == "chunked_end":
            self.wfile.write(frame(b"data: [DONE]\n\n") + b"0\r\n\r\n")
            return
        if self.ending == "reset":
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                       struct.pack("ii", 1, 0))
        self.connection.close()

    def log_message(self, *args):
        pass


class UpstreamFailure(unittest.TestCase):
    """llama-server drops the connection mid-stream: the proxy must still
    record what it saw, marked as an upstream failure, and end the client's
    connection cleanly."""

    def setUp(self):
        FailingLlamaServer.go_on = threading.Event()
        self.upstream = serve(ThreadingHTTPServer(("127.0.0.1", 0), FailingLlamaServer))
        self.record = Path(tempfile.mkdtemp()) / "session.jsonl"
        up = "http://127.0.0.1:%d" % self.upstream.server_port
        self.proxy = serve(make_proxy(("127.0.0.1", 0), up, self.record))

    def tearDown(self):
        FailingLlamaServer.go_on.set()
        FailingLlamaServer.ending = "reset"
        for s in (self.proxy, self.upstream):
            s.shutdown()
            s.server_close()

    REQUEST = {"model": "gpt-oss-20b", "stream": True,
               "messages": [{"role": "user", "content": "hi"}]}

    def stream(self, ending):
        """Run one streamed request whose upstream ends as `ending`; return
        its record and what the proxy wrote to stderr."""
        FailingLlamaServer.ending = ending
        body = json.dumps(self.REQUEST).encode()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            client = socket.create_connection(("127.0.0.1", self.proxy.server_port),
                                              timeout=5)
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                           b"Content-Type: application/json\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body) + body)
            got = b""
            while got.count(b'"content":"x"') < UPSTREAM_CHUNKS:
                data = client.recv(4096)
                self.assertTrue(data, "proxy closed before forwarding the tokens")
                got += data
            FailingLlamaServer.go_on.set()
            # The proxy ends the client's connection (EOF) instead of hanging;
            # the 5 s socket timeout fails the test if it hangs.
            while client.recv(4096):
                pass
            client.close()

            deadline = time.monotonic() + 2.0
            while not (self.record.exists() and self.record.read_text()):
                self.assertLess(time.monotonic(), deadline, "no record written")
                time.sleep(0.02)

        records = [json.loads(l) for l in self.record.read_text().splitlines()]
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["request"], self.REQUEST)
        self.assertEqual(rec["metrics"]["completion_chunks"], UPSTREAM_CHUNKS)
        self.assertGreater(rec["metrics"]["ttft_ms"], 0)
        return rec, stderr.getvalue()

    def assert_upstream_failed(self, rec, stderr):
        self.assertTrue(rec["upstream_failed"])
        self.assertNotIn("client_aborted", rec)
        self.assertEqual(set(rec["metrics"]), METRIC_KEYS)
        self.assertFalse(completed(rec))
        self.assertNotIn("Traceback", stderr)

    def test_an_upstream_reset_mid_stream_is_recorded_as_upstream_failed(self):
        self.assert_upstream_failed(*self.stream("reset"))

    def test_a_chunked_stream_closed_before_its_last_chunk_is_upstream_failed(self):
        self.assert_upstream_failed(*self.stream("chunked_drop"))

    def test_a_chunked_stream_that_ends_properly_is_not_marked(self):
        rec, stderr = self.stream("chunked_end")
        self.assertEqual(set(rec), {"ts", "path", "status", "request", "metrics"})
        self.assertEqual(set(rec["metrics"]), METRIC_KEYS)
        self.assertTrue(completed(rec))
        self.assertNotIn("Traceback", stderr)


def free_port():
    """A local port nothing listens on: bound once, then released."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class HangUpBeforeHeaders(BaseHTTPRequestHandler):
    """Reads the request, then ends its side of the connection without sending
    a response (llama-server crashing on a request). Notes whether the proxy
    then closed its side too, rather than leaving the connection open."""
    proxy_closed = threading.Event()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.connection.shutdown(socket.SHUT_WR)
        self.connection.settimeout(2.0)
        try:
            if self.connection.recv(1) == b"":
                HangUpBeforeHeaders.proxy_closed.set()
        except OSError:
            pass
        self.close_connection = True

    def log_message(self, *args):
        pass


class UpstreamUnreachable(unittest.TestCase):
    """llama-server can't be reached, or drops the connection before sending
    response headers: the proxy must still record the request, marked as an
    upstream failure, and answer the client with a 502."""

    REQUEST = {"model": "gpt-oss-20b", "stream": True,
               "messages": [{"role": "user", "content": "hi"}]}

    def start_proxy(self, upstream_port):
        self.record = Path(tempfile.mkdtemp()) / "session.jsonl"
        self.proxy = serve(make_proxy(("127.0.0.1", 0),
                                      "http://127.0.0.1:%d" % upstream_port, self.record))
        self.addCleanup(self.proxy.server_close)
        self.addCleanup(self.proxy.shutdown)

    def post(self):
        """POST REQUEST through the proxy; return the client's status line,
        the record, and what the proxy wrote to stderr."""
        body = json.dumps(self.REQUEST).encode()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            client = socket.create_connection(("127.0.0.1", self.proxy.server_port),
                                              timeout=5)
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                           b"Content-Type: application/json\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body) + body)
            got = b""
            while data := client.recv(4096):  # the proxy closes it (HTTP/1.0)
                got += data
            client.close()

            deadline = time.monotonic() + 2.0
            while not (self.record.exists() and self.record.read_text()):
                self.assertLess(time.monotonic(), deadline, "no record written")
                time.sleep(0.02)

        records = [json.loads(l) for l in self.record.read_text().splitlines()]
        self.assertEqual(len(records), 1)
        return got.split(b"\r\n", 1)[0], records[0], stderr.getvalue()

    def assert_upstream_failed_before_response(self, status_line, rec, stderr):
        self.assertEqual(status_line.split()[1:2], [b"502"])
        self.assertTrue(rec["upstream_failed"])
        self.assertNotIn("client_aborted", rec)
        # No upstream status: the 502 is the proxy's own answer, not llama-server's.
        self.assertNotIn("status", rec)
        self.assertEqual(rec["request"], self.REQUEST)
        self.assertEqual(rec["path"], "/v1/chat/completions")
        self.assertEqual(rec["metrics"]["completion_chunks"], 0)
        self.assertEqual(set(rec["metrics"]), METRIC_KEYS)
        self.assertIsNone(rec["metrics"]["ttft_ms"])
        self.assertFalse(completed(rec))
        self.assertEqual(stderr, "")

    def test_a_refused_upstream_is_recorded_as_upstream_failed(self):
        self.start_proxy(free_port())
        self.assert_upstream_failed_before_response(*self.post())

    def test_an_upstream_that_closes_before_its_headers_is_upstream_failed(self):
        HangUpBeforeHeaders.proxy_closed = threading.Event()
        upstream = serve(ThreadingHTTPServer(("127.0.0.1", 0), HangUpBeforeHeaders))
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        self.start_proxy(upstream.server_port)
        self.assert_upstream_failed_before_response(*self.post())
        self.assertTrue(HangUpBeforeHeaders.proxy_closed.wait(2.0),
                        "proxy left the upstream connection open")

    def test_the_session_report_counts_it_as_an_upstream_failure(self):
        self.start_proxy(free_port())
        self.post()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            session_report.main(str(self.record))
        self.assertIn("\nrequests 0 (1 excluded: 1 upstream failure) · ", out.getvalue())


if __name__ == "__main__":
    unittest.main()
