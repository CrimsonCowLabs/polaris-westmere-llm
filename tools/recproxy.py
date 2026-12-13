"""Recording proxy for llama-server's OpenAI-compatible API.

Sits between a client (OpenCode) and llama-server, passes every byte through
unchanged, and appends one JSONL record per POST: the request body (for replay)
plus client-side TTFT / decode rate and llama-server's own timings. A POST whose
client hung up mid-response is still recorded, with what arrived before the
hang-up and `"client_aborted": true`, plus `metrics.delivered_chunks`: the token
chunks whose send to the client did not fail (`completion_chunks` also counts
the one whose send did). The upstream request is closed then.
Likewise a POST whose upstream dropped the connection mid-response is recorded
with what arrived before the failure and `"upstream_failed": true`; the client's
connection is then closed. One that failed before the response started (refused,
or dropped before the headers) is recorded the same way, with no chunks and no
"status" (llama-server sent none), and the client gets a 502 from the proxy.

    python3 tools/recproxy.py --listen 127.0.0.1:8081 \\
        --upstream http://127.0.0.1:8080 --record sessions/run1.jsonl
"""

import argparse
import http.client
import json
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Hop-by-hop headers are not forwarded; the proxy re-frames the body itself.
_HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer",
               "upgrade", "proxy-authorization", "proxy-authenticate"}


def _parse_sse_line(line: bytes):
    """Return the JSON chunk carried by an SSE `data:` line, or None."""
    if not line.startswith(b"data: "):
        return None
    payload = line[len(b"data: "):].strip()
    if not payload or payload == b"[DONE]":
        return None
    try:
        return json.loads(payload)
    except ValueError:
        return None


def _has_token(chunk) -> bool:
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        if (delta.get("content") or delta.get("reasoning_content")
                or delta.get("tool_calls")):
            return True
    return False


def measure_stream(events, t_request):
    """Measure one streamed completion.

    `events` is an iterable of (monotonic_time, sse_line) pairs, as seen by the
    client. Returns TTFT, client-side decode rate (one chunk ≈ one token for
    llama-server), and llama-server's own `timings` from the final chunk.
    """
    first = last = None
    n = 0
    timings = None
    for t, line in events:
        chunk = _parse_sse_line(line)
        if chunk is None:
            continue
        if "timings" in chunk:
            timings = chunk["timings"]
        if not _has_token(chunk):
            continue
        n += 1
        if first is None:
            first = t
        last = t
    return {
        "ttft_ms": (first - t_request) * 1000.0 if first is not None else None,
        "completion_chunks": n,
        "decode_tps": (n - 1) / (last - first) if n > 1 and last > first else None,
        "server_timings": timings,
    }


def _cut_short(resp) -> bool:
    """Whether an upstream body that just hit EOF ended early: a chunked body
    without its terminating chunk, or fewer bytes than Content-Length.
    http.client's readline returns b"" for both rather than raising. A body
    with neither framing ends at EOF by definition."""
    if resp.chunked:
        return resp.chunk_left is not None  # set to None by the last chunk
    return bool(resp.length)


def _delivered_chunks(events) -> int:
    """Token chunks a client that hung up was sent, given _forward()'s events
    for its request: all but the last line, whose send to the client failed.
    "Delivered" means only that the write to the client did not fail: a write
    to a dying socket can still succeed into the kernel's buffer and never be
    read, so this can be high, but it never counts the chunk whose send
    failed."""
    return measure_stream(events[:-1], 0.0)["completion_chunks"]


# Every reason incomplete_reason() can give.
INCOMPLETE_REASONS = ("http_error", "client_aborted", "upstream_failed")


def incomplete_reason(record):
    """Why a recorded request did not get its whole response, or None if it
    did: "http_error" (a status other than 200), "client_aborted" (the client
    hung up mid-stream) or "upstream_failed" (the upstream failed, mid-stream
    or before the response), checked in that order. Replays carry no status,
    nor do upstream failures before the response."""
    if record.get("status", 200) != 200:
        return "http_error"
    if record.get("client_aborted"):
        return "client_aborted"
    if record.get("upstream_failed"):
        return "upstream_failed"
    return None


def completed(record) -> bool:
    """Whether a recorded request got its whole response (incomplete_reason()
    has no reason for it)."""
    return incomplete_reason(record) is None


def make_proxy(listen, upstream, record_path, observer=None):
    """Build (but don't start) a recording proxy server. With record_path None
    nothing is recorded. An observer (e.g. prewarm.Prewarmer) is told about
    each POST: observer.request_arrived(path, request) before it is forwarded,
    and observer.response_done(path, request, status, events, outcome) once
    its response has been relayed and recorded; `request` is the parsed JSON
    body (or the decoded text if it isn't JSON). Both run on the client's
    handler thread, so they must return quickly."""
    up = urllib.parse.urlsplit(upstream)
    if record_path is not None:
        record_path = Path(record_path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # close after each response; no re-chunking

        def _forward(self, body):
            """Relay one request. Returns (t_request, status, events, outcome);
            outcome is None, "client_aborted" or "upstream_failed". status is
            None if the upstream failed before sending one; the client then
            gets a 502 from the proxy. On "client_aborted", events is empty
            (sending the headers failed) or ends with the line whose send
            failed."""
            conn = http.client.HTTPConnection(up.hostname, up.port, timeout=3600)
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in _HOP_BY_HOP and k.lower() != "host"}
            t_request = time.monotonic()
            events = []
            try:
                try:
                    conn.request(self.command, self.path, body=body, headers=headers)
                    resp = conn.getresponse()
                except (OSError, http.client.HTTPException):
                    # Refused, reset, or closed before the response headers.
                    self._to_client(self.send_error, HTTPStatus.BAD_GATEWAY)
                    return t_request, None, events, "upstream_failed"
                if not self._to_client(self._send_head, resp):
                    return t_request, resp.status, events, "client_aborted"
                while True:
                    try:
                        line = resp.readline()
                    except (OSError, http.client.HTTPException):
                        line = None  # reset, broken chunk, or the 3600 s timeout
                    if not line:
                        if line is None or _cut_short(resp):
                            # Returning ends the client's connection too (HTTP/1.0).
                            return t_request, resp.status, events, "upstream_failed"
                        break
                    events.append((time.monotonic(), line))
                    if not self._to_client(self._send_line, line):
                        # Stop reading upstream; closing it lets llama-server stop too.
                        return t_request, resp.status, events, "client_aborted"
            finally:
                conn.close()
            return t_request, resp.status, events, None

        def _to_client(self, send, arg):
            """send(arg) to the client; False if the client hung up (e.g. OpenCode
            aborting its title request). Only client writes are caught here, so an
            upstream reset is not mistaken for a client abort. OSError, not just
            ConnectionError: macOS can also raise EPROTOTYPE on a dying socket."""
            try:
                send(arg)
                return True
            except OSError:
                return False

        def _send_head(self, resp):
            self.send_response_only(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in _HOP_BY_HOP:
                    self.send_header(k, v)
            self.end_headers()

        def _send_line(self, line):
            self.wfile.write(line)
            self.wfile.flush()

        def do_GET(self):
            self._forward(None)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            wall = time.time()
            try:
                request = json.loads(body)
            except ValueError:
                request = body.decode("utf-8", "replace")
            if observer is not None:
                observer.request_arrived(self.path, request)
            t_request, status, events, outcome = self._forward(body)
            record = {"ts": wall, "path": self.path, "status": status,
                      "request": request,
                      "metrics": measure_stream(events, t_request)}
            if status is None:  # llama-server never answered; the client got a 502
                del record["status"]
            if outcome:  # metrics cover only what arrived before the cut-off
                record[outcome] = True
            if outcome == "client_aborted":
                record["metrics"]["delivered_chunks"] = _delivered_chunks(events)
            if record_path is not None:
                with lock, record_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")
            if observer is not None:
                observer.response_done(self.path, request, status, events, outcome)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(listen, Handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--listen", default="127.0.0.1:8081")
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--record", required=True)
    a = ap.parse_args()
    host, port = a.listen.rsplit(":", 1)
    server = make_proxy((host, int(port)), a.upstream, a.record)
    print(f"recording {a.listen} -> {a.upstream} into {a.record}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
