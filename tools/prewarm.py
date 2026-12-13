"""Pre-warm proxy: prefill the next turn's prompt while the user reads the answer.

A recording proxy (tools/recproxy.py, same recording) that also watches each
streamed chat completion. When one ends a turn (a final answer, no tool
calls), everything in the next request except the new user message is
already fixed, and the server is idle while the user reads. So the proxy
renders that prompt (the request's messages, the answer as OpenCode sends it
back, and a placeholder user message, cut before the placeholder) with
llama-server's /apply-template and prefills it with `n_predict: 0`. The next
request then only prefills its new user message (#37).

The client's own traffic is passed through unchanged and never waits on the
proxy. With `--parallel 1`, a request that arrives during a pre-warm queues
behind it on the server: if the request continues the pre-warmed messages it
waits and then reuses the prefill; if it doesn't (a compaction, a retry, an
edited message), the proxy first cancels the pre-warm by closing its
connection. llama-server notices and drops the task at its next check, so the
request can still wait for the prefill batch in progress (about 4 s on the
Mac Pro, #37). Pre-warm outcomes are logged as
JSON lines (stderr, or --log); a failed pre-warm never fails a request.

    python3 tools/prewarm.py --listen 100.71.141.80:8081 \\
        --upstream http://100.71.141.80:8080 [--record sessions/run.jsonl]
"""

import argparse
import http.client
import json
import socket
import sys
import threading
import time
import urllib.parse

from recproxy import _parse_sse_line, make_proxy


def turn_answer(lines):
    """The final answer a streamed chat completion ended its turn with, or
    None if it didn't end one. `lines` are its raw SSE lines. A turn ends with
    finish_reason "stop", some content and no tool calls. The content is
    joined from the stream exactly as sent (whitespace included): the
    pre-warmed prompt must match what the client sends back byte for byte."""
    content, finish = [], None
    for line in lines:
        chunk = _parse_sse_line(line)
        if chunk is None:
            continue
        for choice in chunk.get("choices") or []:
            d = choice.get("delta") or {}
            if d.get("tool_calls"):
                return None
            if d.get("content"):
                content.append(d["content"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    if finish != "stop" or not content:
        return None
    return "".join(content)


def next_messages(request, answer):
    """The messages the client will send back next turn, up to its new user
    message: this request's messages plus the answer. OpenCode resends a final
    answer as content only (the template drops a non-last answer's reasoning
    anyway)."""
    return list(request["messages"]) + [{"role": "assistant", "content": answer}]


# Placeholder user message; cut_prompt() removes it and everything after it.
PLACEHOLDER = "."
# What isn't part of the prompt (and that /apply-template doesn't need).
_NOT_PROMPT = ("stream", "stream_options", "max_tokens")


def template_body(request, answer):
    """/apply-template body for the next turn: the request (tools, template
    options) with next_messages() and a placeholder user message."""
    body = {k: v for k, v in request.items() if k not in _NOT_PROMPT}
    body["messages"] = next_messages(request, answer) + [
        {"role": "user", "content": PLACEHOLDER}]
    return body


USER_START = "<|start|>user"


def cut_prompt(rendered):
    """The rendered next-turn prompt up to (not including) the placeholder
    user message: the last `<|start|>user` in the render."""
    at = rendered.rfind(USER_START)
    if at < 0:
        raise ValueError("rendered prompt has no user message to cut at")
    return rendered[:at]


def extends(prewarmed, body):
    """Whether a new request body continues the pre-warmed messages: its
    messages start with exactly them and add more. If not, the pre-warm is
    wasted and must not hold the server."""
    msgs = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(msgs, list) or len(msgs) <= len(prewarmed):
        return False
    return msgs[:len(prewarmed)] == prewarmed


CHAT_PATH = "/v1/chat/completions"


class UpstreamStatus(RuntimeError):
    """llama-server answered a pre-warm's request with a status other than 200."""

    def __init__(self, path, status):
        super().__init__(f"{path} answered HTTP {status}")
        self.status = status


class _Inflight:
    """One pre-warm's /completion request, which another thread can cancel."""

    def __init__(self, messages, conn):
        self.messages, self.conn = messages, conn
        self.cancelled = False
        self.joined_at = None  # monotonic arrival of a request that waits for it
        self.done = threading.Event()

    def cancel(self):
        self.cancelled = True
        sock = self.conn.sock
        if sock is not None:
            try:  # wakes the pre-warm thread; llama-server drops the task
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Prewarmer:
    """Observer for recproxy.make_proxy() that pre-warms the next turn.

    `log` gets one dict per pre-warm, whose "event" is prewarm_done,
    prewarm_failed, prewarm_cancelled (a request that doesn't continue it
    arrived while it ran) or prewarm_skipped (a client request arrived before
    it was sent). One of these four per turn end. A prewarm_done is followed
    by prewarm_reused_unfinished when the next turn arrived while it was
    still running, waited for it and reused it; its wait_s is how long that
    turn waited (from its arrival to the pre-warm's end). Every field but
    "event" is a number, bar a failure's "error", which is only the
    exception's type name (with "status" for an HTTP error): never text from
    a request or a response."""

    # How long a cancelling request waits for the pre-warm thread to let go.
    CANCEL_WAIT_S = 2.0

    def __init__(self, upstream, log, timeout=3600):
        self.up = urllib.parse.urlsplit(upstream)
        self.log, self.timeout = log, timeout
        self._lock = threading.Condition()
        self._requests = 0  # chat requests seen; a pre-warm only follows the latest
        self._inflight = None
        self._running = 0

    # --- observer interface (called on the proxy's handler threads) ---------

    def request_arrived(self, path, request):
        if path != CHAT_PATH:
            return
        now = time.monotonic()
        with self._lock:
            self._requests += 1
            inflight = self._inflight
            if inflight is not None and extends(inflight.messages, request):
                if inflight.joined_at is None:
                    inflight.joined_at = now
                return
        if inflight is not None:
            inflight.cancel()
            inflight.done.wait(self.CANCEL_WAIT_S)

    def response_done(self, path, request, status, events, outcome):
        if (path != CHAT_PATH or status != 200 or outcome
                or not isinstance(request, dict) or not request.get("tools")):
            return
        answer = turn_answer(line for _, line in events)
        if answer is None:
            return
        with self._lock:
            seen = self._requests
            self._running += 1
        threading.Thread(target=self._run, args=(request, answer, seen), daemon=True).start()

    def wait_idle(self, timeout=None):
        """Wait until no pre-warm is running; False on timeout."""
        with self._lock:
            return self._lock.wait_for(lambda: self._running == 0, timeout)

    # --- the pre-warm itself -------------------------------------------------

    def _connect(self):
        return http.client.HTTPConnection(self.up.hostname, self.up.port,
                                          timeout=self.timeout)

    @staticmethod
    def _post(conn, path, body):
        conn.request("POST", path, body=json.dumps(body).encode(),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200:
            raise UpstreamStatus(path, resp.status)
        return json.loads(data)

    def _emit(self, event, t0, **fields):
        self.log({"event": event, "ts": time.time(),
                  "elapsed_s": round(time.monotonic() - t0, 3), **fields})

    def _run(self, request, answer, seen):
        t0 = time.monotonic()
        inflight = None
        try:
            conn = self._connect()
            try:
                rendered = self._post(conn, "/apply-template", template_body(request, answer))
            finally:
                conn.close()
            prompt = cut_prompt(rendered["prompt"])
            conn = self._connect()
            conn.connect()  # before it's cancellable, so cancel() always has a socket
            with self._lock:
                if self._requests != seen:
                    conn.close()
                    self._emit("prewarm_skipped", t0)
                    return
                inflight = self._inflight = _Inflight(next_messages(request, answer), conn)
            result = self._post(conn, "/completion",
                                {"prompt": prompt, "n_predict": 0, "cache_prompt": True})
            with self._lock:  # finished: a later request can't join it any more
                finished = time.monotonic()
                joined_at = inflight.joined_at
                self._inflight = None
            self._emit("prewarm_done", t0, prompt_chars=len(prompt),
                       timings=result.get("timings"))
            if joined_at is not None:
                self.log({"event": "prewarm_reused_unfinished", "ts": time.time(),
                          "wait_s": round(finished - joined_at, 3)})
        except Exception as e:  # a pre-warm must never take the proxy down
            if inflight is not None and inflight.cancelled:
                self._emit("prewarm_cancelled", t0)
            else:
                status = getattr(e, "status", None)
                self._emit("prewarm_failed", t0, error=type(e).__name__,
                           **({"status": status} if isinstance(status, int) else {}))
        finally:
            with self._lock:
                if inflight is not None:
                    inflight.conn.close()
                    if self._inflight is inflight:
                        self._inflight = None
                    inflight.done.set()
                self._running -= 1
                self._lock.notify_all()


def make_prewarm_proxy(listen, upstream, record_path, prewarmer):
    """A recproxy (recording into record_path, or not with None) that
    `prewarmer` watches."""
    return make_proxy(listen, upstream, record_path, observer=prewarmer)


def json_line_log(f):
    """A Prewarmer log that writes each event as a JSON line to file f."""
    lock = threading.Lock()

    def log(event):
        with lock:
            f.write(json.dumps(event) + "\n")
            f.flush()
    return log


def build(argv, stderr=sys.stderr):
    """The proxy server and its Prewarmer from a command line, not started.
    Without --record nothing is recorded, and without --log the events go to
    `stderr`, which under systemd is the journal: then the proxy writes
    nothing to disk."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--listen", default="127.0.0.1:8081")
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--record", default=None,
                    help="also record the session (recproxy JSONL; holds prompt text)")
    ap.add_argument("--log", default=None, help="pre-warm log, JSON lines (default stderr)")
    a = ap.parse_args(argv)
    host, port = a.listen.rsplit(":", 1)
    log_file = open(a.log, "a") if a.log else stderr
    prewarmer = Prewarmer(a.upstream, json_line_log(log_file))
    server = make_prewarm_proxy((host, int(port)), a.upstream, a.record, prewarmer)
    print(f"pre-warming {host}:{server.server_port} -> {a.upstream}"
          + (f", recording into {a.record}" if a.record else ""), file=stderr, flush=True)
    return server, prewarmer


def main(argv=None):
    server, _ = build(argv)
    server.serve_forever()


if __name__ == "__main__":
    main()
