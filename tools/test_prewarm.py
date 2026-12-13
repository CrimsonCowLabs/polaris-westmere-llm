import io
import json
import os
import select
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prewarm import (Prewarmer, build, cut_prompt, extends, make_prewarm_proxy,
                     next_messages, template_body, turn_answer)


def sse(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n"


ROLE = sse({"choices": [{"delta": {"role": "assistant", "content": None}}]})


def delta(**fields) -> bytes:
    return sse({"choices": [{"delta": fields}]})


def finish(reason="stop") -> bytes:
    return sse({"choices": [{"delta": {}, "finish_reason": reason}],
                "timings": {"cache_n": 1, "prompt_n": 2}})


DONE = b"data: [DONE]\n"
BLANK = b"\n"


def final_answer_stream(*parts, reasoning=("Think",)):
    lines = [ROLE]
    for r in reasoning:
        lines += [delta(reasoning_content=r), BLANK]
    for p in parts:
        lines += [delta(content=p), BLANK]
    return lines + [finish(), BLANK, DONE, BLANK]


class TurnAnswer(unittest.TestCase):
    def test_a_final_answer_is_the_streamed_content(self):
        self.assertEqual(turn_answer(final_answer_stream("Done", ": all ", "tests pass.")),
                         "Done: all tests pass.")

    def test_whitespace_in_the_stream_is_kept_byte_for_byte(self):
        self.assertEqual(turn_answer(final_answer_stream("\n Done.", "\n\n", "  ")),
                         "\n Done.\n\n  ")

    def test_non_ascii_content_survives(self):
        self.assertEqual(turn_answer(final_answer_stream("Café ✓")), "Café ✓")

    def test_a_tool_call_is_not_the_end_of_a_turn(self):
        call = delta(tool_calls=[{"index": 0, "function": {"name": "read",
                                                           "arguments": "{}"}}])
        lines = [ROLE, delta(reasoning_content="r"), call, finish("tool_calls"), DONE]
        self.assertIsNone(turn_answer(lines))

    def test_content_alongside_a_tool_call_is_not_the_end_of_a_turn(self):
        call = delta(tool_calls=[{"index": 0, "function": {"name": "read"}}])
        lines = [ROLE, delta(content="Let me look."), call, finish("stop"), DONE]
        self.assertIsNone(turn_answer(lines))

    def test_a_response_cut_at_max_tokens_is_not_the_end_of_a_turn(self):
        lines = [ROLE, delta(content="Partial"), finish("length"), DONE]
        self.assertIsNone(turn_answer(lines))

    def test_a_stream_without_a_finish_reason_is_not_the_end_of_a_turn(self):
        self.assertIsNone(turn_answer([ROLE, delta(content="Hel"), delta(content="lo")]))

    def test_reasoning_alone_is_not_an_answer(self):
        self.assertIsNone(turn_answer(final_answer_stream(reasoning=("only thinking",))))

    def test_a_non_streamed_line_or_garbage_is_ignored(self):
        lines = [b": ping\n", b"data: not json\n"] + final_answer_stream("Ok")
        self.assertEqual(turn_answer(lines), "Ok")


TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {}}}]


def turn_request(**extra):
    return {"model": "gpt-oss-20b", "stream": True, "max_tokens": 8192,
            "stream_options": {"include_usage": True}, "tool_choice": "auto",
            "tools": TOOLS,
            "messages": [{"role": "system", "content": "sys"},
                         {"role": "user", "content": "add a flag"},
                         {"role": "assistant", "content": "", "reasoning_content": "look",
                          "tool_calls": [{"id": "c1", "type": "function",
                                          "function": {"name": "read", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "c1", "content": "file"}],
            **extra}


class NextMessages(unittest.TestCase):
    def test_the_answer_follows_the_turns_messages_as_content_only(self):
        req = turn_request()
        self.assertEqual(next_messages(req, "Done.\n"),
                         req["messages"] + [{"role": "assistant", "content": "Done.\n"}])

    def test_the_request_is_not_modified(self):
        req = turn_request()
        before = json.dumps(req)
        next_messages(req, "Done.")
        self.assertEqual(json.dumps(req), before)


class TemplateBody(unittest.TestCase):
    def test_renders_the_next_messages_plus_a_placeholder_user_message(self):
        body = template_body(turn_request(), "Done.")
        self.assertEqual(body["messages"][:-1], next_messages(turn_request(), "Done."))
        self.assertEqual(body["messages"][-1]["role"], "user")

    def test_keeps_what_shapes_the_prompt_and_drops_streaming_and_limits(self):
        body = template_body(turn_request(), "Done.")
        self.assertEqual(body["tools"], TOOLS)
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(body["model"], "gpt-oss-20b")
        for k in ("stream", "stream_options", "max_tokens"):
            self.assertNotIn(k, body)


GPT_OSS = ("<|start|>system<|message|>sys<|end|><|start|>user<|message|>add a flag<|end|>"
           "<|start|>assistant<|channel|>final<|message|>Done.<|end|>")


class CutPrompt(unittest.TestCase):
    def test_cuts_just_before_the_placeholder_user_message(self):
        rendered = GPT_OSS + "<|start|>user<|message|>.<|end|><|start|>assistant"
        self.assertEqual(cut_prompt(rendered), GPT_OSS)

    def test_a_render_without_a_user_message_is_refused(self):
        with self.assertRaises(ValueError):
            cut_prompt("<|start|>system<|message|>sys<|end|>")


class Extends(unittest.TestCase):
    def setUp(self):
        self.prewarmed = next_messages(turn_request(), "Done.")

    def test_the_next_turn_extends_the_prewarmed_messages(self):
        nxt = turn_request(messages=self.prewarmed + [{"role": "user", "content": "now docs"}])
        self.assertTrue(extends(self.prewarmed, nxt))

    def test_a_different_answer_does_not(self):
        edited = self.prewarmed[:-1] + [{"role": "assistant", "content": "Done. "}]
        nxt = turn_request(messages=edited + [{"role": "user", "content": "now docs"}])
        self.assertFalse(extends(self.prewarmed, nxt))

    def test_a_retry_of_the_turn_does_not(self):
        self.assertFalse(extends(self.prewarmed, turn_request()))

    def test_a_compacted_history_does_not(self):
        nxt = turn_request(messages=[{"role": "system", "content": "sys"},
                                     {"role": "user", "content": "summary"}])
        self.assertFalse(extends(self.prewarmed, nxt))

    def test_a_request_without_messages_does_not(self):
        self.assertFalse(extends(self.prewarmed, {"prompt": "x"}))
        self.assertFalse(extends(self.prewarmed, "not json"))


def render(messages):
    """A stand-in for the gpt-oss template: one block per message."""
    return "".join(f"<|start|>{m['role']}<|message|>{m.get('content') or ''}<|end|>"
                   for m in messages) + "<|start|>assistant"


TOOL_CALL_STREAM = [ROLE, delta(reasoning_content="r"), BLANK,
                    delta(tool_calls=[{"index": 0, "function": {"name": "read",
                                                                "arguments": "{}"}}]),
                    BLANK, finish("tool_calls"), BLANK, DONE, BLANK]


class FakeUpstream:
    """A local llama-server stand-in. /v1/chat/completions streams `stream`
    (lines). /apply-template renders with render() once `template_gate` is
    set (or fails with `template_status`). /completion holds its answer until
    `completion_gate` is set, and notes whether the proxy hung up on it."""

    def __init__(self):
        self.stream = final_answer_stream("Done.\n")
        self.template_status = 200
        self.completion_status = 200
        self.template_gate = threading.Event()
        self.template_gate.set()
        self.completion_gate = threading.Event()
        self.completion_gate.set()
        self.events = []  # (path or "completion-end", time.time(), body/detail), in order
        self.completions = []
        self.completion_started = threading.Event()
        self.completion_ended = threading.Event()
        up = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def reply(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                up.events.append((self.path, time.time(), body))
                if self.path == "/v1/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for line in up.stream:
                        self.wfile.write(line)
                        self.wfile.flush()
                elif self.path == "/apply-template":
                    up.template_gate.wait(5)
                    if up.template_status != 200:
                        self.reply(up.template_status, {"error": "boom"})
                    else:
                        self.reply(200, {"prompt": render(body["messages"])})
                elif self.path == "/completion":
                    up.completions.append(body)
                    up.completion_started.set()
                    hung_up = False
                    deadline = time.monotonic() + 5
                    while not up.completion_gate.is_set() and time.monotonic() < deadline:
                        r, _, _ = select.select([self.connection], [], [], 0.01)
                        if r and self.connection.recv(1) == b"":
                            hung_up = True
                            break
                    up.events.append(("completion-end", time.time(),
                                      {"hung_up": hung_up}))
                    up.completion_ended.set()
                    if hung_up:
                        pass
                    elif up.completion_status != 200:
                        self.reply(up.completion_status, {"error": "boom"})
                    else:
                        self.reply(200, {"content": "", "timings": {"prompt_n": 30,
                                                                     "cache_n": 12}})

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.server.server_port

    def close(self):
        self.template_gate.set()
        self.completion_gate.set()
        self.server.shutdown()
        self.server.server_close()

    def paths(self):
        return [name for name, _, _ in self.events]

    def completion_end(self):
        return next(d for n, _, d in self.events if n == "completion-end")


class PrewarmProxy(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.log = []
        self.prewarmer = Prewarmer(self.up.url, self.log.append)
        self.proxy = make_prewarm_proxy(("127.0.0.1", 0), self.up.url, None, self.prewarmer)
        threading.Thread(target=self.proxy.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.proxy.server_close)
        self.addCleanup(self.proxy.shutdown)
        self.base = "http://127.0.0.1:%d" % self.proxy.server_port

    def post(self, payload):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.read()

    def wait_idle(self):
        self.assertTrue(self.prewarmer.wait_idle(5), "pre-warm still running")

    def events(self):
        return [e["event"] for e in self.log]

    def test_the_end_of_a_turn_prefills_the_next_prompt_without_generating(self):
        req = turn_request()
        self.assertEqual(self.post(req), b"".join(self.up.stream))
        self.wait_idle()
        self.assertEqual(self.up.paths(), ["/v1/chat/completions", "/apply-template",
                                           "/completion", "completion-end"])
        expected = ("<|start|>system<|message|>sys<|end|>"
                    "<|start|>user<|message|>add a flag<|end|>"
                    "<|start|>assistant<|message|><|end|>"
                    "<|start|>tool<|message|>file<|end|>"
                    "<|start|>assistant<|message|>Done.\n<|end|>")
        self.assertEqual(self.up.completions, [
            {"prompt": expected, "n_predict": 0, "cache_prompt": True}])
        self.assertEqual(self.events(), ["prewarm_done"])
        self.assertEqual(self.log[0]["timings"], {"prompt_n": 30, "cache_n": 12})

    def test_the_clients_request_reaches_the_upstream_unchanged(self):
        req = turn_request()
        self.post(req)
        self.wait_idle()
        self.assertEqual(self.up.events[0][2], req)

    def test_a_tool_call_does_not_prewarm(self):
        self.up.stream = TOOL_CALL_STREAM
        self.post(turn_request())
        self.wait_idle()
        self.assertEqual(self.up.paths(), ["/v1/chat/completions"])

    def test_a_request_without_tools_does_not_prewarm(self):
        req = turn_request()
        del req["tools"]
        self.post(req)
        self.wait_idle()
        self.assertEqual(self.up.paths(), ["/v1/chat/completions"])

    def test_a_client_abort_does_not_prewarm(self):
        self.prewarmer.response_done("/v1/chat/completions", turn_request(), 200,
                                     [(0.0, l) for l in final_answer_stream("Done.")],
                                     "client_aborted")
        self.wait_idle()
        self.assertEqual(self.up.paths(), [])

    def test_the_client_does_not_wait_for_the_prewarm(self):
        self.up.completion_gate.clear()
        t0 = time.monotonic()
        self.post(turn_request())
        self.assertLess(time.monotonic() - t0, 2)
        self.assertTrue(self.up.completion_started.wait(5))
        self.assertFalse(self.up.completion_ended.is_set())
        self.up.completion_gate.set()
        self.wait_idle()

    def test_a_failed_render_is_logged_and_the_proxy_keeps_serving(self):
        self.up.template_status = 500
        self.post(turn_request())
        self.wait_idle()
        self.assertEqual(self.events(), ["prewarm_failed"])
        self.assertNotIn("/completion", self.up.paths())
        self.up.stream = TOOL_CALL_STREAM
        self.assertEqual(self.post(turn_request()), b"".join(TOOL_CALL_STREAM))

    def test_a_failed_prewarm_logs_the_error_type_and_status_but_no_text(self):
        self.up.template_status = 500
        self.post(turn_request(messages=[{"role": "user", "content": "SECRET"}]))
        self.wait_idle()
        failed = self.log[0]
        self.assertEqual(failed["error"], "UpstreamStatus")
        self.assertEqual(failed["status"], 500)
        self.assertEqual(set(failed), {"event", "ts", "elapsed_s", "error", "status"})

    def test_an_unreachable_server_for_the_prewarm_is_logged(self):
        prewarmer = Prewarmer("http://127.0.0.1:9", self.log.append)
        prewarmer.response_done("/v1/chat/completions", turn_request(), 200,
                                [(0.0, l) for l in final_answer_stream("Done.")], None)
        self.assertTrue(prewarmer.wait_idle(5))
        self.assertEqual(self.events(), ["prewarm_failed"])

    def test_the_next_turn_waits_for_and_keeps_a_matching_prewarm(self):
        req = turn_request()
        self.up.completion_gate.clear()
        self.post(req)
        self.assertTrue(self.up.completion_started.wait(5))
        self.up.stream = TOOL_CALL_STREAM
        nxt = dict(req, messages=next_messages(req, "Done.\n")
                   + [{"role": "user", "content": "now docs"}])
        client = threading.Thread(target=self.post, args=(nxt,))
        client.start()
        time.sleep(0.2)
        self.assertFalse(self.up.completion_ended.is_set())
        self.up.completion_gate.set()
        client.join(5)
        self.wait_idle()
        self.assertFalse(self.up.completion_end()["hung_up"])
        self.assertEqual(self.events(), ["prewarm_done", "prewarm_reused_unfinished"])

    def test_a_turn_that_reuses_an_unfinished_prewarm_logs_how_long_it_waited(self):
        req = turn_request()
        self.up.completion_gate.clear()
        self.post(req)
        self.assertTrue(self.up.completion_started.wait(5))
        self.up.stream = TOOL_CALL_STREAM
        nxt = dict(req, messages=next_messages(req, "Done.\n")
                   + [{"role": "user", "content": "now docs"}])
        client = threading.Thread(target=self.post, args=(nxt,))
        client.start()
        time.sleep(0.3)
        self.up.completion_gate.set()
        client.join(5)
        self.wait_idle()
        self.assertEqual(self.events(), ["prewarm_done", "prewarm_reused_unfinished"])
        reused = self.log[1]
        self.assertEqual(set(reused), {"event", "ts", "wait_s"})
        self.assertGreaterEqual(reused["wait_s"], 0.25)
        self.assertLess(reused["wait_s"], 3)

    def test_a_turn_after_the_prewarm_finished_logs_no_reuse_event(self):
        req = turn_request()
        self.post(req)
        self.wait_idle()
        self.up.stream = TOOL_CALL_STREAM
        self.post(dict(req, messages=next_messages(req, "Done.\n")
                       + [{"role": "user", "content": "now docs"}]))
        self.wait_idle()
        self.assertEqual(self.events(), ["prewarm_done"])

    def test_a_turn_waiting_on_a_prewarm_that_fails_logs_no_reuse_event(self):
        req = turn_request()
        self.up.completion_gate.clear()
        self.up.completion_status = 500
        self.post(req)
        self.assertTrue(self.up.completion_started.wait(5))
        self.up.stream = TOOL_CALL_STREAM
        nxt = dict(req, messages=next_messages(req, "Done.\n")
                   + [{"role": "user", "content": "now docs"}])
        client = threading.Thread(target=self.post, args=(nxt,))
        client.start()
        time.sleep(0.1)
        self.up.completion_gate.set()
        client.join(5)
        self.wait_idle()
        self.assertEqual(self.events(), ["prewarm_failed"])

    def test_done_and_reuse_events_carry_numbers_only(self):
        secret = "SECRET-PROMPT-TEXT"
        req = turn_request(messages=[{"role": "user", "content": secret}])
        self.up.stream = final_answer_stream(secret)
        self.up.completion_gate.clear()
        self.post(req)
        self.assertTrue(self.up.completion_started.wait(5))
        self.up.stream = TOOL_CALL_STREAM
        nxt = dict(req, messages=next_messages(req, secret)
                   + [{"role": "user", "content": secret}])
        client = threading.Thread(target=self.post, args=(nxt,))
        client.start()
        time.sleep(0.1)
        self.up.completion_gate.set()
        client.join(5)
        self.wait_idle()
        self.assertEqual(self.events(), ["prewarm_done", "prewarm_reused_unfinished"])
        self.assertNotIn(secret, json.dumps(self.log))

        def numbers(v):
            if isinstance(v, dict):
                return all(numbers(x) for x in v.values())
            return isinstance(v, (int, float)) and not isinstance(v, bool)
        for e in self.log:
            self.assertTrue(all(numbers(v) for k, v in e.items() if k != "event"), e)

    def test_a_request_that_does_not_continue_the_prewarm_cancels_it_first(self):
        self.up.completion_gate.clear()
        self.post(turn_request())
        self.assertTrue(self.up.completion_started.wait(5))
        self.up.stream = TOOL_CALL_STREAM
        self.post(turn_request(messages=[{"role": "user", "content": "summary"}]))
        self.assertTrue(self.up.completion_ended.wait(5))
        self.wait_idle()
        self.assertTrue(self.up.completion_end()["hung_up"])
        self.assertEqual(self.events(), ["prewarm_cancelled"])
        # The pre-warm was cancelled before the new request went upstream.
        arrived = [t for n, t, _ in self.up.events if n == "/v1/chat/completions"][-1]
        self.assertLess(self.log[0]["ts"], arrived)

    def test_a_request_before_the_prewarm_is_sent_skips_it(self):
        self.up.template_gate.clear()
        self.post(turn_request())
        self.up.stream = TOOL_CALL_STREAM
        self.post(turn_request(messages=[{"role": "user", "content": "retry"}]))
        self.up.template_gate.set()
        self.wait_idle()
        self.assertNotIn("/completion", self.up.paths())
        self.assertEqual(self.events(), ["prewarm_skipped"])

    def test_each_turn_end_prewarms_once(self):
        self.post(turn_request())
        self.wait_idle()
        self.post(turn_request())
        self.wait_idle()
        self.assertEqual(self.up.paths().count("/apply-template"), 2)
        self.assertEqual(self.up.paths().count("/completion"), 2)


class RecordingOff(unittest.TestCase):
    """The service's command line: no --record, no --log."""

    def test_writes_nothing_to_disk_and_only_events_to_stderr(self):
        up = FakeUpstream()
        self.addCleanup(up.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, cwd)
        err = io.StringIO()
        server, prewarmer = build(["--listen", "127.0.0.1:0", "--upstream", up.url], err)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        req = urllib.request.Request(
            "http://127.0.0.1:%d/v1/chat/completions" % server.server_port,
            data=json.dumps(turn_request()).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            resp.read()
        self.assertTrue(prewarmer.wait_idle(5))
        self.assertEqual(os.listdir(tmp.name), [])
        lines = err.getvalue().splitlines()
        self.assertTrue(lines[0].startswith("pre-warming "), lines[0])
        self.assertNotIn("recording", lines[0])
        self.assertEqual([json.loads(l)["event"] for l in lines[1:]], ["prewarm_done"])


if __name__ == "__main__":
    unittest.main()
