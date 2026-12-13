"""Replay a recorded session against a llama-server, in order, and record
fresh metrics. Restart the server first so its prompt cache starts empty.
A request the client aborted in the recording (`client_aborted`) is capped at
the tokens the client received, so it holds the server about as long as it did
live; its output line carries `"abort_capped": true` when that cap applied.

    python3 tools/replay.py --session bench-results/sessions/phase0-baseline.jsonl \\
        --server http://HOST:8080 --out bench-results/sessions/replay-swa-full.jsonl
"""

import argparse
import json
import time
import urllib.request

from prewarm import turn_answer
from recproxy import measure_stream


def aborted_cap(rec):
    """Generation cap for replaying a request the client aborted in the
    recording: the token chunks the client received (recproxy's
    `delivered_chunks`, or `completion_chunks` in recordings made before that
    field existed, which also counts the chunk whose send failed; one chunk is
    about one token for llama-server), but at least 1, since `max_tokens: 0`
    isn't a cap to llama.cpp. None if the record isn't `client_aborted`."""
    if not rec.get("client_aborted"):
        return None
    metrics = rec.get("metrics") or {}
    chunks = metrics.get("delivered_chunks", metrics.get("completion_chunks"))
    return max(1, chunks or 0)


def replay_cap(rec, max_tokens=None):
    """(cap, abort_capped): the generation cap to replay rec with (None for
    none), the smaller of the global `max_tokens` and aborted_cap(rec), and
    whether the abort cap is the one in effect (strictly below the global)."""
    abort = aborted_cap(rec)
    if abort is not None and (max_tokens is None or abort < max_tokens):
        return abort, True
    return max_tokens, False


def replay_stream(server, rec, max_tokens=None, seed=None):
    """Send rec's request, streamed, capped per replay_cap() (and with
    `seed` if given); return (t_request, [(monotonic time, SSE line)])."""
    body = dict(rec["request"])
    body["stream"] = True
    cap, _ = replay_cap(rec, max_tokens)
    if cap is not None:
        body["max_tokens"] = cap
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(server.rstrip("/") + rec["path"],
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    events = []
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            events.append((time.monotonic(), line))
    return t0, events


def replay_one(server, rec, max_tokens=None):
    """Send rec's request, streamed, capped per replay_cap(); return the
    recproxy.measure_stream() metrics."""
    t0, events = replay_stream(server, rec, max_tokens)
    return measure_stream(events, t0)


def replay_record(server, rec, max_tokens=None, seed=None, turn_end=False):
    """Replay rec and return its line for the replay JSONL: path, request and
    fresh metrics, plus `"abort_capped": true` when the request was capped
    because the client aborted it in the recording (see replay_cap()). With
    turn_end, the line also carries `turn_answer`: the final answer the
    replayed response ended its turn with (prewarm.turn_answer()), or None."""
    t0, events = replay_stream(server, rec, max_tokens, seed)
    out = {"path": rec["path"], "request": rec["request"],
           "metrics": measure_stream(events, t0)}
    if replay_cap(rec, max_tokens)[1]:
        out["abort_capped"] = True
    if turn_end:
        out["turn_answer"] = turn_answer(line for _, line in events)
    return out


def _messages(rec):
    req = rec.get("request")
    msgs = req.get("messages") if isinstance(req, dict) else None
    return msgs if isinstance(msgs, list) else None


def turn_ends(recs):
    """{i: k} for each record i (0-based) that ended a user turn: the next
    record resends i's messages, then a final answer (an assistant message
    without tool calls) at index k, then a new user message. That answer is
    what record i's response was."""
    out = {}
    for i in range(len(recs) - 1):
        msgs, nxt = _messages(recs[i]), _messages(recs[i + 1])
        if msgs is None or nxt is None:
            continue
        k = len(msgs)
        if (len(nxt) > k + 1 and nxt[:k] == msgs and nxt[k].get("role") == "assistant"
                and not nxt[k].get("tool_calls") and nxt[k + 1].get("role") == "user"):
            out[i] = k
    return out


def with_answer(recs, i, k, answer):
    """recs (copied where changed) with record i's turn-ending answer, which
    the records after it carry as messages[k], replaced by `answer`: what a
    client resends when the replayed answer differs from the recorded one.
    A later record whose messages[k] isn't that answer (a rewritten history)
    is left alone."""
    original = _messages(recs[i + 1])[k]
    out = list(recs)
    for j in range(i + 1, len(recs)):
        msgs = _messages(recs[j])
        if msgs is not None and len(msgs) > k and msgs[k] == original:
            new = list(msgs)
            new[k] = {"role": "assistant", "content": answer}
            out[j] = dict(recs[j], request=dict(recs[j]["request"], messages=new))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="cap generation (e.g. 8) to measure TTFT/caching only")
    a = ap.parse_args()
    with open(a.session) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    with open(a.out, "w") as out:
        for i, rec in enumerate(recs, 1):
            line = replay_record(a.server, rec, a.max_tokens)
            m = line["metrics"]
            out.write(json.dumps(line) + "\n")
            out.flush()
            print(f"{i}/{len(recs)} ttft {m['ttft_ms'] or 0:.0f} ms "
                  f"decode {m['decode_tps'] or 0:.2f} tok/s", flush=True)


if __name__ == "__main__":
    main()
