"""Build a recorded session that contains an OpenCode context compaction, by
editing the history of real recorded requests the way OpenCode 1.19.6 does.

OpenCode compacts by sending a side request (no tools, its own system prompt)
that asks the model to summarize the conversation so far. The next agent
request keeps the system prompt and tools but replaces every earlier turn with
that summary. This tool rebuilds both from a recording:

  1. the agent requests of SESSION up to and including --at;
  2. the summary request OpenCode would send after that request
     (its last messages, plus the --reply-file text and the --next-user
     message, serialized the way OpenCode does);
  3. the first agent request after compaction, with the summary the model
     actually writes for (2), fetched from --server;
  4. --continue-from's per-request message deltas (--deltas FIRST-LAST, 1-based
     request numbers in that recording), appended one per request, so the
     conversation keeps growing from the compacted history.

    python3 tools/compact_session.py --session rec.jsonl --at 10 \\
        --reply-file reply.txt --next-user '"Now add a --json flag ..."' \\
        --continue-from phase0-baseline.jsonl --deltas 9-20 \\
        --server http://HOST:8080 --out compaction.jsonl

The message formats and prompts below were read from OpenCode 1.19.6 and
checked against a compaction request it really sent (tools/test_compact_session.py).
OpenCode can also keep the newest turns verbatim after the summary (a "tail");
the built session has no tail, like OpenCode when the whole history is summarized.
"""

import argparse
import copy
import json
import urllib.request

from recproxy import _parse_sse_line

SUMMARY_SYSTEM = (
    "You are a context summarization agent. You are given a conversation between a user "
    "and an agent. Your goal is to produce a structured summary matching the format "
    "specified so another coding agent can continue the work.\n\n"
    "Always follow the exact output structure requested by the user prompt. Keep every "
    "section, preserve exact file paths and identifiers when known, and prefer terse "
    "bullets over paragraphs.\n\n"
    "Do not continue the conversation. Do not respond to any questions in the "
    "conversation. Only output the structured summary in the exact format requested by "
    "the user prompt. Respond in the same language as the conversation.\n")

SUMMARY_TEMPLATE = """\
Output exactly the Markdown structure shown inside <template> and keep the section order unchanged. Do not include the <template> tags in your response.
<template>
## Objective
- [one or two brief sentences describing what the user is trying to accomplish]

## Important Details
- [constraints/preferences, decisions and why, important facts/assumptions, exact context needed to continue, or "(none)"]

## Work State
### Completed
- [finished work, verified facts, or changes made; otherwise "(none)"]

### Active
- [current work, partial changes, or investigation state; otherwise "(none)"]

### Blocked
- [blockers, failing commands, or unknowns; otherwise "(none)"]

## Next Move
1. [immediate concrete action, or "(none)"]
2. [next action if known, or "(none)"]

## Relevant Files
- [file or directory path: why it matters, or "(none)"]
</template>

Rules:
- Keep every section, even when empty.
- Use terse bullets, not prose paragraphs.
- Preserve exact file paths, symbols, commands, error strings, URLs, and identifiers when known.
- Do not mention the summary process or that context was compacted."""

# The compaction marker renders as this user message; the summary follows as
# the assistant's reply, then an auto-compaction adds the CONTINUE message.
RECAP = "What did we do so far?"
CONTINUE = ("Continue if you have next steps, or stop and ask for clarification if you "
            "are unsure how to proceed.")

TOOL_RESULT_MAX = 2000


def _text(content):
    if isinstance(content, list):  # OpenAI content parts
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _cut(text):
    return text if len(text) <= TOOL_RESULT_MAX else text[:TOOL_RESULT_MAX] + "\n[truncated]"


def transcript(messages):
    """OpenCode's plain-text rendering of a conversation for its summary request:
    one block per message, blank-line separated; each tool call is followed by
    its result (cut at 2000 characters)."""
    results = {m.get("tool_call_id"): _text(m.get("content"))
               for m in messages if m.get("role") == "tool"}
    blocks = []
    for m in messages:
        if m["role"] == "user":
            text = _text(m.get("content"))
            if text:
                blocks.append(f"[User]: {text}")
        elif m["role"] == "assistant":
            lines = []
            if m.get("reasoning_content"):
                lines.append(f"[Assistant reasoning]: {m['reasoning_content']}")
            if _text(m.get("content")):
                lines.append(f"[Assistant]: {_text(m.get('content'))}")
            for c in m.get("tool_calls") or []:
                f = c["function"]
                lines.append(f"[Assistant tool call]: {f['name']}({f['arguments']})")
                if c["id"] in results:
                    lines.append(f"[Tool result]: {_cut(results[c['id']])}")
            if lines:
                blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def compaction_request(agent_request, extra=()):
    """The summary request OpenCode sends to compact `agent_request`'s
    conversation (its messages after the system prompt, then `extra`)."""
    conversation = transcript(agent_request["messages"][1:] + list(extra))
    prompt = "\n\n".join([
        f"Here is the conversation so far:\n\n<conversation>\n{conversation}\n</conversation>",
        "Create a new anchored summary from the conversation history in the <conversation> "
        "tags above so another coding agent can continue the work.",
        SUMMARY_TEMPLATE])
    return {"model": agent_request.get("model"),
            "max_tokens": agent_request.get("max_tokens", 8192),
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": SUMMARY_SYSTEM},
                         {"role": "user", "content": prompt}]}


def compacted_request(agent_request, summary):
    """The first agent request after compaction: same system prompt, tools and
    options as `agent_request`, history replaced by the summary."""
    req = copy.deepcopy(agent_request)
    req["messages"] = [req["messages"][0], {"role": "user", "content": RECAP},
                       {"role": "assistant", "content": summary},
                       {"role": "user", "content": CONTINUE}]
    return req


def deltas(records):
    """Messages each request appended to the previous one's."""
    out = []
    for prev, cur in zip(records, records[1:]):
        p, c = prev["request"]["messages"], cur["request"]["messages"]
        if c[:len(p)] != p:
            raise ValueError("the session rewrites its history; it has no deltas there")
        out.append(c[len(p):])
    return out


def summarize(server, request):
    """The summary the model writes for a compaction request (streamed)."""
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(request).encode(),
                                 headers={"Content-Type": "application/json"})
    parts = []
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            chunk = _parse_sse_line(line)
            for choice in (chunk or {}).get("choices") or []:
                parts.append((choice.get("delta") or {}).get("content") or "")
    summary = "".join(parts).strip()
    if not summary:
        raise RuntimeError("the model wrote no summary (all reasoning, or cut off)")
    return summary


def _load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True, help="recording to compact")
    ap.add_argument("--at", type=int, required=True,
                    help="compact after this (1-based) agent request of --session")
    ap.add_argument("--reply-file", help="text of the model's final reply to request --at")
    ap.add_argument("--next-user", help="the user message that arrives before compaction")
    ap.add_argument("--continue-from", required=True, help="recording to take deltas from")
    ap.add_argument("--deltas", required=True, metavar="FIRST-LAST",
                    help="requests of --continue-from whose deltas to append, numbered "
                         "over every record in that file; the range (and the request "
                         "before it) must be agent requests that only append")
    ap.add_argument("--server", help="llama-server that writes the summary")
    ap.add_argument("--summary-file", help="use this summary instead of asking --server")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not (a.server or a.summary_file):
        ap.error("need --server or --summary-file")
    agents = [r for r in _load(a.session)
              if r["request"].get("tools") and r.get("status", 200) == 200]
    if not 1 <= a.at <= len(agents):
        ap.error(f"--at must be 1..{len(agents)} (agent requests in --session)")
    first, last_n = (int(x) for x in a.deltas.split("-"))
    donor = _load(a.continue_from)
    if not 2 <= first <= last_n <= len(donor):
        ap.error(f"--deltas must be FIRST-LAST with 2 <= FIRST <= LAST <= {len(donor)}")
    base = [{"path": r["path"], "request": r["request"]} for r in agents[:a.at]]
    last = base[-1]["request"]
    extra = []
    if a.reply_file:
        with open(a.reply_file) as f:
            extra.append({"role": "assistant", "content": f.read().strip()})
    if a.next_user:
        extra.append({"role": "user", "content": a.next_user})
    summary_req = compaction_request(last, extra)
    if a.summary_file:
        with open(a.summary_file) as f:
            summary = f.read().strip()
    else:
        summary = summarize(a.server, summary_req)
    tail = deltas(donor[first - 2:last_n])  # request k's delta is relative to k-1
    out = base + [{"path": base[-1]["path"], "request": summary_req}]
    req = compacted_request(last, summary)
    out.append({"path": base[-1]["path"], "request": req})
    for d in tail:
        req = dict(req, messages=req["messages"] + d)
        out.append({"path": base[-1]["path"], "request": req})
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} requests: {len(base)} before compaction, 1 summary "
          f"({len(summary)} chars), {len(out) - len(base) - 1} after; written to {a.out}")


if __name__ == "__main__":
    main()
