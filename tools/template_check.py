"""Render a fixed gpt-oss conversation through llama-server and compare (#11).

Each URL is a running llama-server. The script POSTs the same fixed request
(system prompt, tools, an assistant tool call, its result, reasoning_effort
"high") to each server's /apply-template and checks the rendered prompts:

    identical  every render is byte-identical to the first
    date-only  every render differs from the first in the `Current date:` line only
               (so the dates must really differ; identical renders fail it)

Every render must also still carry the tools, channels and requested reasoning
level. Exit status 1 on any failure. Typical use, with servers under faked
clocks (libfaketime): the pinned-date template on two dates (identical), stock
on the pinned date vs pinned (identical), stock on another date vs pinned
(date-only).

    python3 tools/template_check.py --expect identical http://127.0.0.1:8091 http://127.0.0.1:8092
"""

import argparse
import difflib
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

DATE_PREFIX = "Current date: "


def _without_date(text):
    """Lines of `text` with the first date line's value masked: that is the
    system header's; later ones are message content. The line itself is kept,
    so a render that drops it still differs."""
    lines = text.split("\n")
    for i, l in enumerate(lines):
        if l.startswith(DATE_PREFIX):
            lines[i] = DATE_PREFIX + "<date>"
            break
    return lines


def compare(a, b):
    """("identical" | "date-only" | "different", diff lines)."""
    if a == b:
        return "identical", []
    diff = list(difflib.unified_diff(_without_date(a), _without_date(b), lineterm=""))
    return ("date-only", []) if not diff else ("different", diff)


# What the fixture request must still produce, as Harmony renders it.
FEATURES = {
    "reasoning level": "Reasoning: high\n",
    "channels": "# Valid channels: analysis, commentary, final.",
    "tools": "namespace functions {",
    "tool call": "<|start|>assistant to=functions.read<|channel|>commentary",
    "tool result": "<|start|>functions.read to=assistant<|channel|>commentary",
}


def missing_features(prompt):
    """Names of FEATURES whose marker is absent from `prompt`."""
    return [name for name, marker in FEATURES.items() if marker not in prompt]


def check(renders, expect):
    """Failure messages for {label: prompt} against `expect` ("identical" or
    "date-only"), each render compared with the first; [] means pass."""
    if len(renders) < 2:
        raise ValueError("need at least two renders to compare")
    failures = []
    for label, prompt in renders.items():
        missing = missing_features(prompt)
        if missing:
            failures.append(f"{label}: missing {', '.join(missing)}")
    (first, ref), *rest = renders.items()
    for label, prompt in rest:
        verdict, diff = compare(ref, prompt)
        if verdict != expect:
            failures.append(f"{first} vs {label}: {verdict}, expected {expect}")
            failures += diff
    return failures


FIXTURE = {
    "reasoning_effort": "high",
    "messages": [
        {"role": "system", "content": "You are a coding agent. Use the tools."},
        {"role": "user", "content": "What does tools/replay.py do?"},
        {"role": "assistant", "reasoning_content": "I should read the file first.",
         "tool_calls": [{"id": "call_1", "type": "function", "function": {
             "name": "read", "arguments": json.dumps({"path": "tools/replay.py"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "def replay_one(...): ..."},
        {"role": "user", "content": "Summarize it in one line."},
    ],
    "tools": [{"type": "function", "function": {
        "name": "read", "description": "Read a file from the workspace.",
        "parameters": {"type": "object", "required": ["path"],
                       "properties": {"path": {"type": "string",
                                               "description": "Path to read"}}}}}],
}


def render(server):
    req = urllib.request.Request(server.rstrip("/") + "/apply-template",
                                 data=json.dumps(FIXTURE).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["prompt"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expect", required=True, choices=["identical", "date-only"])
    ap.add_argument("--save", help="directory to write each render to (render-N.txt)")
    ap.add_argument("servers", nargs="+", metavar="URL")
    a = ap.parse_args(argv)
    if len(a.servers) < 2:
        ap.error("give at least two server URLs")
    renders = {}
    for i, url in enumerate(a.servers, 1):
        label = f"#{i} {url}"
        prompt = renders[label] = render(url)
        date = next((l for l in prompt.split("\n") if l.startswith(DATE_PREFIX)), "(no date line)")
        print(f"{label}: {len(prompt)} chars, sha256 "
              f"{hashlib.sha256(prompt.encode()).hexdigest()[:16]}, {date}")
        if a.save:
            Path(a.save).mkdir(parents=True, exist_ok=True)
            Path(a.save, f"render-{i}.txt").write_text(prompt)
    failures = check(renders, a.expect)
    print("\n".join(failures) if failures else f"PASS: {a.expect}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
