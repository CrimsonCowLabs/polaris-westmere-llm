"""Replay a recorded session against a llama-server, in order, and record
fresh metrics. Restart the server first so its prompt cache starts empty.

    python3 tools/replay.py --session bench-results/sessions/phase0-baseline.jsonl \\
        --server http://HOST:8080 --out bench-results/sessions/replay-swa-full.jsonl
"""

import argparse
import json
import time
import urllib.request

from recproxy import measure_stream


def replay_one(server, rec, max_tokens=None):
    body = dict(rec["request"])
    body["stream"] = True
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(server.rstrip("/") + rec["path"],
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    events = []
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            events.append((time.monotonic(), line))
    return measure_stream(events, t0)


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
            m = replay_one(a.server, rec, a.max_tokens)
            out.write(json.dumps({"path": rec["path"], "request": rec["request"],
                                  "metrics": m}) + "\n")
            out.flush()
            print(f"{i}/{len(recs)} ttft {m['ttft_ms'] or 0:.0f} ms "
                  f"decode {m['decode_tps'] or 0:.2f} tok/s", flush=True)


if __name__ == "__main__":
    main()
