"""Reply-speed report: how often turn 2 arrives before its pre-warm is done.

Reads the pre-warm proxy's events (tools/prewarm.py; the llama-prewarm
service logs them to its journal) and gives the figures #36's Trigger is
defined on (#38).

- A turn boundary is one turn-ending answer the proxy saw. Each gives
  exactly one of prewarm_done, prewarm_failed, prewarm_cancelled or
  prewarm_skipped, so those four events are counted. A final answer the user
  never replied to (the end of a session) counts too, so the shares below
  are slight lower bounds. A pre-warm in progress when the proxy restarts
  logs nothing, so that boundary is missed.
- A fast reply is a turn that arrived before its pre-warm was done: it
  reused an unfinished pre-warm (prewarm_reused_unfinished, with how long it
  waited) or arrived before the pre-warm was even sent (prewarm_skipped).
  Any chat request skips it, not only the user's reply; with OpenCode's
  title agent off (deploy/opencode.json) that is in practice the reply.
- Replays through the live proxy (config_ab.py --via) log events too: run
  them before the measurement start, or not during the measurement.

    journalctl -u llama-prewarm -o cat | python3 tools/prewarm_report.py --since 2026-12-13T12:00:00Z
"""

import argparse
import json
import sys
from datetime import datetime, timezone

from session_report import median

BOUNDARIES = ("prewarm_done", "prewarm_failed", "prewarm_cancelled", "prewarm_skipped")
REUSED = "prewarm_reused_unfinished"


def parse_journal(lines):
    """The pre-warm events among journal lines: JSON objects with an "event".
    Everything else (the startup line, a traceback) is skipped."""
    events = []
    for line in lines:
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and "event" in obj:
            events.append(obj)
    return events


def parse_since(text):
    """Epoch seconds from an ISO-8601 time (UTC unless it has a zone) or
    from epoch seconds."""
    try:
        return float(text)
    except ValueError:
        pass
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.timestamp()


def _share(n, total):
    return n / total if total else None


def report(events, since=None):
    """#36's Trigger figures from pre-warm events (dicts), counting only
    those at or after `since` (epoch seconds)."""
    if since is not None:
        events = [e for e in events if e.get("ts", 0) >= since]
    counts = {name: 0 for name in BOUNDARIES + (REUSED,)}
    for e in events:
        if e["event"] in counts:
            counts[e["event"]] += 1
    waits = [e["wait_s"] for e in events if e["event"] == REUSED]
    boundaries = sum(counts[name] for name in BOUNDARIES)
    skipped = counts["prewarm_skipped"]
    fast = len(waits) + skipped
    stamps = [e["ts"] for e in events if "ts" in e]
    return {
        "turn_boundaries": boundaries,
        "counts": counts,
        "reused_unfinished": len(waits),
        "reused_share": _share(len(waits), boundaries),
        "median_wait_s": median(waits),
        "skipped": skipped,
        "fast_replies": fast,
        "fast_reply_share": _share(fast, boundaries),
        "first_ts": min(stamps) if stamps else None,
        "last_ts": max(stamps) if stamps else None,
    }


def _utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _pct(share):
    return f"{share * 100:.1f}%" if share is not None else "–"


def render(r):
    c = r["counts"]
    out = [f"turn boundaries: {r['turn_boundaries']} (done {c['prewarm_done']}, "
           f"failed {c['prewarm_failed']}, cancelled {c['prewarm_cancelled']}, "
           f"skipped {c['prewarm_skipped']})"]
    if r["first_ts"] is not None:
        days = (r["last_ts"] - r["first_ts"]) / 86400
        out.append(f"period: {_utc(r['first_ts'])} to {_utc(r['last_ts'])} ({days:.1f} days)")
    wait = f"{r['median_wait_s']:.1f} s" if r["median_wait_s"] is not None else "–"
    out += [
        f"reused an unfinished pre-warm: {r['reused_unfinished']} "
        f"({_pct(r['reused_share'])}), median wait {wait}",
        f"skipped (replied before the pre-warm was sent): {r['skipped']}",
        f"fast replies (reused unfinished + skipped): {r['fast_replies']} "
        f"({_pct(r['fast_reply_share'])})",
        "",
        "#36's Trigger uses the fast-reply share for its 25% / 10% thresholds, and the "
        "median wait of the turns that reused an unfinished pre-warm for its 20 s "
        "condition. It needs at least 50 turn boundaries over at least 2 weeks.",
        "A final answer nobody replied to still counts as a boundary, so the shares are "
        "slight lower bounds.",
    ]
    return "\n".join(out) + "\n"


def main(argv=None, stdin=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("journal", nargs="?", default=None,
                    help="journal text (journalctl -o cat); default stdin")
    ap.add_argument("--since", type=parse_since, default=None,
                    help="count only events at or after this time "
                         "(ISO-8601, UTC unless zoned, or epoch seconds)")
    ap.add_argument("--json", action="store_true", help="print the figures as JSON")
    a = ap.parse_args(argv)
    if a.journal:
        with open(a.journal, errors="replace") as f:
            events = parse_journal(f)
    else:
        events = parse_journal(stdin if stdin is not None else sys.stdin)
    r = report(events, a.since)
    sys.stdout.write(json.dumps(r, indent=1) + "\n" if a.json else render(r))


if __name__ == "__main__":
    main()
