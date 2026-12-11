"""Summarize a recorded/replayed session JSONL: one row per request,
then the warm turns (prompt reused a cached prefix), then the first agent turn's TTFT against its own prefill time (how long it
waited for the server, e.g. behind OpenCode's title request), then every request
that rewrote the conversation instead of appending to it (context compaction).

    python3 tools/session_report.py bench-results/sessions/phase0-baseline.jsonl
"""

import json
import statistics
import sys


def rows(path):
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            m = rec.get("metrics") or {}
            t = m.get("server_timings") or {}
            yield {
                "ttft_s": m["ttft_ms"] / 1000 if m.get("ttft_ms") is not None else None,
                "prompt_n": t.get("prompt_n"),
                "cache_n": t.get("cache_n"),
                "pp_tps": t.get("prompt_per_second"),
                "tg_n": t.get("predicted_n"),
                "tg_tps": t.get("predicted_per_second"),
            }


def first_turn(records):
    """The session's first agent turn (the first successful request carrying
    `tools`; OpenCode's title request has none) and how long its first token waited
    beyond the server's own prefill time (`prompt_ms`).

    wait_share = (TTFT - prefill) / prefill. Near 0 means the turn started
    prefill as soon as it arrived; Phase 0's turn queued behind the title
    request and waited ~95% of its prefill again. None if no agent turn.
    """
    for i, rec in enumerate(records, 1):
        request = rec.get("request")
        if (not isinstance(request, dict) or not request.get("tools")
                or rec.get("status", 200) != 200):  # replays carry no status
            continue
        m = rec.get("metrics") or {}
        ttft_ms = m.get("ttft_ms")
        prompt_ms = (m.get("server_timings") or {}).get("prompt_ms")
        wait_ms = ttft_ms - prompt_ms if None not in (ttft_ms, prompt_ms) else None
        return {
            "index": i,
            "ttft_s": ttft_ms / 1000 if ttft_ms is not None else None,
            "prompt_s": prompt_ms / 1000 if prompt_ms is not None else None,
            "wait_s": wait_ms / 1000 if wait_ms is not None else None,
            "wait_share": wait_ms / prompt_ms if wait_ms is not None and prompt_ms else None,
        }
    return None


def warm_turns(rows):
    """Summary of the warm turns in rows(): requests whose prompt reused a cached
    prefix (cache_n > 0), so TTFT is mostly the prefill of the new tokens on top.
    TTFT stats cover the warm turns that produced a token. None if there are none.
    """
    warm = [r for r in rows if r["cache_n"]]
    if not warm:
        return None
    ttfts = [r["ttft_s"] for r in warm if r["ttft_s"] is not None]
    new = [r["prompt_n"] for r in warm if r["prompt_n"] is not None]
    pps = [r["pp_tps"] for r in warm if r["pp_tps"] is not None]
    return {
        "requests": len(warm),
        "ttft_median": statistics.median(ttfts) if ttfts else None,
        "ttft_total": sum(ttfts) if ttfts else None,
        "new_median": statistics.median(new) if new else None,
        "pp_tps_median": statistics.median(pps) if pps else None,
    }


def history_rewrites(records):
    """Agent requests whose messages don't start with the previous agent
    request's messages, i.e. the client rewrote history (OpenCode's context
    compaction replaces earlier turns with a summary) instead of appending.

    Agent requests are the ones carrying `tools`. Side requests without tools
    (OpenCode's title and compaction-summary requests, each with its own
    system prompt) are skipped, so the conversation is compared across them.
    One entry per rewrite: its 1-based index, how many leading messages it
    shares with the previous agent request, and how many that request had.
    """
    out, prev = [], None
    for i, rec in enumerate(records, 1):
        request = rec.get("request")
        if not isinstance(request, dict) or not request.get("tools"):
            continue
        cur = request.get("messages") or []
        if prev is not None:
            shared = 0
            for a, b in zip(prev, cur):
                if a != b:
                    break
                shared += 1
            if shared < len(prev):
                out.append({"index": i, "shared": shared, "previous": len(prev)})
        prev = cur
    return out


def fmt(v, spec):
    return format(v, spec) if isinstance(v, (int, float)) else "-"


def main(path):
    with open(path) as f:
        records = [json.loads(line) for line in f]
    ft = first_turn(records)
    rs = list(rows(path))
    print("| # | TTFT s | cached | new prompt | prefill t/s | gen tok | decode t/s |")
    print("|--:|--:|--:|--:|--:|--:|--:|")
    for i, r in enumerate(rs, 1):
        print(f"| {i} | {fmt(r['ttft_s'], '.1f')} | {fmt(r['cache_n'], 'd')} | "
              f"{fmt(r['prompt_n'], 'd')} | {fmt(r['pp_tps'], '.0f')} | "
              f"{fmt(r['tg_n'], 'd')} | {fmt(r['tg_tps'], '.2f')} |")
    ttfts = [r["ttft_s"] for r in rs if r["ttft_s"]]
    tgs = [r["tg_tps"] for r in rs if r["tg_tps"]]
    def median(xs):
        return statistics.median(xs) if xs else None
    print(f"\nrequests {len(rs)} · TTFT median {fmt(median(ttfts), '.1f')} s, "
          f"max {fmt(max(ttfts, default=None), '.1f')} s, "
          f"total {fmt(sum(ttfts) if ttfts else None, '.0f')} s · "
          f"decode median {fmt(median(tgs), '.2f')} tok/s")
    warm = warm_turns(rs)
    if warm is not None:
        print(f"\nwarm turns {warm['requests']}: TTFT median {fmt(warm['ttft_median'], '.1f')} s, "
              f"total {fmt(warm['ttft_total'], '.1f')} s · "
              f"new tokens median {fmt(warm['new_median'], '.0f')} · "
              f"prefill median {fmt(warm['pp_tps_median'], '.1f')} t/s")
    if ft is not None:
        share = ft["wait_share"] * 100 if ft["wait_share"] is not None else None
        print(f"\nfirst turn #{ft['index']}: TTFT {fmt(ft['ttft_s'], '.1f')} s, "
              f"prefill {fmt(ft['prompt_s'], '.1f')} s, wait {fmt(ft['wait_s'], '.1f')} s "
              f"({fmt(share, '+.0f')}%)")
    rw = history_rewrites(records)
    print("\nhistory rewrites: " + (", ".join(
        f"#{r['index']} (keeps {r['shared']} of {r['previous']} messages)" for r in rw)
        or "none"))


if __name__ == "__main__":
    main(sys.argv[1])
