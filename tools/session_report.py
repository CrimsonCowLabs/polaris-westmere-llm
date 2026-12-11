"""Summarize a recorded/replayed session JSONL: one row per request.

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


def fmt(v, spec):
    return format(v, spec) if isinstance(v, (int, float)) else "-"


def main(path):
    rs = list(rows(path))
    print("| # | TTFT s | cached | new prompt | prefill t/s | gen tok | decode t/s |")
    print("|--:|--:|--:|--:|--:|--:|--:|")
    for i, r in enumerate(rs, 1):
        print(f"| {i} | {fmt(r['ttft_s'], '.1f')} | {fmt(r['cache_n'], 'd')} | "
              f"{fmt(r['prompt_n'], 'd')} | {fmt(r['pp_tps'], '.0f')} | "
              f"{fmt(r['tg_n'], 'd')} | {fmt(r['tg_tps'], '.2f')} |")
    ttfts = [r["ttft_s"] for r in rs if r["ttft_s"]]
    tgs = [r["tg_tps"] for r in rs if r["tg_tps"]]
    if ttfts:
        print(f"\nrequests {len(rs)} · TTFT median {statistics.median(ttfts):.1f} s, "
              f"max {max(ttfts):.1f} s, total {sum(ttfts):.0f} s · "
              f"decode median {statistics.median(tgs):.2f} tok/s")


if __name__ == "__main__":
    main(sys.argv[1])
