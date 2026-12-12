"""Context-checkpoint lifecycle from llama-server's trace log (`-lv 4`).

Reads llama-server log lines (e.g. `journalctl -u llama-server -o cat`, or
the journal config_ab.py saves with --journal) and lists, per request, the
checkpoints it created, removed and restored, with their token positions.
Only numbers come out, never prompt text.

It assumes one slot (`--parallel 1`, as the service runs): every line after a
request starts is that request's, and some (get_reuse()'s) carry no task id.
A checkpoint is identified by its n_tokens. Start the log at a server start:
removals of checkpoints created before the log begins are ignored.

    python3 tools/checkpoint_log.py bench-results/config-ab/journal-NAME.log
"""

import argparse
import re

_SLOT = r"\| task (\d+) \| "
_POS = r"pos_min = (-?\d+), pos_max = (-?\d+), n_tokens = (\d+)"

_LAUNCH = re.compile(_SLOT + r"processing task")
_RELEASE = re.compile(_SLOT + r"stop processing: n_tokens = (\d+)")
_CREATED = re.compile(r"created context checkpoint \d+ of \d+ \(" + _POS)
_REMOVED = [  # (how, pattern); "how" names why llama-server dropped it
    ("cap", re.compile(r"erasing old context checkpoint \(" + _POS)),
    ("thinned", re.compile(r"erasing context checkpoint too close to a later one \(" + _POS)),
    ("invalidated", re.compile(r"erased invalidated context checkpoint \(" + _POS)),
]
_SUPERSEDED = re.compile(r"superseding context checkpoint at n_tokens = (\d+)")
_RESTORED = re.compile(r"restored context checkpoint \(" + _POS)
_THRESHOLD = re.compile(r"checking checkpoint with \[-?\d+, -?\d+\] against (-?\d+)")
_FULL = re.compile(r"forcing full prompt re-processing")
_CACHED = re.compile(r"cached n_tokens = (\d+), memory_seq_rm")


def _ckpt(m):
    pos_min, pos_max, n_tokens = (int(g) for g in m.groups()[:3])
    return {"n_tokens": n_tokens, "pos_min": pos_min, "pos_max": pos_max}


def _removal(line):
    for how, pat in _REMOVED:
        if m := pat.search(line):
            return {"how": how, **_ckpt(m)}
    return None


def _event(req, kind, ckpt):
    req[kind].append(ckpt)
    req["events"].append((kind, ckpt))


def parse(lines):
    """One dict per launched task, in order: `n` (1-based request number),
    `task`, `created` and `removed` checkpoints (each removal with
    `how`: cap, thinned, superseded or invalidated), and from the cache-reuse
    step: `reuse_threshold` (get_reuse()'s pos_min threshold: a checkpoint is
    usable only below it), the `restored` checkpoint, `full_reprocess` (no
    usable cache) and `cached` (prompt tokens kept). `end_tokens` is what the
    slot held at release. `events` holds the creations and removals in log
    order, as ("created" | "removed", checkpoint)."""
    reqs = []
    for line in lines:
        if m := _LAUNCH.search(line):
            reqs.append({"n": len(reqs) + 1, "task": int(m.group(1)), "created": [],
                         "removed": [], "reuse_threshold": None, "restored": None,
                         "full_reprocess": False, "cached": None, "end_tokens": None,
                         "events": []})
        elif not reqs:
            continue
        elif m := _CREATED.search(line):
            _event(reqs[-1], "created", _ckpt(m))
        elif m := _SUPERSEDED.search(line):
            _event(reqs[-1], "removed", {"how": "superseded", "n_tokens": int(m.group(1)),
                                         "pos_min": None, "pos_max": None})
        elif removed := _removal(line):
            _event(reqs[-1], "removed", removed)
        elif m := _RESTORED.search(line):
            reqs[-1]["restored"] = _ckpt(m)
        elif m := _THRESHOLD.search(line):
            reqs[-1]["reuse_threshold"] = int(m.group(1))
        elif _FULL.search(line):
            reqs[-1]["full_reprocess"] = True
        elif m := _CACHED.search(line):
            # logged before every prompt batch: the first one is the reuse
            if reqs[-1]["cached"] is None:
                reqs[-1]["cached"] = int(m.group(1))
        elif m := _RELEASE.search(line):
            reqs[-1]["end_tokens"] = int(m.group(2))
    return reqs


def lifecycle(reqs):
    """Every checkpoint parse() saw, in creation order: its positions,
    `created` (request number), and `removed` / `how` (None while held).
    A removal matches the held checkpoint at the same n_tokens."""
    out, held = [], {}
    for r in reqs:
        for kind, c in r["events"]:
            if kind == "created":
                entry = {**c, "created": r["n"], "removed": None, "how": None}
                held[c["n_tokens"]] = entry
                out.append(entry)
            elif (entry := held.pop(c["n_tokens"], None)) is not None:
                entry["removed"], entry["how"] = r["n"], c["how"]
    return out


# gpt-oss-20b's sliding window (llama_model_n_swa).
N_SWA = 128


def divergence(req, n_swa=N_SWA):
    """Prompt position where `req` stopped matching the cache, from the
    threshold get_reuse() logged: pos_min_thold = pos_next - n_swa + 2 when
    the prompt has new tokens. None if get_reuse() checked no checkpoint."""
    t = req["reuse_threshold"]
    return None if t is None else t + n_swa - 2


def _join(ckpts, fmt="{n_tokens}"):
    return ", ".join(fmt.format(**c) for c in ckpts) or "–"


def render(reqs, n_swa=N_SWA):
    """Markdown: one row per request (cached tokens, checkpoints created and
    removed, what the slot held afterwards), then, for each request that
    re-prefilled from 0, the checkpoints that ever sat at or before its
    divergence point and when each was dropped."""
    out = ["| # | task | cached | created (n_tokens) | removed (n_tokens, why) | held after |",
           "|--:|--:|--:|---|---|---|"]
    life = lifecycle(reqs)
    for r in reqs:
        held = [c["n_tokens"] for c in life
                if c["created"] <= r["n"] and (c["removed"] is None or c["removed"] > r["n"])]
        cached = "–" if r["cached"] is None else str(r["cached"])
        if r["full_reprocess"]:
            cached += " (full re-prefill)"
        span = (f"{len(held)}: {min(held)}–{max(held)}" if held else "0")
        out.append(f"| {r['n']} | {r['task']} | {cached} | {_join(r['created'])} "
                   f"| {_join(r['removed'], '{n_tokens} {how}')} | {span} |")
    for r in reqs:
        at = divergence(r, n_swa) if r["full_reprocess"] else None
        if at is None:
            continue
        before = [c for c in life if c["n_tokens"] <= at and c["created"] < r["n"]]
        out += ["", f"Request {r['n']} diverged at token {at} (n_swa {n_swa}). "
                    f"Checkpoints at or before it:", "",
                "| n_tokens | created in | removed in |", "|--:|--:|---|"]
        out += [f"| {c['n_tokens']} | {c['created']} | "
                + (f"{c['removed']} ({c['how']})" if c["removed"] else "held") + " |"
                for c in before]
        if not before:
            out.append("| none | – | – |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", help="llama-server log (journalctl -o cat), taken with -lv 4")
    ap.add_argument("--n-swa", type=int, default=N_SWA,
                    help=f"the model's sliding window (default {N_SWA}, gpt-oss)")
    a = ap.parse_args(argv)
    with open(a.log, errors="replace") as f:
        print(render(parse(f), a.n_swa), end="")


if __name__ == "__main__":
    main()
