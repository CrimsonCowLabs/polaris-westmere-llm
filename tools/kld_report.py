"""KL-divergence gate for a configuration change that alters numerics (e.g. the
KV-cache type): summarize `llama-perplexity --kl-divergence` logs against the
gate and exit non-zero if any fails.

    python3 tools/kld_report.py q8_0=bench-results/kld/q8_0.log

Each log comes from a run against the same `--kl-divergence-base` logits
(the reference config, e.g. f16 KV). Exit 0 if every log passes the gate, 1 if
any fails it, 2 if a log can't be read or holds no KLD statistics. The gate
and its rationale are in docs/plan.md (Decisions, "KL gate for configuration
changes").
"""

import re
import sys

# Gate (docs/plan.md Decisions, #15). A change may move the logits no further
# than an equivalent-numerics control we already ship does: f16 KV with flash
# attention on vs off measured mean KLD 0.0083, same top p 98.9%, PPL ratio
# 0.998 (code corpus, 8k context). The limits sit just past that control.
GATE = {"kld_mean_max": 0.01,      # mean KL divergence, nats per token
        "top_p_same_min": 98.0,    # % of tokens whose top-1 prediction is unchanged
        "ppl_ratio_max": 1.005}    # perplexity at most 0.5% worse

_NUM = r"(-?\d+(?:\.\d+)?)"
_FIELDS = {  # name: (regex, groups -> keys)
    "ppl": (rf"Mean PPL\(Q\)\s*:\s*{_NUM}", ("ppl_q",)),
    "ppl_base": (rf"Mean PPL\(base\)\s*:\s*{_NUM}", ("ppl_base",)),
    "ratio": (rf"Mean PPL\(Q\)/PPL\(base\)\s*:\s*{_NUM}\s*±\s*{_NUM}",
              ("ppl_ratio", "ppl_ratio_err")),
    "kld": (rf"Mean\s+KLD:\s*{_NUM}\s*±\s*{_NUM}", ("kld_mean", "kld_mean_err")),
    "p99": (rf"99\.0%\s+KLD:\s*{_NUM}", ("kld_p99",)),
    "max": (rf"Maximum KLD:\s*{_NUM}", ("kld_max",)),
    "top": (rf"Same top p:\s*{_NUM}\s*±\s*{_NUM}\s*%", ("top_p_same", "top_p_same_err")),
}


def parse_kld_log(text):
    """Summary statistics of one --kl-divergence run (top p in %)."""
    out = {}
    for name, (pattern, keys) in _FIELDS.items():
        m = re.search(pattern, text)
        if m is None:
            raise ValueError(f"no {name!r} statistic in the log (not a finished "
                             f"--kl-divergence run?)")
        out.update(zip(keys, map(float, m.groups())))
    return out


def gate_failures(r, gate=GATE):
    """Human-readable reasons `r` fails the gate; empty if it passes."""
    out = []
    if r["kld_mean"] > gate["kld_mean_max"]:
        out.append(f"mean KLD {r['kld_mean']:.6f} > {gate['kld_mean_max']}")
    if r["top_p_same"] < gate["top_p_same_min"]:
        out.append(f"same top p {r['top_p_same']:.2f}% < {gate['top_p_same_min']}%")
    if r["ppl_ratio"] > gate["ppl_ratio_max"]:
        out.append(f"PPL(Q)/PPL(base) {r['ppl_ratio']:.4f} > {gate['ppl_ratio_max']}")
    return out


def render_header(label="KV vs f16"):
    return (f"| {label} | mean KLD | 99% KLD | max KLD | same top p | PPL(Q)/PPL(base) | gate |\n"
            "|---|--:|--:|--:|--:|--:|---|")


def render_row(name, r):
    fails = gate_failures(r)
    verdict = "pass" if not fails else "**FAIL**: " + "; ".join(fails)
    return (f"| {name} | {r['kld_mean']:.6f} ± {r['kld_mean_err']:.6f} | {r['kld_p99']:.4f} "
            f"| {r['kld_max']:.3f} | {r['top_p_same']:.2f} ± {r['top_p_same_err']:.2f}% "
            f"| {r['ppl_ratio']:.4f} ± {r['ppl_ratio_err']:.4f} | {verdict} |")


def main(argv=None):
    specs = sys.argv[1:] if argv is None else argv
    if not specs:
        print(__doc__, file=sys.stderr)
        return 2
    print(render_header())
    failed = False
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or "/" in name:  # an unnamed path, which may contain '='
            name, path = spec, spec
        try:
            with open(path, encoding="utf-8") as f:
                r = parse_kld_log(f.read())
        except (OSError, ValueError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            return 2
        failed |= bool(gate_failures(r))
        print(render_row(name, r))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
