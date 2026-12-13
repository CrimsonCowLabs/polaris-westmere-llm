"""Config A/B harness: replay a recorded session against named server configs.

For each config: write its LLAMA_ARGS into the llama-server EnvironmentFile,
restart the unit (empty prompt cache), replay the session with generation
capped (TTFT + cache reuse) while sampling VRAM/GTT and checking for a VRAM
spill, and optionally replay again uncapped for decode rate. The original env file is restored and
the service restarted at the end, on success, failure, Ctrl-C or SIGTERM.
Run on the llama-server host as a user with passwordless sudo.

A config is NAME=OVERRIDES: flags that replace (or are appended to) the
current LLAMA_ARGS. An empty override is the current config. A config can
also set other env-file lines (e.g. GGML_OP_OFFLOAD_MIN_BATCH) with
--config-env NAME=KEY=VALUE; they are replaced, or appended if absent.

    python3 tools/config_ab.py --session bench-results/sessions/phase0-baseline.jsonl \\
        --config 'swa-checkpoints=' --config 'swa-full=--n-cpu-moe 18 --swa-full'
"""

import argparse
import contextlib
import glob
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from dataclasses import dataclass

from prewarm import Prewarmer, json_line_log, make_prewarm_proxy
from replay import replay_record, turn_ends, with_answer
from session_report import median, rows as report_rows


def env_value(text, key):
    """Value of KEY in a systemd EnvironmentFile (unquoted, `# comment` stripped)."""
    m = re.search(rf"^{re.escape(key)}=(.*)$", text, re.M)
    if m is None:
        raise KeyError(key)
    return re.sub(r"\s+#.*$", "", m.group(1)).strip()


def with_env_value(text, key, value):
    """`text` with the KEY= line replaced by KEY=value; every other byte kept."""
    pat = re.compile(rf"^{re.escape(key)}=.*$", re.M)
    if not pat.search(text):
        raise KeyError(key)
    return pat.sub(lambda _: f"{key}={value}", text, count=1)


def with_env_line(text, key, value):
    """`text` with KEY=value: the existing KEY= line replaced, else appended.
    A key set more than once is refused: systemd applies the last assignment."""
    if len(re.findall(rf"^{re.escape(key)}=", text, re.M)) > 1:
        raise ValueError(f"{key} is set more than once in the env file")
    try:
        return with_env_value(text, key, value)
    except KeyError:
        sep = "" if not text or text.endswith("\n") else "\n"
        return f"{text}{sep}{key}={value}\n"


def config_env_text(original, args, env):
    """The env file for one config: LLAMA_ARGS=args, then each (key, value) in
    `env` set (replaced, or appended if the original lacks it)."""
    text = with_env_value(original, "LLAMA_ARGS", args)
    for key, value in env:
        text = with_env_line(text, key, value)
    return text


def _is_flag(tok):
    return re.match(r"^--?[A-Za-z]", tok) is not None


def _flag_groups(args):
    """Split an argument string into [flag, value?] groups, in order."""
    groups = []
    for tok in args.split():
        if _is_flag(tok) or not groups:
            groups.append([tok])
        else:
            groups[-1].append(tok)
    return groups


def apply_overrides(base, overrides):
    """Base LLAMA_ARGS with each flag in `overrides` replaced in place (with its
    value), or appended if the base doesn't have it. Flags are matched by their
    exact spelling, so override `-c` with `-c`, not `--ctx-size`."""
    groups = _flag_groups(base)
    index = {g[0]: i for i, g in enumerate(groups)}
    for g in _flag_groups(overrides):
        if g[0] in index:
            groups[index[g[0]]] = g
        else:
            index[g[0]] = len(groups)
            groups.append(g)
    return " ".join(tok for g in groups for tok in g)


def summarize(rows):
    """Per-config numbers from session_report.rows() of one replay.

    TTFT stats cover requests that produced a token; p90 is nearest-rank.
    cached_share = cached prompt tokens / all prompt tokens (cached + new).
    decode_median leaves out requests capped because the client aborted them
    (`abort_capped`, set by replay_session): a few tokens aren't a decode rate.
    """
    ttfts = sorted(r["ttft_s"] for r in rows if r["ttft_s"] is not None)
    tgs = [r["tg_tps"] for r in rows if r["tg_tps"] and not r.get("abort_capped")]
    cached = sum(r["cache_n"] or 0 for r in rows)
    new = sum(r["prompt_n"] or 0 for r in rows)
    return {
        "requests": len(rows),
        "ttft_median": median(ttfts),
        "ttft_p90": ttfts[math.ceil(0.9 * len(ttfts)) - 1] if ttfts else None,
        "ttft_max": ttfts[-1] if ttfts else None,
        "ttft_total": sum(ttfts) if ttfts else None,
        "cached_share": cached / (cached + new) if cached + new else None,
        "decode_median": median(tgs),
        "abort_capped": sum(1 for r in rows if r.get("abort_capped")),
    }


# Spill detection. A fitting llama-server legitimately keeps ~1.0-1.3 GiB in GTT
# (pinned host buffers; more with --swa-full), so total GTT use alone can't tell
# a spill from a config that fits. amdgpu's per-client fdinfo can: when VRAM is
# overcommitted, buffers requested in VRAM get placed in GTT instead, so
# amd-requested-vram exceeds drm-memory-vram and GTT grows by exactly the gap.
# (At 64k context --n-cpu-moe 12 shows a 692 MiB gap; --n-cpu-moe 14 shows 0.)
SPILL_TOLERANCE_MIB = 16

# With --load-mode none the CPU experts live in a ~6.2 GiB pinned Vulkan_Host
# buffer that amdgpu counts as GTT from startup, so GTT use is large by design,
# and the server keeps allocating GTT it asks for: over the Phase 0 replay every
# config, fitting or not, grew GTT by ~594 MiB with a 0 MiB fdinfo gap (#15).
# So GTT growth only decides when fdinfo is missing. Over a 16k-token prefill
# without that, fitting configs grew 2-4 MiB and a marginal spill 35 MiB.
GTT_GROWTH_TOLERANCE_MIB = 16


def spill_reasons(spilled, gtt_growth):
    """Why a config counts as spilling (empty if it doesn't). `spilled` is the
    fdinfo gap and decides when measured; GTT growth since startup is the
    fallback without fdinfo. MiB, None when unmeasured."""
    if spilled is not None:
        return ([f"{spilled:.0f} MiB of VRAM buffers placed in GTT"]
                if spilled > SPILL_TOLERANCE_MIB else [])
    if gtt_growth is not None and gtt_growth > GTT_GROWTH_TOLERANCE_MIB:
        return [f"GTT grew {gtt_growth:.0f} MiB during the replay (no fdinfo to tell why)"]
    return []


def is_spill(spilled, gtt_growth):
    """Spill verdict (see spill_reasons)."""
    return bool(spill_reasons(spilled, gtt_growth))


_FDINFO_KEYS = {"drm-client-id": "client", "drm-memory-vram": "vram",
                "drm-memory-gtt": "gtt", "amd-requested-vram": "requested_vram",
                "amd-requested-gtt": "requested_gtt"}


def parse_fdinfo(text):
    """amdgpu DRM client counters (KiB) from one /proc/PID/fdinfo/FD, or None."""
    fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
    if fields.get("drm-driver", "").strip() != "amdgpu":
        return None
    out = {}
    for key, name in _FDINFO_KEYS.items():
        if key in fields:
            v = fields[key].split()[0]
            out[name] = v if name == "client" else int(v)
    return out


def spilled_mib(clients):
    """MiB requested in VRAM but resident elsewhere (GTT), over distinct DRM
    clients; None when the kernel doesn't report amd-requested-vram."""
    seen = {c["client"]: c for c in clients if "requested_vram" in c and "vram" in c}
    if not seen:
        return None
    return sum(max(0, c["requested_vram"] - c["vram"]) for c in seen.values()) / 1024


@contextlib.contextmanager
def restoring(service):
    """Restore the service's EnvironmentFile and restart it on the way out,
    whatever the way out is (success, exception, Ctrl-C, SIGTERM via main()).

    A backup copy sits next to the env file while the run is in progress, so a
    run killed with SIGKILL leaves evidence; the next run refuses to start
    until that is resolved rather than adopting a modified config as "original".
    """
    original = service.read_env()
    stale = service.read_backup()
    if stale is not None and stale != original:
        raise RuntimeError(
            "a previous run left a backup that differs from the current env file; "
            "restore it (or delete it) before running again")
    service.save_backup(original)
    try:
        yield original
    finally:
        # A second Ctrl-C / SIGTERM must not cut the restore itself short.
        old = {}
        if threading.current_thread() is threading.main_thread():
            old = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            service.write_env(original)
            service.restart()
            if service.read_env() != original:
                raise RuntimeError("env file still differs from the original after restore")
            service.remove_backup()
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)
        try:
            service.wait_healthy()
        except Exception as e:  # restored either way; don't mask the run's outcome
            print(f"warning: original config restored, but {e}", file=sys.stderr)


def _cell(v, spec, unit=""):
    return f"{format(v, spec)}{unit}" if v is not None else "–"


def failed_result(name, args, error, env=()):
    """Result entry for a config that couldn't be measured."""
    return {"name": name, "args": args, "env": list(env), "error": error}


def render_table(results):
    """Markdown comparison table (pasteable into an issue), one row per config,
    then each config's full LLAMA_ARGS and a loud warning for every spill."""
    out = ["| Config | TTFT median | p90 | max | total | cached "
           "| peak VRAM | peak GTT | GTT growth | decode |",
           "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in results:
        if r.get("error"):
            out.append(f"| {r['name']} | failed" + " | –" * 8 + " |")
            continue
        s, m = r["summary"], r["mem"]
        cached = s["cached_share"] * 100 if s["cached_share"] is not None else None
        gtt = _cell(m["gtt_peak_mib"], ".0f", " MiB") + (" **SPILL**" if m["spill"] else "")
        out.append(" | ".join([
            f"| {r['name']}", _cell(s["ttft_median"], ".1f", " s"),
            _cell(s["ttft_p90"], ".1f", " s"), _cell(s["ttft_max"], ".1f", " s"),
            _cell(s["ttft_total"], ".0f", " s"), _cell(cached, ".1f", "%"),
            _cell(m["vram_peak_mib"], ".0f", " MiB"), gtt,
            _cell(m.get("gtt_growth_mib"), "+.0f", " MiB"),
            _cell(r["decode"], ".2f", " tok/s")]) + " |")
    out.append("")
    for r in results:
        env = ", ".join(f"`{k}={v}`" for k, v in r.get("env", []))
        n = (r.get("summary") or {}).get("abort_capped")
        aborted = (f" ({n} client-aborted request{'s' if n > 1 else ''} capped at what "
                   f"the client received)" if n else "")
        out.append(f"- `{r['name']}`: `{r['args']}`" + (f" with env {env}" if env else "")
                   + aborted)
    for r in results:
        if r.get("error"):
            out += ["", f"> `{r['name']}` failed: {r['error']}"]
        elif r["mem"]["spill"]:
            m = r["mem"]
            why = spill_reasons(m.get("spilled_mib"), m.get("gtt_growth_mib"))
            out += ["", f"> **WARNING: `{r['name']}` spilled VRAM into GTT "
                        f"({'; '.join(why) or 'flagged by the run'}). Prefill is 6–7× slower "
                        f"when it spills, so this config does not fit.**"]
    return "\n".join(out) + "\n"


def parse_config(spec):
    """`name=overrides` -> (name, overrides). The name ends up in file names."""
    name, sep, overrides = spec.partition("=")
    if not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"config must be NAME=OVERRIDES with a file-safe NAME: {spec!r}")
    return name, overrides.strip()


def parse_config_env(spec):
    """`name=KEY=VALUE` -> (name, key, value): an extra env-file line for one
    config (e.g. GGML_OP_OFFLOAD_MIN_BATCH=4). LLAMA_ARGS is set by --config.
    Values systemd's EnvironmentFile parser would rewrite (quotes, backslashes,
    line breaks, trailing whitespace) are refused, so the recorded value is the
    one the server sees."""
    name, _, rest = spec.partition("=")
    key, sep, value = rest.partition("=")
    if (not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or key == "LLAMA_ARGS"
            or re.search(r"[\"'\\\r\n]|\s$", value)):
        raise ValueError(f"config env must be NAME=KEY=VALUE (KEY not LLAMA_ARGS; no quotes, "
                         f"backslashes or trailing whitespace in VALUE): {spec!r}")
    return name, key, value


def env_by_config(names, envs):
    """{config name: [(key, value), ...]} from parse_config_env() results, in
    command-line order. An entry naming no config is an error (a typo)."""
    out = {n: [] for n in names}
    for name, key, value in envs:
        if name not in out:
            raise ValueError(f"--config-env names no --config: {name!r}")
        out[name].append((key, value))
    return out


# --- host side: systemd unit, GPU memory, replay ------------------------------

class SystemdService:
    """The llama-server unit and its EnvironmentFile, changed through sudo."""

    def __init__(self, unit, env_path, health_timeout=300):
        self.unit, self.env_path = unit, env_path
        self.backup_path = env_path + ".config-ab-backup"
        self.health_timeout = health_timeout

    def _sudo(self, *cmd, data=None):
        subprocess.run(["sudo", *cmd], input=data, stdout=subprocess.DEVNULL, check=True)

    def read_env(self):
        return Path(self.env_path).read_bytes().decode()

    def write_env(self, text):
        self._sudo("tee", self.env_path, data=text.encode())

    def read_backup(self):
        p = Path(self.backup_path)
        return p.read_bytes().decode() if p.exists() else None

    def save_backup(self, text):
        self._sudo("tee", self.backup_path, data=text.encode())

    def remove_backup(self):
        self._sudo("rm", "-f", self.backup_path)

    def restart(self):
        self._sudo("systemctl", "restart", self.unit)

    def main_pid(self):
        out = subprocess.run(["systemctl", "show", "-p", "MainPID", "--value", self.unit],
                             capture_output=True, text=True).stdout.strip()
        return int(out) if out.isdigit() and out != "0" else None

    def journal(self, since):
        return subprocess.run(["sudo", *journal_cmd(self.unit, since)], capture_output=True,
                              text=True, errors="replace", check=True).stdout

    def server_url(self):
        env = self.read_env()
        return f"http://{env_value(env, 'LLAMA_HOST')}:{env_value(env, 'LLAMA_PORT')}"

    def wait_healthy(self):
        url, deadline = self.server_url() + "/health", time.monotonic() + self.health_timeout
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError(f"{self.unit} not healthy after {self.health_timeout} s "
                           f"(see journalctl -u {self.unit})")


def journal_cmd(unit, since):
    """journalctl command for `unit`'s messages since the epoch time `since`,
    without metadata. It rounds down to the second, so the log can open with
    the previous server's last lines; checkpoint_log.py skips everything before
    the first request."""
    return ["journalctl", "-u", unit, "--since", f"@{int(since)}", "-o", "cat", "--no-pager"]


def save_journal(service, since, path):
    """Write the service's log since `since` to `path`. It holds prompt text
    at verbose levels, so keep it under bench-results/ (not committed).
    Best effort: a failure only warns, so it never decides a config's result."""
    try:
        text = service.journal(since)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"  warning: journal not saved to {path}: {e}", file=sys.stderr, flush=True)
        return
    Path(path).write_text(text)


def find_gpu_meminfo():
    """amdgpu sysfs directory exposing mem_info_{vram,gtt}_used, or None."""
    found = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"))
    return os.path.dirname(found[0]) if found else None


def read_client_fdinfo(pid):
    """Parsed amdgpu fdinfo for every DRM fd of process `pid` (may be empty)."""
    clients = []
    for f in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:
            c = parse_fdinfo(Path(f).read_text())
        except OSError:  # fd closed meanwhile, or not ours to read
            continue
        if c is not None:
            clients.append(c)
    return clients


class MemSampler:
    """Background thread tracking device-wide peak VRAM and GTT use (MiB, from
    amdgpu sysfs) and the peak spill of the server process (from its fdinfo).

    mark_startup() records the GTT level once the server is up; gtt_growth is
    then how far GTT rose above it (None without a mark). A final sample is
    taken on exit."""

    def __init__(self, devdir, pid_fn, interval=0.5):
        self.devdir, self.pid_fn, self.interval = devdir, pid_fn, interval
        self.vram_peak = self.gtt_peak = self.spill_peak = None
        self.gtt_startup = self._gtt_after_mark = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        with self._lock:
            gtt = None
            if self.devdir is not None:
                vram, gtt = (int(Path(self.devdir, f"mem_info_{k}_used").read_text()) / 2**20
                             for k in ("vram", "gtt"))
                self.vram_peak = max(self.vram_peak or 0, vram)
                self.gtt_peak = max(self.gtt_peak or 0, gtt)
                if self.gtt_startup is not None:
                    self._gtt_after_mark = max(self._gtt_after_mark or 0, gtt)
            pid = self.pid_fn()
            spilled = spilled_mib(read_client_fdinfo(pid)) if pid else None
            if spilled is not None:
                self.spill_peak = max(self.spill_peak or 0, spilled)
            return gtt

    def mark_startup(self):
        """Take the current GTT use as the level the replay must not grow past."""
        with self._lock:
            self.gtt_startup = self._gtt_after_mark = None
        gtt = self._sample()
        with self._lock:
            self.gtt_startup = self._gtt_after_mark = gtt

    @property
    def gtt_growth(self):
        if self.gtt_startup is None:
            return None
        return max(0, self._gtt_after_mark - self.gtt_startup)

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        try:
            self._sample()
        except Exception:  # keep what was measured, and the with-block's own error
            pass


@dataclass(frozen=True)
class Turns:
    """How replay_session() plays user turns (#37). Each request that ended a
    user turn (replay.turn_ends(), plus the 0-based indices in `extra`) is
    replayed uncapped with `seed`, so it gives a whole answer, and the next
    request waits `gap` seconds (the user reading it). The requests after an
    auto-detected turn end resend the answer the replay got, as the client
    would, instead of the recorded one; an `extra` turn end (e.g. a compaction
    summary, which the next request doesn't resend) changes nothing after it."""
    gap: float
    seed: int
    extra: tuple = ()


def replay_session(server, recs, out_path, max_tokens, label, turns=None):
    """Replay recs into out_path; return its session_report.rows(), each with
    `abort_capped` (True if capped because the client aborted it). With
    `turns` (a Turns), user turns are played as Turns describes."""
    capped = []
    ends = turn_ends(recs) if turns else {}
    stops = set(ends) | set(turns.extra if turns else ())
    with open(out_path, "w") as out:
        for i in range(len(recs)):
            rec = recs[i]
            if i in stops:
                line = replay_record(server, rec, None, seed=turns.seed, turn_end=True)
                answer = line["turn_answer"]
                if i in ends and answer is not None:
                    recs = with_answer(recs, i, ends[i], answer)
                elif i in ends:
                    print(f"  {label} {i + 1}: did not end its turn; later requests keep "
                          f"the recorded answer", file=sys.stderr, flush=True)
            else:
                line = replay_record(server, rec, max_tokens)
            capped.append(bool(line.get("abort_capped")))
            m = line["metrics"]
            out.write(json.dumps(line) + "\n")
            out.flush()
            print(f"  {label} {i + 1}/{len(recs)} ttft {(m['ttft_ms'] or 0) / 1000:.1f} s"
                  + (" (capped: client aborted)" if line.get("abort_capped") else "")
                  + (f" (turn end, {m['completion_chunks']} chunks)" if i in stops else ""),
                  file=sys.stderr, flush=True)
            if i in stops and i + 1 < len(recs):
                time.sleep(turns.gap)
    return [{**r, "abort_capped": c} for r, c in zip(report_rows(out_path), capped)]


# How long a replay waits for the last pre-warm before stopping the proxy.
PREWARM_DRAIN_S = 600


@contextlib.contextmanager
def through_prewarm_proxy(server, log_path):
    """Run a pre-warm proxy (tools/prewarm.py, not recording) in front of
    `server` on a free local port; yield its URL. Its pre-warm events go to
    log_path as JSON lines."""
    with open(log_path, "a") as log:
        prewarmer = Prewarmer(server, json_line_log(log))
        proxy = make_prewarm_proxy(("127.0.0.1", 0), server, None, prewarmer)
        thread = threading.Thread(target=proxy.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{proxy.server_address[1]}"
        finally:
            if not prewarmer.wait_idle(PREWARM_DRAIN_S):
                print("  warning: a pre-warm was still running when the replay ended",
                      file=sys.stderr, flush=True)
            proxy.shutdown()
            proxy.server_close()
            thread.join()


def replay_target(server, a, out_dir, name):
    """Context manager yielding the URL config `name` is replayed against:
    the server itself, a local pre-warm proxy (--prewarm, logging to
    prewarm-NAME.jsonl in out_dir) or an already-running proxy (--via, e.g.
    the live llama-prewarm service, whose events go to its own journal)."""
    if a.prewarm:
        return through_prewarm_proxy(server, out_dir / f"prewarm-{name}.jsonl")
    return contextlib.nullcontext(a.via or server)


def run_config(service, devdir, original_env, name, args, env, recs, out_dir, a):
    print(f"== {name}: {args}" + "".join(f" {k}={v}" for k, v in env),
          file=sys.stderr, flush=True)
    service.write_env(config_env_text(original_env, args, env))
    started = time.time()
    try:
        service.restart()  # also empties the prompt cache
        with MemSampler(devdir, service.main_pid) as mem:
            service.wait_healthy()
            time.sleep(2)  # let load-time staging buffers go before taking the GTT level
            mem.mark_startup()
            server = service.server_url()
            turns = (Turns(a.turn_gap, a.turn_seed, tuple(n - 1 for n in a.turn_end))
                     if a.turn_gap is not None else None)
            with replay_target(server, a, out_dir, name) as target:
                rows = replay_session(target, recs, out_dir / f"replay-{name}.jsonl",
                                      a.max_tokens, "capped", turns)
            decode = None
            if a.decode_pass:
                decode = summarize(replay_session(
                    server, recs[:a.decode_requests or None],
                    out_dir / f"decode-{name}.jsonl", None, "uncapped"))["decode_median"]
    finally:  # a config that failed is the one whose log you want
        if a.journal:
            save_journal(service, started, out_dir / f"journal-{name}.log")
    spill = is_spill(mem.spill_peak, mem.gtt_growth)
    if mem.spill_peak is None:
        print(f"  {name}: no amdgpu fdinfo for the server process; spill not checked",
              file=sys.stderr, flush=True)
    if spill:
        print(f"\n!!!!! WARNING: {name} SPILLED VRAM INTO GTT (fdinfo gap "
              f"{_cell(mem.spill_peak, '.0f', ' MiB')}, GTT growth "
              f"{_cell(mem.gtt_growth, '.0f', ' MiB')}). "
              f"Prefill is 6-7x slower; this config does not fit. !!!!!\n",
              file=sys.stderr, flush=True)
    return {"name": name, "args": args, "env": list(env), "summary": summarize(rows),
            "decode": decode,
            "mem": {"vram_peak_mib": mem.vram_peak, "gtt_peak_mib": mem.gtt_peak,
                    "gtt_startup_mib": mem.gtt_startup, "gtt_growth_mib": mem.gtt_growth,
                    "spilled_mib": mem.spill_peak, "spill": spill}}


def _sigterm(signum, frame):
    raise SystemExit(128 + signum)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True, help="recorded session JSONL")
    ap.add_argument("--config", action="append", required=True, type=parse_config,
                    metavar="NAME=OVERRIDES", help="repeat once per config")
    ap.add_argument("--config-env", action="append", default=[], type=parse_config_env,
                    metavar="NAME=KEY=VALUE",
                    help="extra env-file line for config NAME (set, or appended); repeatable. "
                         "It can't unset a key: to measure a default, set it explicitly")
    ap.add_argument("--out", default="bench-results/config-ab",
                    help="directory for per-config replays and comparison.md")
    ap.add_argument("--max-tokens", type=int, default=8,
                    help="generation cap for the TTFT/cache pass (default 8)")
    ap.add_argument("--decode-pass", action="store_true",
                    help="also replay uncapped and report the decode rate (slow)")
    ap.add_argument("--decode-requests", type=int, default=0,
                    help="limit the uncapped pass to the first N requests (0 = all)")
    ap.add_argument("--turn-gap", type=float, default=None, metavar="SECONDS",
                    help="play user turns: replay each request that ended one uncapped "
                         "(seeded), resend its answer in later requests, and wait SECONDS "
                         "(the user reading it) before the next turn (#37)")
    ap.add_argument("--turn-seed", type=int, default=37,
                    help="sampling seed for turn-ending requests with --turn-gap (default 37)")
    ap.add_argument("--turn-end", type=int, action="append", default=[], metavar="N",
                    help="also treat request N (1-based) as a turn end with --turn-gap, "
                         "e.g. a compaction summary; repeatable")
    ap.add_argument("--prewarm", action="store_true",
                    help="replay through a pre-warm proxy (tools/prewarm.py); its log "
                         "goes to prewarm-NAME.jsonl in --out")
    ap.add_argument("--via", default=None, metavar="URL",
                    help="replay through an already-running proxy at URL (e.g. the live "
                         "llama-prewarm service on :8081) instead of the server itself. Its "
                         "pre-warms land in that proxy's journal, the one #36's reply-speed "
                         "report reads, and the replay doesn't wait for its last one")
    ap.add_argument("--journal", action="store_true",
                    help="save each config's service log to journal-NAME.log in --out "
                         "(add -lv 4 to a config for checkpoint traces; "
                         "see tools/checkpoint_log.py)")
    ap.add_argument("--health-timeout", type=float, default=300,
                    help="seconds a config may take to load before it counts as failed")
    ap.add_argument("--unit", default="llama-server")
    ap.add_argument("--env-file", default="/etc/default/llama-server")
    a = ap.parse_args(argv)
    names = [n for n, _ in a.config]
    if len(set(names)) != len(names):
        ap.error("config names must be unique")
    if a.turn_end and a.turn_gap is None:
        ap.error("--turn-end needs --turn-gap")
    if a.prewarm and a.turn_gap is None:
        ap.error("--prewarm needs --turn-gap: a capped replay never ends a turn")
    if a.via and a.turn_gap is None:
        ap.error("--via needs --turn-gap: a capped replay never ends a turn")
    if a.prewarm and a.via:
        ap.error("--via and --prewarm are exclusive: --prewarm runs its own proxy")
    try:
        envs = env_by_config(names, a.config_env)
    except ValueError as e:
        ap.error(str(e))
    with open(a.session) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    bad = [n for n in a.turn_end if not 1 <= n <= len(recs)]
    if bad:
        ap.error(f"--turn-end {bad[0]}: the session has requests 1-{len(recs)}")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    devdir = find_gpu_meminfo()
    if devdir is None:
        print("no amdgpu mem_info in sysfs: VRAM/GTT columns disabled",
              file=sys.stderr)
    service = SystemdService(a.unit, a.env_file, a.health_timeout)
    signal.signal(signal.SIGTERM, _sigterm)
    results = []
    with restoring(service) as original:
        base = env_value(original, "LLAMA_ARGS")
        for name, overrides in a.config:
            args = apply_overrides(base, overrides)
            try:
                results.append(run_config(service, devdir, original, name, args,
                                          envs[name], recs, out_dir, a))
            except Exception as e:  # e.g. never healthy, HTTP error: try the next config
                print(f"!! {name} failed: {e}", file=sys.stderr, flush=True)
                results.append(failed_result(name, args, str(e), envs[name]))
            # Rewritten after every config, so a failed run keeps what it measured.
            md = render_table(results)
            (out_dir / "comparison.md").write_text(md)
            (out_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(md)
    print(f"written to {out_dir / 'comparison.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
