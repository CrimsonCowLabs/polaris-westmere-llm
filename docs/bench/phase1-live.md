# Live OpenCode session: runbook (#16, #35)

How to record a live OpenCode session on the **deployed** service, with the same two-turn task
as Phase 0 (`docs/bench/phase0.md`, "Headline"). Agents don't run this session: it needs
OpenCode with edit and bash permissions, so a person drives it.

This version is for #35: confirm in real use that turn 2 stays warm on the deployed fix,
llama-server with `--ctx-checkpoints 64` (#33, #34) behind the pre-warm proxy (#37, #38). Since
2026-12-13 the deployed service is also Phase 3's: the patched build with the SSSE3 kernel
(#41) and `GGML_OP_OFFLOAD_MIN_BATCH=40` (#42), so the session is also the first live
measurement of Phase 3. The
Phase 1 live session (#16) used an earlier version of this runbook, which applied the combined
Phase 1 config by hand; see this file's git history. Don't follow that version any more: its
step 1 overwrites the live env file and `/etc/default/llama-server.phase0`.

Where a command runs:
- **host**: the Mac Pro, over SSH, in your working copy `~/src/polaris-westmere-llm`;
- **laptop**: the MacBook, in your checkout of this repo (`$REPO` below).

The request path during the session:

```
OpenCode (laptop) -> recproxy :8082 -> llama-prewarm :8081 -> llama-server :8080
                     records the session   pre-warms turn 2       the deployed build
```

The recording proxy sits in front of the pre-warm proxy, so the recording shows what OpenCode
sees with the fix. 8081 belongs to `llama-prewarm` (#38); don't start anything else on it.

## 1. Check the deployed service (host)

Nothing in this step changes the service. It only checks that what's running is the deployed
config (README, "Live service" and "Pre-warm proxy").

```bash
cd ~/src/polaris-westmere-llm
git pull --ff-only                      # for the current tools/; the service doesn't run from here
ip=$(sed -n 's/^LLAMA_HOST=//p' /etc/default/llama-server)

# The live env file matches the deploy clone's example, apart from LLAMA_HOST and comments
# (prints SAME):
diff <(grep -vE '^(#|$|LLAMA_HOST=)' ~/src/pwl-deploy/deploy/llama-server.env.example) \
     <(sudo grep -vE '^(#|$|LLAMA_HOST=)' /etc/default/llama-server) && echo SAME

systemctl is-active llama-server llama-prewarm                     # active, active
pid=$(systemctl show -p MainPID --value llama-server)
readlink /proc/$pid/exe
#   /home/aaron/src/pwl-deploy/build/llama-patched/bin/llama-server   (since #41)
tr '\0' '\n' < /proc/$pid/cmdline | grep -A1 -- --ctx-checkpoints  # --ctx-checkpoints, 64
sudo tr '\0' '\n' < /proc/$pid/environ | grep MIN_BATCH            # GGML_OP_OFFLOAD_MIN_BATCH=40
journalctl -u llama-server -o cat -n 400 --no-pager | grep -m1 pwl_vec_dot
#   ... MXFP4 vec_dot = pwl_vec_dot_mxfp4_q8_0 (pwl-kernels)
curl -s "http://$ip:8080/health"; echo                             # {"status":"ok"}
curl -s "http://$ip:8081/health"; echo                             # {"status":"ok"} via the proxy
grep -c current_date <(curl -s "http://$ip:8080/props")            # >= 1: pinned template
# Renders twice and checks the tools, channels and reasoning level are in the prompt.
python3 tools/template_check.py --expect identical "http://$ip:8080" "http://$ip:8080"
#   ... Current date: 2026-12-10   (twice), then PASS: identical
```

If any check fails, fix the deploy first (README, "Live service"); don't record on a config
that isn't the deployed one. If only `SAME` fails, check that `~/src/pwl-deploy` is at current
main (`git -C ~/src/pwl-deploy pull --ff-only`): a config change deployed after the clone's
last pull leaves its example behind the live file.

## 2. Start the recording proxy (host)

Name the recording after the ticket. It goes under `bench-results/`, which git ignores.

```bash
cd ~/src/polaris-westmere-llm
ip=$(sed -n 's/^LLAMA_HOST=//p' /etc/default/llama-server)   # if this is a new shell
rec=bench-results/sessions/issue35-live.jsonl
mkdir -p bench-results/sessions
tmux new-session -d -s rec \
  "python3 tools/recproxy.py --listen $ip:8082 --upstream http://$ip:8081 --record $rec"
tmux ls                                                            # rec: 1 windows
curl -s "http://$ip:8082/health"; echo                             # {"status":"ok"} end to end
```

Restart llama-server right before the session, so the first turn is cold as it was in Phase 0.
The pre-warm proxy doesn't need a restart; it keeps running while llama-server restarts.

```bash
sudo systemctl restart llama-server
for i in $(seq 1 60); do curl -sf "http://$ip:8080/health" >/dev/null && break; sleep 5; done
```

## 3. Point OpenCode at the recording proxy (laptop)

Use the same task in the same scratch copy of `tools/` as Phase 0: `tools/` from the
Phase 0 commit `0dbd319`, where `recproxy.py` has no `--max-records` yet.

```bash
rm -rf /tmp/pwl-live && mkdir -p /tmp/pwl-live
git -C "$REPO" archive 0dbd319 tools | tar -x -C /tmp/pwl-live
cd /tmp/pwl-live/tools
MACPRO_HOST=<macpro-tailscale-host> MACPRO_PORT=8082 \
  OPENCODE_CONFIG="$REPO/deploy/opencode.json" opencode --standalone
```

**OpenCode 2.x: add `--standalone`** (`... opencode --standalone`). The 2.x TUI connects to a
background server started earlier with its own environment, so without it `OPENCODE_CONFIG` and
`MACPRO_*` never reach the server, and the TUI falls back to OpenCode's default hosted model
(seen in #35). `opencode models --standalone` with the same variables should list
`macpro/gpt-oss-20b`.

Set `MACPRO_PORT=8082` on this command line only: your everyday setting stays 8081.
`deploy/opencode.json` selects `macpro/gpt-oss-20b` and disables the title agent (#10).
Check the TUI shows the Mac Pro's `gpt-oss-20b` before sending turn 1. Use the TUI, as in
Phase 0. Leave OpenCode's default permission prompts on, and approve each edit and test run
yourself.

## 4. Run the Phase 0 task (laptop, in the TUI)

Send turn 1 and let it finish, including its test run:

```text
Read recproxy.py and test_recproxy.py. Add a --max-records N option to recproxy.py that stops recording after N records (keep proxying). Add a test for it in the same style as the existing tests, then run: python3 -m unittest test_recproxy
```

**Before sending turn 2, wait for the pre-warm.** It takes about 80 s after turn 1's final
answer. Watch for it on the host:

```bash
journalctl -u llama-prewarm -o cat -f      # wait for a "prewarm_done" line, then Ctrl-C
```

If no `prewarm_done` line appears within about 3 minutes, note what the journal shows instead
(`prewarm_failed`, `prewarm_cancelled`, or nothing), and send turn 2 anyway. That result is
worth recording too.

Then send turn 2 and let it finish:

```text
Now update the module docstring in recproxy.py to document --max-records, and run the tests again.
```

Then quit OpenCode. Don't start a third turn: Phase 0 had only these two.

## 5. Stop the proxy and produce the per-turn table (host)

```bash
tmux kill-session -t rec
python3 tools/session_report.py "$rec"
```

Turn 2's first request is the one that matters: its cached tokens should be nearly the whole
prompt, and its TTFT near the warm-turn median, not the ~124 s of the Phase 1 live session.

The pre-warm events from the session (numbers only, no prompt text):

```bash
journalctl -u llama-prewarm -o cat --since "-30 min" --no-pager | grep '"event"'
```

Also check that nothing spilled during the session: the fdinfo gap should be 0 MiB.

```bash
pid=$(systemctl show -p MainPID --value llama-server)
for f in /proc/$pid/fdinfo/*; do
  grep -q 'drm-driver:.*amdgpu' "$f" 2>/dev/null || continue
  awk '/^amd-requested-vram:/{r=$2} /^drm-memory-vram:/{v=$2} END{print (r-v)/1024 " MiB"}' "$f"
done | sort -u
```

The recording holds full prompt text. Keep it on the host under `bench-results/` (ignored
by git) and don't commit it. The session's turn end also lands in the pre-warm journal that
#36's measurement reads. That's intended: it's a real session.

## 6. Write it up

In `docs/bench/phase1.md`, add a "Live session on the deployed fix (#35)" section after
"Pre-warming turn 2 (#37)":

1. Paste the `session_report.py` table.
2. Add a comparison with the Phase 1 live session ("Phase 1 roll-up (#16)" → "Live session"):
   turn 2's first request (cached tokens and TTFT; Phase 1: 0 cached, 123.7 s), the session's
   total TTFT (Phase 1: 335 s), the warm-turn median (Phase 1: 3.9 s), the cold first turn and
   the decode median (Phase 1: 4.60 tok/s), from `session_report.py`'s summary lines. Name the
   OpenCode version used (Phase 0 and Phase 1: 1.19.6).
3. Add the pre-warm event for the turn boundary (`elapsed_s`, and whether turn 2 reused it)
   and the fdinfo result.
4. Tick #35's criteria and close #23 with the result, as #35 says.
