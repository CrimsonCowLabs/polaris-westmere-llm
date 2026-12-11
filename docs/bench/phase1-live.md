# Phase 1 live session: runbook (#16)

How to record the Phase 1 live OpenCode session on the combined Phase 1 config, with the same
two-turn task as Phase 0 (`docs/bench/phase0.md`, "Headline"). Agents don't run this session:
it needs OpenCode with edit and bash permissions, so a person drives it.
The results go in `docs/bench/phase1.md`, under "Phase 1 roll-up (#16)" → "Live session".

Where a command runs:
- **host**: the Mac Pro, over SSH, in your working copy `~/src/polaris-westmere-llm`;
- **laptop**: the MacBook, in your checkout of this repo (`$REPO` below).

## 1. Apply the combined config (host)

The combined config is `deploy/llama-server.env.example` as it is on `main`:
- the #11 template flags;
- `--load-mode none` (#13);
- `-t 12 -C 0xfff --cpu-strict 1` (#14);
- `GGML_OP_OFFLOAD_MIN_BATCH=4` (#13).

`--n-cpu-moe 14`, f16 KV, `-ub 2048` and SWA checkpoints are unchanged.

```bash
cd ~/src/polaris-westmere-llm
git pull --ff-only                      # needs main with #10-#16 (tools + deploy files)

# Keep the Phase 0 env file, then write the example with this host's Tailscale IP.
sudo cp -p /etc/default/llama-server /etc/default/llama-server.phase0
ip=$(sed -n 's/^LLAMA_HOST=//p' /etc/default/llama-server.phase0)
sed "s/^LLAMA_HOST=.*/LLAMA_HOST=$ip/" deploy/llama-server.env.example \
  | sudo tee /etc/default/llama-server >/dev/null

# Only LLAMA_HOST may differ from the example (prints nothing if so):
diff <(grep -v '^LLAMA_HOST=' deploy/llama-server.env.example) \
     <(grep -v '^LLAMA_HOST=' /etc/default/llama-server)

# Install the unit and /etc/llama-server/gpt-oss-pinned-date.jinja, daemon-reload,
# and restart the service (which also empties the prompt cache).
deploy/install-llama-server.sh
```

The pinned date stays at the example's `2026-12-10`. Leave it there for this session: a
different date only changes ~10 tokens of the system prompt.

Check that the service came up with the combined config (the load takes ~50 s):

```bash
for i in $(seq 1 60); do curl -sf "http://$ip:8080/health" >/dev/null && break; sleep 5; done
systemctl is-active llama-server                                   # active
tr '\0' ' ' < /proc/$(systemctl show -p MainPID --value llama-server)/cmdline; echo
grep -c current_date <(curl -s "http://$ip:8080/props")            # >= 1: pinned template
# Renders twice and checks the tools, channels and reasoning level are in the prompt.
python3 tools/template_check.py --expect identical "http://$ip:8080" "http://$ip:8080"
#   ... Current date: 2026-12-10   (twice), then PASS: identical
```

To go back to Phase 0 later:
`sudo cp -p /etc/default/llama-server.phase0 /etc/default/llama-server && sudo systemctl restart llama-server`.

## 2. Start the recording proxy (host)

```bash
cd ~/src/polaris-westmere-llm
ip=$(sed -n 's/^LLAMA_HOST=//p' /etc/default/llama-server)   # if this is a new shell
mkdir -p bench-results/sessions
tmux new-session -d -s rec \
  "python3 tools/recproxy.py --listen $ip:8081 --upstream http://$ip:8080 \
     --record bench-results/sessions/phase1-live.jsonl"
tmux ls                                                            # rec: 1 windows
```

Restart the service right before the session, so the first turn is cold as it was in
Phase 0. `install-llama-server.sh` already restarted it; do this again if anything has
used the server since:
`sudo systemctl restart llama-server`, then wait for `/health` as in step 1.

## 3. Point OpenCode at the proxy (laptop)

Use the same task in the same scratch copy of `tools/` as Phase 0: `tools/` from the
Phase 0 commit `0dbd319`, where `recproxy.py` has no `--max-records` yet.

```bash
rm -rf /tmp/pwl-live && mkdir -p /tmp/pwl-live
git -C "$REPO" archive 0dbd319 tools | tar -x -C /tmp/pwl-live
cd /tmp/pwl-live/tools
MACPRO_HOST=<macpro-tailscale-host> MACPRO_PORT=8081 \
  OPENCODE_CONFIG="$REPO/deploy/opencode.json" opencode
```

`deploy/opencode.json` selects `macpro/gpt-oss-20b` and disables the title agent (#10).
Use the TUI, as in Phase 0. Leave OpenCode's default permission prompts on, and approve
each edit and test run yourself.

## 4. Run the Phase 0 task (laptop, in the TUI)

Send turn 1 and let it finish, including its test run:

```text
Read recproxy.py and test_recproxy.py. Add a --max-records N option to recproxy.py that stops recording after N records (keep proxying). Add a test for it in the same style as the existing tests, then run: python3 -m unittest test_recproxy
```

Then send turn 2 and let it finish:

```text
Now update the module docstring in recproxy.py to document --max-records, and run the tests again.
```

Then quit OpenCode. Don't start a third turn: Phase 0 had only these two.

## 5. Stop the proxy and produce the per-turn table (host)

```bash
tmux kill-session -t rec
python3 tools/session_report.py bench-results/sessions/phase1-live.jsonl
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
by git) and don't commit it.

## 6. Write it up

In `docs/bench/phase1.md`, "Phase 1 roll-up (#16)" → "Live session":

1. Paste the `session_report.py` table in place of the placeholder.
2. Fill in the "Phase 1 live" column of the comparison table from its summary lines:
   - `requests … · TTFT median …, decode median …` gives the all-requests TTFT median and
     decode median;
   - `warm turns …` gives the warm-turn median;
   - `first turn #N: TTFT …` gives the cold first turn.
3. Fill the live numbers into the drafted #2 summary in the same section, post it on #2,
   and tick #16's live-session criterion.
