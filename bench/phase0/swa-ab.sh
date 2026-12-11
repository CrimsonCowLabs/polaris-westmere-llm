#!/usr/bin/env bash
# Phase 0: --swa-full vs default SWA checkpoints, by replaying a recorded
# OpenCode session (generation capped, so this measures TTFT + cache reuse).
# Each config gets a freshly restarted server (empty prompt cache).
# --swa-full needs ~1.5 GB more KV in VRAM, so it moves 4 more expert layers to CPU.
#   bench/phase0/swa-ab.sh bench-results/sessions/phase0-baseline.jsonl
set -euo pipefail
SESSION=$1
OUT=${2:-bench-results/sessions}
ENV=/etc/default/llama-server
sudo cp "$ENV" "$ENV.swa-ab-backup"
trap 'sudo cp "$ENV.swa-ab-backup" "$ENV"; sudo systemctl restart llama-server' EXIT
# systemd EnvironmentFile syntax (unquoted values with spaces) can't be sourced by bash.
val() { sed -n "s/^$1=//p" "$ENV" | sed 's/[[:space:]]*#.*$//'; }
host=$(val LLAMA_HOST); port=$(val LLAMA_PORT); base_args=$(val LLAMA_ARGS)

run() { # name, args
  local name=$1 args=$2
  sudo sed -i "s|^LLAMA_ARGS=.*|LLAMA_ARGS=$args|" "$ENV"
  sudo systemctl restart llama-server
  until curl -sf "http://$host:$port/health" >/dev/null; do sleep 2; done
  journalctl -u llama-server -n 200 -o cat --no-pager | grep -m1 "Vulkan0 (RX" | sed "s/^.*|  8192/  VRAM: 8192/" || true
  echo "== $name: $args"
  python3 tools/replay.py --session "$SESSION" --server "http://$host:$port" \
    --max-tokens 8 --out "$OUT/replay-$name.jsonl" | tail -1
  python3 tools/session_report.py "$OUT/replay-$name.jsonl" | tail -1
}
run swa-checkpoints "$base_args"
run swa-full "${base_args/--n-cpu-moe 14/--n-cpu-moe 18} --swa-full"
