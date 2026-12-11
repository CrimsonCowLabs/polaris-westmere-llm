#!/usr/bin/env bash
# Phase 0: --swa-full vs default SWA checkpoints, by replaying a recorded
# OpenCode session through the config A/B harness (tools/config_ab.py):
# fresh server per config, generation capped, original config restored at the end.
# --swa-full needs ~1.5 GB more KV in VRAM, so it moves 4 more expert layers to CPU.
#   bench/phase0/swa-ab.sh bench-results/sessions/phase0-baseline.jsonl [OUT_DIR] [extra harness args]
set -euo pipefail
SESSION=$1
OUT=${2:-bench-results/config-ab/swa}
exec python3 "$(dirname "$0")/../../tools/config_ab.py" --session "$SESSION" --out "$OUT" \
  --config 'swa-checkpoints=' \
  --config 'swa-full=--n-cpu-moe 18 --swa-full' \
  "${@:3}"
