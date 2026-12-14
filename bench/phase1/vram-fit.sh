#!/usr/bin/env bash
# Phase 1 (#15): does a KV type x ubatch x --n-cpu-moe config fit the RX 570?
# For each config, start a standalone llama-server with the service flags plus
# the config's overrides, read the VRAM breakdown it logs at load, then prefill
# one long prompt (cold, no cache) while sampling device VRAM/GTT and the
# server's amdgpu fdinfo. A config spills if amd-requested-vram exceeds
# drm-memory-vram, or if GTT grows past its level at /health (the CPU experts'
# pinned Vulkan_Host buffer is GTT from startup, so GTT use alone says nothing).
# The service is stopped for the run and restarted on any exit.
#   bench/phase1/vram-fit.sh OUT_DIR 'NAME|OVERRIDES' ...
#   e.g. bench/phase1/vram-fit.sh bench-results/vram-fit 'q8-ub1024-n11|-ctk q8_0 -ctv q8_0 -ub 1024 --n-cpu-moe 11'
# Env: PROMPT_TOKENS (approx. prompt length, default 16000), PROMPT_FILE (text to
# cut it from; default the llama.cpp docs and sources, repeated as needed),
# GGML_OP_OFFLOAD_MIN_BATCH (default 40, the service's value since #42; #15 ran 4),
# LLAMA_SERVER (default the hand-built stock server; the service runs
# ~/src/pwl-deploy/build/llama-patched/bin/llama-server, #41).
# VRAM use keeps growing with context depth, so confirm a candidate near full
# context too: PROMPT_TOKENS=56000 is ~61k tokens of the default text (#15).
set -euo pipefail
OUT=${1:?usage: vram-fit.sh OUT_DIR 'NAME|OVERRIDES' ...}; shift
SERVER=${LLAMA_SERVER:-$HOME/src/llama.cpp/build/bin/llama-server}
MODEL=${LLAMA_MODEL:-/srv/models/gpt-oss-20b-MXFP4.gguf}
SRC=${LLAMA_SRC:-$HOME/src/llama.cpp}
UNIT=${LLAMA_UNIT:-llama-server}
PORT=${PORT:-18080}
TOKENS=${PROMPT_TOKENS:-16000}
MIN_BATCH=${GGML_OP_OFFLOAD_MIN_BATCH:-40}
# The #14 service flags, minus the chat-template flags (no effect on memory).
BASE=(-a gpt-oss-20b -c 65536 -ngl 99 --n-cpu-moe 14 -t 12 -C 0xfff --cpu-strict 1
      -b 2048 -ub 2048 --parallel 1 --cache-ram 32768 --metrics --load-mode none)
mkdir -p "$OUT"
DEV=$(dirname "$(ls /sys/class/drm/card*/device/mem_info_gtt_used | head -1)")
mib() { echo $(( $(cat "$DEV/mem_info_$1_used") / 1048576 )); }

# Prompt: ~4 characters per token of English/code text.
python3 - "$OUT/prompt.json" "$TOKENS" "${PROMPT_FILE:-}" "$SRC" <<'EOF'
import glob, json, sys
out, tokens, src_file, src = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
files = [src_file] if src_file else sorted(glob.glob(f"{src}/docs/**/*.md", recursive=True)
                                            + glob.glob(f"{src}/src/*.cpp"))
text = "".join(open(f, errors="replace").read() for f in files)
need = tokens * 4
text = (text * (need // max(len(text), 1) + 1))[:need]
json.dump({"prompt": text, "n_predict": 1, "cache_prompt": False}, open(out, "w"))
EOF

PID=
cleanup() {
  if [[ -n $PID ]] && kill -0 "$PID" 2>/dev/null; then kill "$PID"; wait "$PID" || true; fi
  sudo systemctl start "$UNIT"
}
trap cleanup EXIT
sudo systemctl stop "$UNIT"
sleep 3

# Max of (amd-requested-vram - drm-memory-vram) over the server's amdgpu fds, MiB.
fdinfo_gap() {
  local f req vram gap=0
  for f in /proc/"$1"/fdinfo/*; do
    grep -q 'drm-driver:.*amdgpu' "$f" 2>/dev/null || continue
    req=$(awk '/^amd-requested-vram:/ { print $2 }' "$f")
    vram=$(awk '/^drm-memory-vram:/ { print $2 }' "$f")
    [[ -n $req && -n $vram ]] || continue
    (( (req - vram) / 1024 > gap )) && gap=$(( (req - vram) / 1024 ))
  done
  echo "$gap"
}

echo "name load_vram_mib load_gtt_mib peak_vram_mib peak_gtt_mib gtt_growth_mib fdinfo_gap_mib prompt_n prefill_tps model_mib kv_mib compute_mib" \
  > "$OUT/results.txt"
for spec in "$@"; do
  name=${spec%%|*}; overrides=${spec#*|}
  # Overrides replace a base flag's value (same spelling) or are appended. A
  # token starting with '-' is a flag, so values can't be negative numbers.
  args=("${BASE[@]}")
  read -ra ov <<< "$overrides"
  i=0
  while (( i < ${#ov[@]} )); do
    flag=${ov[i]}; val=; (( i + 1 < ${#ov[@]} )) && [[ ${ov[i+1]} != -* ]] && val=${ov[i+1]}
    found=
    for j in "${!args[@]}"; do
      if [[ ${args[j]} == "$flag" ]]; then found=1; [[ -n $val ]] && args[j+1]=$val; fi
    done
    [[ -n $found ]] || args+=("$flag" ${val:+"$val"})
    i=$(( i + 1 + (${#val} > 0) ))
  done
  echo "== $name: ${args[*]}" >&2
  GGML_OP_OFFLOAD_MIN_BATCH=$MIN_BATCH "$SERVER" --host 127.0.0.1 --port "$PORT" -m "$MODEL" \
    "${args[@]}" -lv 4 > "$OUT/server-$name.log" 2>&1 &
  PID=$!
  healthy=
  for _ in $(seq 1 600); do
    kill -0 "$PID" 2>/dev/null || break
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then healthy=1; break; fi
    sleep 0.5
  done
  if [[ -z $healthy ]]; then
    echo "$name failed - - - - - - - - - - -" | tee -a "$OUT/results.txt"
    kill "$PID" 2>/dev/null || true; wait "$PID" || true; PID=; continue
  fi
  sleep 2
  v0=$(mib vram); g0=$(mib gtt); pv=$v0; pg=$g0; gap=$(fdinfo_gap "$PID")
  curl -sf "http://127.0.0.1:$PORT/completion" -d @"$OUT/prompt.json" > "$OUT/completion-$name.json" &
  CURL=$!
  while kill -0 "$CURL" 2>/dev/null; do
    v=$(mib vram); g=$(mib gtt); x=$(fdinfo_gap "$PID")
    (( v > pv )) && pv=$v; (( g > pg )) && pg=$g; (( x > gap )) && gap=$x
    sleep 0.5
  done
  wait "$CURL" || echo "$name: completion request failed" >&2
  read -r pn tps < <(python3 -c 'import json,sys; t=json.load(open(sys.argv[1]))["timings"]; print(t["prompt_n"], round(t["prompt_per_second"], 1))' \
    "$OUT/completion-$name.json" 2>/dev/null || echo "- -")
  # Device line of the memory breakdown llama-server prints once loaded:
  # | - Vulkan0 (...) | total = free + (self = model + context + compute) + unaccounted |
  read -r model kv compute < <(grep 'memory_breakdown_print: |   - Vulkan0' "$OUT/server-$name.log" | tail -1 \
    | sed -E 's/.*\(\s*[0-9]+ =\s*([0-9]+) \+\s*([0-9]+) \+\s*([0-9]+)\).*/\1 \2 \3/') || true
  echo "$name $v0 $g0 $pv $pg $(( pg - g0 )) $gap $pn $tps ${model:--} ${kv:--} ${compute:--}" | tee -a "$OUT/results.txt"
  kill "$PID" 2>/dev/null || true; wait "$PID" || true; PID=
  sleep 3
done
