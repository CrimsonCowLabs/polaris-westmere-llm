#!/usr/bin/env bash
# Phase 1 (#13): prefill t/s vs batch size for each op-offload setting, with
# llama-bench on the service's split (-ngl 99 --n-cpu-moe 14, -t 12 pinned one
# thread per physical core as the service runs it, #14; #13's runs were
# unpinned, so compare new runs with them only loosely).
# Each prompt size fits one ubatch (-b/-ub 2048), so pN is one ubatch of N tokens.
# The service holds most of the 8 GB of VRAM, so it is stopped for the sweep and
# restarted on any exit. Summarize with tools/prefill_sweep.py.
#   bench/phase1/prefill-sweep.sh [OUT_DIR] [REPS]
# Env: SIZES (comma list of prompt sizes), ONLY (space list of setting names).
set -euo pipefail
OUT=${1:-bench-results/prefill-sweep}
REPS=${2:-3}
BENCH=${LLAMA_BENCH:-$HOME/src/llama.cpp/build/bin/llama-bench}
MODEL=${LLAMA_MODEL:-/srv/models/gpt-oss-20b-MXFP4.gguf}
UNIT=${LLAMA_UNIT:-llama-server}
SIZES=${SIZES:-8,16,32,64,128,256,512,1024}
mkdir -p "$OUT"

restart() { sudo systemctl start "$UNIT"; }
trap restart EXIT
sudo systemctl stop "$UNIT"

COMMON=(-m "$MODEL" -ngl 99 -ncmoe 14 -t 12 -C 0xfff --cpu-strict 1 -b 2048 -ub 2048 -n 0
        -r "$REPS" -o jsonl)

# NAME  ENV  EXTRA-ARGS. GGML_OP_OFFLOAD_MIN_BATCH (Vulkan, default 32) is the
# smallest batch whose ops on host-resident weights are offloaded to the GPU;
# --no-op-offload keeps them on the CPU at every batch size.
run() {
  local name=$1 env=$2; shift 2
  [[ -z ${ONLY:-} || " $ONLY " == *" $name "* ]] || return 0
  echo "== $name ($env $*)" >&2
  env $env "$BENCH" "${COMMON[@]}" -p "$SIZES" "$@" > "$OUT/$name.jsonl" 2> "$OUT/$name.log"
}
run offload-default ''
run no-op-offload   '' -nopo 1
run min-batch-128   'GGML_OP_OFFLOAD_MIN_BATCH=128'
run load-mode-none  '' -lm none
# Force offload at every batch size, to place the crossover below 32:
#   ONLY='no-op-offload min-batch-1 load-mode-none-min-batch-1' SIZES=1,4,8,12,16,24,32 \
#     bench/phase1/prefill-sweep.sh bench-results/prefill-sweep-small
run min-batch-1     'GGML_OP_OFFLOAD_MIN_BATCH=1'
run load-mode-none-min-batch-1 'GGML_OP_OFFLOAD_MIN_BATCH=1' -lm none
# The service's loading (#13): the CPU path with the experts in the pinned buffer.
# The service's crossover (#42) is this against load-mode-none-min-batch-1:
#   ONLY='load-mode-none-no-op-offload load-mode-none-min-batch-1' SIZES=1,2,4,8,16,24,32,36,40,48,64,128 \
#     bench/phase1/prefill-sweep.sh bench-results/prefill-sweep-service 5
#   python3 tools/prefill_sweep.py bench-results/prefill-sweep-service \
#     --cpu load-mode-none-no-op-offload --gpu load-mode-none-min-batch-1
run load-mode-none-no-op-offload '' -lm none -nopo 1
