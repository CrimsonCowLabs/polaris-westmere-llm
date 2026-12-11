#!/usr/bin/env bash
# Phase 1 (#14): decode (tg) and small-batch prefill (pp) vs CPU thread count,
# thread pinning and --numa, with llama-bench on the service's config
# (-ngl 99 --n-cpu-moe 14, -b/-ub 2048, --load-mode none,
# GGML_OP_OFFLOAD_MIN_BATCH=4). The service holds most of the 8 GB of VRAM, so
# it is stopped for the sweep and restarted on any exit.
# Host topology (lscpu -e): CPUs 0-11 are the 12 physical cores (even = socket 0,
# odd = socket 1); 12-23 are their hyperthread siblings.
#   bench/phase1/cpu-sweep.sh [OUT_DIR] [REPS]
# Env: ONLY (space list of run names).
set -euo pipefail
OUT=${1:-bench-results/cpu-sweep}
REPS=${2:-5}
BENCH=${LLAMA_BENCH:-$HOME/src/llama.cpp/build/bin/llama-bench}
MODEL=${LLAMA_MODEL:-/srv/models/gpt-oss-20b-MXFP4.gguf}
UNIT=${LLAMA_UNIT:-llama-server}
mkdir -p "$OUT"

restart() { sudo systemctl start "$UNIT"; }
trap restart EXIT
sudo systemctl stop "$UNIT"

COMMON=(-m "$MODEL" -ngl 99 -ncmoe 14 -b 2048 -ub 2048 -lm none -p 4,32,128 -n 64
        -r "$REPS" -o jsonl)

run() {
  local name=$1; shift
  [[ -z ${ONLY:-} || " $ONLY " == *" $name "* ]] || return 0
  echo "== $name ($*)" >&2
  # A failed run is reported and the sweep goes on to the next one.
  GGML_OP_OFFLOAD_MIN_BATCH=4 "$BENCH" "${COMMON[@]}" "$@" \
    > "$OUT/$name.jsonl" 2> "$OUT/$name.log" || echo "!! $name failed (see $OUT/$name.log)" >&2
}
run threads          -t 6,8,12,16,24
# One thread per physical core, pinned (--cpu-strict places thread i on the
# i-th CPU of the mask): both sockets, socket 0 only, all 24 logical CPUs.
run pinned-12        -t 12 -C 0xfff --cpu-strict 1
run pinned-6-socket0 -t 6 -C 0x555 --cpu-strict 1
run pinned-24        -t 24 -C 0xffffff --cpu-strict 1
# Linux sees one NUMA node here (no SRAT), so ggml_is_numa() is false: expect a no-op.
run numa-distribute  -t 12 --numa distribute
