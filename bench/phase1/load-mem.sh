#!/usr/bin/env bash
# Phase 1 (#14): llama-server load time and memory with and without mmap.
# Starts a standalone server on 127.0.0.1 with the service's flags plus each
# --load-mode, times start -> /health 200, sends one short completion, then
# records the process's peak/current RSS (VmHWM, RssAnon, RssFile, VmLck, VmPin),
# the drop in MemAvailable and the rise in the GPU's GTT use. "cold" drops the page cache
# first, so the 13 GB model is read from disk. The service is stopped for the
# run and restarted on any exit.
#   bench/phase1/load-mem.sh [OUT_DIR] [REPS]
# Env: MODES (default "mmap none"), CACHES (default "cold warm").
set -euo pipefail
OUT=${1:-bench-results/load-mem}
REPS=${2:-2}
SERVER=${LLAMA_SERVER:-$HOME/src/llama.cpp/build/bin/llama-server}
MODEL=${LLAMA_MODEL:-/srv/models/gpt-oss-20b-MXFP4.gguf}
UNIT=${LLAMA_UNIT:-llama-server}
PORT=${PORT:-18080}
ARGS=(-a gpt-oss-20b -c 65536 -ngl 99 --n-cpu-moe 14 -t 12 -b 2048 -ub 2048
      --parallel 1 --cache-ram 32768 --metrics)
mkdir -p "$OUT"
GTT=$(ls /sys/class/drm/card*/device/mem_info_gtt_used | head -1)

PID=
cleanup() {
  if [[ -n $PID ]] && kill -0 "$PID" 2>/dev/null; then kill "$PID"; wait "$PID" || true; fi
  sudo systemctl start "$UNIT"
}
trap cleanup EXIT
sudo systemctl stop "$UNIT"
sleep 3

kib() { awk -v k="$1:" '$1 == k { print $2 }' "$2"; }
mib() { echo $(( $1 / 1024 )); }

echo "mode cache rep load_s vmhwm_mib rss_anon_mib rss_file_mib vmlck_mib vmpin_mib avail_drop_mib gtt_rise_mib" \
  > "$OUT/results.txt"
for rep in $(seq 1 "$REPS"); do
  for cache in ${CACHES:-cold warm}; do
    for mode in ${MODES:-mmap none}; do
      if [[ $cache == cold ]]; then sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; fi
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
        echo "something already answers on port $PORT; stop it first" >&2; exit 1
      fi
      avail0=$(kib MemAvailable /proc/meminfo)
      gtt0=$(cat "$GTT")
      t0=$(date +%s.%N)
      GGML_OP_OFFLOAD_MIN_BATCH=4 "$SERVER" --host 127.0.0.1 --port "$PORT" -m "$MODEL" \
        "${ARGS[@]}" --load-mode "$mode" > "$OUT/server-$mode-$cache-$rep.log" 2>&1 &
      PID=$!
      healthy=
      for _ in $(seq 1 2400); do
        kill -0 "$PID" 2>/dev/null || { echo "server died ($mode $cache)" >&2; exit 1; }
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then healthy=1; break; fi
        sleep 0.25
      done
      [[ -n $healthy ]] || { echo "server not healthy after 600 s ($mode $cache)" >&2; exit 1; }
      t1=$(date +%s.%N)
      curl -sf "http://127.0.0.1:$PORT/completion" \
        -d '{"prompt":"Write a haiku about old computers.","n_predict":16}' >/dev/null
      s=/proc/$PID/status
      avail1=$(kib MemAvailable /proc/meminfo)
      echo "$mode $cache $rep $(echo "$t1 - $t0" | bc) $(mib "$(kib VmHWM "$s")")" \
        "$(mib "$(kib RssAnon "$s")") $(mib "$(kib RssFile "$s")") $(mib "$(kib VmLck "$s")")" \
        "$(mib "$(kib VmPin "$s")") $(mib $(( avail0 - avail1 ))) $(( ($(cat "$GTT") - gtt0) / 1048576 ))" \
        | tee -a "$OUT/results.txt"
      kill "$PID"; wait "$PID" || true; PID=
      sleep 3
    done
  done
done
