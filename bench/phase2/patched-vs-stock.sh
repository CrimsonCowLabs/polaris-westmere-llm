#!/usr/bin/env bash
# Phase 2 (#27): the patched llama.cpp (MXFP4 vec_dot from the Rust crate) vs stock.
# Reused as the Phase 3 gate's decode A/B (#40).
# 1. Greedy identity: each build's llama-server answers one /completion (fixed
#    seed, temperature 0, return_tokens) and the token ids are compared. perf
#    samples the server during the request, to show which MXFP4 vec_dot ran
#    (NAME.perf.txt) and the top CPU costs of the decode (NAME.perf-top.txt by
#    symbol, NAME.perf-dso.txt by library).
# 2. llama-bench, the builds interleaved, ROUNDS rounds, with the Phase 1 thread
#    settings and the service's split (bench/phase1/cpu-sweep.sh's pinned-12 row):
#    pp4, pp128 and tg64. Then tools/bench_rounds.py summarizes the rounds into
#    rounds.md.
# The GPU runs need the service's VRAM: it is stopped and restarted on any exit.
# CPU_ONLY=1 runs both steps on the CPU (-dev none), with the service left up;
# its llama-bench is tg32 only (#27's CPU-only check).
#   bench/phase2/patched-vs-stock.sh OUT_DIR [ROUNDS]
# Env: STOCK, PATCHED (build dirs; default the repo's build/llama-{stock,patched}),
#      LLAMA_MODEL, LLAMA_UNIT, PORT, CPU_ONLY.
# Exits 1 if the greedy outputs differ (after the benchmark, so it still runs).
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:?usage: patched-vs-stock.sh OUT_DIR [ROUNDS]}
ROUNDS=${2:-3}
STOCK=${STOCK:-$repo/build/llama-stock}
PATCHED=${PATCHED:-$repo/build/llama-patched}
MODEL=${LLAMA_MODEL:-/srv/models/gpt-oss-20b-MXFP4.gguf}
UNIT=${LLAMA_UNIT:-llama-server}
PORT=${PORT:-18081}
THREADS=(-t 12 -C 0xfff --cpu-strict 1)
if [[ -n ${CPU_ONLY:-} ]]; then SPLIT=(-dev none -ngl 0); else SPLIT=(-ngl 99 --n-cpu-moe 14); fi
export GGML_OP_OFFLOAD_MIN_BATCH=4
mkdir -p "$OUT"

PID= PERF=
cleanup() {
  [[ -n $PERF ]] && sudo kill -INT "$PERF" 2>/dev/null || true
  if [[ -n $PID ]] && kill -0 "$PID" 2>/dev/null; then kill "$PID"; wait "$PID" || true; fi
  [[ -n ${CPU_ONLY:-} ]] || { sudo systemctl start "$UNIT"; echo "== service started $(date -Is)" >&2; }
}
trap cleanup EXIT
if [[ -z ${CPU_ONLY:-} ]]; then
  echo "== service stopped $(date -Is)" >&2
  sudo systemctl stop "$UNIT"
  sleep 3
fi

REQUEST='{"prompt": "The three most important ideas in computer architecture are", "n_predict": 48,
  "temperature": 0, "seed": 42, "cache_prompt": false, "return_tokens": true}'

greedy() {
  local name=$1 bin=$2/bin i
  "$bin/llama-server" -m "$MODEL" "${SPLIT[@]}" "${THREADS[@]}" -c 4096 --parallel 1 \
    --load-mode none --port "$PORT" > "$OUT/$name.server.log" 2>&1 &
  PID=$!
  for i in $(seq 300); do
    curl -sf "localhost:$PORT/health" > /dev/null && break
    kill -0 "$PID" 2>/dev/null || { echo "!! $name server died (see $OUT/$name.server.log)" >&2; return 1; }
    [[ $i == 300 ]] && { echo "!! $name server not healthy after 300 s" >&2; return 1; }
    sleep 1
  done
  sudo perf record -q -F 499 -p "$PID" -o "$OUT/$name.perf.data" 2> /dev/null &
  PERF=$!
  sleep 1
  curl -sf "localhost:$PORT/completion" -d "$REQUEST" > "$OUT/$name.completion.json"
  sudo kill -INT "$PERF"; wait "$PERF" || true; PERF=
  kill "$PID"; wait "$PID" || true; PID=
  sudo perf report -i "$OUT/$name.perf.data" --stdio --sort dso,symbol 2> /dev/null \
    | sed -E 's/[[:space:]]+(-+[[:space:]]*)*$//' > "$OUT/$name.perf-all.txt" || true
  grep -E 'vec_dot_mxfp4' "$OUT/$name.perf-all.txt" > "$OUT/$name.perf.txt" || true
  grep -vE '^(#|$)' "$OUT/$name.perf-all.txt" | head -20 > "$OUT/$name.perf-top.txt" || true
  # libgomp has no symbols, so its share is spread over many address rows: per-DSO totals.
  sudo perf report -i "$OUT/$name.perf.data" --stdio --sort dso 2> /dev/null \
    | grep -vE '^(#|$)' | sed -E 's/[[:space:]]+$//' > "$OUT/$name.perf-dso.txt" || true
  echo "== $name: $(grep -o 'MXFP4 vec_dot = .*' "$OUT/$name.server.log" || echo 'MXFP4 vec_dot: no log line (stock)')" >&2
  sed 's/^/   /' "$OUT/$name.perf.txt" >&2
}
greedy stock "$STOCK"
greedy patched "$PATCHED"
python3 - "$OUT" <<'EOF' | tee "$OUT/identity.txt" >&2
import json, sys
out = sys.argv[1]
s, p = (json.load(open(f"{out}/{n}.completion.json")) for n in ("stock", "patched"))
same = s["tokens"] == p["tokens"] and s["content"] == p["content"]
print(f"greedy identity: {'IDENTICAL' if same else 'DIFFERENT'}: "
      f"{len(s['tokens'])} vs {len(p['tokens'])} tokens")
print("stock tokens:  ", s["tokens"])
print("patched tokens:", p["tokens"])
print("text:", json.dumps(s["content"]))
EOF
identical=0
grep -q IDENTICAL "$OUT/identity.txt" || identical=1

if [[ -n ${CPU_ONLY:-} ]]; then
  BENCH=(-m "$MODEL" -dev none -ngl 0 "${THREADS[@]}" -p 0 -n 32 -r 5 -o jsonl)
else
  BENCH=(-m "$MODEL" -ngl 99 -ncmoe 14 "${THREADS[@]}" -b 2048 -ub 2048 -lm none
         -p 4,128 -n 64 -r 5 -o jsonl)
fi
rm -f "$OUT"/bench-*-*.jsonl "$OUT"/bench-*-*.log  # a rerun's summary pools only its own rounds
for r in $(seq "$ROUNDS"); do
  for b in stock patched; do
    dir=$STOCK; [[ $b == patched ]] && dir=$PATCHED
    echo "== bench $b round $r $(date -Is)" >&2
    "$dir/bin/llama-bench" "${BENCH[@]}" > "$OUT/bench-$b-$r.jsonl" 2> "$OUT/bench-$b-$r.log" \
      || echo "!! bench $b round $r failed (see $OUT/bench-$b-$r.log)" >&2
  done
done
python3 "$repo/tools/bench_rounds.py" "$OUT" | tee "$OUT/rounds.md" >&2 \
  || echo "!! bench_rounds.py could not summarize the rounds (see its ERROR above)" >&2
exit $identical
