#!/usr/bin/env bash
# STREAM memory bandwidth: whole machine, and each socket alone.
# Mac Pro 5,1 topology (lscpu -e): socket 0 = even CPUs, socket 1 = odd CPUs,
# CPU n and n+12 are HT siblings. Linux sees ONE NUMA node (no SRAT), so
# first-touch pages are not socket-local; per-socket numbers include remote traffic.
set -euo pipefail
OUT=${1:-bench-results/stream}
mkdir -p "$OUT" build
if [[ ! -x build/stream ]]; then
  curl -fsSL https://www.cs.virginia.edu/stream/FTP/Code/stream.c -o build/stream.c
  # 3 × 80M doubles ≈ 1.9 GB, ~40× the 2 × 12 MB L3.
  gcc -O3 -march=native -fopenmp -mcmodel=medium \
      -DSTREAM_ARRAY_SIZE=80000000 -DNTIMES=20 build/stream.c -o build/stream
fi
run() { # name, cpu list
  local name=$1 cpus=$2 n
  n=$(tr ',' '\n' <<<"$cpus" | wc -l)
  OMP_NUM_THREADS=$n OMP_PROC_BIND=true OMP_PLACES="{${cpus//,/\},\{}}" \
    build/stream > "$OUT/$name.txt"
  printf '%-22s %3d thr  ' "$name" "$n"
  awk '/^(Copy|Scale|Add|Triad):/ {printf "%s %8.0f MB/s  ", $1, $2} END {print ""}' "$OUT/$name.txt"
}
seq_csv() { seq -s, "$@"; }
run all-24t           "$(seq_csv 0 23)"
run all-12t-1perCore  "$(seq_csv 0 11)"
run socket0-6t        "$(seq_csv 0 2 10)"
run socket1-6t        "$(seq_csv 1 2 11)"
run socket0-12t-HT    "$(seq_csv 0 2 22)"
run socket1-12t-HT    "$(seq_csv 1 2 23)"
