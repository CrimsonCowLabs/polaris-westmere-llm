#!/usr/bin/env bash
# Build the kernel crate (kernels/) into the static library the llama.cpp patch
# set links, then run the Westmere guard over the crate's own object code.
#
#   scripts/build-kernels.sh    # -> target/release/libpwl_kernels.a
#
# The staticlib also bundles Rust's std, which carries CPUID-dispatched AVX2/FMA
# paths (memchr, compiler_builtins' fma) that never run on Westmere. So the guard
# scans the archive members compiled from this crate (pwl_kernels-*), not std's.
# A llama.cpp binary that links the library is scanned whole by
# build-llama-stock.sh's guard.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=lib/westmere-scan.sh
source "$repo/scripts/lib/westmere-scan.sh"
cd "$repo"
cargo build --release -p pwl-kernels

target=${CARGO_TARGET_DIR:-target}
[[ $target == /* ]] || target=$repo/$target
lib=$target/release/libpwl_kernels.a
if [[ ! -f $lib ]]; then echo "ERROR: cargo built no $lib" >&2; exit 1; fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
members=()
while IFS= read -r m; do members+=("$m"); done < <(ar t "$lib" | grep '^pwl_kernels-' || true)
# A guard that scanned nothing proves nothing.
if [[ ${#members[@]} == 0 ]]; then echo "ERROR: no pwl_kernels objects in $lib" >&2; exit 1; fi
(cd "$tmp" && ar x "$lib" "${members[@]}")

fail=0
for m in "${members[@]}"; do
  n=$(westmere_scan "$tmp/$m")
  if [[ "$n" != 0 ]]; then echo "ERROR: $m: $n non-Westmere instructions" >&2; fail=1; fi
done
# The objects scanned must be the ones holding the C-ABI exports.
exports=$(nm --defined-only "${members[@]/#/$tmp/}" 2>/dev/null | awk '$2 == "T" && $3 ~ /^pwl_/ { print $3 }' | sort -u)
if [[ -z $exports ]]; then echo "ERROR: no pwl_* exports in the crate objects of $lib" >&2; fail=1; fi
[[ $fail == 0 ]] || exit 1
echo "OK: ${#members[@]} crate objects in $(basename "$lib") are Westmere-clean; exports: $(echo $exports)"
