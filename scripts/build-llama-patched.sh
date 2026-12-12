#!/usr/bin/env bash
# Build the patched llama.cpp: the pinned submodule plus the patch set in
# patches/llama.cpp/, with the CPU backend linking the kernel crate
# (pwl_kernels.o, prelinked from libpwl_kernels.a). Same cmake flags and
# Westmere guard as the stock build (lib/llama-westmere.sh).
#
#   scripts/build-llama-patched.sh [build dir]    # default: build/llama-patched
#
# 1. scripts/build-kernels.sh builds the crate and pwl_kernels.o (and guards them).
# 2. The submodule's committed HEAD is cloned (git clone --shared, no copy of
#    the objects) into <build dir>-src, reset to that commit and cleaned, and
#    the patches are applied there in name order. The submodule itself is never
#    touched, so the stock build and tools/kl_gate.py's corpus don't change.
# 3. cmake builds <build dir>-src into <build dir> with -DGGML_CPU_PWL_KERNELS=ON.
#    (Not <build dir>/src: llama.cpp builds its own src/ subdirectory there.)
# 4. The guard scans every binary in <build dir>/bin, and some binary there
#    must define pwl_vec_dot_mxfp4_q8_0 (the CPU backend, libggml-cpu.so).
#
# Re-running it starts again from the submodule's HEAD, so it picks up a
# submodule bump. A patch that no longer applies fails before cmake runs; see
# the README, "Patch set", for how to refresh the patches.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=lib/llama-westmere.sh
source "$repo/scripts/lib/llama-westmere.sh"
SUB=$repo/third_party/llama.cpp
PATCHES=$repo/patches/llama.cpp
BUILD=${1:-$repo/build/llama-patched}
[[ $BUILD == /* ]] || BUILD=$PWD/$BUILD
BUILD=${BUILD%/}
SRC=$BUILD-src
SYMBOL=pwl_vec_dot_mxfp4_q8_0
if [[ ! -f $SUB/CMakeLists.txt ]]; then
  echo "ERROR: no llama.cpp source in $SUB" >&2
  echo "  the submodule isn't initialised: run 'git submodule update --init' in $repo" >&2
  exit 1
fi
patches=()
for p in "$PATCHES"/*.patch; do [[ -f $p ]] && patches+=("$p"); done
if [[ ${#patches[@]} == 0 ]]; then echo "ERROR: no patches in $PATCHES" >&2; exit 1; fi
base=$(git -C "$SUB" rev-parse HEAD)
short=$(git -C "$SUB" rev-parse --short HEAD)

"$repo/scripts/build-kernels.sh"
target=${CARGO_TARGET_DIR:-target}
[[ $target == /* ]] || target=$repo/$target
obj=$target/release/pwl_kernels.o

# The patched source: a shared clone of the submodule, reset to its HEAD.
if [[ ! -d $SRC/.git ]]; then
  rm -rf "$SRC"
  mkdir -p "$(dirname "$SRC")"
  git clone -q --shared --no-checkout "$SUB" "$SRC"
fi
git -C "$SRC" checkout -qf --detach "$base"
git -C "$SRC" clean -qfdx
for p in "${patches[@]}"; do
  if ! git -C "$SRC" apply --whitespace=nowarn "$p"; then
    echo "ERROR: $(basename "$p") doesn't apply to llama.cpp $short" >&2
    echo "  refresh the patch set for the new commit: see the README, \"Patch set\"" >&2
    exit 1
  fi
done

cmake -S "$SRC" -B "$BUILD" "${LLAMA_WESTMERE_CMAKE_ARGS[@]}" \
  -DGGML_CPU_PWL_KERNELS=ON -DGGML_CPU_PWL_KERNELS_OBJ="$obj" \
  -DGGML_CPU_PWL_KERNELS_INCLUDE="$repo/kernels/include"
cmake --build "$BUILD" -j "$(nproc)"

# Guard: nothing this CPU can't execute may appear in any built binary...
scanned=$(westmere_guard_bin_dir "$BUILD/bin")
# ...and the Rust kernel must have been linked in.
linked=()
for f in "$BUILD"/bin/*; do
  [[ -f "$f" && ! -L "$f" ]] || continue
  file -b "$f" | grep -q '^ELF' || continue
  nm "$f" 2>/dev/null | awk -v s="$SYMBOL" '$NF == s && $(NF-1) ~ /^[tT]$/ { found = 1 } END { exit !found }' \
    && linked+=("$(basename "$f")")
done
if [[ ${#linked[@]} == 0 ]]; then echo "ERROR: no binary in $BUILD/bin defines $SYMBOL" >&2; exit 1; fi
echo "OK: all $scanned binaries are Westmere-clean; $SYMBOL in ${linked[*]};" \
  "llama.cpp $short + ${#patches[@]} patches"
