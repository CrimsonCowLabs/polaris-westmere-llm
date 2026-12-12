#!/usr/bin/env bash
# Build stock llama.cpp for the Mac Pro 5,1: Vulkan (RADV, RX 570) + an
# SSE4.2-only CPU backend (flags and guard in lib/llama-westmere.sh).
#
#   scripts/build-llama-stock.sh [llama.cpp dir] [build dir]
#
# By default it builds the pinned submodule, third_party/llama.cpp, into
# build/llama-stock at the repo root (outside the submodule, so the submodule
# stays clean). Init the submodule first: git submodule update --init
# A llama.cpp dir named on the command line builds into <dir>/build unless a
# build dir is named too.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=lib/llama-westmere.sh
source "$repo/scripts/lib/llama-westmere.sh"
if [[ $# -ge 1 ]]; then
  SRC=$1
  BUILD=${2:-$SRC/build}
else
  SRC=$repo/third_party/llama.cpp
  BUILD=$repo/build/llama-stock
fi
if [[ ! -f $SRC/CMakeLists.txt ]]; then
  echo "ERROR: no llama.cpp source in $SRC" >&2
  [[ $# -ge 1 ]] || echo "  the submodule isn't initialised: run 'git submodule update --init' in $repo" >&2
  exit 1
fi

cmake -S "$SRC" -B "$BUILD" "${LLAMA_WESTMERE_CMAKE_ARGS[@]}"
cmake --build "$BUILD" -j "$(nproc)"

# Guard: nothing this CPU can't execute may appear in any built binary.
scanned=$(westmere_guard_bin_dir "$BUILD/bin")
echo "OK: all $scanned binaries are Westmere-clean; llama.cpp $(git -C "$SRC" rev-parse --short HEAD)"
