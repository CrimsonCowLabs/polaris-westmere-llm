#!/usr/bin/env bash
# Build stock llama.cpp for the Mac Pro 5,1: Vulkan (RADV, RX 570) + an
# SSE4.2-only CPU backend. Westmere has no AVX/AVX2/FMA/F16C *and no BMI2*;
# ggml turns GGML_BMI2 on by default, which SIGILLs in ggml_cpu_init (shlx).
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

cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_SSE42=ON \
  -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF \
  -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_CCACHE=ON -DLLAMA_CURL=ON
cmake --build "$BUILD" -j "$(nproc)"

# Guard: nothing this CPU can't execute may appear in any built binary.
# objdump prints "addr:<TAB>mnemonic operands"; flag VEX/EVEX (v*) mnemonics,
# BMI1/BMI2 mnemonics, and ymm/zmm operands. (andnps/pextrd are SSE and fine;
# tzcnt is `rep bsf` and runs as BSF on pre-BMI CPUs, same result for x != 0.)
# Allowlisted: miniaudio's FLAC decoder (ma_dr_flac__*, in libmtmd) checks CPUID
# before using lzcnt.
scan() {
  objdump -d --no-show-raw-insn "$1" 2>/dev/null | awk -F'\t' '
    /^[0-9a-f]+ </ { fn = $0 }
    NF >= 2 && fn !~ /ma_dr_flac__/ { split($2, w, " "); m = w[1]
      if (m ~ /^v/ || m ~ /^(andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|lzcnt)$/ || $2 ~ /%[yz]mm/) n++ }
    END { print n + 0 }'
}
fail=0 scanned=0
for f in "$BUILD"/bin/*; do
  [[ -f "$f" && ! -L "$f" ]] || continue
  file -b "$f" | grep -q '^ELF' || continue
  scanned=$((scanned + 1))
  n=$(scan "$f")
  if [[ "$n" != 0 ]]; then echo "ERROR: $(basename "$f"): $n non-Westmere instructions" >&2; fail=1; fi
done
# A guard that scanned nothing proves nothing.
if [[ $scanned == 0 ]]; then echo "ERROR: no binaries to check in $BUILD/bin" >&2; fail=1; fi
[[ $fail == 0 ]] || exit 1
echo "OK: all $scanned binaries are Westmere-clean; llama.cpp $(git -C "$SRC" rev-parse --short HEAD)"
