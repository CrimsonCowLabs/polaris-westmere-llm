# The llama.cpp build for the Mac Pro 5,1, shared by scripts/build-llama-stock.sh
# and scripts/build-llama-patched.sh. Source it; it defines:
#
#   LLAMA_WESTMERE_CMAKE_ARGS   cmake configure args: Vulkan (RADV, RX 570) + an
#                               SSE4.2-only CPU backend
#   westmere_guard_bin_dir DIR  scans every ELF file in DIR with westmere_scan;
#                               prints errors and returns 1 if any holds an
#                               instruction Westmere can't run, or if DIR held
#                               no binaries; else prints how many it scanned
#
# Westmere has no AVX/AVX2/FMA/F16C *and no BMI2*; ggml turns GGML_BMI2 on by
# default, which SIGILLs in ggml_cpu_init (shlx).
# shellcheck source=westmere-scan.sh
source "$(dirname "${BASH_SOURCE[0]}")/westmere-scan.sh"

LLAMA_WESTMERE_CMAKE_ARGS=(
  -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_SSE42=ON
  -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF
  -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_CCACHE=ON -DLLAMA_CURL=ON
)

westmere_guard_bin_dir() {
  local dir=$1 f n fail=0 scanned=0
  for f in "$dir"/*; do
    [[ -f "$f" && ! -L "$f" ]] || continue
    file -b "$f" | grep -q '^ELF' || continue
    scanned=$((scanned + 1))
    n=$(westmere_scan "$f")
    if [[ "$n" != 0 ]]; then echo "ERROR: $(basename "$f"): $n non-Westmere instructions" >&2; fail=1; fi
  done
  # A guard that scanned nothing proves nothing.
  if [[ $scanned == 0 ]]; then echo "ERROR: no binaries to check in $dir" >&2; fail=1; fi
  [[ $fail == 0 ]] || return 1
  echo "$scanned"
}
