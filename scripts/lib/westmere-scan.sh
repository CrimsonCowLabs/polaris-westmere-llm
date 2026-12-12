# Westmere instruction guard, shared by the llama.cpp builds (lib/llama-westmere.sh)
# and scripts/build-kernels.sh. Source it; it defines westmere_scan.
#
# Westmere has SSE4.2/SSSE3 only: no AVX/AVX2/FMA/F16C, and no BMI1/BMI2.
#
#   westmere_scan FILE   prints how many instructions in FILE (an ELF binary,
#                        object or archive) this CPU can't execute
#
# objdump prints "addr:<TAB>mnemonic operands"; flag VEX/EVEX (v*) mnemonics,
# BMI1/BMI2 mnemonics, and ymm/zmm operands. (andnps/pextrd are SSE and fine;
# tzcnt is `rep bsf` and runs as BSF on pre-BMI CPUs, same result for x != 0.)
# Allowlisted: miniaudio's FLAC decoder (ma_dr_flac__*, in libmtmd) checks CPUID
# before using lzcnt.
westmere_scan() {
  objdump -d --no-show-raw-insn "$1" 2>/dev/null | awk -F'\t' '
    /^[0-9a-f]+ </ { fn = $0 }
    NF >= 2 && fn !~ /ma_dr_flac__/ { split($2, w, " "); m = w[1]
      if (m ~ /^v/ || m ~ /^(andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|lzcnt)$/ || $2 ~ /%[yz]mm/) n++ }
    END { print n + 0 }'
}
