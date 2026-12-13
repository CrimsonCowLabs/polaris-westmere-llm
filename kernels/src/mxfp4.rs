//! MXFP4 × Q8_0 dot product: the SSSE3 kernel the export runs, and the scalar port it is
//! tested against.
//!
//! Both are bit-identical to the loop the stock SSE4.2 build runs (`ggml_vec_dot_mxfp4_q8_0`
//! in ggml-cpu/arch/x86/quants.c, the same code as `ggml_vec_dot_mxfp4_q8_0_generic`). Per
//! block, that loop takes an exact int sum of 32 products, then one float step,
//! `sumf += (fp16(y.d) * e8m0_half(x.e)) * (float)sumi`, in block order. The SSSE3 kernel
//! does the int sums with SIMD and keeps the float step scalar and in order, so it rounds
//! exactly as stock does.

use crate::ggml::{BlockMxfp4, BlockQ8_0, KVALUES_MXFP4, QK_MXFP4, e8m0_to_fp32_half, fp16_to_fp32};

/// The block's scale: `fp16(y.d) * e8m0_half(x.e)`, in ggml's order.
#[inline(always)]
fn scale(xb: &BlockMxfp4, yb: &BlockQ8_0) -> f32 {
    fp16_to_fp32(yb.d) * e8m0_to_fp32_half(xb.e)
}

/// Dot product of MXFP4 blocks `x` with Q8_0 blocks `y` (same count): the SSSE3 kernel on
/// x86_64, the scalar port elsewhere. What the export runs.
///
/// # Safety
/// On x86_64 the CPU must support SSSE3. Nothing checks for it at run time: the crate exists
/// to be linked into the patched llama.cpp build, which is host-only and compiled for SSE4.2
/// (GGML_SSE42=ON, scripts/lib/llama-westmere.sh), so it already needs a CPU with SSSE3;
/// Westmere has both. A pre-SSSE3 x86_64 CPU would fault on the first pshufb. See README,
/// "Kernel crate".
#[inline]
pub unsafe fn vec_dot(x: &[BlockMxfp4], y: &[BlockQ8_0]) -> f32 {
    // SAFETY: the caller guarantees SSSE3.
    #[cfg(target_arch = "x86_64")]
    let sumf = unsafe { vec_dot_ssse3(x, y) };
    #[cfg(not(target_arch = "x86_64"))]
    let sumf = vec_dot_scalar(x, y);
    sumf
}

/// The scalar port of ggml's loop, keeping its float operations in their order: per block,
/// the scale is `fp16(y.d) * e8m0_half(x.e)`; the int sum is converted to float and multiplied
/// by it; the products are summed in block order into one float. The reference the SSSE3
/// kernel is tested and benchmarked against.
pub fn vec_dot_scalar(x: &[BlockMxfp4], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf: f32 = 0.0;
    for (xb, yb) in x.iter().zip(y) {
        let d = scale(xb, yb);

        let mut sumi1: i32 = 0;
        let mut sumi2: i32 = 0;
        for j in 0..QK_MXFP4 / 2 {
            sumi1 += yb.qs[j] as i32 * KVALUES_MXFP4[(xb.qs[j] & 0xf) as usize] as i32;
            sumi2 += yb.qs[j + QK_MXFP4 / 2] as i32 * KVALUES_MXFP4[(xb.qs[j] >> 4) as usize] as i32;
        }
        sumf += d * (sumi1 + sumi2) as f32;
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_abs_epi8, _mm_add_epi16, _mm_and_si128, _mm_cvtepi32_ps, _mm_cvtsi128_si32, _mm_hadd_epi32,
    _mm_loadu_si128, _mm_madd_epi16, _mm_maddubs_epi16, _mm_set1_epi8, _mm_set1_epi16, _mm_shuffle_epi8,
    _MM_HINT_T0, _mm_prefetch, _mm_sign_epi8, _mm_srli_epi16, _mm_storeu_ps,
};

/// Blocks per iteration of the SSSE3 kernel's main loop (see [`vec_dot_ssse3`]). Tuned on the
/// Mac Pro (docs/bench/phase3.md): 4 beat 1, 2 and 8 in cache.
#[cfg(target_arch = "x86_64")]
const UNROLL: usize = 4;

/// How far ahead of the current blocks the main loop prefetches the weights, in bytes (about
/// 60 blocks). Without it, the streamed working set ran 35% slower than in cache; from 768 to
/// 2048 bytes it runs within 4% (docs/bench/phase3.md).
#[cfg(target_arch = "x86_64")]
const PREFETCH_BYTES: usize = 1024;

/// The int sum of one block, as four i32 lanes that add up to it.
///
/// pshufb looks the 16 E2M1 codes of each half up in `kvalues` (signed, -12..=12). pmaddubsw
/// multiplies unsigned bytes by signed ones, so the sign moves to the weights: |q8| (pabsb,
/// 0..=128 as unsigned) times `kvalue · sign(q8)` (psignb). This way round it is exact for
/// q8 = -128 too, whose |q8| fits a u8. ggml's AVX helper does it the other way round
/// (|kvalue| times `q8 · sign(kvalue)`), which would negate -128 to itself. Each i16 lane of
/// the two halves' pmaddubsw sum is at most 2 · 2 · 128 · 12 = 6144, far from saturating, and
/// pmaddwd by 1 widens to i32.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "ssse3")]
unsafe fn block_isum(xb: &BlockMxfp4, yb: &BlockQ8_0, kvalues: __m128i) -> __m128i {
    // SAFETY: each load reads 16 bytes inside the block it points into (qs is 16 bytes in
    // BlockMxfp4, 32 in BlockQ8_0); _mm_loadu_si128 takes any alignment.
    unsafe {
        let m4 = _mm_set1_epi8(0x0f);
        let q4 = _mm_loadu_si128(xb.qs.as_ptr().cast());
        let lo = _mm_shuffle_epi8(kvalues, _mm_and_si128(q4, m4));
        let hi = _mm_shuffle_epi8(kvalues, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
        let y0 = _mm_loadu_si128(yb.qs.as_ptr().cast());
        let y1 = _mm_loadu_si128(yb.qs.as_ptr().add(16).cast());
        let p0 = _mm_maddubs_epi16(_mm_abs_epi8(y0), _mm_sign_epi8(lo, y0));
        let p1 = _mm_maddubs_epi16(_mm_abs_epi8(y1), _mm_sign_epi8(hi, y1));
        _mm_madd_epi16(_mm_add_epi16(p0, p1), _mm_set1_epi16(1))
    }
}

/// The SSSE3 kernel: [`vec_dot_scalar`]'s result, bit for bit, with the int sums in SIMD.
///
/// [`UNROLL`] blocks at a time: their int sums are reduced together (phaddd), converted to
/// float (exact: |sumi| <= 32 · 128 · 12 < 2^24) and then each block's float step runs as a
/// scalar in block order. The leftover blocks take the same steps one at a time. Each
/// iteration also prefetches the weights [`PREFETCH_BYTES`] ahead (prefetcht0); a prefetch is
/// a hint and never faults, so running past the end of the row is harmless.
///
/// # Safety
/// The CPU must support SSSE3. Nothing else: `x` and `y` are slices. They are the same length
/// in every call; if not, both are cut to the shorter, as [`vec_dot_scalar`]'s zip does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
pub unsafe fn vec_dot_ssse3(x: &[BlockMxfp4], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let nb = x.len().min(y.len());
    let (x, y) = (&x[..nb], &y[..nb]);
    // SAFETY: the caller guarantees SSSE3; the one unaligned load reads the 16-byte table.
    unsafe {
        let kvalues = _mm_loadu_si128(KVALUES_MXFP4.as_ptr().cast());
        let mut sumf: f32 = 0.0;

        let (xs, ys) = (x.chunks_exact(UNROLL), y.chunks_exact(UNROLL));
        let (x_tail, y_tail) = (xs.remainder(), ys.remainder());
        for (xc, yc) in xs.zip(ys) {
            // wrapping_add: the address may lie past the slice, which prefetching allows and
            // pointer `add` would not.
            _mm_prefetch::<_MM_HINT_T0>(xc.as_ptr().cast::<i8>().wrapping_add(PREFETCH_BYTES));
            let s0 = block_isum(&xc[0], &yc[0], kvalues);
            let s1 = block_isum(&xc[1], &yc[1], kvalues);
            let s2 = block_isum(&xc[2], &yc[2], kvalues);
            let s3 = block_isum(&xc[3], &yc[3], kvalues);
            // [sumi0, sumi1, sumi2, sumi3]
            let s = _mm_hadd_epi32(_mm_hadd_epi32(s0, s1), _mm_hadd_epi32(s2, s3));
            let mut f = [0f32; UNROLL];
            _mm_storeu_ps(f.as_mut_ptr(), _mm_cvtepi32_ps(s));
            for k in 0..UNROLL {
                sumf += scale(&xc[k], &yc[k]) * f[k];
            }
        }
        for (xb, yb) in x_tail.iter().zip(y_tail) {
            let s = block_isum(xb, yb, kvalues);
            let s = _mm_hadd_epi32(s, s);
            let sumi = _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
            sumf += scale(xb, yb) * sumi as f32;
        }
        sumf
    }
}
