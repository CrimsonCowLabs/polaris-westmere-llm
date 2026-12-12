//! MXFP4 × Q8_0 dot product.

use crate::ggml::{BlockMxfp4, BlockQ8_0, KVALUES_MXFP4, QK_MXFP4, e8m0_to_fp32_half, fp16_to_fp32};

/// Dot product of MXFP4 blocks `x` with Q8_0 blocks `y` (same count).
///
/// A scalar port of the loop the stock SSE4.2 build runs (`ggml_vec_dot_mxfp4_q8_0` in
/// ggml-cpu/arch/x86/quants.c, the same code as `ggml_vec_dot_mxfp4_q8_0_generic`), keeping
/// its float operations in their order so the result is bit-identical: per block, the scale is
/// `fp16(y.d) * e8m0_half(x.e)`; the int sum is converted to float and multiplied by it; the
/// products are summed in block order into one float.
pub fn vec_dot_mxfp4_q8_0(x: &[BlockMxfp4], y: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sumf: f32 = 0.0;
    for (xb, yb) in x.iter().zip(y) {
        let d = fp16_to_fp32(yb.d) * e8m0_to_fp32_half(xb.e);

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
