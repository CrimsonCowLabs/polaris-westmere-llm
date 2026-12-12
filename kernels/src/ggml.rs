//! ggml's block layouts and scalar conversions, ported 1:1 from the pinned submodule
//! (`ggml/src/ggml-common.h`, `ggml/src/ggml-impl.h`).

use core::ffi::{c_int, c_void};

/// ggml's `ggml_vec_dot_t` (`ggml/include/ggml-cpu.h`): the type of the `vec_dot` slot in the
/// CPU backend's type-traits table.
pub type VecDotFn = unsafe extern "C" fn(
    n: c_int,
    s: *mut f32,
    bs: usize,
    vx: *const c_void,
    bx: usize,
    vy: *const c_void,
    by: usize,
    nrc: c_int,
);

/// ggml's `ggml_from_float_t` (`quantize_row_*`): `k` floats in, `k / QK` blocks out.
pub type QuantizeRowFn = unsafe extern "C" fn(x: *const f32, vy: *mut c_void, k: i64);

pub const QK_MXFP4: usize = 32;
pub const QK8_0: usize = 32;

/// `block_mxfp4`: 32 FP4 (E2M1) values sharing one E8M0 scale. 17 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockMxfp4 {
    /// E8M0 scale.
    pub e: u8,
    /// Element j in the low nibble of `qs[j]`, element j + 16 in its high nibble.
    pub qs: [u8; QK_MXFP4 / 2],
}

/// `block_q8_0`: 32 int8 values sharing one FP16 delta. 34 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    /// FP16 delta, as raw bits (`ggml_half`).
    pub d: u16,
    pub qs: [i8; QK8_0],
}

const _: () = assert!(core::mem::size_of::<BlockMxfp4>() == 1 + QK_MXFP4 / 2);
const _: () = assert!(core::mem::size_of::<BlockQ8_0>() == 2 + QK8_0);

/// `kvalues_mxfp4` (= `kvalues_fp4`): E2M1 values, doubled. The doubling is undone by
/// [`e8m0_to_fp32_half`].
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `ggml_compute_fp16_to_fp32`. On a build without F16C (Westmere), ggml's
/// `GGML_CPU_FP16_TO_FP32` reads `ggml_table_f32_f16`, which `ggml_cpu_init` fills with this
/// function, so computing it gives the same bits.
#[inline]
pub fn fp16_to_fp32(h: u16) -> f32 {
    let w = (h as u32) << 16;
    let sign = w & 0x8000_0000;
    let two_w = w.wrapping_add(w);

    let exp_offset: u32 = 0xE0 << 23;
    let exp_scale = f32::from_bits(0x0780_0000); // 0x1.0p-112f
    let normalized_value = f32::from_bits((two_w >> 4) + exp_offset) * exp_scale;

    let magic_mask: u32 = 126 << 23;
    let magic_bias = 0.5f32;
    let denormalized_value = f32::from_bits((two_w >> 17) | magic_mask) - magic_bias;

    let denormalized_cutoff: u32 = 1 << 27;
    let result = sign
        | if two_w < denormalized_cutoff {
            denormalized_value.to_bits()
        } else {
            normalized_value.to_bits()
        };
    f32::from_bits(result)
}

/// `ggml_e8m0_to_fp32_half`: 2^(x - 128). What `GGML_CPU_E8M0_TO_FP32_HALF` is without AVX.
#[inline]
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        // 0x00200000 = 2^(-128), 0x00400000 = 2^(-127): denormals.
        0x0020_0000 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}
