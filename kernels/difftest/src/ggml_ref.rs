//! ggml's reference functions, compiled from the submodule by build.rs.
//!
//! Every function in ggml-cpu/quants.c, ggml-cpu/arch/x86/quants.c and ggml-quants.c is linked;
//! a new kernel's reference only needs its declaration here. Call [`init`] (the check functions
//! do) before calling one directly.

use core::ffi::{c_int, c_void};
use std::sync::Once;

unsafe extern "C" {
    fn pwl_ref_init();
    /// ggml-impl.h's `ggml_e8m0_to_fp32_half`, exported by the shim.
    pub fn pwl_ref_e8m0_to_fp32_half(x: u8) -> f32;
    /// ggml-cpu.c's FP16 table, which `GGML_CPU_FP16_TO_FP32` reads on a build without F16C.
    pub static ggml_table_f32_f16: [f32; 1 << 16];

    /// What the stock Westmere build dispatches for MXFP4 (arch/x86/quants.c): its non-AVX
    /// scalar loop.
    pub fn ggml_vec_dot_mxfp4_q8_0(
        n: c_int, s: *mut f32, bs: usize, vx: *const c_void, bx: usize, vy: *const c_void,
        by: usize, nrc: c_int,
    );
    /// The portable reference (ggml-cpu/quants.c), compiled but not dispatched on x86.
    pub fn ggml_vec_dot_mxfp4_q8_0_generic(
        n: c_int, s: *mut f32, bs: usize, vx: *const c_void, bx: usize, vy: *const c_void,
        by: usize, nrc: c_int,
    );

    /// What the stock Westmere build dispatches to quantize activations to Q8_0.
    pub fn quantize_row_q8_0(x: *const f32, vy: *mut c_void, k: i64);
    /// ggml-quants.c's reference.
    pub fn quantize_row_q8_0_ref(x: *const f32, vy: *mut c_void, k: i64);
}

/// Fill the lookup tables ggml_cpu_init() would. Idempotent.
pub fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe { pwl_ref_init() });
}
