//! Westmere kernels for ggml (llama.cpp), exported over a C ABI.
//!
//! Every exported function has the signature of the ggml function-pointer slot it replaces, so
//! a one-line hook in ggml-cpu's type-traits table can point at it. The C declarations are in
//! `include/pwl_kernels.h`.
//!
//! Ground rules (see AGENTS.md): stable Rust, `std::arch` plus `#[target_feature]` for SIMD,
//! nothing past SSE4.2, and code that stays 1:1 portable to C.

use core::ffi::{c_int, c_void};

pub mod ggml;
pub mod mxfp4;

use ggml::{BlockMxfp4, BlockQ8_0, QK_MXFP4};

/// Drop-in for ggml's `ggml_vec_dot_mxfp4_q8_0` (a `ggml_vec_dot_t`): `*s` = the dot product
/// of `n` MXFP4 weights at `vx` with `n` Q8_0 activations at `vy`. Bit-identical to the scalar
/// loop the stock SSE4.2 build runs.
///
/// # Safety
/// As for ggml's: `n` is a multiple of 32, `nrc` is 1, `vx` and `vy` point to `n / 32` blocks
/// each, and `s` is writable. `bs`, `bx` and `by` are unused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pwl_vec_dot_mxfp4_q8_0(
    n: c_int,
    s: *mut f32,
    bs: usize,
    vx: *const c_void,
    bx: usize,
    vy: *const c_void,
    by: usize,
    nrc: c_int,
) {
    // ggml asserts these with assert(), which its release build compiles out.
    debug_assert!(nrc == 1);
    debug_assert!(n >= 0 && n as usize % QK_MXFP4 == 0);
    let _ = (bs, bx, by, nrc);
    // As C's `n / QK`: a non-positive n means no blocks, never a huge slice.
    let nb = (n / QK_MXFP4 as c_int).max(0) as usize;
    // SAFETY: the caller guarantees nb blocks behind each pointer.
    let (x, y) = unsafe {
        (
            core::slice::from_raw_parts(vx.cast::<BlockMxfp4>(), nb),
            core::slice::from_raw_parts(vy.cast::<BlockQ8_0>(), nb),
        )
    };
    unsafe { *s = mxfp4::vec_dot_mxfp4_q8_0(x, y) };
}

// The export must fit ggml's vec_dot slot.
const _: ggml::VecDotFn = pwl_vec_dot_mxfp4_q8_0;
