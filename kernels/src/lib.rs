//! Westmere kernels for ggml (llama.cpp), exported over a C ABI.
//!
//! Every exported function has the signature of the ggml function-pointer slot it replaces, so
//! a one-line hook in ggml-cpu's type-traits table can point at it. The C declarations are in
//! `include/pwl_kernels.h`.
//!
//! Ground rules (see AGENTS.md): stable Rust, `std::arch` plus `#[target_feature]` for SIMD,
//! nothing past SSE4.2, and code that stays 1:1 portable to C. The crate is built for baseline
//! x86-64; each SIMD kernel enables its instruction set per function and is called without a
//! runtime CPU check (see the `# Safety` section of [`mxfp4::vec_dot`]).

use core::ffi::{c_int, c_void};

pub mod ggml;
pub mod mxfp4;

use ggml::{BlockMxfp4, BlockQ8_0, QK_MXFP4};

/// The body of every MXFP4 × Q8_0 `ggml_vec_dot_t` in the crate: `*s = dot(x, y)` over the
/// blocks behind `vx` and `vy`. The export and the internal references share it, so they can
/// differ only in `dot`.
///
/// # Safety
/// As for [`pwl_vec_dot_mxfp4_q8_0`], plus whatever `dot` needs.
#[inline(always)]
unsafe fn mxfp4_q8_0_slot(
    dot: impl FnOnce(&[BlockMxfp4], &[BlockQ8_0]) -> f32,
    n: c_int,
    s: *mut f32,
    vx: *const c_void,
    vy: *const c_void,
    nrc: c_int,
) {
    // ggml asserts these with assert(), which its release build compiles out.
    debug_assert!(nrc == 1);
    debug_assert!(n >= 0 && n as usize % QK_MXFP4 == 0);
    // As C's `n / QK`: a non-positive n means no blocks, never a huge slice.
    let nb = (n / QK_MXFP4 as c_int).max(0) as usize;
    // SAFETY: the caller guarantees nb blocks behind each pointer and a writable `s`.
    unsafe {
        let x = core::slice::from_raw_parts(vx.cast::<BlockMxfp4>(), nb);
        let y = core::slice::from_raw_parts(vy.cast::<BlockQ8_0>(), nb);
        *s = dot(x, y);
    }
}

/// Drop-in for ggml's `ggml_vec_dot_mxfp4_q8_0` (a `ggml_vec_dot_t`): `*s` = the dot product
/// of `n` MXFP4 weights at `vx` with `n` Q8_0 activations at `vy`. Runs the SSSE3 kernel
/// ([`mxfp4::vec_dot`]), bit-identical to the scalar loop the stock SSE4.2 build runs.
///
/// # Safety
/// As for ggml's: `n` is a multiple of 32, `nrc` is 1, `vx` and `vy` point to `n / 32` blocks
/// each, and `s` is writable. `bs`, `bx` and `by` are unused. The CPU has SSSE3.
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
    let _ = (bs, bx, by);
    // SAFETY: the caller's guarantees, as documented above, SSSE3 included.
    unsafe { mxfp4_q8_0_slot(|x, y| mxfp4::vec_dot(x, y), n, s, vx, vy, nrc) }
}

// The export must fit ggml's vec_dot slot.
const _: ggml::VecDotFn = pwl_vec_dot_mxfp4_q8_0;

/// Internal references in the shape of the ggml slots, so the differential tests and the
/// microbenchmark call them like the exports. Not exported to C (no `#[no_mangle]`), so
/// llama.cpp never calls them.
pub mod reference {
    use super::*;

    /// [`pwl_vec_dot_mxfp4_q8_0`] running the scalar port ([`mxfp4::vec_dot_scalar`]) instead
    /// of the SSSE3 kernel.
    ///
    /// # Safety
    /// As for [`pwl_vec_dot_mxfp4_q8_0`], except that it needs no SSSE3.
    pub unsafe extern "C" fn vec_dot_mxfp4_q8_0_scalar(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const c_void,
        bx: usize,
        vy: *const c_void,
        by: usize,
        nrc: c_int,
    ) {
        let _ = (bs, bx, by);
        // SAFETY: the caller's guarantees, as documented above.
        unsafe { mxfp4_q8_0_slot(mxfp4::vec_dot_scalar, n, s, vx, vy, nrc) }
    }

    const _: ggml::VecDotFn = vec_dot_mxfp4_q8_0_scalar;
}
