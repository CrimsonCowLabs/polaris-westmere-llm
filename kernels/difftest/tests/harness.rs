//! The harness itself: it catches a kernel that is off by one ulp, and its quantize_row path
//! works (on the x86 quantize_row_q8_0 the stock build runs vs ggml's reference, which Phase 4
//! will replace).

use core::ffi::{c_int, c_void};
use pwl_difftest::{RANDOM_BLOCKS, check_quantize_row, check_vec_dot, ggml_ref};
use pwl_kernels::ggml::{BlockMxfp4, BlockQ8_0, QK8_0};

/// The reference, with the last bit of the result flipped.
unsafe extern "C" fn one_ulp_off(
    n: c_int, s: *mut f32, bs: usize, vx: *const c_void, bx: usize, vy: *const c_void, by: usize,
    nrc: c_int,
) {
    unsafe {
        ggml_ref::ggml_vec_dot_mxfp4_q8_0(n, s, bs, vx, bx, vy, by, nrc);
        *s = f32::from_bits((*s).to_bits() ^ 1);
    }
}

#[test]
#[should_panic(expected = "rows differ from the reference")]
fn a_kernel_one_ulp_off_fails() {
    check_vec_dot::<BlockMxfp4, BlockQ8_0>("one ulp off", one_ulp_off, ggml_ref::ggml_vec_dot_mxfp4_q8_0);
}

/// Writes nothing.
unsafe extern "C" fn leaves_output_unwritten(
    _n: c_int, _s: *mut f32, _bs: usize, _vx: *const c_void, _bx: usize, _vy: *const c_void,
    _by: usize, _nrc: c_int,
) {
}

#[test]
#[should_panic(expected = "rows differ from the reference")]
fn a_kernel_that_writes_nothing_fails() {
    check_vec_dot::<BlockMxfp4, BlockQ8_0>(
        "writes nothing",
        leaves_output_unwritten,
        ggml_ref::ggml_vec_dot_mxfp4_q8_0,
    );
}

#[test]
fn the_stock_quantize_row_q8_0_matches_ggmls_reference() {
    let r = check_quantize_row::<BlockQ8_0>(
        "quantize_row_q8_0 vs quantize_row_q8_0_ref",
        ggml_ref::quantize_row_q8_0,
        ggml_ref::quantize_row_q8_0_ref,
    );
    assert!(r.random_blocks >= RANDOM_BLOCKS && r.edge_case_rows > 0, "{r:?}");
}

/// Writes one byte less than a full row.
unsafe extern "C" fn quantize_short(x: *const f32, vy: *mut c_void, k: i64) {
    unsafe {
        let mut row = vec![0u8; k as usize / QK8_0 * size_of::<BlockQ8_0>()];
        ggml_ref::quantize_row_q8_0_ref(x, row.as_mut_ptr().cast(), k);
        std::ptr::copy_nonoverlapping(row.as_ptr(), vy.cast::<u8>(), row.len() - 1);
    }
}

#[test]
#[should_panic(expected = "rows differ from the reference")]
fn a_quantize_row_that_misses_a_byte_fails() {
    check_quantize_row::<BlockQ8_0>("short", quantize_short, ggml_ref::quantize_row_q8_0_ref);
}
