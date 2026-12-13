//! MXFP4 × Q8_0, bit for bit, three ways: the export (`pwl_vec_dot_mxfp4_q8_0`, the SSSE3
//! kernel), the crate's scalar port (`reference::vec_dot_mxfp4_q8_0_scalar`) and ggml.

use pwl_difftest::{RANDOM_BLOCKS, Report, check_vec_dot, ggml_ref};
use pwl_kernels::ggml::{BlockMxfp4, BlockQ8_0, VecDotFn};
use pwl_kernels::pwl_vec_dot_mxfp4_q8_0;
use pwl_kernels::reference::vec_dot_mxfp4_q8_0_scalar;

fn check(name: &str, kernel: VecDotFn, reference: VecDotFn) {
    let r: Report = check_vec_dot::<BlockMxfp4, BlockQ8_0>(name, kernel, reference);
    assert!(r.random_blocks >= RANDOM_BLOCKS && r.edge_case_rows > 0, "{r:?}");
}

#[test]
fn matches_the_x86_function_the_stock_build_dispatches() {
    check(
        "mxfp4 x q8_0 vs ggml_vec_dot_mxfp4_q8_0",
        pwl_vec_dot_mxfp4_q8_0,
        ggml_ref::ggml_vec_dot_mxfp4_q8_0,
    );
}

#[test]
fn matches_the_generic_reference() {
    check(
        "mxfp4 x q8_0 vs ggml_vec_dot_mxfp4_q8_0_generic",
        pwl_vec_dot_mxfp4_q8_0,
        ggml_ref::ggml_vec_dot_mxfp4_q8_0_generic,
    );
}

#[test]
fn matches_the_scalar_port() {
    check("mxfp4 x q8_0 vs the scalar port", pwl_vec_dot_mxfp4_q8_0, vec_dot_mxfp4_q8_0_scalar);
}

#[test]
fn the_scalar_port_matches_the_x86_function_the_stock_build_dispatches() {
    check(
        "scalar port vs ggml_vec_dot_mxfp4_q8_0",
        vec_dot_mxfp4_q8_0_scalar,
        ggml_ref::ggml_vec_dot_mxfp4_q8_0,
    );
}

/// The int part is exact only if no i16 lane saturates and the sign trick survives -128:
/// q8 = -128 against kvalue -12 or +12 in every lane: block sums of +(32 · 128 · 12) and
/// -(32 · 128 · 12), the largest of either sign.
#[test]
fn the_largest_int_sums_are_exact() {
    ggml_ref::init();
    let y = [BlockQ8_0 { d: 0x3c00, qs: [-128; 32] }; 5];
    for (code, e) in [(0xffu8, 128u8), (0x77, 128), (0xf7, 128), (0xff, 1), (0x77, 254)] {
        let x = [BlockMxfp4 { e, qs: [code; 16] }; 5];
        for blocks in 1..=x.len() {
            let n = (blocks * 32) as i32;
            let run = |f: VecDotFn| {
                let mut s = f32::NAN;
                unsafe { f(n, &mut s, 4, x.as_ptr().cast(), 0, y.as_ptr().cast(), 0, 1) };
                s.to_bits()
            };
            let want = run(ggml_ref::ggml_vec_dot_mxfp4_q8_0);
            assert_eq!(run(pwl_vec_dot_mxfp4_q8_0), want, "code {code:#04x}, e {e}, {blocks} blocks");
            assert_eq!(run(vec_dot_mxfp4_q8_0_scalar), want, "scalar: code {code:#04x}, e {e}, {blocks} blocks");
        }
    }
    // And the value itself: kvalue -12 × q8 -128 in all 32 lanes, at scale 1 (fp16 1.0, e = 128).
    let x = [BlockMxfp4 { e: 128, qs: [0xff; 16] }];
    let mut s = 0f32;
    unsafe { pwl_vec_dot_mxfp4_q8_0(32, &mut s, 4, x.as_ptr().cast(), 0, y.as_ptr().cast(), 0, 1) };
    assert_eq!(s, (32 * 128 * 12) as f32);
}

#[test]
fn a_non_positive_n_gives_what_ggml_gives() {
    ggml_ref::init();
    let x = [BlockMxfp4 { e: 127, qs: [0x77; 16] }];
    let y = [BlockQ8_0 { d: 0x3c00, qs: [1; 32] }];
    for n in [0, -32, -64] {
        let run = |f: VecDotFn| {
            let mut s = f32::NAN;
            unsafe { f(n, &mut s, 4, x.as_ptr().cast(), 0, y.as_ptr().cast(), 0, 1) };
            s.to_bits()
        };
        let want = run(ggml_ref::ggml_vec_dot_mxfp4_q8_0);
        assert_eq!(run(pwl_vec_dot_mxfp4_q8_0), want, "n = {n}");
        assert_eq!(run(vec_dot_mxfp4_q8_0_scalar), want, "scalar: n = {n}");
    }
}
