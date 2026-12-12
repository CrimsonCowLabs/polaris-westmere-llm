//! pwl_vec_dot_mxfp4_q8_0 against ggml, bit for bit.

use pwl_difftest::{RANDOM_BLOCKS, check_vec_dot, ggml_ref};
use pwl_kernels::ggml::{BlockMxfp4, BlockQ8_0};
use pwl_kernels::pwl_vec_dot_mxfp4_q8_0;

#[test]
fn matches_the_x86_function_the_stock_build_dispatches() {
    let r = check_vec_dot::<BlockMxfp4, BlockQ8_0>(
        "mxfp4 x q8_0 vs ggml_vec_dot_mxfp4_q8_0",
        pwl_vec_dot_mxfp4_q8_0,
        ggml_ref::ggml_vec_dot_mxfp4_q8_0,
    );
    assert!(r.random_blocks >= RANDOM_BLOCKS && r.edge_case_rows > 0, "{r:?}");
}

#[test]
fn matches_the_generic_reference() {
    let r = check_vec_dot::<BlockMxfp4, BlockQ8_0>(
        "mxfp4 x q8_0 vs ggml_vec_dot_mxfp4_q8_0_generic",
        pwl_vec_dot_mxfp4_q8_0,
        ggml_ref::ggml_vec_dot_mxfp4_q8_0_generic,
    );
    assert!(r.random_blocks >= RANDOM_BLOCKS && r.edge_case_rows > 0, "{r:?}");
}

#[test]
fn a_non_positive_n_gives_what_ggml_gives() {
    ggml_ref::init();
    let x = [BlockMxfp4 { e: 127, qs: [0x77; 16] }];
    let y = [BlockQ8_0 { d: 0x3c00, qs: [1; 32] }];
    for n in [0, -32, -64] {
        let run = |f: pwl_kernels::ggml::VecDotFn| {
            let mut s = f32::NAN;
            unsafe { f(n, &mut s, 4, x.as_ptr().cast(), 0, y.as_ptr().cast(), 0, 1) };
            s.to_bits()
        };
        assert_eq!(run(pwl_vec_dot_mxfp4_q8_0), run(ggml_ref::ggml_vec_dot_mxfp4_q8_0), "n = {n}");
    }
}
