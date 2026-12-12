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
