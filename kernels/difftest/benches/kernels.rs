//! Kernel microbenchmark: each kernel against its ggml reference, on the same blocks.
//!
//!     cargo bench -p pwl-difftest --bench kernels -- [--cpu N] [--out FILE]
//!
//! Adding a kernel takes one line here, with the same pair as its differential test.

use pwl_difftest::{bench, ggml_ref};
use pwl_kernels::ggml::{BlockMxfp4, BlockQ8_0};

fn main() {
    bench::run(|b| {
        b.vec_dot::<BlockMxfp4, BlockQ8_0>("mxfp4_q8_0", pwl_kernels::pwl_vec_dot_mxfp4_q8_0, ggml_ref::ggml_vec_dot_mxfp4_q8_0);
    });
}
