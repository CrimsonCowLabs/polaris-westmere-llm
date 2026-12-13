//! Kernel microbenchmark: each kernel against its ggml reference, on the same blocks.
//!
//!     cargo bench -p pwl-difftest --bench kernels -- [--cpu N] [--out FILE]
//!
//! Adding a kernel takes one line here, with the same implementations as its differential
//! test: "rust" is always the export (what llama.cpp runs), and any internal reference the
//! crate keeps (a scalar port) is timed beside it under its own name.

use pwl_difftest::{bench, ggml_ref};
use pwl_kernels::ggml::{BlockMxfp4, BlockQ8_0};
use pwl_kernels::{pwl_vec_dot_mxfp4_q8_0, reference};

fn main() {
    bench::run(|b| {
        b.vec_dot::<BlockMxfp4, BlockQ8_0>(
            "mxfp4_q8_0",
            &[("rust", pwl_vec_dot_mxfp4_q8_0), ("scalar", reference::vec_dot_mxfp4_q8_0_scalar)],
            ggml_ref::ggml_vec_dot_mxfp4_q8_0,
        );
    });
}
