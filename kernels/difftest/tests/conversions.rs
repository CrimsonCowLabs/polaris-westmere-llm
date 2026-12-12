//! The kernels' scalar conversions against ggml's, over every input.

use pwl_difftest::ggml_ref;
use pwl_kernels::ggml::{e8m0_to_fp32_half, fp16_to_fp32};

#[test]
fn fp16_to_fp32_matches_ggmls_table_for_all_65536_inputs() {
    ggml_ref::init();
    for h in 0..=u16::MAX {
        let (ours, ggml) = (fp16_to_fp32(h), unsafe { ggml_ref::ggml_table_f32_f16[h as usize] });
        assert_eq!(ours.to_bits(), ggml.to_bits(), "fp16 {h:#06x}");
    }
}

#[test]
fn e8m0_to_fp32_half_matches_ggml_for_all_256_inputs() {
    for e in 0..=u8::MAX {
        let (ours, ggml) = (e8m0_to_fp32_half(e), unsafe { ggml_ref::pwl_ref_e8m0_to_fp32_half(e) });
        assert_eq!(ours.to_bits(), ggml.to_bits(), "e8m0 {e}");
    }
}
