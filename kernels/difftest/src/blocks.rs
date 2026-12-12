//! Test data for each ggml block type: random blocks and the edge cases every kernel over the
//! type must get right. A kernel over a new block type needs one [`Block`] impl here.

use crate::Rng;
use pwl_kernels::ggml::{BlockMxfp4, BlockQ8_0, QK_MXFP4, QK8_0};

pub trait Block: Copy + 'static {
    /// Elements per block.
    const QK: usize;
    fn random(rng: &mut Rng) -> Self;
    /// Each one is also tested as a single-block row against every edge case of the other
    /// operand.
    fn edge_cases() -> Vec<Self>;
}

/// A finite FP16 delta. Mostly the range real Q8_0 deltas live in (|d| ≈ 2^-14..2^5),
/// sometimes any finite value, subnormals included.
fn random_fp16(rng: &mut Rng) -> u16 {
    let sign = (rng.next_u64() as u16 & 1) << 15;
    let (exp, mant) = (rng.below(32) as u16, rng.next_u64() as u16 & 0x3ff);
    if rng.below(8) == 0 {
        return sign | (exp.min(30) << 10) | mant; // exponent 31 is inf/NaN
    }
    sign | ((1 + rng.below(20) as u16) << 10) | mant
}

const FP16_MAX: u16 = 0x7bff; // 65504
const FP16_MIN_SUBNORMAL: u16 = 0x0001;
const FP16_NEG_ZERO: u16 = 0x8000;

impl Block for BlockQ8_0 {
    const QK: usize = QK8_0;
    fn random(rng: &mut Rng) -> Self {
        let mut qs = [0i8; QK8_0];
        if rng.below(8) == 0 {
            // Large and one-signed: big int sums, so products round and their order shows.
            let neg = rng.below(2) == 0;
            qs.iter_mut().for_each(|q| {
                let m = 96 + rng.below(32) as i8;
                *q = if neg { -m } else { m };
            });
        } else {
            qs.iter_mut().for_each(|q| *q = rng.next_u64() as i8);
        }
        BlockQ8_0 { d: random_fp16(rng), qs }
    }
    fn edge_cases() -> Vec<Self> {
        let one = 0x3c00; // 1.0
        let ramp: [i8; QK8_0] = core::array::from_fn(|i| (i as i32 * 8 - 128) as i8);
        vec![
            BlockQ8_0 { d: 0, qs: [127; QK8_0] },            // zero delta
            BlockQ8_0 { d: FP16_NEG_ZERO, qs: [-128; QK8_0] }, // -0 delta
            BlockQ8_0 { d: one, qs: [0; QK8_0] },             // all-zero quants
            BlockQ8_0 { d: 0, qs: [0; QK8_0] },               // all-zero block
            BlockQ8_0 { d: FP16_MAX, qs: [127; QK8_0] },      // max magnitude
            BlockQ8_0 { d: FP16_MAX, qs: [-128; QK8_0] },
            BlockQ8_0 { d: FP16_MAX | 0x8000, qs: [-127; QK8_0] },
            BlockQ8_0 { d: FP16_MIN_SUBNORMAL, qs: [127; QK8_0] },
            BlockQ8_0 { d: one, qs: ramp },
            // Unequal halves at max delta: see BlockMxfp4's opposite-sign edge case.
            BlockQ8_0 { d: FP16_MAX, qs: core::array::from_fn(|i| if i < QK8_0 / 2 { 127 } else { 64 }) },
        ]
    }
}

impl Block for BlockMxfp4 {
    const QK: usize = QK_MXFP4;
    fn random(rng: &mut Rng) -> Self {
        let mut qs = [0u8; QK_MXFP4 / 2];
        if rng.below(8) == 0 {
            // Only the largest codes (±6, ±8, ±12); the high half's sign is random.
            let hi_sign = (rng.below(2) as u8) << 3;
            qs.iter_mut().for_each(|q| *q = (5 + rng.below(3) as u8) | ((5 + rng.below(3) as u8) | hi_sign) << 4);
        } else {
            qs.iter_mut().for_each(|q| *q = rng.next_u64() as u8);
        }
        // Mostly the scales real weights use (2^-28..2^12), sometimes any of the 256.
        let e = if rng.below(8) == 0 { rng.next_u64() as u8 } else { 100 + rng.below(41) as u8 };
        BlockMxfp4 { e, qs }
    }
    fn edge_cases() -> Vec<Self> {
        // 0x77: +12 in both nibbles (largest magnitude), 0xff: -12, 0x88: -0.
        let mut v: Vec<Self> = [0u8, 1, 2, 127, 128, 253, 254, 255]
            .into_iter()
            .flat_map(|e| [BlockMxfp4 { e, qs: [0x77; 16] }, BlockMxfp4 { e, qs: [0xff; 16] }])
            .collect();
        v.push(BlockMxfp4 { e: 127, qs: [0; 16] }); // all-zero quants
        v.push(BlockMxfp4 { e: 0, qs: [0; 16] }); // all-zero block
        v.push(BlockMxfp4 { e: 127, qs: [0x88; 16] }); // -0 codes
        v.push(BlockMxfp4 { e: 127, qs: core::array::from_fn(|i| (i as u8) << 4 | i as u8) }); // every code
        // +12 low, -12 high: the two half-sums have opposite signs, so with an overflowing
        // scale (e >= 254 against BlockQ8_0's max delta with unequal halves) only
        // d * (sumi1 + sumi2) gives inf; summing d * sumi1 + d * sumi2 gives inf - inf = NaN.
        v.extend([127u8, 254, 255].map(|e| BlockMxfp4 { e, qs: [0xf7; 16] }));
        v
    }
}
