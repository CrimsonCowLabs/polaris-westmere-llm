//! Differential harness: run a kernel and ggml's reference on the same data and require
//! bit-identical output.
//!
//! A new kernel needs no change here, only:
//! - the kernel, exported from pwl-kernels with the signature of its ggml slot;
//! - its reference's declaration in [`ggml_ref`] (build.rs already links all of ggml's quants
//!   sources);
//! - a test in `tests/` calling the check for its signature: [`check_vec_dot`] for a
//!   `ggml_vec_dot_t`, [`check_quantize_row`] for a `quantize_row_*` (`ggml_from_float_t`);
//! - a [`blocks::Block`] impl, if it introduces a block type that has none.
//!
//! Data is pseudo-random from a fixed seed, so failures reproduce. Set `PWL_DIFFTEST_SEED` to
//! try another.

use core::ffi::{c_int, c_void};

pub mod bench;
pub mod blocks;
pub mod ggml_ref;

use blocks::Block;
use pwl_kernels::ggml::{QuantizeRowFn, VecDotFn};

/// Random blocks per check, at least. Each check also runs every edge case.
pub const RANDOM_BLOCKS: usize = 20_000;

/// Row lengths, in units of the larger block. 90 is a gpt-oss-20b row (2880 elements).
const ROW_UNITS: &[usize] = &[1, 2, 3, 4, 7, 8, 16, 31, 90];

/// Rows mixing edge-case and random blocks, per check.
const MIXED_ROWS: usize = 2_000;

/// What a check ran. It panics on the first mismatching rows instead of returning.
#[derive(Debug)]
pub struct Report {
    pub rows: usize,
    pub random_blocks: usize,
    pub edge_case_rows: usize,
}

/// splitmix64: small, fast, and enough for test data.
pub struct Rng(u64);

impl Rng {
    pub const DEFAULT_SEED: u64 = 0x0026_5eed_0f9e_573e;

    pub fn from_env() -> Self {
        let seed = std::env::var("PWL_DIFFTEST_SEED")
            .ok()
            .map(|s| s.parse().expect("PWL_DIFFTEST_SEED must be a u64"))
            .unwrap_or(Self::DEFAULT_SEED);
        Rng(seed)
    }

    pub fn seed(&self) -> u64 {
        self.0
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in 0..n.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Collects mismatches and panics with the first few, plus how to reproduce.
struct Mismatches {
    what: String,
    seed: u64,
    count: usize,
    shown: Vec<String>,
}

impl Mismatches {
    fn new(what: &str, seed: u64) -> Self {
        Mismatches { what: what.into(), seed, count: 0, shown: Vec::new() }
    }

    fn add(&mut self, detail: impl FnOnce() -> String) {
        self.count += 1;
        if self.shown.len() < 5 {
            self.shown.push(detail());
        }
    }

    fn finish(self, rows: usize) {
        assert!(
            self.count == 0,
            "{}: {} of {rows} rows differ from the reference (seed {}):\n  {}",
            self.what,
            self.count,
            self.seed,
            self.shown.join("\n  ")
        );
    }
}

/// Lets two functions write into buffers pre-filled with different garbage, so a byte one
/// of them leaves unwritten shows up as a difference.
const FILL_KERNEL: u8 = 0xa5;
const FILL_REFERENCE: u8 = 0x5a;

fn row_unit<X: Block, Y: Block>() -> usize {
    let unit = X::QK.max(Y::QK);
    assert!(unit % X::QK == 0 && unit % Y::QK == 0, "block sizes must divide each other");
    unit
}

fn random_row<B: Block>(rng: &mut Rng, n: usize) -> Vec<B> {
    (0..n / B::QK).map(|_| B::random(rng)).collect()
}

/// `n` elements' worth of blocks, each an edge case half the time.
fn mixed_row<B: Block>(rng: &mut Rng, n: usize, edges: &[B]) -> Vec<B> {
    (0..n / B::QK)
        .map(|_| {
            if rng.below(2) == 0 { edges[rng.below(edges.len() as u64) as usize] } else { B::random(rng) }
        })
        .collect()
}

/// Repeat `b` to fill `n` elements.
fn repeated<B: Block>(b: B, n: usize) -> Vec<B> {
    vec![b; n / B::QK]
}

pub(crate) fn call_vec_dot<X: Block, Y: Block>(f: VecDotFn, x: &[X], y: &[Y], n: usize, fill: u8) -> u32 {
    let mut s = f32::from_bits(u32::from_ne_bytes([fill; 4]));
    // SAFETY: x and y hold n elements each; nrc = 1, so the strides are unused.
    unsafe {
        f(
            n as c_int,
            &mut s,
            size_of::<f32>(),
            x.as_ptr().cast::<c_void>(),
            size_of_val(x),
            y.as_ptr().cast::<c_void>(),
            size_of_val(y),
            1,
        )
    };
    s.to_bits()
}

/// Check a `ggml_vec_dot_t` over X × Y blocks against its reference: random rows of several
/// lengths ([`RANDOM_BLOCKS`] X blocks in all), every pair of edge cases as one-block rows,
/// and rows mixing edge cases with random blocks. Results must match bit for bit.
pub fn check_vec_dot<X: Block, Y: Block>(name: &str, kernel: VecDotFn, reference: VecDotFn) -> Report {
    ggml_ref::init();
    let mut rng = Rng::from_env();
    let unit = row_unit::<X, Y>();
    let mut bad = Mismatches::new(name, rng.seed());
    let mut report = Report { rows: 0, random_blocks: 0, edge_case_rows: 0 };

    let mut compare = |x: &[X], y: &[Y], report: &mut Report| {
        let n = x.len() * X::QK;
        let (k, r) = (call_vec_dot(kernel, x, y, n, FILL_KERNEL), call_vec_dot(reference, x, y, n, FILL_REFERENCE));
        if k != r {
            bad.add(|| {
                format!(
                    "row {} (n = {n}): kernel {} ({k:#010x}), reference {} ({r:#010x})",
                    report.rows,
                    f32::from_bits(k),
                    f32::from_bits(r)
                )
            });
        }
        report.rows += 1;
    };

    for &u in ROW_UNITS.iter().cycle() {
        if report.random_blocks >= RANDOM_BLOCKS {
            break;
        }
        let n = u * unit;
        let (x, y) = (random_row::<X>(&mut rng, n), random_row::<Y>(&mut rng, n));
        compare(&x, &y, &mut report);
        report.random_blocks += x.len();
    }

    let (xe, ye) = (X::edge_cases(), Y::edge_cases());
    for &xb in &xe {
        for &yb in &ye {
            compare(&repeated(xb, unit), &repeated(yb, unit), &mut report);
            report.edge_case_rows += 1;
        }
    }
    for _ in 0..MIXED_ROWS {
        let n = ROW_UNITS[rng.below(ROW_UNITS.len() as u64) as usize] * unit;
        let (x, y) = (mixed_row(&mut rng, n, &xe), mixed_row(&mut rng, n, &ye));
        compare(&x, &y, &mut report);
        report.edge_case_rows += 1;
    }

    bad.finish(report.rows);
    report
}

/// Activations as a model produces them: roughly normal, at a random scale per row, with the
/// odd outlier.
fn random_floats(rng: &mut Rng, k: usize) -> Vec<f32> {
    let scale = 2f32.powi(rng.below(31) as i32 - 20);
    (0..k)
        .map(|_| {
            let g = (0..4).map(|_| rng.unit()).sum::<f32>() - 2.0;
            if rng.below(64) == 0 { g * scale * 100.0 } else { g * scale }
        })
        .collect()
}

fn float_edge_rows(k: usize) -> Vec<Vec<f32>> {
    let alternating = |a: f32, b: f32| (0..k).map(|i| if i % 2 == 0 { a } else { b }).collect();
    let mut one_hot = vec![0.0; k];
    one_hot[k / 2] = -3.5;
    vec![
        vec![0.0; k],
        vec![-0.0; k],
        vec![f32::MAX; k],
        alternating(f32::MAX, -f32::MAX),
        vec![f32::MIN_POSITIVE; k],
        vec![f32::from_bits(1); k], // smallest subnormal
        alternating(1e-30, -1e30),
        alternating(65504.0 * 127.0, -1.0),
        one_hot,
        (0..k).map(|i| i as f32 - k as f32 / 2.0).collect(),
    ]
}

fn call_quantize_row(f: QuantizeRowFn, x: &[f32], out_bytes: usize, fill: u8) -> Vec<u8> {
    // u64 storage: aligned for any block type.
    let mut out = vec![u64::from_ne_bytes([fill; 8]); out_bytes.div_ceil(8)];
    // SAFETY: out holds the x.len() / QK blocks f writes.
    unsafe { f(x.as_ptr(), out.as_mut_ptr().cast::<c_void>(), x.len() as i64) };
    out.iter().flat_map(|w| w.to_ne_bytes()).take(out_bytes).collect()
}

/// Check a `quantize_row_*` producing Y blocks against its reference: random rows (at least
/// [`RANDOM_BLOCKS`] output blocks) and edge-case rows. The output bytes must match.
pub fn check_quantize_row<Y: Block>(name: &str, kernel: QuantizeRowFn, reference: QuantizeRowFn) -> Report {
    ggml_ref::init();
    let mut rng = Rng::from_env();
    let mut bad = Mismatches::new(name, rng.seed());
    let mut report = Report { rows: 0, random_blocks: 0, edge_case_rows: 0 };

    let mut compare = |x: &[f32], report: &mut Report| {
        let bytes = x.len() / Y::QK * size_of::<Y>();
        let (k, r) = (call_quantize_row(kernel, x, bytes, FILL_KERNEL), call_quantize_row(reference, x, bytes, FILL_REFERENCE));
        if k != r {
            let at = k.iter().zip(&r).position(|(a, b)| a != b).unwrap();
            bad.add(|| format!("row {} (k = {}): first differing byte {at} of {bytes}", report.rows, x.len()));
        }
        report.rows += 1;
    };

    for &u in ROW_UNITS.iter().cycle() {
        if report.random_blocks >= RANDOM_BLOCKS {
            break;
        }
        let k = u * Y::QK;
        compare(&random_floats(&mut rng, k), &mut report);
        report.random_blocks += u;
    }
    for &u in ROW_UNITS {
        for x in float_edge_rows(u * Y::QK) {
            compare(&x, &mut report);
            report.edge_case_rows += 1;
        }
    }

    bad.finish(report.rows);
    report
}
