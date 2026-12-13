//! Microbenchmark harness: times a kernel's implementations (the export, plus any internal
//! reference such as a scalar port) against its ggml reference on the same blocks and writes
//! a results file a later run can be compared with (`tools/bench_compare.py`).
//!
//! The kernels are registered in `benches/kernels.rs`, one line each, with the same
//! implementations and reference as the differential tests; [`run`] does the rest:
//!
//! ```sh
//! cargo bench -p pwl-difftest --bench kernels -- [--cpu N] [--out FILE]
//! ```
//!
//! For each kernel it times every implementation single-threaded, pinned to one CPU, on two
//! working sets ([`WorkingSet`]) of gpt-oss-20b rows ([`ROW_BLOCKS`] blocks): warm-up first,
//! then many samples taken in turn, forwards then backwards (A, B, C, C, B, A, ...), so drift
//! hits them all equally. It does that in [`PROCESSES`] child processes, one after another, and
//! pools their samples. It reports ns per weight block and GB/s, the weight and activation
//! bytes the kernel reads per second ([`bytes_per_block`]): the median, the range of the
//! processes' medians (the spread two runs are compared by), and quartiles and min-max.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use crate::blocks::Block;
use crate::{Rng, call_vec_dot, ggml_ref};
use pwl_kernels::ggml::VecDotFn;

/// Order statistics of a set of samples. Quartiles interpolate linearly between the closest
/// ranks (numpy's default), so `q3 - q1` is the interquartile range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub min: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub max: f64,
}

impl Summary {
    pub fn of(samples: &[f64]) -> Summary {
        assert!(!samples.is_empty(), "no samples");
        let mut v = samples.to_vec();
        v.sort_by(f64::total_cmp);
        let q = |p: f64| {
            let r = p * (v.len() - 1) as f64;
            let (lo, hi) = (r.floor() as usize, r.ceil() as usize);
            v[lo] + (v[hi] - v[lo]) * (r - lo as f64)
        };
        Summary { min: v[0], q1: q(0.25), median: q(0.5), q3: q(0.75), max: v[v.len() - 1] }
    }
}

/// Bytes a vec_dot over X × Y reads per X (weight) block: the weight block plus the
/// activation blocks covering the same elements.
pub fn bytes_per_block<X: Block, Y: Block>() -> usize {
    size_of::<X>() + size_of::<Y>() * X::QK / Y::QK
}

/// Throughput in GB/s (10^9 bytes per second), which is bytes per nanosecond.
pub fn gb_per_s(bytes_per_block: usize, ns_per_block: f64) -> f64 {
    bytes_per_block as f64 / ns_per_block
}

/// Where the weights live while a kernel runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkingSet {
    /// A few rows, read over and over: they stay in L1. The kernel's compute ceiling.
    InCache,
    /// Far more rows than the last-level cache holds, each read once per pass: the weights
    /// come from RAM, as in decode.
    Streamed,
}

impl WorkingSet {
    pub fn name(self) -> &'static str {
        match self {
            WorkingSet::InCache => "in-cache",
            WorkingSet::Streamed => "streamed",
        }
    }
}

/// What a results file records about the run as a whole.
#[derive(Clone, Debug)]
pub struct Meta {
    pub host: String,
    pub cpu_model: String,
    /// The logical CPU the benchmark was pinned to.
    pub cpu: usize,
    pub governor: String,
    /// Processes the samples were pooled from (see [`run`]).
    pub processes: usize,
    /// The kernels' version.
    pub git_sha: String,
    /// UTC, ISO 8601.
    pub date: String,
}

/// One implementation of one kernel, timed on one working set.
#[derive(Clone, Debug)]
pub struct Measurement {
    pub kernel: String,
    /// "rust" (the pwl-kernels export), another of the crate's implementations ("scalar",
    /// its scalar port) or "ggml" (the reference).
    pub imp: String,
    pub working_set: WorkingSet,
    /// Weights and activations, in bytes.
    pub working_set_bytes: usize,
    pub row_blocks: usize,
    /// Weight + activation bytes the kernel reads per weight block: what GB/s counts.
    pub bytes_per_block: usize,
    /// The weight bytes alone: in the streamed set the only bytes that come from RAM.
    pub weight_bytes_per_block: usize,
    /// Timed samples per implementation, from all processes.
    pub samples: usize,
    /// Over all processes' samples.
    pub ns_per_block: Summary,
    /// The lowest and highest of the processes' own medians: how far the median moves from
    /// one process to the next, the spread a later run's median should fall in.
    pub process_medians: (f64, f64),
}

impl Measurement {
    /// GB/s at the median and quartiles of ns/block. Fewer ns is more GB/s, so GB/s's lower
    /// quartile comes from ns's upper one.
    pub fn gb_per_s(&self) -> (f64, f64, f64) {
        let ns = &self.ns_per_block;
        let g = |ns| gb_per_s(self.bytes_per_block, ns);
        (g(ns.median), g(ns.q3), g(ns.q1))
    }

    pub fn weight_gb_per_s(&self) -> f64 {
        gb_per_s(self.weight_bytes_per_block, self.ns_per_block.median)
    }
}

/// A results file: JSON, one line per measurement, so two files diff line by line.
/// `tools/bench_compare.py` reads it.
pub fn results_json(meta: &Meta, results: &[Measurement]) -> String {
    let rows: Vec<String> = results
        .iter()
        .map(|m| {
            let ns = &m.ns_per_block;
            let (g_median, g_q1, g_q3) = m.gb_per_s();
            format!(
                "    {{\"kernel\": {}, \"impl\": {}, \"working_set\": {}, \"working_set_bytes\": {}, \
                 \"row_blocks\": {}, \"bytes_per_block\": {}, \"weight_bytes_per_block\": {}, \"samples\": {}, \
                 \"ns_per_block\": {{\"median\": {}, \"q1\": {}, \"q3\": {}, \"min\": {}, \"max\": {}}}, \
                 \"process_medians\": {{\"min\": {}, \"max\": {}}}, \"gb_per_s\": {{\"median\": {}, \"q1\": {}, \"q3\": {}}}, \"weight_gb_per_s\": {}}}",
                json_str(&m.kernel),
                json_str(&m.imp),
                json_str(m.working_set.name()),
                m.working_set_bytes,
                m.row_blocks,
                m.bytes_per_block,
                m.weight_bytes_per_block,
                m.samples,
                json_num(ns.median),
                json_num(ns.q1),
                json_num(ns.q3),
                json_num(ns.min),
                json_num(ns.max),
                json_num(m.process_medians.0),
                json_num(m.process_medians.1),
                json_num(g_median),
                json_num(g_q1),
                json_num(g_q3),
                json_num(m.weight_gb_per_s()),
            )
        })
        .collect();
    format!(
        "{{\n  \"schema\": \"pwl-kernel-bench/1\",\n  \"host\": {},\n  \"cpu_model\": {},\n  \"cpu\": {},\n  \
         \"governor\": {},\n  \"processes\": {},\n  \"git_sha\": {},\n  \"date\": {},\n  \"results\": [\n{}\n  ]\n}}\n",
        json_str(&meta.host),
        json_str(&meta.cpu_model),
        meta.cpu,
        json_str(&meta.governor),
        meta.processes,
        json_str(&meta.git_sha),
        json_str(&meta.date),
        rows.join(",\n")
    )
}

/// `secs` since the Unix epoch as `YYYY-MM-DDThh:mm:ssZ` (Howard Hinnant's civil_from_days).
pub fn utc_iso8601(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem / 60 % 60, rem % 60)
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_num(x: f64) -> String {
    if x.is_finite() { format!("{x}") } else { "null".into() }
}

/// Blocks per row: a gpt-oss-20b expert row, 2880 elements (as in the differential tests).
pub const ROW_BLOCKS: usize = 90;

/// The CPU to pin to by default. The live llama-server decodes on CPUs 0-11 (`-C 0xfff`); on
/// the Mac Pro every CPU in 12-23 is a hyperthread sibling of one of those (`lscpu -e`), so
/// this is the sibling of the last one, CPU 11, on the second socket.
pub const DEFAULT_CPU: usize = 23;

/// Marks a child process's sample line, so the parent can tell it from anything else printed.
const SAMPLE_TAG: &str = "pwl-samples";

/// One measurement's raw ns/block samples as a child process reports them: tab-separated
/// metadata, then the samples. Rust's `{}` round-trips every f64.
fn sample_line(m: &Measurement, ns: &[f64]) -> String {
    let ns: Vec<String> = ns.iter().map(|x| format!("{x}")).collect();
    format!(
        "{SAMPLE_TAG}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        m.kernel,
        m.imp,
        m.working_set.name(),
        m.working_set_bytes,
        m.row_blocks,
        m.bytes_per_block,
        m.weight_bytes_per_block,
        ns.join(" ")
    )
}

/// The inverse of [`sample_line`]: the measurement (summarizing these samples alone) and the
/// samples. None for any other line.
fn parse_sample_line(line: &str) -> Option<(Measurement, Vec<f64>)> {
    let f: Vec<&str> = line.split('\t').collect();
    let [tag, kernel, imp, ws, ws_bytes, row_blocks, bpb, wbpb, ns] = f[..] else { return None };
    if tag != SAMPLE_TAG {
        return None;
    }
    let working_set = [WorkingSet::InCache, WorkingSet::Streamed].into_iter().find(|w| w.name() == ws)?;
    let ns: Vec<f64> = ns.split(' ').map(str::parse).collect::<Result<_, _>>().ok()?;
    if ns.is_empty() {
        return None;
    }
    let m = Measurement {
        kernel: kernel.into(),
        imp: imp.into(),
        working_set,
        working_set_bytes: ws_bytes.parse().ok()?,
        row_blocks: row_blocks.parse().ok()?,
        bytes_per_block: bpb.parse().ok()?,
        weight_bytes_per_block: wbpb.parse().ok()?,
        samples: ns.len(),
        ns_per_block: Summary::of(&ns),
        process_medians: (Summary::of(&ns).median, Summary::of(&ns).median),
    };
    Some((m, ns))
}

/// Pool the sample lines of several processes' outputs: one measurement per (kernel, impl,
/// working set), in first-seen order, summarizing every process's samples together.
fn pool<'a>(outputs: impl IntoIterator<Item = &'a str>) -> Vec<Measurement> {
    let mut pooled: Vec<(Measurement, Vec<f64>)> = Vec::new();
    for (m, ns) in outputs.into_iter().flat_map(str::lines).filter_map(parse_sample_line) {
        let same = |p: &&mut (Measurement, Vec<f64>)| {
            p.0.kernel == m.kernel && p.0.imp == m.imp && p.0.working_set == m.working_set
        };
        match pooled.iter_mut().find(same) {
            Some((p, all)) => {
                let (lo, hi) = p.process_medians;
                p.process_medians = (lo.min(m.process_medians.0), hi.max(m.process_medians.1));
                all.extend(ns);
            }
            None => pooled.push((m, ns)),
        }
    }
    pooled
        .into_iter()
        .map(|(m, ns)| Measurement { samples: ns.len(), ns_per_block: Summary::of(&ns), ..m })
        .collect()
}

/// How much to time per process. [`Config::default`] is what the recorded runs use.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Weight bytes in the in-cache working set (whole rows, at least one). 12 KiB is 8
    /// MXFP4 rows (12 240 B), plus a 3060 B Q8_0 activation row: well inside the 32 KB L1d.
    pub in_cache_bytes: usize,
    /// Weight bytes in the streamed working set: several times the 12 MB L3.
    pub streamed_bytes: usize,
    pub in_cache_samples: usize,
    pub streamed_samples: usize,
    /// Minimum duration of one in-cache sample; a streamed sample is one pass over all rows.
    pub in_cache_sample_time: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            in_cache_bytes: 12 << 10,
            streamed_bytes: 64 << 20,
            in_cache_samples: 101,
            streamed_samples: 15,
            in_cache_sample_time: Duration::from_millis(2),
        }
    }
}

/// Processes a run pools its samples from. Each gets its own address-space layout, which
/// moves a kernel's median by more than one process's spread (0.1-0.5% on the Mac Pro, where
/// a single process's IQR is about 0.05%), so the spread a run reports has to include it.
pub const PROCESSES: usize = 5;

/// Collects one process's samples; `benches/kernels.rs` registers each kernel on it.
pub struct Bench {
    cfg: Config,
    sampled: Vec<(Measurement, Vec<f64>)>,
}

/// Weight rows plus the activation row they are all multiplied with: in decode one activation
/// row meets every weight row, so it stays hot while the weights stream.
struct VecDotData<X, Y> {
    x: Vec<X>,
    y: Vec<Y>,
    rows: usize,
}

impl<X: Block, Y: Block> VecDotData<X, Y> {
    fn new(rng: &mut Rng, rows: usize) -> Self {
        let y_blocks = ROW_BLOCKS * X::QK / Y::QK;
        VecDotData {
            x: (0..rows * ROW_BLOCKS).map(|_| X::random(rng)).collect(),
            y: (0..y_blocks).map(|_| Y::random(rng)).collect(),
            rows,
        }
    }

    fn bytes(&self) -> usize {
        size_of_val(self.x.as_slice()) + size_of_val(self.y.as_slice())
    }

    /// The result's bits.
    fn call(&self, f: VecDotFn, row: usize) -> u32 {
        let x = &self.x[row * ROW_BLOCKS..(row + 1) * ROW_BLOCKS];
        call_vec_dot(f, x, &self.y, ROW_BLOCKS * X::QK, 0)
    }

    /// `reps` passes over every row; returns ns per block.
    fn time(&self, f: VecDotFn, reps: usize) -> f64 {
        // Through black_box, neither function can be inlined or its calls elided.
        let f = black_box(f);
        let start = Instant::now();
        for _ in 0..reps {
            for row in 0..self.rows {
                black_box(self.call(f, row));
            }
        }
        start.elapsed().as_nanos() as f64 / (reps * self.rows * ROW_BLOCKS) as f64
    }
}

impl Bench {
    pub fn new(cfg: Config) -> Self {
        Bench { cfg, sampled: Vec::new() }
    }

    /// Every measurement's samples, one [`sample_line`] each.
    fn sample_lines(&self) -> String {
        self.sampled.iter().map(|(m, ns)| sample_line(m, ns) + "\n").collect()
    }

    /// Time a `ggml_vec_dot_t` over X × Y blocks: each of the crate's implementations in
    /// `rust`, under its own "impl" name, against the ggml reference (impl "ggml").
    pub fn vec_dot<X: Block, Y: Block>(&mut self, kernel: &str, rust: &[(&str, VecDotFn)], reference: VecDotFn) {
        ggml_ref::init();
        let mut rng = Rng(Rng::DEFAULT_SEED);
        let row_bytes = ROW_BLOCKS * size_of::<X>();
        let sets = [
            (WorkingSet::InCache, (self.cfg.in_cache_bytes / row_bytes).max(1), self.cfg.in_cache_samples),
            (WorkingSet::Streamed, self.cfg.streamed_bytes.div_ceil(row_bytes), self.cfg.streamed_samples),
        ];
        let imps: Vec<(&str, VecDotFn)> = rust.iter().copied().chain([("ggml", reference)]).collect();
        for (ws, rows, samples) in sets {
            let data = VecDotData::<X, Y>::new(&mut rng, rows);
            // Time what the differential tests check, or the numbers mean nothing.
            for row in 0..rows.min(64) {
                let r = data.call(reference, row);
                for &(imp, f) in rust {
                    let k = data.call(f, row);
                    assert!(k == r, "{kernel} ({imp}): {k:#010x} != reference {r:#010x} on row {row}: run cargo test");
                }
            }
            let reps = match ws {
                WorkingSet::InCache => {
                    // Warm up (clocks, caches, branch predictors), then size a sample so the
                    // fastest implementation takes at least in_cache_sample_time.
                    let warm = Instant::now();
                    while warm.elapsed() < Duration::from_millis(200) {
                        for &(_, f) in &imps {
                            data.time(f, 16);
                        }
                    }
                    let fastest = imps.iter().map(|&(_, f)| data.time(f, 64)).fold(f64::INFINITY, f64::min);
                    let per_pass = fastest * (rows * ROW_BLOCKS) as f64;
                    ((self.cfg.in_cache_sample_time.as_nanos() as f64 / per_pass).ceil() as usize).max(1)
                }
                WorkingSet::Streamed => {
                    for _ in 0..2 {
                        for &(_, f) in &imps {
                            data.time(f, 1);
                        }
                    }
                    1
                }
            };
            let mut ns: Vec<Vec<f64>> = vec![Vec::with_capacity(samples); imps.len()];
            for i in 0..samples {
                for slot in 0..imps.len() {
                    let j = sample_order(imps.len(), i, slot);
                    ns[j].push(data.time(imps[j].1, reps));
                }
            }
            for (&(imp, _), ns) in imps.iter().zip(ns) {
                let m = Measurement {
                    kernel: kernel.into(),
                    imp: imp.into(),
                    working_set: ws,
                    working_set_bytes: data.bytes(),
                    row_blocks: ROW_BLOCKS,
                    bytes_per_block: bytes_per_block::<X, Y>(),
                    weight_bytes_per_block: size_of::<X>(),
                    samples,
                    ns_per_block: Summary::of(&ns),
                    process_medians: (Summary::of(&ns).median, Summary::of(&ns).median),
                };
                self.sampled.push((m, ns));
            }
        }
    }
}

/// Which of `n` implementations takes `slot` (0 = first) in sample `i`: the order rotates by
/// one every two samples and runs backwards in every other one (ABBA BAAB for two; ABC CBA
/// BCA ACB CAB BAC for three), so over 2n samples each implementation takes each slot twice,
/// and drift and any position effect hit them all equally.
fn sample_order(n: usize, i: usize, slot: usize) -> usize {
    let k = if i % 2 == 0 { slot } else { n - 1 - slot };
    (k + i / 2) % n
}

/// The time of every other implementation of `m`'s kernel and working set over ggml's,
/// median over median, in results order. `m` is the ggml measurement.
fn over_ggml<'a>(results: &'a [Measurement], m: &Measurement) -> Vec<(&'a str, f64)> {
    results
        .iter()
        .filter(|r| r.kernel == m.kernel && r.working_set == m.working_set && r.imp != "ggml")
        .map(|r| (r.imp.as_str(), r.ns_per_block.median / m.ns_per_block.median))
        .collect()
}

fn print_measurement(m: &Measurement) {
    let ns = &m.ns_per_block;
    let (g_median, g_q1, g_q3) = m.gb_per_s();
    println!(
        "{:<12} {:<9} {:<6}  ns/block {:6.2} [process medians {:.2}-{:.2}; IQR {:.2}-{:.2}, \
         min-max {:.2}-{:.2}]  GB/s {:.3} [IQR {:.3}-{:.3}], weights only {:.3}",
        m.kernel,
        m.working_set.name(),
        m.imp,
        ns.median,
        m.process_medians.0,
        m.process_medians.1,
        ns.q1,
        ns.q3,
        ns.min,
        ns.max,
        g_median,
        g_q1,
        g_q3,
        m.weight_gb_per_s()
    );
}

#[cfg(target_os = "linux")]
mod affinity {
    use core::ffi::c_int;

    unsafe extern "C" {
        fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const u64) -> c_int;
        fn sched_getcpu() -> c_int;
    }

    /// Pin the calling thread (and so the single-threaded benchmark) to `cpu`.
    pub fn pin(cpu: usize) -> Result<(), String> {
        let mut mask = [0u64; 16]; // glibc's cpu_set_t: 1024 bits
        if cpu >= 1024 {
            return Err(format!("CPU {cpu} out of range"));
        }
        mask[cpu / 64] |= 1 << (cpu % 64);
        // SAFETY: mask is a valid cpu_set_t of the size passed.
        if unsafe { sched_setaffinity(0, size_of_val(&mask), mask.as_ptr()) } != 0 {
            return Err(format!("sched_setaffinity(CPU {cpu}): {}", std::io::Error::last_os_error()));
        }
        // SAFETY: no arguments, no preconditions.
        let now = unsafe { sched_getcpu() };
        if now != cpu as c_int {
            return Err(format!("pinned to CPU {cpu} but running on {now}"));
        }
        Ok(())
    }
}

fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn cpu_model() -> String {
    read_trimmed("/proc/cpuinfo")
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, v)| v.split_whitespace().collect::<Vec<_>>().join(" "))
        })
        .unwrap_or_else(|| "unknown".into())
}

/// `PWL_BENCH_GIT_SHA` if set (a scratch copy has no .git), else the checkout's HEAD.
fn git_sha(repo: &Path) -> String {
    if let Ok(s) = std::env::var("PWL_BENCH_GIT_SHA") {
        return s;
    }
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match (git(&["rev-parse", "--short=12", "HEAD"]), git(&["status", "--porcelain", "--untracked-files=no"])) {
        (Some(sha), Some(st)) if st.is_empty() => sha,
        (Some(sha), _) => format!("{sha}-dirty"),
        _ => "unknown".into(),
    }
}

const USAGE: &str = "usage: cargo bench -p pwl-difftest --bench kernels -- [--cpu N] [--out FILE]
  --cpu N     pin to logical CPU N (default 23; avoid the llama-server's 0-11)
  --out FILE  results file (default bench-results/kernels/<UTC date>.json; relative paths
              are from the repo root, since cargo runs benchmarks in the crate's directory)
Compare two results files: python3 tools/bench_compare.py OLD.json NEW.json";

/// The benchmark's `main`: parse the command line, pin, run every kernel `register` adds,
/// print the numbers and write the results file.
pub fn run(register: impl FnOnce(&mut Bench)) {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let repo = repo.canonicalize().unwrap_or(repo);
    let (mut cpu, mut out, mut child) = (DEFAULT_CPU, None, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--child" => child = true, // internal: one process's samples, to stdout
            "--cpu" => cpu = args.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| usage_exit()),
            "--out" => out = Some(PathBuf::from(args.next().unwrap_or_else(|| usage_exit()))),
            "--bench" => {} // cargo bench passes it
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            _ => usage_exit(),
        }
    }

    #[cfg(target_os = "linux")]
    if let Err(e) = affinity::pin(cpu) {
        eprintln!("ERROR: {e}");
        std::process::exit(2);
    }
    #[cfg(not(target_os = "linux"))]
    {
        eprintln!("ERROR: pinning to a CPU is implemented for Linux only; results would be unpinned");
        std::process::exit(2);
    }
    if child {
        let mut bench = Bench::new(Config::default());
        register(&mut bench);
        print!("{}", bench.sample_lines());
        return;
    }
    if cpu < 12 {
        eprintln!("WARNING: CPU {cpu} is one the live llama-server decodes on (0-11); use 12-23");
    }

    let secs = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs();
    let meta = Meta {
        host: read_trimmed("/proc/sys/kernel/hostname").unwrap_or_else(|| "unknown".into()),
        cpu_model: cpu_model(),
        cpu,
        governor: read_trimmed(format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"))
            .unwrap_or_else(|| "unknown".into()),
        processes: PROCESSES,
        git_sha: git_sha(&repo),
        date: utc_iso8601(secs),
    };
    println!(
        "{} on {} ({}), CPU {} ({} governor), kernels {}, {} processes\n",
        meta.date, meta.host, meta.cpu_model, meta.cpu, meta.governor, meta.git_sha, meta.processes
    );

    // Each child inherits the pinning, times every kernel on the same data and prints its
    // samples; they run one after another, never two at once.
    let exe = std::env::current_exe().expect("the benchmark's own path");
    let mut outputs = Vec::new();
    for p in 1..=PROCESSES {
        let child = std::process::Command::new(&exe)
            .args(["--child", "--cpu", &cpu.to_string()])
            .stderr(std::process::Stdio::inherit())
            .output()
            .unwrap_or_else(|e| panic!("{}: {e}", exe.display()));
        if !child.status.success() {
            eprintln!("ERROR: benchmark process {p} failed: {}", child.status);
            std::process::exit(1);
        }
        let output = String::from_utf8_lossy(&child.stdout).into_owned();
        let medians: Vec<String> = pool([output.as_str()])
            .iter()
            .map(|m| format!("{} {} {:.2}", m.working_set.name(), m.imp, m.ns_per_block.median))
            .collect();
        println!("process {p}/{PROCESSES}: {}", medians.join(", "));
        outputs.push(output);
    }
    let results = pool(outputs.iter().map(String::as_str));
    println!();
    for m in &results {
        print_measurement(m);
        if m.imp == "ggml" {
            let ratios: Vec<String> =
                over_ggml(&results, m).iter().map(|(imp, r)| format!("{imp}/ggml time {r:.3}")).collect();
            if !ratios.is_empty() {
                println!("{:<25} {}\n", "", ratios.join(", "));
            }
        }
    }

    let out = out.unwrap_or_else(|| PathBuf::from(format!("bench-results/kernels/{}.json", meta.date.replace(':', ""))));
    let out = repo.join(out); // an absolute `out` replaces repo
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    }
    std::fs::write(&out, results_json(&meta, &results)).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    println!("GB/s counts weight + activation bytes read; \"weights only\" the weight bytes, which in");
    println!("the streamed set are all that come from RAM. Spreads are over all {PROCESSES} processes.");
    println!("results: {}", out.display());
}

fn usage_exit() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_of_odd_samples_is_order_independent() {
        let s = Summary::of(&[5.0, 1.0, 4.0, 2.0, 3.0]);
        assert_eq!((s.min, s.q1, s.median, s.q3, s.max), (1.0, 2.0, 3.0, 4.0, 5.0));
    }

    #[test]
    fn summary_quartiles_interpolate_like_numpy() {
        // numpy.percentile([1, 2, 3, 4], [25, 50, 75]) = [1.75, 2.5, 3.25]
        let s = Summary::of(&[4.0, 3.0, 2.0, 1.0]);
        assert_eq!((s.q1, s.median, s.q3), (1.75, 2.5, 3.25));
    }

    #[test]
    fn an_mxfp4_block_against_q8_0_reads_51_bytes() {
        // block_mxfp4 is 17 bytes, block_q8_0 34, both 32 elements.
        use pwl_kernels::ggml::{BlockMxfp4, BlockQ8_0};
        assert_eq!(bytes_per_block::<BlockMxfp4, BlockQ8_0>(), 51);
    }

    #[test]
    fn gb_per_s_is_bytes_per_nanosecond() {
        assert_eq!(gb_per_s(51, 25.5), 2.0);
        assert_eq!(gb_per_s(51, 51.0), 1.0);
    }

    fn sample_measurement(imp: &str) -> Measurement {
        Measurement {
            kernel: "mxfp4_q8_0".into(),
            imp: imp.into(),
            working_set: WorkingSet::Streamed,
            working_set_bytes: 1 << 26,
            row_blocks: 90,
            bytes_per_block: 51,
            weight_bytes_per_block: 17,
            samples: 3,
            ns_per_block: Summary { min: 10.2, q1: 17.0, median: 34.0, q3: 51.0, max: 102.0 },
            process_medians: (30.0, 40.5),
        }
    }

    #[test]
    fn results_file_is_one_json_object_with_a_line_per_measurement() {
        let meta = Meta {
            host: "ubuntu-macpro".into(),
            cpu_model: "Intel(R) Xeon(R) CPU E5645 @ 2.40GHz".into(),
            cpu: 23,
            governor: "schedutil".into(),
            processes: 5,
            git_sha: "0e865f3".into(),
            date: "2026-12-11T21:30:00Z".into(),
        };
        let json = results_json(&meta, &[sample_measurement("rust"), sample_measurement("ggml")]);
        // GB/s's quartiles come from the opposite ns quartiles: 51 / 51 = 1, 51 / 17 = 3.
        // Weight GB/s counts the 17 weight bytes only: 17 / 34 = 0.5.
        let row = |imp| {
            format!(
                r#"    {{"kernel": "mxfp4_q8_0", "impl": "{imp}", "working_set": "streamed", "working_set_bytes": 67108864, "row_blocks": 90, "bytes_per_block": 51, "weight_bytes_per_block": 17, "samples": 3, "ns_per_block": {{"median": 34, "q1": 17, "q3": 51, "min": 10.2, "max": 102}}, "process_medians": {{"min": 30, "max": 40.5}}, "gb_per_s": {{"median": 1.5, "q1": 1, "q3": 3}}, "weight_gb_per_s": 0.5}}"#
            )
        };
        let expected = format!(
            r#"{{
  "schema": "pwl-kernel-bench/1",
  "host": "ubuntu-macpro",
  "cpu_model": "Intel(R) Xeon(R) CPU E5645 @ 2.40GHz",
  "cpu": 23,
  "governor": "schedutil",
  "processes": 5,
  "git_sha": "0e865f3",
  "date": "2026-12-11T21:30:00Z",
  "results": [
{},
{}
  ]
}}
"#,
            row("rust"),
            row("ggml")
        );
        assert_eq!(json, expected);
    }

    #[test]
    fn samples_survive_the_trip_from_a_child_process() {
        let line = sample_line(&sample_measurement("ggml"), &[40.5, 41.25, 39.0]);
        let (m, ns) = parse_sample_line(&line).expect("a sample line");
        assert_eq!(
            (m.kernel.as_str(), m.imp.as_str(), m.working_set, m.working_set_bytes),
            ("mxfp4_q8_0", "ggml", WorkingSet::Streamed, 1 << 26)
        );
        assert_eq!((m.bytes_per_block, m.weight_bytes_per_block), (51, 17));
        assert_eq!(ns, [40.5, 41.25, 39.0]);
        assert!(parse_sample_line("mxfp4_q8_0   in-cache  rust  ns/block 40.1").is_none());
    }

    #[test]
    fn pooling_summarizes_all_processes_samples_per_measurement() {
        let (rust, ggml) = (sample_measurement("rust"), sample_measurement("ggml"));
        let first = [sample_line(&rust, &[1.0, 2.0]), sample_line(&ggml, &[10.0])];
        let second = [sample_line(&rust, &[3.0, 4.0]), sample_line(&ggml, &[20.0])];
        let pooled = pool([first.join("\n"), second.join("\n")].iter().map(String::as_str));
        assert_eq!(pooled.len(), 2);
        assert_eq!((pooled[0].imp.as_str(), pooled[0].samples, pooled[0].ns_per_block.median), ("rust", 4, 2.5));
        assert_eq!((pooled[1].imp.as_str(), pooled[1].samples, pooled[1].ns_per_block.median), ("ggml", 2, 15.0));
        assert_eq!((pooled[0].ns_per_block.min, pooled[0].ns_per_block.max), (1.0, 4.0));
        // Each process's own median, lowest and highest: rust's were 1.5 and 3.5.
        assert_eq!(pooled[0].process_medians, (1.5, 3.5));
        assert_eq!(pooled[1].process_medians, (10.0, 20.0));
    }

    #[test]
    fn every_implementation_takes_every_slot_equally_often() {
        let order = |n, i| (0..n).map(|slot| sample_order(n, i, slot)).collect::<Vec<_>>();
        assert_eq!(order(2, 0), [0, 1]);
        assert_eq!(order(2, 1), [1, 0]);
        assert_eq!(order(3, 0), [0, 1, 2]);
        assert_eq!(order(3, 1), [2, 1, 0]);
        for n in 1..=5 {
            let mut count = vec![vec![0; n]; n]; // [implementation][slot]
            for i in 0..2 * n {
                let o = order(n, i);
                let mut seen = o.clone();
                seen.sort();
                assert_eq!(seen, (0..n).collect::<Vec<_>>(), "sample {i} of {n}: {o:?}");
                for (slot, &j) in o.iter().enumerate() {
                    count[j][slot] += 1;
                }
            }
            assert!(count.iter().flatten().all(|&c| c == 2), "{n}: {count:?}");
        }
    }

    #[test]
    fn every_implementation_is_timed_relative_to_ggml() {
        let at = |imp, ws, median| Measurement {
            working_set: ws,
            ns_per_block: Summary { min: median, q1: median, median, q3: median, max: median },
            ..sample_measurement(imp)
        };
        let results = [
            at("rust", WorkingSet::InCache, 10.0),
            at("scalar", WorkingSet::InCache, 40.0),
            at("ggml", WorkingSet::InCache, 50.0),
            at("rust", WorkingSet::Streamed, 20.0),
            at("ggml", WorkingSet::Streamed, 40.0),
        ];
        assert_eq!(over_ggml(&results, &results[2]), [("rust", 0.2), ("scalar", 0.8)]);
        assert_eq!(over_ggml(&results, &results[4]), [("rust", 0.5)]);
    }

    #[test]
    fn utc_dates_are_iso_8601() {
        assert_eq!(utc_iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_iso8601(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_iso8601(1_700_000_000), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn json_strings_are_escaped() {
        assert_eq!(json_str("a\"b\\c\nd\u{1}"), r#""a\"b\\c\nd\u0001""#);
    }

    #[test]
    fn non_finite_numbers_are_null() {
        assert_eq!(json_num(f64::NAN), "null");
        assert_eq!(json_num(f64::INFINITY), "null");
        assert_eq!(json_num(1.5), "1.5");
    }
}
