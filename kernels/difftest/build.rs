//! Compiles ggml's scalar reference from the pinned submodule (third_party/llama.cpp) with
//! the float-relevant flags of the stock Westmere build (scripts/build-llama-stock.sh), and
//! links it into this test crate as libggml_ref.a.
//!
//! The sources are whole files, so every vec_dot / quantize_row reference in them is linked:
//! a new kernel's test only has to declare its reference in src/ggml_ref.rs.

use std::path::{Path, PathBuf};
use std::process::Command;

/// ggml sources compiled as they are, unmodified.
const GGML_SOURCES: &[&str] = &[
    "ggml/src/ggml-cpu/quants.c",          // *_generic references
    "ggml/src/ggml-cpu/arch/x86/quants.c", // the x86 functions the stock build dispatches
    "ggml/src/ggml-quants.c",              // quantize_row_*_ref, called by both
];

/// The stock build's compile flags for these files (ninja -t commands in build/llama-stock),
/// minus warnings, -fopenmp, -fvisibility and the shared-library defines, none of which
/// change code generation for them. Notably: -O3, SSE4.2, no AVX/FMA/F16C, no -ffast-math,
/// so there is no FMA to contract into and float operations keep ggml's order.
const CFLAGS: &[&str] = &[
    "-O3",
    "-msse4.2",
    "-std=gnu11",
    "-fPIC",
    "-DNDEBUG",
    "-D_GNU_SOURCE",
    "-D_XOPEN_SOURCE=600",
    "-DGGML_SSE42",
];

fn main() {
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    assert!(
        target_arch == "x86_64",
        "pwl-difftest compares against ggml's x86 build and only builds for x86_64 (got {target_arch})"
    );

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo = manifest.join("../..").canonicalize().unwrap();
    let llama = repo.join("third_party/llama.cpp");
    assert!(
        llama.join("ggml/src/ggml-cpu/quants.c").is_file(),
        "no llama.cpp source in {}: run 'git submodule update --init' in {}",
        llama.display(),
        repo.display()
    );
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    let includes = [
        llama.join("ggml/include"),
        llama.join("ggml/src"),
        llama.join("ggml/src/ggml-cpu"),
        repo.join("kernels/include"),
    ];

    let shim = manifest.join("csrc/ggml_ref_shim.c");
    let mut sources: Vec<PathBuf> = GGML_SOURCES.iter().map(|s| llama.join(s)).collect();
    sources.push(shim.clone());

    let mut objects = Vec::new();
    for (i, src) in sources.iter().enumerate() {
        let obj = out.join(format!("{i}-{}.o", src.file_stem().unwrap().to_str().unwrap()));
        let mut cmd = Command::new("cc");
        cmd.args(CFLAGS);
        if *src == shim {
            // The shim's check that pwl_kernels.h fits ggml's slots must fail the build with
            // any GCC, not only 14+, where this is an error by default.
            cmd.arg("-Werror=incompatible-pointer-types");
        }
        for inc in &includes {
            cmd.arg("-I").arg(inc);
        }
        cmd.arg("-c").arg(src).arg("-o").arg(&obj);
        run(&mut cmd);
        objects.push(obj);
    }

    let lib = out.join("libggml_ref.a");
    let _ = std::fs::remove_file(&lib);
    run(Command::new("ar").arg("crs").arg(&lib).args(&objects));

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ggml_ref");
    println!("cargo:rustc-link-lib=m");
    for src in &sources {
        rerun_if_changed(src);
    }
    for dir in &includes {
        rerun_if_changed(dir); // cargo scans a directory recursively
    }
}

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?} failed: {status}");
}

fn rerun_if_changed(p: &Path) {
    println!("cargo:rerun-if-changed={}", p.display());
}
