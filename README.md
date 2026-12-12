# polaris-westmere-llm

Fast local LLM inference on a Mac Pro 5,1. It uses Westmere SSE kernels written in Rust and linked
into llama.cpp, plus Vulkan prefill on a Radeon RX 570 (Polaris). The goal is to serve a coding
agent (gpt-oss-20b, MXFP4) over the LAN with the best TTFT and tok/s that 2010-era hardware can
manage.

- Plan and roadmap: [`docs/plan.md`](docs/plan.md)
- Work tracking: GitHub Issues

## Building llama.cpp

llama.cpp is a git submodule at `third_party/llama.cpp`, pinned to the commit every benchmark was
taken on. Clone with `git clone --recurse-submodules`, or init it in an existing clone:

```sh
git submodule update --init
scripts/build-llama-stock.sh    # -> build/llama-stock/bin/llama-server
```

The script builds Vulkan plus an SSE4.2-only CPU backend and fails if any binary holds an
instruction Westmere can't run. `scripts/build-llama-stock.sh <llama.cpp dir> [build dir]` builds
another checkout instead (into `<dir>/build` by default).

## Rust toolchain

The kernel crate builds with stable Rust, and its tests and benchmarks have to run on the Westmere
host itself: the MacBook is arm64. On the Mac Pro, Rust is installed per user with rustup
(stable **1.100.1**, `x86_64-unknown-linux-gnu`, installed 2026-12-11):

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
source ~/.cargo/env
rustc --version
```

## Kernel crate

The Westmere kernels are a Rust crate, `kernels/` (`pwl-kernels`, no dependencies). It builds a
staticlib, `libpwl_kernels.a`, which the llama.cpp patch set links. Each kernel is exported over
the C ABI with the signature of the ggml-cpu slot it replaces (`kernels/include/pwl_kernels.h`):

| Export | Replaces | Signature |
|---|---|---|
| `pwl_vec_dot_mxfp4_q8_0` | `ggml_vec_dot_mxfp4_q8_0` | `ggml_vec_dot_t` |

`kernels/difftest/` (`pwl-difftest`) is test-only. Its `build.rs` compiles ggml's own quants
sources from the submodule (`ggml-cpu/quants.c`, `ggml-cpu/arch/x86/quants.c`,
`ggml-quants.c`) with the stock build's flags (`-O3 -msse4.2`, no AVX/FMA/F16C, no fast-math),
and the tests require the kernels to match those references bit for bit, on random and
edge-case blocks.

Build and test on the Mac Pro, from the repo root (init the submodule first). The tests compare
against ggml's x86 build, so `pwl-difftest` only builds for x86_64: `cargo` fails on the MacBook.

```sh
source ~/.cargo/env
cargo build --release
cargo test --release              # includes the differential tests
cargo clippy --release --all-targets
scripts/build-kernels.sh          # builds libpwl_kernels.a + Westmere guard over the crate's objects
```

`PWL_DIFFTEST_SEED=<u64> cargo test --release` reruns the differential tests on other random
data. A failure prints the seed and the first differing rows.

Adding a kernel needs no harness change: export it from `kernels/src/lib.rs` (plus its line in
`pwl_kernels.h`), declare its ggml reference in `kernels/difftest/src/ggml_ref.rs`, and add a test
in `kernels/difftest/tests/` that calls `check_vec_dot` or `check_quantize_row`. A new block type
also needs a `Block` impl (random blocks + edge cases) in `kernels/difftest/src/blocks.rs`.

When you sync a working copy from the MacBook, don't preserve mtimes (`rsync -rlp --checksum`,
not `rsync -a`). An older mtime on a changed file makes cargo keep a stale build.

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
