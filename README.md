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

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
