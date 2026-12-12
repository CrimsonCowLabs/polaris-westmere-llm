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

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
