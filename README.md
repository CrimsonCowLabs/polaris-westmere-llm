# polaris-westmere-llm

Fast local LLM inference on a Mac Pro 5,1. It uses Westmere SSE kernels written in Rust and linked
into llama.cpp, plus Vulkan prefill on a Radeon RX 570 (Polaris). The goal is to serve a coding
agent (gpt-oss-20b, MXFP4) over the LAN with the best TTFT and tok/s that 2010-era hardware can
manage.

- Plan and roadmap: [`docs/plan.md`](docs/plan.md)
- Work tracking: GitHub Issues

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
