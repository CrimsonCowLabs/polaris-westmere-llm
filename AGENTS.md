# polaris-westmere-llm

Making a 2010 Mac Pro 5,1 (2× Xeon E5645 Westmere, 128 GB DDR3, Radeon RX 570 Polaris) run a local
coding-agent LLM (gpt-oss-20b MXFP4 via llama.cpp) as fast as the hardware allows.
Prefill/TTFT matters most, then decode tok/s.

The plan, decisions, roadmap, and llama.cpp findings are in `docs/plan.md`. Read it before you start work.

## Ground rules

- **Westmere has SSE4.2/SSSE3 only: no AVX, AVX2, FMA or F16C.** Any CPU code path that
  assumes them is dead on this machine.
- The GPU is Polaris (gfx803): Vulkan (RADV) only, no ROCm.
- Kernels are Rust: `std::arch` intrinsics plus `#[target_feature]`, on stable Rust, behind a C ABI.
  Keep them 1:1 portable to C so they can be upstreamed.
- llama.cpp is a pinned git submodule plus a small patch set. Upgrade it deliberately and rerun the
  benchmarks when you do.
- Every kernel ships with differential tests against ggml's scalar reference, a microbenchmark, and
  a KL-divergence gate. A change can't ship without a passing KL gate.
- Each roadmap phase is gated on benchmark data. If the numbers say a different order is better,
  reorder the phases.
- Commits must be GPG-signed. The repo's local git config already sets this up.

## Agent skills

### Issue tracker

Issues live in GitHub Issues on `CrimsonCowLabs/polaris-westmere-llm` (use the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the default five labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root, created as needed. See `docs/agents/domain.md`.
