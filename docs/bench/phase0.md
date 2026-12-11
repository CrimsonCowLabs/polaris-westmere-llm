# Phase 0: install + baseline

Measured 2026-12-10 on the Mac Pro 5,1 (2× Xeon E5645, 128 GB DDR3-1333, RX 570 8 GB),
Ubuntu 26.04.1, kernel 7.0.0-48, Mesa 26.2.4 RADV, GCC 15.2. llama.cpp at `0bc838c`,
built with `scripts/build-llama-stock.sh`. Model: `ggml-org/gpt-oss-20b-GGUF`
`gpt-oss-20b-MXFP4.gguf` (sha256 `27cd6c43…ae35901`, 11.27 GiB).

## Setup gotchas (fixed in scripts)

- **`GGML_BMI2` defaults to ON** even with `GGML_NATIVE=OFF`; Westmere has no BMI2, so
  every binary SIGILLs in `ggml_cpu_init` (`shlx`). The plan's flag list was incomplete. The build
  script now sets `GGML_BMI2=OFF`, then disassembles every built binary and fails if any
  VEX/EVEX, BMI1/2 or ymm/zmm instruction is present. (`tzcnt` is allowed: it runs as `bsf`.
  miniaudio's FLAC decoder in `libmtmd` is allowlisted: it checks CPUID before `lzcnt`.)
- The Vulkan build also needs `spirv-headers` (and `glslc`).
- RADV only enumerates the GPU if the user is in the `render` group. Otherwise llama.cpp
  silently gets `llvmpipe` only.

## Memory bandwidth (STREAM, `bench/phase0/stream.sh`)

| Run | Threads | Copy MB/s | Triad MB/s |
|---|--:|--:|--:|
| whole machine | 24 | 23 424 | 21 414 |
| whole machine, 1 per core | 12 | 24 433 | 21 478 |
| socket 0 only | 6 | 14 226 | 12 627 |
| socket 1 only | 6 | 14 218 | 12 618 |
| socket 0 + HT | 12 | 13 630 | 12 566 |

**~21.5 GB/s total, ~12.6 GB/s per socket**, about half the plan's 40–45 GB/s estimate.
Likely causes: 4 DIMMs per CPU on 3 channels (unbalanced interleave) and no NUMA
locality (firmware exposes no SRAT, so pages aren't socket-local). HT adds nothing.
The decode ceiling for CPU-resident experts is therefore ≈ 21 GB/s ÷ ~1.9 GB/token ≈ **11 tok/s**,
not 15–20.

## llama-bench

`-t 12`, MXFP4, f16 KV, flash-attn auto.

**Expert split (`-ngl 99 --n-cpu-moe N`), pp512 / tg64, ub 512:**

| N (CPU MoE layers) | pp512 t/s | tg64 t/s |
|--:|--:|--:|
| 24 (all experts on CPU) | 90.8 | 2.91 |
| 16 | 114.2 | 4.26 |
| 12 | 131.4 | 5.50 |
| 10 | 141.5 | 6.71 |
| 8 | **37.7** (VRAM spill) | 7.73 |

**ubatch at pp4096:** N=10: ub 512 → 136, ub 1024 → 198, **ub 2048 → 253 t/s**.
CPU-resident experts are streamed over PCIe 2.0 per ubatch, so larger ubatches amortize it.
N=9 is erratic (37 t/s at ub 1024): peak VRAM 7979/8192 MiB plus 2.4 GB in GTT.

**CPU reference (`-ngl 0`):** tg64 **2.81 tok/s** at `-t 12`, 2.48 at `-t 24`. That is ~25% of
the bandwidth ceiling, so the scalar MXFP4 vec_dot is compute-bound. This is the target for Phase 3.
(pp512 at `-ngl 0` is 81.6 t/s, but that still uses the GPU through op offload.)

**`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT`:** no effect (pp512 131.8 vs 131.5, tg64 5.38 vs 5.51,
within noise). RADV on Polaris exposes `VK_KHR_shader_integer_dot_product` with nothing
accelerated, and llama.cpp already reports `int dot: 0`. The plan's concern doesn't apply at this
commit.

## Server fit (64k context)

`-c 65536 -ub 2048 --parallel 1`, f16 KV, default SWA (checkpoints). 10k-token prompt:

| N | VRAM need (model + KV + compute) | peak VRAM | prefill t/s | decode t/s |
|--:|---|--:|--:|--:|
| 12 | 6095 + 1590 + 692 = 8377 > 8115 free | 7783 + 1.8 GB GTT | **29** | 5.27 |
| 13 | 5691 + 1590 + 692 = 7973 | 8062 | 196 | 5.12 |
| 14 | 5287 + 1590 + 692 = 7568 | 7656 | 191 | 4.78 |

Overcommitting VRAM doesn't fail. It silently spills to GTT and prefill drops **6–7×**.
The service runs **N=14** for ~500 MiB headroom. N=13 is a Phase 1 candidate.
KV: full-attention layers 1536 MiB + SWA 54 MiB. `--swa-full` would grow the SWA part
to ~1.5 GB, i.e. roughly 3 more expert layers pushed to CPU.

Also logged by the server: with experts overridden to CPU, it suggests `--load-mode none`
(no mmap). That's a Phase 1 item.

## Headline: recorded OpenCode session

OpenCode 1.19.6 on the MacBook → Tailscale → `tools/recproxy.py` → llama-server (service config
above, N=14). Two-turn agentic task in a scratch copy of `tools/` ("add a `--max-records`
option with a test", then "update the docstring and rerun tests"). 20 requests, ~35 min
wall-clock. The recording (with full request bodies, so it may contain prompt text) stays on the
host under `bench-results/` and is not committed.

| # | TTFT s | cached | new prompt | prefill t/s | gen tok | decode t/s |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 12.3 | 0 | 648 | 56 | 209 | 4.10 |
| 2 | 128.6 | 0 | 11625 | 176 | 42 | 4.90 |
| 3 | – | 0 | 11738 | 175 | 81 | 4.76 |
| 4 | 14.6 | 11738 | 1885 | 136 | 33 | 4.93 |
| 5 | – | 13633 | 92 | 21 | 64 | 4.88 |
| 6 | 10.0 | 13725 | 119 | 13 | 190 | 4.68 |
| 7 | 21.3 | 13954 | 2285 | 111 | 1400 | 4.51 |
| 8 | 5.9 | 17530 | 125 | 26 | 118 | 4.20 |
| 9 | 5.6 | 17669 | 120 | 25 | 134 | 4.27 |
| 10 | 8.8 | 17844 | 590 | 73 | 318 | 4.48 |
| 11 | 6.6 | 18590 | 182 | 35 | 103 | 3.54 |
| 12 | 8.6 | 18795 | 555 | 71 | 226 | 4.10 |
| 13 | 6.2 | 19387 | 207 | 38 | 152 | 4.08 |
| 14 | 6.1 | 19610 | 156 | 29 | 186 | 3.49 |
| 15 | 5.8 | 19828 | 140 | 28 | 164 | 4.64 |
| 16 | 6.0 | 20003 | 145 | 28 | 941 | 4.67 |
| 17 | 8.5 | 20623 | 482 | 63 | 130 | 4.82 |
| 18 | 14.9 | 21156 | 1406 | 101 | 1793 | 4.58 |
| 19 | 15.4 | 22979 | 1395 | 96 | 792 | 4.54 |
| 20 | 6.0 | 25055 | 130 | 25 | 1066 | 4.80 |

**Baseline: warm-turn TTFT median 8.5 s; cold first turn 128.6 s; decode median 4.56 tok/s.**
(Rows 3 and 5 are pure tool-call turns. The proxy that recorded them predates the fix that counts
`tool_calls` deltas as tokens, so it has no client TTFT for them. Server timings are unaffected.)

Findings:

1. **Cold start = 11.6k-token system prompt + tools ≈ 66 s of prefill**, plus ~60 s of
   **queueing**: OpenCode fires its title-generation request at the same moment as the first
   turn, and with `--parallel 1` the agent turn waits for the title to finish decoding (row 1).
   **Fixed in #10:** `deploy/opencode.json` disables OpenCode's title agent. See
   "First turn vs title generation" below.
2. **Small-batch prefill is slow: 13–38 t/s for 100–200-token follow-ups**, so even a tiny
   tool result costs ~5–6 s TTFT. Below the GPU op-offload batch threshold, the CPU-resident
   experts go through the scalar MXFP4 path. Phase 3/4 kernels should help warm TTFT, not only
   decode. **Corrected in #13:** batches of 32+ tokens were already offloaded. The cost is a
   fixed PCIe stream of the CPU experts per ubatch, which `--load-mode none` halves
   (`docs/bench/phase1.md`).
3. **Prompt cache invalidated at midnight UTC.** Row 3 reprocessed everything (`cache_n = 0`,
   the server picked its slot by LRU, not by LCP). The gpt-oss template renders
   `Current date: YYYY-MM-DD` in the first ~30 tokens, and the host runs on UTC. Every session
   alive at 00:00 UTC (16:00 Pacific) loses its whole cache once. **Mitigated 2026-12-10:** the host
   timezone is now America/Los_Angeles, so the miss happens at local midnight. **Fixed in #11:**
   the service now renders with a pinned date. See "Pinned chat-template date" below.
4. Decode stays at 4.2–4.9 tok/s up to 25k context; generation dominates wall-clock.

## `--swa-full` vs SWA checkpoints (`bench/phase0/swa-ab.sh`)

Replay of the recorded session above, with generation capped at 8 tokens, on a freshly restarted
server per config:

| Config | TTFT median | max | total | decode |
|---|--:|--:|--:|--:|
| checkpoints, `--n-cpu-moe 14` | 10.6 s | 67.0 s | **252 s** | **4.88 tok/s** |
| `--swa-full`, `--n-cpu-moe 18` | 10.0 s | 71.8 s | 272 s | 3.83 tok/s |

**Checkpoints win on this session.** `--swa-full`'s extra ~1.5 GB of KV pushes 4 more expert layers
to the CPU, which costs ~22% of decode. This session never compacted its context, though, and
compaction is the case `--swa-full` was expected to win. #12 measured a compacting session:
checkpoints win there too (`docs/bench/phase1.md`). The service keeps checkpoints.

## First turn vs title generation (#10)

Live `opencode run` sessions (OpenCode 1.19.6, one turn, scratch copy of `tools/`, through
`tools/recproxy.py`), each on a freshly restarted server. "Wait" is the first agent turn's TTFT
minus its own server prefill time (`prompt_ms`); `tools/session_report.py` prints it as the
`first turn` line.

| Config | title request | first-turn TTFT | prefill | wait | turn decode | peak VRAM | spill |
|---|---|--:|--:|--:|--:|--:|---|
| Phase 0 recording (`--parallel 1`, title on) | 12.3 s TTFT, 209 tok | 128.6 s | 66.1 s | 62.6 s (+95%) | 4.90 tok/s | – | – |
| `--parallel 1`, title on (before) | 11.9 s TTFT, 95 tok | 97.7 s | 65.5 s | 32.1 s (+49%) | 4.72 tok/s | – | – |
| **`--parallel 1`, `agent.title.disable`** (chosen) | none | **66.7 s** | 65.9 s | **0.8 s (+1%)** | 4.64 tok/s | – | – |
| `--parallel 2 --kv-unified`, title on | concurrent | 73.9 s | 67.6 s | 6.3 s (+9%) | 2.46 tok/s | 7661 MiB | none |

Before the fix the wait is the title request's whole prefill + decode, so it scales with
however long a title the model writes (32–63 s seen).

`--parallel 2 --kv-unified` keeps `-c 65536` as one shared pool, and `/slots` reports
`n_ctx` 65536 for each slot, so the agent keeps its 64k and nothing spills (amdgpu fdinfo shows
no VRAM buffer placed in GTT). It still loses: the title decodes alongside the agent's prefill and
first tokens. That slows the prefill itself (67.6 s vs 65.9 s), so the first-turn TTFT is 7.2 s
(11%) above the chosen config even though "wait" shows only 6.3 s, and the agent decodes at half
speed while the title runs.
(`opencode run` aborts the title request when the turn ends; the TUI would let it finish.)
Without `--kv-unified`, two slots split `-c` and the agent would get 32k.

The title request is the only tool-less request in the 20-request Phase 0 session, so no other
hidden OpenCode agent (summary, compaction) queued ahead of a later turn there. A session that
compacts would send one; that is #12's territory.

Chosen: disable the title agent; the service stays at `--parallel 1`. The cost is that sessions
keep OpenCode's default title instead of a generated one.

## Pinned chat-template date (#11)

The stock gpt-oss template renders `"Current date: " + strftime_now("%Y-%m-%d")` (llama.cpp's
`strftime_now` reads the clock at every render, in local time), with no kwarg to override it. So
the first request after midnight shares only ~20 tokens with the cache.
`deploy/gpt-oss-pinned-date.jinja` is the GGUF's own template (byte-identical to llama.cpp's
`models/templates/openai-gpt-oss-120b.jinja`). It differs in two places: a comment line, and
the date line, which reads `current_date` when it's defined and otherwise falls back to
`strftime_now`. The service sets
`--chat-template-kwargs '{"current_date":"…"}'`, and a client may override that per request.
llama.cpp applies its gpt-oss `{%- if false %}` workaround to override templates too, and
`/props` reports the same `chat_template_caps` for both templates.

Checked with `tools/template_check.py` (a fixed request with tools, a tool call and its result,
`reasoning_effort: high`) against CPU-only llama-servers on loopback under libfaketime clocks:

| Servers (clock) | Verdict |
|---|---|
| stock 2026-12-10 vs stock 2026-12-11 | date-only (the bug) |
| pinned 2026-12-10 vs pinned 2027-03-01 | **byte-identical** |
| stock 2026-12-10 vs pinned (pinned to 2026-12-10) | **byte-identical** |
| stock 2026-12-11 vs pinned 2027-03-01 | date-only |
| systemd service with the pinned config vs pinned side server | byte-identical |

All 20 recorded Phase 0 requests (real OpenCode system prompt and tools, 2.8–101k chars)
give the same three verdicts.

Replay of the Phase 0 session through `tools/config_ab.py` (generation capped at 8 tokens,
fresh server per config):

| Config | TTFT median | p90 | max | total | cached | peak VRAM | peak GTT |
|---|--:|--:|--:|--:|--:|--:|--:|
| stock template | 10.6 s | 22.0 s | 67.0 s | 252 s | 92.6% | 7687 MiB | 1084 MiB |
| pinned date | 10.6 s | 22.0 s | 66.9 s | 252 s | 92.6% | 7687 MiB | 1084 MiB |

No regression. Per-request `cache_n` matches stock to within 4 tokens.

Gotcha: write the JSON single-quoted in `LLAMA_ARGS`. systemd substitutes `${LLAMA_ARGS}`
into the unit's `sh -c` script, so a bare `{"current_date":…}` reaches llama-server as
`{current_date:…}`, and the server exits with a JSON parse error.
