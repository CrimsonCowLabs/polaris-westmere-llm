# Phase 1: configuration wins

Same host, build and model as Phase 0 (`docs/bench/phase0.md`). Every A/B here is a replay
through `tools/config_ab.py`: a fresh server per config, generation capped at 8 tokens for
TTFT and cache reuse, then a short uncapped pass (first 3 requests) for decode, with VRAM
spill checked via amdgpu fdinfo.

## SWA cache mode with context compaction (#12)

Phase 0 found default SWA checkpoints beat `--swa-full` on a session that never compacted.
The plan expected `--swa-full` to win once OpenCode compacts, because compaction rewrites
the history, and the worry was that checkpoints would then force a full reprocess.

### The compaction session

It is an edited history built from real recorded requests with `tools/compact_session.py`,
shaped exactly like what OpenCode 1.19.6 sends when it compacts:

1. **Requests 1–10**: a real OpenCode 1.19.6 recording (title agent disabled, 9 tools), one
   turn in a scratch copy of `tools/` ("add a `--since N` option to `session_report.py` with
   a test"), growing from 11.3k to ~17.5k tokens.
2. **Request 11, OpenCode's summary request**: no tools, OpenCode's
   "context summarization agent" system prompt, and one user message holding the transcript
   of requests 1–10 (plus the turn's final reply and the next user message, "Now add a
   `--json` flag…") in OpenCode's `[User]:` / `[Assistant reasoning]:` /
   `[Assistant tool call]:` / `[Tool result]:` format, then its summary template. The
   summary text in request 12 is what gpt-oss-20b wrote for this request on the service.
3. **Request 12, the first agent request after compaction**: the same system prompt and
   tools, then `What did we do so far?`, the summary as the assistant's reply, and
   OpenCode's `Continue if you have next steps…` message. Every earlier turn is gone.
4. **Requests 13–24**: the conversation continues; each request appends the messages that
   Phase 0's requests 9–20 appended (real OpenCode tool calls and results).

The prompts and formats were read from the OpenCode 1.19.6 binary and checked against a
compaction request OpenCode really sent (a deny-all-permissions run with the context limit
lowered so the second turn auto-compacts; `tools/test_compact_session.py` pins that capture).
That run also showed the post-compaction shape above. OpenCode can keep the newest turns
verbatim after the summary (a "tail"); this session has none, which is what OpenCode sends
when it summarizes the whole history.

Verified programmatically: `tools/session_report.py` prints
`history rewrites: #12 (keeps 1 of 20 messages)`, i.e. request 12 shares only the system
prompt with request 10. Request 11 isn't an extension of request 10 either. The Phase 0
session reports `none`. The recordings contain prompt text and stay on the host.

### Results

**Compaction session** (24 requests):

| Config | TTFT median | p90 | max | total | cached | peak VRAM | peak GTT | decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| **checkpoints, `--n-cpu-moe 14`** | **8.2 s** | **15.9 s** | **65.9 s** | **279 s** | 91.2% | 7674 MiB | 1084 MiB | **4.56 tok/s** |
| `--swa-full`, `--n-cpu-moe 18` | 9.9 s | 30.4 s | 72.6 s | 366 s | 87.8% | 7782 MiB | 1331 MiB | 3.03 tok/s |

**Phase 0 session** (20 requests, no compaction):

| Config | TTFT median | p90 | max | total | cached | peak VRAM | peak GTT | decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| **checkpoints, `--n-cpu-moe 14`** | 10.6 s | **22.0 s** | **67.0 s** | **252 s** | 92.6% | 7688 MiB | 1091 MiB | **4.58 tok/s** |
| `--swa-full`, `--n-cpu-moe 18` | 10.1 s | 25.4 s | 72.6 s | 275 s | 92.6% | 7795 MiB | 1338 MiB | 3.71 tok/s |

Neither config spilled VRAM. "decode" is the median of the short uncapped pass.

Around the compaction (TTFT s / cached / new prompt tokens):

| Request | checkpoints | `--swa-full` |
|---|--:|--:|
| 10, last turn before | 9.0 / 15954 / 688 | 10.1 / 15951 / 691 |
| 11, summary request | 30.7 / 0 / 4957 | 30.4 / 59 / 4898 |
| 12, first turn after | **11.2 / 11277 / 355** | **72.6 / 0 / 11632** |
| 13 | 6.2 / 11635 / 131 | 6.8 / 11635 / 131 |

Findings:

1. **Checkpoints survive compaction.** This llama.cpp build (`0bc838c`) creates a context
   checkpoint at the start of the first user message (and near the end of every prompt), so
   after the rewrite the server restores the system prompt + tools (11.3k tokens) and
   prefills only the summary turn. The plan's fear (a full reprocess) didn't happen.
2. **`--swa-full` did the full reprocess instead.** Request 11 reused 59 tokens of the slot's
   prompt (the shared chat-template header), and request 12 then found nothing to reuse:
   cached 0, 11.6k tokens prefilled, 72.6 s. Under checkpoints request 11 reused nothing, and
   the previous agent prompt came back from the host-RAM cache (`--cache-ram`) for request 12.
   We didn't dig into the server's slot/cache-ram selection further: the observed behaviour
   is what the service would see.
3. The summary request itself is a fresh ~5k-token prefill in both configs (own system
   prompt, no tools), ~30 s.
4. `--swa-full` still costs 19–34% of decode: its extra ~1.5 GB of KV pushes 4 more
   expert layers to the CPU.

**Decision: keep default SWA checkpoints (`--n-cpu-moe 14`, no `--swa-full`).** They win on
both sessions. The `--ctx-checkpoints` follow-up only applied if checkpoints lost on the
compaction session alone, so it wasn't run; the default (32 per slot, 8192-token minimum
spacing) was enough here. The service config and `deploy/llama-server.env.example` are
unchanged.

## Small-batch prefill on warm turns (#13)

Phase 0 saw warm turns of 100–600 new tokens prefill at only 13–38 t/s. The guess was that
these batches fall below the GPU op-offload threshold, so the 14 expert layers on the CPU
run on the scalar MXFP4 path. **That guess was wrong.** The cause is a fixed cost per ubatch:
the CPU-resident experts are streamed over PCIe for every offloaded ubatch, and with the
default mmap load they are streamed from pageable memory.

### Controls at `0bc838c`

- **`GGML_OP_OFFLOAD_MIN_BATCH`** (env, Vulkan backend, default **32**;
  `ggml-vulkan.cpp` `ggml_backend_vk_device_offload_op`). This is the smallest batch at which
  an op on host-resident weights runs on the GPU. For `MUL_MAT_ID` the batch is the token
  count (`ne[2]`), so 100–600-token turns were already offloaded.
- **`--no-op-offload`** (`-nopo 1` in llama-bench): host-weight ops stay on the CPU at every
  batch size.
- **`--load-mode none`** (no mmap). With mmap, the expert weights overridden to the CPU are
  `CPU_Mapped` (pageable file pages), and llama-server warns
  "tensor overrides to CPU are used with mmap enabled - consider using --load-mode none".
  Without mmap they load into a **pinned `Vulkan_Host` buffer** (6249 MiB), which the GPU
  can stream from directly.
- llama-server always runs **the last 4 tokens of a prompt as their own batch**, so it can
  checkpoint just before the end (`server-context.cpp`, `checkpoint_offsets = {4 + n_ubatch, 4}`).
  It also breaks a batch at the last user message. With the default threshold, that 4-token
  tail runs on the CPU on every turn.

### Prefill t/s vs batch size

`bench/phase1/prefill-sweep.sh` runs llama-bench with the service's split
(`-ngl 99 -ncmoe 14 -t 12 -b 2048 -ub 2048`). Each pN is a single ubatch of N tokens, with
3 reps and the service stopped. `tools/prefill_sweep.py` builds the table.
"min 1" is `GGML_OP_OFFLOAD_MIN_BATCH=1`, which forces offload at every size.

| batch | CPU (`-nopo 1`) | mmap, min 32 (before) | mmap, min 1 | `-lm none`, min 32 | `-lm none`, min 1 |
|--:|--:|--:|--:|--:|--:|
| 1 | **4.7** | (CPU) | 1.9 | (CPU) | 4.2 |
| 4 | 5.5 | (CPU) | 3.6 | (CPU) | **7.6** |
| 8 | 5.8 | 5.6 | 6.3 | 5.6 | **13.2** |
| 12 | 5.7 | (CPU) | 7.0 | (CPU) | **12.8** |
| 16 | 5.8 | 5.7 | 8.2 | 5.7 | **15.1** |
| 24 | 5.9 | (CPU) | 11.2 | (CPU) | **20.7** |
| 32 | 6.0 | 13.1 | 13.7 | 24.3 | **25.6** |
| 64 | 6.1 | 23.1 | = min 32 | **42.3** | = min 32 |
| 128 | 6.1 | 40.7 | = min 32 | **72.7** | = min 32 |
| 256 | 6.2 | 70.6 | = min 32 | **119.8** | = min 32 |
| 512 | 6.2 | 121.7 | = min 32 | **192.8** | = min 32 |
| 1024 | 6.2 | 187.2 | = min 32 | **260.1** | = min 32 |

Stddev is ≤ 2.3 t/s everywhere (≤ 0.9 below 256). "(CPU)" marks sizes below the threshold:
they run the CPU path. `GGML_OP_OFFLOAD_MIN_BATCH=128` was also measured. It matched the
CPU column below 128 and the default column from 128 up, which confirms the env var works.

- **The CPU path is flat at ~6 t/s**: ~0.17 s per token for 14 expert layers on scalar MXFP4.
- **An offloaded ubatch costs a fixed ~2.3 s with mmap** (32 tokens take 2.4 s, 128 take 3.1 s),
  because the CPU experts are copied over PCIe 2.0 from pageable memory. **Pinned
  (`-lm none`) halves that to ~1.2 s** (32 tokens: 1.25 s). The large-batch gain follows:
  pp1024 rises from 187 to 260 t/s.
- **Crossover (offload beats the CPU from here up): batch 8 with mmap, batch 4 with
  `-lm none`.** The default threshold of 32 is too high either way. Batch 1 (decode) stays
  faster on the CPU, so a threshold of 4 doesn't touch decode.
- Decode is unchanged: tg64 is 4.40 ± 0.26 with mmap and 4.34 ± 0.39 with `-lm none`.

### Warm-turn TTFT on the recorded session

This is the Phase 0 session (20 requests) through `tools/config_ab.py`, with the decode pass
on the first 3 requests. `GGML_OP_OFFLOAD_MIN_BATCH` is an environment variable, not a
flag, so for the third row it was appended to the env file for that run only.
"Warm" = requests that reused a cached prefix (`cache_n > 0`; 18 of 20), and
`tools/session_report.py` now prints them as a `warm turns` line.

| Config | warm TTFT median | warm total | TTFT median | p90 | max (cold) | total | peak VRAM | peak GTT | decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| mmap, min 32 (before) | 9.1 s | 179 s | 10.0 s | 22.0 s | 67.0 s | 259 s | 7688 MiB | 1091 MiB | 4.37 tok/s |
| `--load-mode none` | 7.8 s | 144 s | 8.7 s | 18.6 s | 56.0 s | 209 s | 7699 MiB | 7206 MiB | 4.22 tok/s |
| **`--load-mode none`, `GGML_OP_OFFLOAD_MIN_BATCH=4`** | **6.9 s** | **138 s** | **7.5 s** | **18.4 s** | **56.0 s** | **202 s** | 7699 MiB | 7206 MiB | 4.24 tok/s |

Small warm turns (TTFT s; rows 3 and 5 are tool-call-only, with no TTFT):

| Request (new tokens) | before | `-lm none` | `-lm none`, min 4 |
|---|--:|--:|--:|
| 6 (119) | 10.0 | 8.4 | **5.2** |
| 9 (130) | 5.8 | 4.1 | **3.9** |
| 13 (240) | 6.6 | 5.0 | **4.7** |
| 14 (168) | 6.2 | 4.5 | **4.3** |
| 15 (198) | 6.6 | 4.7 | **4.4** |
| 16 (176) | 6.3 | **4.6** | 5.0 |

None of the configs spilled VRAM (amdgpu fdinfo). The peak-GTT jump is the pinned 6.2 GB
`Vulkan_Host` buffer, which amdgpu accounts as GTT, so it isn't a spill. The cold first turn
also gains (67 → 56 s). The uncapped decode pass is only 3 requests, and its 3% dip is
within noise: llama-bench tg64 above shows no difference, and the capped pass's per-request
decode medians are 4.72, 4.74 and 4.55 tok/s.

**Decision: add `--load-mode none` to `LLAMA_ARGS` and set `GGML_OP_OFFLOAD_MIN_BATCH=4` in
the env file.** Warm-turn TTFT median drops from 9.1 to 6.9 s (−24%) and session TTFT total
drops 22%. 120-token tool results now take ~4–5 s instead of ~6–10 s. Both are configuration
changes, so no code is needed. The cost is 6.2 GB of pinned (unswappable) RAM, which is fine
on a 128 GB host, and the unit already sets `LimitMEMLOCK=infinity`. The remaining floor is
the ~1.2 s per offloaded ubatch of PCIe streaming plus the CPU path's ~0.17 s/token. That
floor is where Phase 3 and Phase 7 can help: faster CPU expert kernels raise the crossover,
and with it the right threshold. Re-measure the threshold with `prefill-sweep.sh` after Phase 3.
