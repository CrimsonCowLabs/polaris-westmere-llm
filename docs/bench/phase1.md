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

## CPU runtime flags: threads, pinning, NUMA, mmap (#14)

Baseline: the #13 service config, i.e. the Phase 0 args plus `--load-mode none`, with
`GGML_OP_OFFLOAD_MIN_BATCH=4` in the env file (`tools/config_ab.py --config-env` sets it per
config). The chat-template flags from #11 don't affect speed and weren't on the host.
CPU topology (`lscpu -e`): 2 sockets × 6 cores × 2 HT. CPUs 0–11 are the 12 physical cores
(even = socket 0, odd = socket 1), and 12–23 are their hyperthread siblings.

### Threads and pinning

`bench/phase1/cpu-sweep.sh` runs llama-bench (5 reps, service stopped), and
`tools/config_ab.py` replays the Phase 0 session (20 requests, decode pass on the first 3).
"Warm" is the `warm turns` line of `tools/session_report.py` (18 requests with `cache_n > 0`).

| Setting | warm TTFT median | warm total | TTFT total | replay decode | llama-bench tg64 |
|---|--:|--:|--:|--:|--:|
| `-t 6` | 7.2 s | 150 s | 214 s | 2.63 tok/s | 2.68 ± 0.03 |
| `-t 6 -C 0x555 --cpu-strict 1` (socket 0 only) | – | – | – | – | 2.50 ± 0.00 |
| `-t 8` | 7.1 s | 141 s | 205 s | 3.26 tok/s | 3.28 ± 0.03 |
| `-t 12` (before) | 6.9 s | 139 s | 203 s | 4.09 tok/s | 4.57 ± 0.03 |
| `-t 12`, repeat | 7.0 s | 138 s | 202 s | 4.19 tok/s | 4.06 ± 0.32, 4.14 ± 0.31 |
| `-t 16` | – | – | – | – | 2.85 ± 0.01 |
| `-t 24` | 7.0 s | 141 s | 205 s | 3.55 tok/s | 3.68 ± 0.09 |
| `-t 24 -C 0xffffff --cpu-strict 1` | – | – | – | – | 3.69 ± 0.04 |
| `-t 12 -tb 24` | 7.3 s | 139 s | 203 s | 4.36 tok/s | – |
| **`-t 12 -C 0xfff --cpu-strict 1`** | **6.9 s** | **137 s** | **201 s** | **4.45 tok/s** | 4.48 ± 0.07 |
| `-t 12 --numa distribute` | 7.0 s | 139 s | 202 s | 4.04 tok/s | 3.75 ± 0.38; 4.30 ± 0.16, 3.81 ± 0.49 |

The second and third llama-bench figures for `-t 12` and `--numa` come from a later recheck
that interleaved the two (plain, numa, plain, numa). Prefill doesn't depend on any of these
flags: llama-bench pp4/pp32/pp128 is 7.4–8.1 / 25.2–25.9 / 71.1–72.5 t/s in every row,
because with `GGML_OP_OFFLOAD_MIN_BATCH=4` every batch of 4+ tokens runs on the GPU. None of
the replays spilled VRAM.

Pinning tiebreak: a live server on the session's first 3 requests, decode pass only,
interleaved u1 p1 u2 p2 u3 p3 (`bench-results/pin-ab`). Per-request decode t/s:

| Round | unpinned `-t 12` | pinned `-t 12 -C 0xfff --cpu-strict 1` |
|---|--:|--:|
| 1 | 3.86 / 4.48 / 4.23 | 4.26 / 4.53 / 4.52 |
| 2 | 3.82 / 4.57 / 4.06 | 4.31 / 4.57 / 4.50 |
| 3 | 3.93 / 4.54 / 4.25 | 4.43 / 4.65 / 4.64 |
| median | 4.23 | **4.52** |

Findings:

1. **12 threads, one per physical core, is the best count.** Decode is memory-bound on 12
   cores. With 6 or 8 threads, cores sit idle. With 16, some threads share a core with
   another and the step waits on the slowest (2.85 tok/s). With 24, every core is shared
   (3.6–3.7). Socket 0 alone with 6 pinned threads (2.50) is no faster than 6 unpinned:
   there is no locality to gain (next item).
2. **Unpinned `-t 12` is a lottery.** The scheduler sometimes puts two compute threads on
   one core's HT siblings. llama-bench gave 4.57 ± 0.03 in the sweep but 4.06 ± 0.32 and
   4.14 ± 0.31 in the recheck. Under the server, which has its own HTTP and driver threads,
   long generations ran at 3.8–3.9 tok/s. **Pinning one thread per core
   (`-C 0xfff --cpu-strict 1`) removes the variance**: 4.48 ± 0.07 in llama-bench, and
   +7% median decode, and +12% on the long first generation (4.33 vs 3.87 tok/s mean),
   winning every interleaved round. Warm-turn
   TTFT doesn't change (6.9 s).
3. **`-tb 24` doesn't help.** Batch threads only run batches of under 4 tokens on the CPU
   now. Its 4.36 replay decode is within the unpinned spread, and decode uses `-t`, not `-tb`.
4. **`--numa distribute` is a no-op here.** `numactl -H` and `lscpu` show one node with all
   24 CPUs (the firmware exposes no SRAT, Phase 0). Every NUMA path in ggml at `0bc838c`
   (thread affinity, disabled chunking, `MADV_RANDOM` on the mapping) is gated on
   `ggml_is_numa()`, which is `n_nodes > 1`. The numbers agree: it lands inside the unpinned
   `-t 12` spread on both llama-bench and the replay. Real NUMA placement needs the firmware
   to describe the nodes (Phase 5, #6).

### Load time and memory with and without mmap

`bench/phase1/load-mem.sh`: standalone llama-server with the service flags (`-t 12`,
`GGML_OP_OFFLOAD_MIN_BATCH=4`), timed from start to `/health` 200, then one 16-token
completion, then `/proc/PID/status` and `/proc/meminfo`. "cold" drops the page cache first
(model on the HDD). 2 reps each; the reps agreed within 0.5 s and 60 MiB.

| `--load-mode` | load, cold | load, warm | peak RSS (VmHWM) | RssFile after | MemAvailable drop | GTT rise | VmLck / VmPin |
|---|--:|--:|--:|--:|--:|--:|--:|
| `mmap` (default) | 56.4 s | 6.6 s | 11 755 MiB | 6 714 MiB | 1.1–1.2 GiB | 963 MiB | 0 / 0 |
| **`none`** | **49.2 s** | 8.5 s | 212 MiB | 83 MiB | 6.6–6.8 GiB | 6 605 MiB | 0 / 0 |

- **mmap's big RSS is file pages.** The whole 13 GB file is touched through the mapping
  (VmHWM 11.5 GiB), and the CPU experts stay mapped (RssFile 6.7 GiB). They are reclaimable
  page cache, so MemAvailable drops only ~1.2 GiB.
- **`--load-mode none` holds 6.6 GiB of pinned memory that RSS doesn't show.** The CPU
  experts live in the driver's pinned `Vulkan_Host` buffer, which counts as GTT, not as
  process RSS (212 MiB). It is not reclaimable, as the 6.6–6.8 GiB MemAvailable drop shows.
  On this 124 GiB host, with `--cache-ram` capped at 32 GiB, that leaves ~80 GiB free. It's
  not a problem.
- VmLck is 0: the buffer is pinned by amdgpu, not by `mlock`. The standalone runs worked
  under the shell's 8 MiB `ulimit -l`, so the unit's `LimitMEMLOCK=infinity` isn't what
  allows it.
- **A cold first load is 7 s faster without mmap** (49 vs 56 s: one sequential read instead
  of page faults). A warm restart is 2 s slower (8.5 vs 6.6 s: the experts are copied into
  the pinned buffer instead of being mapped). Both are negligible for a service.

This confirms #13's choice of `--load-mode none`: no RSS or pinned-memory pressure, and
first-load time improves.

**Decision: keep `-t 12` and pin it, one thread per physical core:
`-t 12 -C 0xfff --cpu-strict 1`.** Decode is +7% median and stops dipping to
3.8 tok/s, warm-turn TTFT is unchanged, and it's a pure runtime flag. The mask is
host-specific: it assumes CPUs 0–11 are distinct physical cores (`lscpu -e`). No
`--numa` (a no-op with one node), no `-tb`, and `--load-mode none` stays.

## Freeing VRAM for more expert layers on the GPU (#15)

Each expert layer moved from the CPU to the GPU raised decode by ~0.3–0.6 tok/s in Phase 0,
and one layer's experts take 404 MiB of VRAM. The levers are the KV cache type (q8_0 halves
the 1.5 GiB of f16 KV), the ubatch (the compute buffer scales with it) and `--n-cpu-moe`.
Baseline: the #14 service config (`deploy/llama-server.env.example`) without the two
chat-template flags (no effect on speed or memory; the template file isn't on the host), with
`GGML_OP_OFFLOAD_MIN_BATCH=4`. The same applies to every config below.

### KV cache type: KL divergence vs f16 KV

Flash attention is already on: `-fa auto` resolves to enabled on Vulkan/Polaris at `0bc838c`
("Flash Attention enabled" in the server log), so quantizing V needs no `-fa` change, and K-only
and V-only were measured as well. Stock `llama-perplexity` with
`-b 2048 -ub 512 -ngl 99 --n-cpu-moe 16 -t 12 -C 0xfff --cpu-strict 1 --load-mode none`
(the KV type is the only difference between runs). f16-KV logits were saved with
`--kl-divergence-base`, then each variant ran `--kl-divergence`; `tools/kld_report.py` builds the
table and applies the gate.

Corpora:
- **Code** (the gate corpus): llama.cpp's own `src/*.cpp` and `src/*.h` at `0bc838c`,
  concatenated in `git ls-files` order (5.25 MB). 8k context, 10 chunks; the second 4k
  tokens of each chunk are scored (41k tokens). f16 PPL 2.53.
- **wikitext-2 test**: `wikitext-2-raw-v1.zip` from the URL in llama.cpp's
  `scripts/get-wikitext-2.sh` (extracted with Python's `zipfile`, as the host has no `unzip`).
  4k context, 16 chunks. gpt-oss is a chat model and scores raw wikitext badly, and worse as
  the context grows (PPL ~200–540 at 512 tokens, 1488 at 4k, ~26 000 at 8k, the same with
  flash attention on or off). Its top-1 and PPL figures are noisy even for the control,
  so it's reported for reference only.

Code corpus, vs f16 KV:

| KV | mean KLD | 99% KLD | max KLD | same top p | PPL(Q)/PPL(base) | gate |
|---|--:|--:|--:|--:|--:|---|
| f16, repeat run | 0.000000 | 0.0000 | 0.000 | 100.00% | 1.0000 | pass |
| f16, `-fa off` (control) | 0.0083 ± 0.0006 | 0.126 | 8.58 | 98.88 ± 0.05% | 0.9981 ± 0.0009 | pass |
| **q8_0 K + V** | **0.0342 ± 0.0014** | 0.810 | 14.88 | **97.03 ± 0.08%** | **1.0135 ± 0.0019** | **fail** |
| q8_0 K, f16 V | 0.0332 ± 0.0014 | 0.793 | 12.81 | 97.19 ± 0.08% | 1.0120 ± 0.0019 | fail |
| f16 K, q8_0 V | 0.0174 ± 0.0009 | 0.349 | 8.38 | 98.04 ± 0.07% | 0.9960 ± 0.0013 | fail (KLD) |

wikitext-2 (reference): q8_0 K + V gives mean KLD 0.0345 ± 0.0008, same top p 89.96%, and a
PPL ratio of 1.0140. The `-fa off` control gives 0.0085, 96.30% and 1.0093.

- The runs are deterministic (the repeat gives KLD 0 to within the uint16 log-prob storage),
  so every non-zero KLD is the variant's own numerics.
- **q8_0 KV loses quality on this model.** The median token barely moves (median KLD
  0.0001), but the tail does: 1% of tokens have KLD > 0.8, and the top-1 prediction changes
  on 3% of them, four times as far from f16 as the flash-attention control. Most of the damage
  comes from K. V alone does half as much, but it's still twice the control.
- **The gate, and how it was set.** Before any run, the gate was set at mean KLD ≤ 0.005,
  same top p ≥ 97% and PPL ratio ≤ 1.005, from llama.cpp's published KLD for near-lossless
  weight quants (q6_K). The first control, f16 KV with flash attention off, failed it:
  mean KLD 0.0083. Swapping the attention kernel is a change we already ship (`-fa auto`),
  so a gate it fails sits below this setup's noise floor. The gate was recalibrated to
  just past that control: **mean KLD ≤ 0.01, same top p ≥ 98%, PPL ratio ≤ 1.005, on the
  code corpus** (`tools/kld_report.py` `GATE`, plan Decisions). q8_0 fails both versions,
  in all three variants, so the recalibration doesn't change the outcome.

**KV stays f16.**

### VRAM fit: ubatch × `--n-cpu-moe`

`bench/phase1/vram-fit.sh` starts a standalone server per config, reads the device line of
the VRAM breakdown llama-server logs once loaded (model + KV + compute), then prefills one
16k-token prompt cold (`cache_prompt: false`) while sampling device VRAM and GTT (amdgpu sysfs)
and the server's fdinfo gap (`amd-requested-vram` − `drm-memory-vram`).

| config | model + KV + compute (MiB) | peak VRAM | GTT growth | fdinfo gap | prefill t/s | fits |
|---|--:|--:|--:|--:|--:|---|
| f16, ub 2048, n 14 (before) | 5286 + 1590 + 692 | 7679 | 3 | 0 | 197.7 | yes |
| f16, ub 2048, n 13 | 5691 + 1590 + 692 | 8084 | 4 | 0 | 200.1 | at 16k only (spills by 61k, below) |
| f16, ub 2048, n 12 | 6095 + 1590 + 692 | 7798 | 3 | **692** | 29.1 | spill |
| f16, ub 1024, n 13 | 5691 + 1566 + 411 | 7778 | 3 | 0 | 176.6 | yes |
| f16, ub 1024, n 12 | 6095 + 1566 + 411 | 8162 | 35 | 32 | 135.6 | spill (marginal) |
| f16, ub 1024, n 11 | 6500 + 1566 + 411 | 8162 | 35 | 443 | 25.7 | spill |
| f16, ub 512, n 12 | 6095 + 1554 + 272 | 8032 | 3 | 0 | 142.2 | yes |
| f16, ub 512, n 11 | 6500 + 1554 + 272 | 8165 | 35 | 304 | 23.3 | spill |
| q8_0, ub 2048, n 12 | 6095 + 845 + 692 | 7745 | 2 | 0 | 201.1 | yes (fails KL gate) |
| q8_0, ub 1024, n 11 | 6500 + 832 + 411 | 7856 | 2 | 0 | 182.2 | yes (fails KL gate) |

- The device has 8192 MiB, and ~77 MiB is in use before the server starts. At this 16k
  depth, model + KV + compute of 7973 MiB (n 13, ub 2048) fits, and 8072 MiB (n 12, ub 1024)
  spills. Deeper contexts need more (next sections).
- Halving the ubatch frees 305 MiB (2048 → 1024: compute 281, SWA KV padding 24) and then
  151 MiB (→ 512). Each step is less than one expert layer (404 MiB). At 16k, ub 1024 fits
  nothing ub 2048 doesn't (both fit n 13 and spill at n 12). ub 512 is the only way to
  reach n 12 with f16, and it costs 29% of cold prefill speed.
- q8_0 would have fit n 12 at ub 2048 (and n 11 at ub 1024), but it fails the KL gate.

### Spill detection with `--load-mode none`

With the CPU experts in a pinned `Vulkan_Host` buffer, GTT starts at 5.2–6.6 GiB, so peak GTT
says nothing about spills. `tools/config_ab.py` now also records the GTT level 2 s after
`/health` and the growth above it ("GTT growth" column).

- **The fdinfo gap is the check that works.** It flags every spill above: 692 MiB for
  f16 / ub 2048 / n 12, which prefills at 29 t/s, and 32 MiB for the marginal ub 1024 / n 12.
  It is 0 for every config that fits.
- **GTT growth during a replay is not a spill signal.** Over the Phase 0 replay, every
  config grew GTT by the same ~594 MiB, the fitting n 14 baseline included, with a 0 MiB
  fdinfo gap. The buffers were requested as GTT, most likely host-side copies for the
  prompt cache: the single-prompt screen above, with the cache off, grew 2–4 MiB. A spill
  that exists from load doesn't grow GTT either (f16 / ub 2048 / n 12: +3 MiB, gap 692 MiB).
- So `config_ab.py` uses the fdinfo gap whenever amdgpu reports it, and falls back to GTT
  growth (> 16 MiB) only without it.
- Confirmed through the harness: f16 / ub 2048 / `--n-cpu-moe 12` on the session's first 2
  requests is flagged with "692 MiB of VRAM buffers placed in GTT", and its cold
  9.6k-token first turn takes 34.1 s.

### Full-session A/B, round 1

`tools/config_ab.py` on the Phase 0 session (20 requests, decode pass on the first 3), every
config with `GGML_OP_OFFLOAD_MIN_BATCH=4`. The two candidates are the configs that fit
one or two more layers in the 16k screen:

| Config | TTFT median | p90 | max | total | warm median | warm total | peak VRAM | fdinfo gap | decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `--n-cpu-moe 14` (before) | 7.4 s | 18.4 s | 56.0 s | 201 s | 6.9 s | 136.9 s | 7699 MiB | 0 | 4.66 tok/s |
| `--n-cpu-moe 13` | 7.2 s | 18.1 s | 55.0 s | 197 s | 6.7 s | 134.3 s | 8104 MiB | 0 | 4.89 tok/s |
| `--n-cpu-moe 12 -ub 512` | 8.3 s | 21.7 s | 77.3 s | 245 s | 7.9 s | 158.7 s | 8097 MiB | 0 | 5.30 tok/s |

Uncapped decode per request (first 3 requests; t/s):

| Request | before | n 13 | n 12, ub 512 |
|--:|--:|--:|--:|
| 1 | 4.44 | 4.75 | 5.12 |
| 2 | 4.66 | 4.99 | 5.36 |
| 3 | 4.70 | 4.89 | 5.30 |

- None of them spilled over the session: the fdinfo gap stayed at 0 across the whole replay.
  GTT grew 594 MiB in all three, as explained above.
- `--n-cpu-moe 13` (ub 2048) gave +5% decode at no TTFT cost, and looked like the winner.
  It isn't: it spills and crashes near full context (next section).
- `--n-cpu-moe 12 -ub 512` gives +14% decode but loses TTFT, which comes first: warm
  median +1.0 s, total +22%, and the cold first turn 56 → 77 s. Each 2k-token chunk now takes
  4 ubatches, and each ubatch streams the CPU experts over PCIe.

### Near-full context: VRAM keeps growing with depth

The session only reaches ~18k tokens, and the screen above used 16k. Because the service runs
at 64k, `vram-fit.sh` was also run with `PROMPT_TOKENS=56000`, one cold prefill of 60 845
tokens:

| config | peak VRAM, 16k prompt | peak VRAM, 61k prompt | fdinfo gap | result |
|---|--:|--:|--:|---|
| f16, ub 2048, n 14 (before) | 7679 | 7766 | 0 | completes, 103.7 t/s |
| f16, ub 2048, n 13 | 8084 | 8104 | **56** | **llama-server aborts at ~27k tokens** |
| f16, ub 1024, n 13 | 7778 | 7956 | 0 | completes, 96.8 t/s |

- Peak VRAM rises another 90–180 MiB between 16k and 61k of context. The KV cache and compute
  buffers are allocated up front, so this is something llama.cpp allocates later.
- n 13 at ub 2048 had ~90 MiB of headroom at 16k, but it overcommits as the context grows.
  llama-server then aborts with `GGML_ASSERT(id >= 0 && id < n_expert) failed` in
  `llama_context::sched_copy_experts`: the router's expert ids come back corrupt once buffers
  spill (fdinfo gap 56 MiB at the time). The same prompt runs cleanly on n 14 and on n 13 at
  ub 1024, so the abort is induced by the spill. It is not a bug that hits the shipped config.
- **The shipped config (n 14, ub 2048) is safe at near-full context**: 0 fdinfo gap, and
  peak VRAM 7766 MiB.
- So a config has to be checked at near-full context, not just against the session.
  `PROMPT_TOKENS=56000 bench/phase1/vram-fit.sh` is the check. 60k tokens of this text is
  65 955 tokens, over the 64k context.

### Full-session A/B, round 2: `--n-cpu-moe 13 -ub 1024`

The only one-more-layer f16 config that survives 61k:

| Config | TTFT median | p90 | max | total | warm median | warm total | peak VRAM | fdinfo gap | decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **`--n-cpu-moe 14` (before)** | 7.5 s | **18.5 s** | **56.0 s** | **201 s** | 6.9 s | **137.2 s** | 7699 MiB | 0 | 4.57 tok/s |
| `--n-cpu-moe 13 -ub 1024` | 7.2 s | 19.2 s | 63.0 s | 211 s | 6.7 s | 140.6 s | 7799 MiB | 0 | 4.88 tok/s |

Uncapped decode per request: before 4.43 / 4.63 / 4.57, n 13 ub 1024 4.75 / 4.98 / 4.88 t/s.

- +7% decode, ahead on every request, and the warm median is 0.2 s lower.
- TTFT is worse where it adds up: session total +5% (201 → 211 s), warm total +2.5%, and the
  cold first turn 56 → 63 s. A 2k-token chunk takes two ubatches, each paying the PCIe
  stream of the CPU experts (cold 16k prefill 197.7 → 176.6 t/s in the screen).
- No spill, again (fdinfo gap 0, GTT +594 MiB as in every replay).

**Decision: no change. Keep `--n-cpu-moe 14`, f16 KV, `-ub 2048`.**
- q8_0 KV would free one or two layers, but it fails the KL gate (K especially).
- The one-more-layer config that fits at ub 2048 (n 13) spills and crashes near full context.
- The one that fits at 64k (n 13, ub 1024) costs 5% of session TTFT for 7% of decode, and
  TTFT comes first.
- Measured trade-off for #16 to weigh: **`--n-cpu-moe 13 -ub 1024`: decode +7%
  (4.57 → 4.88 tok/s), session TTFT +5% (201 → 211 s), cold turn +7 s.**

`deploy/llama-server.env.example` is unchanged.

## Phase 1 roll-up (#16)

The winners of #10–#15 together, checked for interactions (the VRAM, slot and offload settings
compete for the same 8 GB), A/B'd against the Phase 0 service config, and then measured live.

### The combined config

`deploy/llama-server.env.example` plus `deploy/opencode.json`, as on `main`:

| Setting | From | Change vs Phase 0 |
|---|---|---|
| OpenCode `agent.title.disable` | #10 | the first turn no longer queues behind the title request |
| `--chat-template-file …/gpt-oss-pinned-date.jinja --chat-template-kwargs '{"current_date":"…"}'` | #11 | the cache survives midnight |
| default SWA checkpoints, no `--swa-full` | #12 | none |
| `--load-mode none` + `GGML_OP_OFFLOAD_MIN_BATCH=4` | #13 | pinned CPU experts, offload from batch 4 |
| `-t 12 -C 0xfff --cpu-strict 1` | #14 | one decode thread pinned per physical core |
| `--n-cpu-moe 14`, f16 KV, `-ub 2048` | #15 | none (see the n13/ub1024 decision below) |

### Interaction checks

- **Near-full context.** `PROMPT_TOKENS=56000 bench/phase1/vram-fit.sh` ran with the combined
  flags, template included (from a scratch copy of `deploy/`). It prefilled one cold 60 845-token
  prompt at 103.6 t/s, with peak VRAM 7766 MiB, fdinfo gap 0 and GTT growth 3 MiB. The load
  breakdown was 5286 + 1590 + 692 MiB, the same as #15's n 14 row. The template flags change
  nothing about memory.
- **No spill over either full replay.** The fdinfo gap stayed at 0 MiB for every config in both
  A/Bs below. Under `--load-mode none`, GTT grew 594 MiB (Phase 0 session) and 393 MiB
  (compaction session). That is the prompt-cache growth #15 explained, and the n 13 config
  grew by the same amount.
- **The template works through systemd with the rest of the flags.** For the A/B the harness
  wrote the combined `LLAMA_ARGS` into the env file, with the quoted kwargs JSON, and systemd
  started it. While the service ran it, `tools/template_check.py` rendered its fixture through
  the service twice: `PASS: identical`, sha256 `55db96f1…`, `Current date: 2026-12-10` on a host
  whose clock said 2026-12-11. That is the same render as #11's pinned and stock-on-2026-12-10
  servers. `/props` reports the pinned template, and the standalone server's
  `example_format` shows the pinned date too.
- **Cache reuse is unchanged.** Both sessions keep the same cached share (92.6% / 91.2%) under
  all three configs. Checkpoints still survive compaction with the other flags on: request 12
  restores 11 277 tokens (TTFT 6.5 s; it was 11.2 s under the Phase 0 config).

### Harness A/B: Phase 0 service config vs combined Phase 1 config

`tools/config_ab.py --decode-pass --decode-requests 3`. A fresh service per config,
generation capped at 8 tokens for TTFT, then an uncapped pass on the first 3 requests for
decode.
- `phase0` is the host's live Phase 0 `LLAMA_ARGS`, with no offload env line.
- `phase1` is the example's `LLAMA_ARGS` with the template path pointing at the scratch copy,
  plus `--config-env phase1=GGML_OP_OFFLOAD_MIN_BATCH=4`.
- `n13/ub1024` is `phase1` with `--n-cpu-moe 13 -ub 1024`.

"Warm" and "cold" come from `tools/session_report.py` on each capped replay. Warm turns are the
requests with `cache_n > 0`; cold is the first agent turn. The recorded sessions replay agent
requests only, so no cold turn waits for a title request: `wait` is 0.7–0.8 s in every row.

**Phase 0 session** (20 requests):

| Config | TTFT median | p90 | max = cold | total | warm median | warm total | peak VRAM | fdinfo gap | decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `phase0` | 10.6 s | 22.0 s | 67.0 s | 252 s | 9.6 s | 172.9 s | 7688 MiB | 0 | 4.27 tok/s |
| **`phase1`** | **7.4 s** | **18.3 s** | **56.1 s** | **201 s** | 6.9 s | **137.4 s** | 7699 MiB | 0 | 4.65 tok/s |
| `n13/ub1024` | 7.3 s | 19.2 s | 63.0 s | 211 s | 6.7 s | 140.4 s | 7799 MiB | 0 | 4.76 tok/s |

**Compaction session** (24 requests, #12):

| Config | TTFT median | p90 | max = cold | total | warm median | warm total | peak VRAM | fdinfo gap | decode |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `phase0` | 8.2 s | 16.0 s | 65.9 s | 278 s | 8.1 s | 181.3 s | 7674 MiB | 0 | 4.52 tok/s |
| **`phase1`** | **6.0 s** | **14.2 s** | **54.7 s** | **220 s** | 5.4 s | **141.6 s** | 7686 MiB | 0 | 4.53 tok/s |
| `n13/ub1024` | 5.9 s | 15.2 s | 61.9 s | 231 s | 5.2 s | 143.5 s | 7786 MiB | 0 | 4.98 tok/s |

Around the compaction (TTFT s / cached / new prompt tokens):

| Request | `phase0` | `phase1` | `n13/ub1024` |
|---|--:|--:|--:|
| 10, last turn before | 9.1 / 15951 / 691 | 7.1 / 15951 / 691 | 6.9 / 15951 / 691 |
| 11, summary request | 30.6 / 0 / 4957 | 24.0 / 0 / 4957 | 26.0 / 0 / 4957 |
| 12, first turn after | 11.2 / 11277 / 355 | **6.5** / 11277 / 355 | 6.2 / 11277 / 355 |
| 13 | 5.5 / 11635 / 131 | 3.7 / 11635 / 131 | 3.5 / 11635 / 131 |

Uncapped decode per request (first 3 requests, t/s):

| Session | `phase0` | `phase1` | `n13/ub1024` |
|---|--:|--:|--:|
| Phase 0 | 4.27 / 4.78 / 3.61 | 4.43 / 4.66 / 4.65 | 4.76 / 4.75 / 4.98 |
| compaction | 4.78 / 4.25 / 4.52 | 4.47 / 4.53 / 4.53 | 5.00 / 4.98 / 4.97 |

- **The combined config wins on TTFT everywhere, with no bad interaction.**
  - Session TTFT: −20% on the Phase 0 session (252 → 201 s), −21% on the compaction session
    (278 → 220 s).
  - Warm median: 9.6 → 6.9 s and 8.1 → 5.4 s.
  - Cold turn: 11 s faster in both (67.0 → 56.1 s, 65.9 → 54.7 s).
  - Summary request: 22% faster (30.6 → 24.0 s).
- **The gains are what #13 and #14 measured on their own.** #13 + #14 alone gave 201–202 s of
  session TTFT and a 6.9 s warm median on the Phase 0 session. The template, title and
  checkpoint settings add no cost.
- **Decode doesn't regress.** Phase 1 holds 4.4–4.7 tok/s on every request. The unpinned
  Phase 0 config dips to 3.6 (request 3), which is the variance #14 removed. Its medians
  (4.27 / 4.52) come from a 3-request sample.

### Decision: `--n-cpu-moe 13 -ub 1024`? No, keep n 14 / ub 2048

#15 left this trade-off to the roll-up. Measured again here, on top of the full combined config
and on both sessions:

| vs `phase1` | Phase 0 session | compaction session |
|---|--:|--:|
| decode (3-request median) | +2% (4.65 → 4.76) | +10% (4.53 → 4.98) |
| session TTFT total | +5% (201 → 211 s) | +5% (220 → 231 s) |
| cold first turn | +6.9 s (56.1 → 63.0) | +7.2 s (54.7 → 61.9) |
| summary request | – | +2.0 s (24.0 → 26.0) |
| warm median | −0.2 s | −0.2 s |

Peak VRAM at 61k (#15) rises from 7766 to 7956 MiB.

**Decision: stay on `--n-cpu-moe 14 -ub 2048`.**
- TTFT comes first, and n 13 / ub 1024 loses it where it adds up. Every new session's cold turn
  is 7 s slower, and so is every long prefill (summary requests, big tool results): a 2k-token
  chunk takes two ubatches, and each one streams the CPU experts over PCIe. The 0.2 s gain in
  the warm median is smaller than the loss on any single long turn.
- The decode gain is real (+7% in #15, +2–10% here). But at ~4.7 tok/s it saves only ~10 s on a
  1000-token reply, about what one cold turn loses.
- n 14 also keeps 190 MiB more VRAM headroom at near-full context. A spill near 64k is a crash,
  not just a slowdown (#15).
- **Revisit when the cost per ubatch changes.** Phase 7 (#8) may make the PCIe stream cheaper,
  and Phase 3 (#4) kernels shrink the decode gain from each layer moved to the GPU. Rerun this
  A/B and `PROMPT_TOKENS=56000 bench/phase1/vram-fit.sh` then. #43 did, after Phase 3
  (`docs/bench/phase3.md`): the decision stands.

`deploy/llama-server.env.example` is unchanged: it is the combined Phase 1 config.

### Live session

A person records this session by following `docs/bench/phase1-live.md`, with the same task as
Phase 0:
- the OpenCode TUI, in a scratch copy of `tools/` at `0dbd319`;
- two turns: "add `--max-records` with a test", then "update the docstring and rerun the tests";
- through `tools/recproxy.py` to the service running the combined config.

Recorded 2026-12-11 with OpenCode 1.19.6 on the MacBook, through `tools/recproxy.py` on the host,
to the service running the combined config. Turn 1 is requests 1–27 and turn 2 is 28–31. All 31
requests completed: no client aborts, upstream failures or HTTP errors. The fdinfo gap after the
session was 0 MiB.

`python3 tools/session_report.py bench-results/sessions/phase1-live.jsonl`:

| # | TTFT s | cached | new prompt | prefill t/s | gen tok | decode t/s |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 56.7 | 0 | 11692 | 209 | 43 | 4.60 |
| 2 | 2.9 | 11714 | 39 | 18 | 40 | 4.51 |
| 3 | 3.2 | 11772 | 75 | 31 | 49 | 4.53 |
| 4 | 12.5 | 11858 | 1813 | 155 | 50 | 4.61 |
| 5 | 18.0 | 13683 | 2352 | 136 | 820 | 4.61 |
| 6 | 3.4 | 16783 | 88 | 34 | 75 | 4.61 |
| 7 | 6.3 | 16910 | 523 | 95 | 81 | 4.61 |
| 8 | 3.4 | 17452 | 78 | 30 | 102 | 4.59 |
| 9 | 3.7 | 17596 | 107 | 37 | 52 | 4.57 |
| 10 | 5.8 | 17717 | 456 | 91 | 172 | 4.60 |
| 11 | 3.5 | 18268 | 93 | 34 | 141 | 4.61 |
| 12 | 3.9 | 18386 | 136 | 44 | 92 | 4.61 |
| 13 | 5.0 | 18577 | 312 | 74 | 113 | 4.61 |
| 14 | 3.9 | 18909 | 113 | 37 | 154 | 4.61 |
| 15 | 3.6 | 19092 | 100 | 36 | 158 | 4.60 |
| 16 | 3.6 | 19292 | 82 | 29 | 628 | 4.61 |
| 17 | 6.8 | 19455 | 566 | 94 | 119 | 4.62 |
| 18 | 9.1 | 20104 | 882 | 107 | 177 | 4.60 |
| 19 | 3.4 | 21112 | 67 | 26 | 122 | 4.60 |
| 20 | 3.8 | 21237 | 99 | 33 | 91 | 4.58 |
| 21 | 3.9 | 21368 | 101 | 33 | 131 | 4.61 |
| 22 | 4.9 | 21564 | 257 | 63 | 313 | 4.60 |
| 23 | 3.8 | 22045 | 108 | 36 | 1227 | 4.60 |
| 24 | 8.5 | 23340 | 722 | 95 | 56 | 4.60 |
| 25 | 5.3 | 24082 | 287 | 65 | 152 | 4.60 |
| 26 | 3.6 | 24466 | 74 | 27 | 45 | 4.60 |
| 27 | 3.5 | 24555 | 67 | 25 | 56 | 4.60 |
| 28 | 123.7 | 0 | 21374 | 176 | 74 | 4.57 |
| 29 | 6.5 | 21408 | 481 | 84 | 564 | 4.60 |
| 30 | 5.6 | 22127 | 344 | 73 | 42 | 4.56 |
| 31 | 3.5 | 22480 | 67 | 26 | 36 | 4.58 |

```text
requests 31 · TTFT median 3.9 s, max 123.7 s, total 335 s · decode median 4.60 tok/s
warm turns 29: TTFT median 3.9 s, total 154.6 s · new tokens median 108 · prefill median 37.1 t/s
first turn #1: TTFT 56.7 s, prefill 55.9 s, wait 0.8 s (+1%)
history rewrites: none
```

**Turn 2 re-prefills the whole prompt (#23).** Request 28, the first of turn 2, reused 0 cached
tokens. It re-prefilled 21 374 tokens in 123.7 s, 37% of the session's total TTFT.
- OpenCode resent the history unchanged: request 27's messages are a prefix of request 28's.
- The gpt-oss chat template stops rendering an earlier tool call's reasoning once a final answer
  follows it, and turn 1 ended with one. The rendered prompt therefore changes from turn 1's
  first assistant message (about 11.7k tokens) onward and shrinks from about 24.6k to 21.4k
  tokens.
- llama-server had no checkpoint it could reuse.

Phase 0's recording didn't show this, because its turn 1 had not ended with a final answer when
turn 2 began. Any multi-turn session will pay it, once per user turn after a finished turn. #23
tracks the checkpoint and template options.

#### Root cause: the checkpoint count cap evicts turn 1's early checkpoints (#32)

**Reproduced in a replay.** `tools/config_ab.py` replayed the live recording on the Phase 1
config plus `-lv 4` (trace logging), with `--journal` to keep the service log, and
`tools/checkpoint_log.py` read the checkpoint lifecycle out of that log:

```sh
python3 tools/config_ab.py --session bench-results/sessions/phase1-live.jsonl \
    --config 'phase1-trace=-lv 4' --journal --out bench-results/issue32
python3 tools/checkpoint_log.py bench-results/issue32/journal-phase1-trace.log
```

Request 28 reused 0 tokens and re-prefilled 21 374 in 123.1 s (live: 123.7 s). The other
requests reused the cache as they did live. Their cached counts differ after a long live reply,
because the replay caps generation at 8 tokens and the next request prefills the reply instead
(request 6: 16 042 cached vs 16 783 live). The checkpoints that matter were created and evicted
at the same positions and in the same requests as in the live journal (table below). Session
TTFT 360 s, peak VRAM 7697 MiB, no spill. The raw journal holds prompt text and stays on the
host; only these numbers are kept.

**Divergence point: token 11 692**, the end of request 1's prompt, where turn 1's first
assistant message starts. Tokenizing the rendered prompts gives the same number: request 28
shares exactly request 1's 11 692 tokens with request 27, and nothing after them.

**How checkpoints are made** (`server-context.cpp` at `0bc838c`). A request creates one:
- before each prompt batch that is near the end of the prompt (less than a ubatch left), starts a
  user message, or starts more than `--checkpoint-min-step` (8192) past the last checkpoint. A
  short warm request is a single such batch, so it checkpoints where its uncached part starts
  (the cached prefix it resumed from). A cold or long prefill doesn't get one at its start;
- 4 tokens before the end of its prompt, and 2048 before the end
  (`min(n_batch, 4 + n_ubatch)` with `-b 2048 -ub 2048`) if it prefills more than that;
- at a user-message start, if it is the last user message or more than the min-step past the
  last checkpoint.

Each is 3.0 MiB (the SWA layers' KV, about 2.3k positions), held in host RAM. Before adding
one, `create_checkpoint()` does two things, in this order:
1. **Thinning** ("erasing context checkpoint too close to a later one", trace level): it keeps
   the current request's own checkpoints, the oldest checkpoint, every checkpoint within
   `--checkpoint-min-step` of the current position, and, further back, one per min-step span.
   Turn 1 spans only 11.7k → 24.6k tokens, so almost everything is "within 8192 of now" and
   thinning drops little.
2. **The count cap** ("erasing old context checkpoint", warning level): while 32
   (`--ctx-checkpoints`) are held, it erases the **front** of the list, the oldest. It doesn't
   spare the oldest checkpoint that thinning keeps.

Turn 1's requests are short (median ~185 new tokens in the replay) and each adds two
checkpoints, so 32 checkpoints cover only the last ~6k tokens of the session. The cap was first
hit at request 16, and from then on every request evicted the oldest one or two. Selected
requests (all 31 are in `phase1-turn2-checkpoints.md`):

| Request | cached | created (n_tokens) | removed (n_tokens, why) | held after: count, span |
|--:|--:|---|---|---|
| 1 | 0 | 9644, 11627, 11688 | – | 3: 9644–11688 |
| 15 | 19026 | 19026, 19188 | – | 31: 9644–19188 |
| 16 | 19198 | 19198, 19370 | 9644 cap | 32: 11627–19370 |
| 17 | 19377 | 19377, 20017 | 11627 cap; 11699, 11749, 11756 thinned | 30: 11688–20017 |
| 18 | 20024 | 20024, 20982 | 11843, 11854 thinned | 30: 11688–20982 |
| 19 | 20989 | 20989, 21175 | – | 32: 11688–21175 |
| 20 | 21183 | 21183, 21332 | **11688 cap**, 13667 cap | 32: 13987–21332 |
| 21–27 | | two each | the two oldest each (cap) | 32: 18367–24618 after 27 |
| 28 | **0** | 11627, 19326, 21345, 21370 | all 32 invalidated | 4: 11627–21370 |

Checkpoints that ever sat at or before the divergence point (token 11 692):

| n_tokens | created in | evicted in | live journal |
|--:|--:|---|---|
| 9644 | request 1 (2048 before its end) | request 16 (cap) | request 16 |
| 11627 | request 1 (its user message) | request 17 (cap) | request 17 |
| 11688 | request 1 (4 before its end) | request 20 (cap) | request 20 |

When request 28 arrived, the slot held 32 checkpoints from 18 367 to 24 618, all past the
divergence point. `get_reuse()` found none it could use, so the server re-prefilled from 0
("forcing full prompt re-processing") and dropped all 32 as invalidated. The 11 688 checkpoint
alone would have kept about 11 687 tokens (pos_max 11 687 ≤ 11 692, pos_min 9384 below the reuse
threshold 11 566), leaving ~9.7k to prefill instead of 21.4k. `--cache-ram` didn't help
either: it holds states of other prompts, and none of them was a closer match.

**The working explanation in #32 holds, with corrections:**
- Confirmed: the count cap (32) evicts the oldest checkpoint first, and that removed every
  checkpoint at or before the divergence point during turn 1 (requests 16, 17 and 20, the same
  in the live journal). No checkpoint at or before 11 692 was left.
- Corrected: a short request checkpoints where its uncached part starts and 4 tokens before its
  end (plus 2048 before the end for a long prefill). User-message starts only count for the last
  user message or past the min-step.
- Corrected: the live journal's evictions at 15–18k are the later ones. The ones that mattered
  were at 9644, 11 627 and 11 688, also in the live journal.
- Added: `--checkpoint-min-step` thinning keeps the oldest checkpoint on purpose, but the cap
  runs after it and evicts that one anyway. With short agent requests the cap, not thinning,
  decides what survives.

For #33: the checkpoint at the end of request 1 has to survive a whole turn. Here a turn of
27 requests created 55 checkpoints. Settings to measure, by request 28's TTFT:
- `--ctx-checkpoints 64` or 128: keeps all of turn 1 here, at 3 MiB per checkpoint in host
  RAM (192 or 384 MiB). A long enough turn still evicts it.
- `--checkpoint-min-step` 1024–2048: thinning should keep the held count under the cap. It
  keeps the oldest checkpoint (9644, 2048 tokens before request 1's end), but not necessarily
  11 688, so turn 2 might resume from 9644 rather than 11 688. Not measured yet.
- Both together.

**vs the Phase 0 baseline.** The live columns compare one recording with another, but
generation lengths differ between live sessions. The replay columns are the like-for-like check.

| Metric | Phase 0 live | Phase 1 live | Phase 0 config, replay | Phase 1 config, replay |
|---|--:|--:|--:|--:|
| TTFT median, all requests | 8.5 s | 3.9 s | 10.6 s | 7.4 s |
| warm-turn TTFT median (`warm turns`, `cache_n > 0`) | 7.5 s | 3.9 s | 9.6 s | 6.9 s |
| cold first agent turn | 128.6 s | 56.7 s | 67.0 s | 56.1 s |
| decode median | 4.56 tok/s | 4.60 tok/s | 4.27 tok/s | 4.65 tok/s |

- **Live, Phase 0 → Phase 1:**
  - the warm-turn median halves (7.5 → 3.9 s);
  - the cold first turn falls from 128.6 to 56.7 s, and the 62.6 s Phase 0 spent queued behind
    the title request is gone (#10);
  - decode is flat.
- **Total TTFT isn't comparable** (291 s over 20 requests in Phase 0, 335 s over 31 in Phase 1).
  The model took 27 requests to finish turn 1 this time, and 124 s of the 335 s is the turn-2
  re-prefill (#23).

- The Phase 0 figure #16 quotes ("warm-turn TTFT median 8.5 s") is the median over all requests
  with a TTFT, including the title request. `session_report.py`'s `warm turns` line (requests
  with `cache_n > 0`) gives 7.5 s for the same recording, so the table lists both.
- **Replay warm turns are slower than live ones.** The capped replay generates only 8 tokens, so
  each next request has to prefill the recorded reply as new tokens (median 455 new tokens per
  warm turn vs 182 live). Compare live with live, and replay with replay.

#### Checkpoint settings for turn 2 (#33)

**Result: ship `--ctx-checkpoints 64`.** Request 28 resumes from a checkpoint instead of
re-prefilling everything: 123.1 → 81.3 s, session TTFT 360 → 318 s. Compaction reuse is
unchanged (6.5 s). No checkpoint setting gets request 28 near warm-turn speed (~5 s), so the
template option is now #36.

**Method.** `tools/config_ab.py` replayed the Phase 1 live recording (`phase1-live.jsonl`, 31
requests) once per config on the Phase 1 service config. Two passes:
- **Traced** (`-lv 4` added, `--journal`): six configs, read with `tools/checkpoint_log.py`
  for the checkpoints and the host RAM they hold.
- **Untraced** (no `-lv 4`): base, `--ctx-checkpoints 64`, and
  `--ctx-checkpoints 64 --checkpoint-min-step 2048`. These give the TTFT used for the
  decision.

The two passes agree within 0.2 s on request 28 (123.3 vs 123.1 s for base; 81.4 vs 81.3 s for
`ctx64`) and within 1 s on session totals, so trace logging doesn't skew the timings here. Host
RAM is the peak count of held checkpoints × 3.002 MiB (from the `created context checkpoint
N of M` lines, which only `-lv 4` logs). Run on 2026-12-12 at llama.cpp `0bc838c`.

**Live recording** (31 requests; request 28 is the first of turn 2):

| Config | req 28 TTFT | req 28 cached / re-prefilled | resumed from | session TTFT | warm-turn median | peak checkpoints held (host RAM) | peak VRAM | fdinfo gap |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| base (32, min-step 8192) | 123.1 s | 0 / 21 374 | – (full re-prefill) | 360 s | 4.5 s (29) | 32 (96 MiB) | 7697 MiB | 0 |
| **`--ctx-checkpoints 64`** | **81.3 s** | 9 643 / 11 731 | 9644 | **318 s** | 4.9 s (30) | 44 (132 MiB) | 7697 MiB | 0 |
| `--ctx-checkpoints 128` | 81.4 s | 9 643 / 11 731 | 9644 | 318 s | 4.9 s (30) | 44 (132 MiB) | 7697 MiB | 0 |
| `--checkpoint-min-step 2048` | 81.4 s | 9 643 / 11 731 | 9644 | 318 s | 4.9 s (30) | 21 (63 MiB) | 7697 MiB | 0 |
| `--checkpoint-min-step 1024` | 81.4 s | 9 643 / 11 731 | 9644 | 318 s | 4.9 s (30) | 15 (45 MiB) | 7697 MiB | 0 |
| `--ctx-checkpoints 64 --checkpoint-min-step 2048` | 81.4 s | 9 643 / 11 731 | 9644 | 317 s | 4.9 s (30) | 21 (63 MiB) | 7697 MiB | 0 |

- Rows 1, 2 and 6 give the untraced TTFT. Rows 3–5 were measured traced only. On rows 1, 2
  and 6, the traced and untraced runs agree within 0.2 s on request 28.
- "warm-turn median" is `session_report.py`'s `warm turns` line (requests with
  `cache_n > 0`; the count is in brackets). It rises 4.5 → 4.9 s because request 28 now reuses
  cache and so joins the warm set, not because any warm request got slower. Requests other
  than 28 have the same TTFT in every config (TTFT median 5.4 s in all).
- No config spilled: fdinfo gap 0, and GTT grew by the same 580 MiB in every run.

**Why every candidate gives the same 81.4 s.** All five resume from the same checkpoint,
9644, the one created 2048 tokens before the end of request 1's prompt. They then re-prefill
the same 11 731 tokens. The two checkpoints closer to the divergence point (token 11 692),
11 627 and 11 688, don't survive any of them:
- **Thinning** keeps, behind the last min-step tokens, only the newest checkpoint of each
  min-step span (walking back from the newest), plus the oldest checkpoint
  (`create_checkpoint()`, `server-context.cpp`). Request 1's checkpoints 11 627 and 11 688
  sit in the same span as 11 699–11 854, created by requests 2–4. Once the prompt grows past
  them by more than the min-step, the newest of that span (11 854) is kept and 11 627/11 688 are
  dropped. 11 854 is past the divergence point, so it's useless to turn 2. Both were thinned in
  request 17 under the default min-step of 8192 (`--ctx-checkpoints 64`/`128`), in request 5 at
  2048 and in request 4 at 1024.
- **The cap** is what broke the base config: at 32 it evicted 9644 too, the oldest, which
  thinning would have kept (#32). Raising the cap, or lowering the min-step so fewer
  checkpoints are held, both keep 9644, and nothing else.
- Resuming from 11 688 instead would still leave ~9.7k tokens to prefill, about 67 s at
  request 28's rate (11 731 tokens in 81.4 s). No checkpoint can do better than that, because
  everything after 11 692 is a different prompt (the template drops earlier reasoning, #23).

**Compaction session (#12 behaviour).** #12's compaction session file is no longer on the
host, and nothing recorded its path. It was rebuilt the documented way (see "The compaction
session" above) with `tools/compact_session.py`, from the recordings that exist:

```sh
python3 tools/compact_session.py --session bench-results/sessions/phase1-live.jsonl --at 10 \
    --continue-from bench-results/sessions/phase0-baseline.jsonl --deltas 9-20 \
    --summary-file bench-results/sessions/compaction-issue33-summary.txt \
    --out bench-results/sessions/compaction-issue33.jsonl
```

- Requests 1–10 are the first 10 of the Phase 1 live recording.
- Request 11 is OpenCode's summary request for them. It has no `--reply-file` or
  `--next-user`, because request 10 is mid-turn.
- Request 12 is the compacted request. Its summary is what gpt-oss-20b wrote for request 11 on
  the service, through `compact_session.summarize()`, a plain HTTP request with no OpenCode
  involved. Two of three attempts ended in reasoning only with no summary text, so the third
  was saved with `--summary-file`.
- Requests 13–24 append the Phase 0 session's deltas 9–20.
- 24 requests, no tail. `session_report.py` prints
  `history rewrites: #12 (keeps 1 of 20 messages)`, the same shape as #12's session.
- The file sits in the scratch clone's gitignored bench-results on the host
  (`~/src/pwl-issue33/bench-results/sessions/compaction-issue33.jsonl`, with the summary text
  beside it), along with the two recordings it was built from.

Because its first 10 requests differ from #12's, its numbers are compared with the Phase 1
config on the same file:

| Config | req 12 TTFT | req 12 cached / new | resumed from | session TTFT | warm-turn median | peak checkpoints (RAM) | fdinfo gap |
|---|--:|--:|--:|--:|--:|--:|--:|
| base (Phase 1 config) | 6.5 s | 11 626 / 349 | 11 627 (first user message) | 226 s | 6.0 s | 29 (87 MiB) | 0 |
| **`--ctx-checkpoints 64`** | **6.5 s** | 11 626 / 349 | 11 627 | **227 s** | 6.0 s | 29 (87 MiB) | 0 |
| `--ctx-checkpoints 64 --checkpoint-min-step 2048` | **17.6 s** | 9 643 / 2 332 | 9644 | 238 s | 5.9 s | 15 (45 MiB) | 0 |
| #12 roll-up (`phase1`, #12's session) | 6.5 s | 11 277 / 355 | – | 220 s | 5.4 s | – | 0 |

- `--ctx-checkpoints 64` keeps #12's behaviour. After compaction the server restores the
  checkpoint at the start of the first user message (system prompt + tools) and prefills only
  the summary turn, the same as base, at the same 6.5 s.
- As in #12, request 11 (the summary request) invalidates the slot's checkpoints, and
  request 12 gets request 10's state, checkpoints included, back from `--cache-ram`.
- **A lower min-step breaks it.** At min-step 2048, the first-user-message checkpoint (11 627)
  is thinned in request 5 (11 699–11 854 share its span). After compaction only the oldest,
  9644, matches, so request 12 prefills 2.3k tokens instead of 349: 17.6 s, 2.7× base. That
  rules out `--checkpoint-min-step 1024`/`2048`, alone or with a higher cap.
- #12's 6.5 s matching base's 6.5 s here is partly coincidence. The sessions differ:
  - this one's request 12 resumes from 11 626 tokens, #12's from 11 277;
  - its summary is a different text (1.3k characters), which gpt-oss-20b wrote for a different
    10-request history (the Phase 1 live task, not #12's `--since N` task);
  - request 12's new tokens happen to be about the same (349 vs 355), so the TTFT matches.
    The session totals and warm medians differ for the reasons above.

**Why `--ctx-checkpoints 64` and not something else:**
- It is the smallest change that keeps a checkpoint at or before turn 2's divergence point
  while keeping #12's reuse after compaction: one flag, default thinning.
- `128` measured the same (thinning held 44 at most here), so it buys nothing on this
  recording.
- The min-step candidates hold fewer checkpoints but fail the compaction check above.
- Cost: 3.0 MiB of host RAM per checkpoint, 132 MiB at this session's peak and 192 MiB at
  most. That's next to nothing against `--cache-ram 32768` and 124 GiB. VRAM is unchanged.

**Limits.**
- With the default min-step, every checkpoint in the last 8192 tokens is kept. A turn of
  many short requests (two checkpoints per request) can therefore still pass 64 and evict
  9644. This turn of 27 requests peaked at 44.
- After a long session, the first-user-message checkpoint is thinned at any setting (it shares
  a min-step span with the requests after it). A compaction then resumes from 9644, about 2k
  tokens earlier, rather than from 11 627. Under the old cap of 32, a long turn could evict
  9644 as well and leave nothing to resume from.
- Request 28 still takes 81 s against a ~5 s warm turn. The rest is the template's
  doing: #36 (render earlier reasoning in the pinned template) takes that on, with a quality
  check.

#### Pre-warming turn 2 while the user reads (#37)

**Result: ship the pre-warm proxy.** On the Phase 1 live recording, with the live gap between
turns, request 28 goes from 81.6 s to **3.1 s**, with 21 341 tokens cached and 29 new. Session
TTFT goes from 318 s to 240 s. The prompt format is unchanged, so no quality gate is needed, and
the compaction session is unchanged. Deploying it in front of the live service is a separate
ticket.

**The idea.** Once turn 1's final answer arrives, everything in turn 2's prompt except the new
user message is fixed, and the server sits idle while the user reads. `tools/prewarm.py` is
`tools/recproxy.py` with an observer. When a streamed chat completion ends a turn
(finish_reason `stop`, some content, no tool calls, a request with `tools`), it:
1. builds the next prompt: the request's messages, the answer as `{role: assistant, content}`
   (byte for byte), and a placeholder user message;
2. renders it with `/apply-template` and cuts it just before the placeholder's
   `<|start|>user`;
3. prefills it with `POST /completion` (`n_predict: 0`, `cache_prompt: true`).

The client's traffic passes through unchanged and never waits on the proxy. With
`--parallel 1`, a request that arrives during a pre-warm queues behind it on the server:
- If its messages start with exactly the pre-warmed messages, it waits, then reuses the
  prefill.
- If not (a compaction, a retry, an edited message), the proxy cancels the pre-warm by closing
  its connection, then forwards the request.
- A request that arrives before the pre-warm is sent cancels it before it starts.

Pre-warm failures are logged and never fail a request.

**Feasibility (offline, read-only against the service).** The pre-warm prompt was built from
request 27's messages plus turn 1's answer, then tokenized with the service's `/tokenize`.
- Request 28 renders to 21 374 tokens, the recorded `prompt_n`. Its new user message starts
  at token 21 345.
- The pre-warm prompt is 21 345 tokens and shares all of them with request 28. So it covers
  everything up to the new user message, and only the 29 tokens of the user message and the
  generation prompt are left.
- For comparison, request 27's own prompt shares only 11 692 tokens with request 28 (#32).

How OpenCode sent the answer back:
- Request 28's messages are request 27's 54 messages plus 2: the answer, and the new user
  message.
- The answer is `{role, content}` only, with no `reasoning_content`. The tool-call messages
  before it keep theirs.
- The recording has no response bodies, so the answer can't be compared byte for byte with
  what was streamed. The token counts match exactly, though: the content is 52 tokens, the
  same as request 27's 52 streamed chunks. Request 27's `predicted_n` is 56, which is those 52
  plus the 4 control tokens of a final-channel message. So the model wrote no reasoning, and
  OpenCode resent the streamed content unchanged.

What matters for the prefix:
- **Reasoning doesn't.** Adding a `reasoning_content` to the answer still gives 21 345 shared
  tokens, because the template drops a non-last final answer's reasoning.
- **Whitespace does.** One trailing newline on the answer breaks the match at 21 343. So the
  proxy joins the streamed content exactly as sent, and its tests pin that.

**`n_predict: 0` on the live build.** It isn't "generate nothing". llama-server samples one
token (`tokens_predicted` 1, `stop_type` limit), which costs about 0.2 s. It does leave the
prompt cached, in the slot and in `--cache-ram`. On a 2 703-token synthetic prompt, a
follow-up request reused all 2 703 tokens, and so did one made after another prompt had
evicted it from the slot. The pre-warm below likewise logged `predicted_n` 1. Using
`n_predict: 1` would behave the same, so the proxy sends 0.

**Cancelling works, at the cost of the batch in progress.** A synthetic long prefill had its
connection closed after 3 s. A tiny request sent right after it finished 4.9 s after the close,
0.5 s of that its own prompt. So llama-server dropped the task at its next check, after about
4.4 s (the 2048-token batch it was on).

**Replay method.** `tools/config_ab.py` on the live service config (`--ctx-checkpoints 64`),
Phase 1 live recording, with two new options:
- **`--turn-gap S`:**
  - The request that ended a user turn (request 27, found by `replay.turn_ends()`) is replayed
    uncapped, with the recorded request's sampling settings (no temperature is set, so the
    server defaults apply) and a fixed `seed` (37).
  - Requests 28–31 resend the answer the replay produced, as OpenCode would, in place of the
    recorded one.
  - The replay waits S seconds before request 28.
  - Everything else is capped at 8 tokens, as before.
- **`--prewarm`:** replays through `tools/prewarm.py` and logs its pre-warms.

The no-proxy baseline uses the same substituted-answer replay, so the comparison is like for
like. The replayed answer is the same in every run: 238 characters, 48 streamed chunks
(`predicted_n` 52), against the recorded 264 characters and 52 chunks. The gap is the live one:
request 28 arrived 275 s after request 27's answer finished.

| Run | req 28 TTFT | req 28 cached / new | session TTFT | warm-turn median | pre-warm | fdinfo gap |
|---|--:|--:|--:|--:|---|--:|
| #33 `--ctx-checkpoints 64` (recorded answer, for reference) | 81.3 s | 9 643 / 11 731 | 318 s | 4.9 s (30) | – | 0 |
| baseline, no proxy (substituted answer) | 81.6 s | 9 643 / 11 727 | 318 s | 4.9 s (30) | – | 0 |
| **proxy, 275 s gap (live)** | **3.1 s** | **21 341 / 29** | **240 s** | **4.4 s (30)** | done in 79.0 s: 11 698 prefilled, 9 643 cached | 0 |
| proxy, 10 s gap (turn 2 arrives mid-pre-warm) | 72.0 s | 21 341 / 29 | 308 s | 4.9 s (30) | done in 79.1 s; request 28 waited for it | 0 |
| proxy, 0 s gap | 81.5 s | 9 643 / 11 727 | 319 s | 4.9 s (30) | skipped: request 28 arrived 57 ms in, before it was sent | 0 |

- **With the live gap,** request 28 runs at warm-turn speed. The pre-warm resumes from the 9644
  checkpoint (#33) and prefills the same ~11.7k tokens that request 28 used to (79 s), but in
  the reading time. Request 28 then prefills 29 tokens.
- **Turn 2 arriving early** waits for the pre-warm and reuses it: 72.0 s, with the same 21 341
  cached tokens. That is the pre-warm's remaining time plus the user message, and still 9.6 s
  better than no proxy. The worst case is no worse than today.
- **At a 0 s gap** the next request arrives before the pre-warm is sent, so it is skipped and
  request 28 is exactly the baseline. A person can't reply in 57 ms. This case only shows that
  the skip path costs nothing.
- Requests other than 28 are unchanged (same TTFTs within noise). No run spilled: fdinfo gap 0,
  peak VRAM 7697 MiB, GTT growth 581 MiB in all of them.

**Compaction session** (`compaction-issue33.jsonl`, #33). Run with `--turn-gap 0 --turn-end 11`,
so the summary request is answered in full as it is live and request 12 follows at once, as
OpenCode's compaction does:

| Run | req 12 TTFT | req 12 cached / new | session TTFT | warm-turn median | pre-warms | fdinfo gap |
|---|--:|--:|--:|--:|--:|--:|
| #33 `--ctx-checkpoints 64` (for reference) | 6.5 s | 11 626 / 349 | 227 s | 6.0 s | – | 0 |
| baseline, no proxy | 6.5 s | 11 626 / 349 | 226.5 s | 6.0 s | – | 0 |
| proxy | 6.5 s | 11 626 / 349 | 226.6 s | 6.0 s | 0 | 0 |

No worse. The summary request carries no `tools`, so the proxy doesn't pre-warm after it, and
nothing else in this session ends a turn. If a turn's final answer triggered a compaction, the
summary request wouldn't continue the pre-warmed messages, so it would cancel the pre-warm and
wait at most the batch in progress (~4.4 s, above).

**Limits.**
- The gain needs the user to take longer than the pre-warm (here 79 s) to read and reply. A
  faster reply waits for the rest of the pre-warm, which is still no slower than today.
- `turn_ends()` only sees a turn end when the next recorded request continues it. A request in
  between (e.g. a title request, which `deploy/opencode.json` turns off) hides it from the
  replay.
- The pre-warm prompt matches only while OpenCode keeps resending the streamed content
  unchanged and the template keeps rendering a non-last final answer without its reasoning.
  An OpenCode or template change needs the offline check rerun.

#### Live session on the deployed fix (#35)

**Turn 2 stays warm in real use.** Recorded 2026-12-13 by following `docs/bench/phase1-live.md`
with the same two-turn task, on the deployed service: the patched build with the SSSE3 kernel
(#41), `GGML_OP_OFFLOAD_MIN_BATCH=40` (#42), `--ctx-checkpoints 64` (#33, #34), behind the
pre-warm proxy (#37, #38), through `tools/recproxy.py` on 8082. **OpenCode 2.5.1**, not 1.19.6:
it is what's used day to day, so the session checks that setup. OpenCode 2.x only reads
`OPENCODE_CONFIG` with `--standalone` (runbook, step 3). Turn 1 is requests 1–39 and turn 2 is
40–42. All 42 requests completed, with no history rewrites. The fdinfo gap after the session was
0 MiB.

`python3 tools/session_report.py bench-results/sessions/issue35-live.jsonl`:

| # | TTFT s | cached | new prompt | prefill t/s | gen tok | decode t/s |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 39.2 | 0 | 8365 | 215 | 53 | 15.02 |
| 2 | 2.5 | 8388 | 90 | 40 | 36 | 15.28 |
| 3 | 10.2 | 8489 | 1773 | 179 | 42 | 15.20 |
| 4 | 15.3 | 10274 | 2314 | 154 | 669 | 15.11 |
| 5 | 2.4 | 13216 | 54 | 27 | 369 | 14.56 |
| 6 | 2.6 | 13583 | 84 | 37 | 64 | 15.01 |
| 7 | 7.9 | 13703 | 1018 | 135 | 308 | 15.02 |
| 8 | 3.4 | 14842 | 215 | 69 | 84 | 14.93 |
| 9 | 2.5 | 15090 | 74 | 33 | 94 | 14.95 |
| 10 | 2.9 | 15180 | 106 | 41 | 89 | 14.94 |
| 11 | 2.6 | 15305 | 92 | 39 | 118 | 14.97 |
| 12 | 2.9 | 15426 | 113 | 44 | 453 | 14.93 |
| 13 | 4.5 | 15651 | 370 | 89 | 120 | 14.89 |
| 14 | 7.6 | 16111 | 890 | 122 | 631 | 14.90 |
| 15 | 5.9 | 17049 | 608 | 109 | 127 | 14.86 |
| 16 | 5.9 | 17754 | 592 | 107 | 644 | 14.86 |
| 17 | 6.3 | 18407 | 628 | 106 | 184 | 14.64 |
| 18 | 2.8 | 19189 | 84 | 34 | 606 | 14.78 |
| 19 | 6.4 | 19295 | 628 | 104 | 76 | 14.89 |
| 20 | 6.2 | 19975 | 592 | 101 | 107 | 14.80 |
| 21 | 2.7 | 20628 | 70 | 30 | 86 | 14.77 |
| 22 | 2.9 | 20709 | 100 | 39 | 85 | 14.50 |
| 23 | 2.8 | 20819 | 96 | 39 | 79 | 14.67 |
| 24 | 1.7 | 20993 | 24 | 19 | 67 | 14.66 |
| 25 | 1.5 | 21083 | 24 | 21 | 67 | 14.68 |
| 26 | 1.5 | 21173 | 24 | 21 | 79 | 14.67 |
| 27 | 1.5 | 21275 | 24 | 21 | 67 | 14.70 |
| 28 | 1.5 | 21365 | 24 | 21 | 65 | 14.65 |
| 29 | 1.5 | 21453 | 24 | 21 | 85 | 14.67 |
| 30 | 1.5 | 21561 | 24 | 21 | 65 | 14.69 |
| 31 | 1.6 | 21649 | 24 | 21 | 65 | 14.50 |
| 32 | 1.5 | 21737 | 24 | 21 | 77 | 14.58 |
| 33 | 1.6 | 21837 | 24 | 21 | 97 | 14.75 |
| 34 | 1.6 | 21957 | 24 | 21 | 97 | 14.57 |
| 35 | 1.6 | 22077 | 24 | 21 | 48 | 14.35 |
| 36 | 2.6 | 22111 | 62 | 28 | 45 | 14.75 |
| 37 | 6.4 | 22188 | 576 | 97 | 246 | 14.55 |
| 38 | 2.8 | 22952 | 80 | 33 | 516 | 14.54 |
| 39 | 6.8 | 23518 | 588 | 93 | 909 | 14.57 |
| 40 | 1.8 | 21435 | 29 | 21 | 390 | 14.84 |
| 41 | 5.0 | 21499 | 375 | 82 | 39 | 14.40 |
| 42 | 2.7 | 21884 | 65 | 29 | 79 | 14.85 |

```text
requests 42 · TTFT median 2.8 s, max 39.2 s, total 195 s · decode median 14.76 tok/s
warm turns 41: TTFT median 2.7 s, total 156.2 s · new tokens median 84 · prefill median 37.0 t/s
first turn #1: TTFT 39.2 s, prefill 38.9 s, wait 0.3 s (+1%)
history rewrites: none
```

Against the Phase 1 live session (above):

| | Phase 1 live (1.19.6) | #35 (2.5.1) |
|---|--:|--:|
| turn 2's first request | #28: 0 cached, 21 374 new, 123.7 s | #40: 21 435 cached, 29 new, **1.8 s** |
| session TTFT total | 335 s | 195 s |
| warm-turn median | 3.9 s | 2.7 s |
| cold first turn | 56.7 s (11 692 tokens) | 39.2 s (8 365 tokens) |
| decode median | 4.60 tok/s | **14.76 tok/s** |

- **The pre-warm made turn 2 warm.** The prompt still shrinks at the turn boundary, as in #23
  (request 39 had 23 518 cached tokens, request 40's prompt is 21 464), but the pre-warm had
  already prefilled the new prefix: its `prewarm_done` event (`elapsed_s` 97.2, `cache_n` 6 316,
  `prompt_n` 15 119) ends at exactly the 21 435 tokens request 40 found cached. Turn 1's answer
  finished about 303 s before turn 2 was sent, so the pre-warm was done 206 s before it arrived.
  A second `prewarm_done` (5.8 s) after turn 2 prepared a third turn that wasn't sent.
- **OpenCode 2.5.1 still resends turn 1's answer in the form the pre-warm expects** (#37's
  offline check was on 1.19.6), shown by the 29-token request.
- **Decode is Phase 3's**: 14.4–15.3 tok/s on every request, matching the replays (#42,
  14.3–15.1), against 4.5–4.6 in Phase 1.
- **The cold-turn and total TTFT rows are not like for like.** OpenCode 2.5.1's first prompt is
  8 365 tokens against 1.19.6's 11 692, and the session has 42 requests against 31. Prefill
  speed on the cold turn is the same (215 vs 209 t/s). Turn 2, decode and the warm median
  compare directly.

### Code follow-ups (Phase 2–7)

Phase 1 needed no code. The findings that will need code, and where they are linked:

| Finding | Source | Issue |
|---|---|---|
| The scalar CPU expert path is flat at ~6 t/s, and the CPU/GPU crossover is batch 4. Re-tune `GGML_OP_OFFLOAD_MIN_BATCH` after the kernels land | #13 | #4, #8 (commented by #13) |
| The ~1.2 s fixed PCIe stream per offloaded ubatch is the floor for small turns. It is also why ub 1024 loses TTFT | #13, #15, #16 | #8 |
| Benchmark kernels with the pinned `-t 12 -C 0xfff --cpu-strict 1` (unpinned decode varies by ±10%). The Phase 1 decode baseline is the reference | #14, #16 | #4, #5 |
| The CPU now runs only 1–3-token batches, so a medium-batch CPU tile only matters if CPU kernels move the crossover up | #13, #14 | #7 |
| `--numa distribute` is a no-op (one node, no SRAT). With `--load-mode none` the CPU experts sit in a driver-pinned `Vulkan_Host` buffer, not in file pages, so placement has to handle that buffer | #14 | #6 |
| VRAM grows with context depth, and a spill near 64k aborts in `sched_copy_experts`. Every Vulkan or buffer change needs the 61k `vram-fit.sh` check | #15 | #8 |
| Phase 1 already built the harness and gates: replay, config A/B with the fdinfo spill check, the compaction session, and the KL gate for config changes. A llama.cpp upgrade must re-run checkpoint placement (#12), the template check (#11), the offload crossover (#13) and the 61k fit (#15) | #11–#15 | #3 |

### Summary posted on #2

Posted on #2 on 2026-12-11, which closed it along with #16.

```markdown
## Phase 1 results: configuration only, no code

Full write-up: `docs/bench/phase1.md` ("Phase 1 roll-up (#16)"). Decisions: `docs/plan.md`.

**Shipped config** (`deploy/llama-server.env.example`, `deploy/opencode.json`):
- OpenCode's title agent off (#10)
- pinned chat-template date (#11)
- SWA checkpoints, no `--swa-full` (#12)
- `--load-mode none` + `GGML_OP_OFFLOAD_MIN_BATCH=4` (#13)
- `-t 12 -C 0xfff --cpu-strict 1` (#14)
- `--n-cpu-moe 14`, f16 KV, `-ub 2048` (#15, #16)
- `--cache-ram 32768`, 64k context, `--parallel 1`

**Live OpenCode session, same task as Phase 0:**

| | Phase 0 | Phase 1 |
|---|--:|--:|
| TTFT median, all requests | 8.5 s | 3.9 s |
| warm-turn TTFT median | 7.5 s | 3.9 s |
| cold first turn | 128.6 s | 56.7 s |
| decode median | 4.56 tok/s | 4.60 tok/s |

Open: the first request of each later user turn re-prefills the whole prompt (124 s here) because
the gpt-oss template drops earlier reasoning. Tracked in #23.

**Replay A/B** (`tools/config_ab.py`, Phase 0 service config vs Phase 1):

| Session | TTFT total | warm median | cold turn | decode |
|---|--:|--:|--:|--:|
| Phase 0 (20 req) | 252 → 201 s (−20%) | 9.6 → 6.9 s | 67.0 → 56.1 s | 4.27 → 4.65 tok/s |
| compaction (24 req) | 278 → 220 s (−21%) | 8.1 → 5.4 s | 65.9 → 54.7 s | 4.52 → 4.53 tok/s |

Neither replay spilled VRAM (fdinfo gap 0), and a 61k-token prefill completes (peak 7766 MiB).

**Not shipped:**
- `--swa-full`: −19–34% decode.
- q8_0 KV: fails the KL gate.
- `--numa distribute`: a no-op with one NUMA node.
- `--n-cpu-moe 13`: crashes near 64k at ub 2048. At ub 1024 it gains 2–10% decode but costs 5%
  of TTFT and a 7 s slower cold turn.

**Checklist:**
- Prompt cache, `--cache-ram` ≈ 32 GB: kept, plus the pinned date (#11) and checkpoints (#12).
- `--n-cpu-moe` split, `-t 12`, `--numa distribute`: n 14; `-t 12`, pinned; no `--numa` (#14, #15).
- Batch/ubatch sizes, KV cache type: `-b`/`-ub 2048`, f16 KV (#15).

Code follow-ups are linked from #3–#8 (table in the doc). Phase 2 is next.
```
