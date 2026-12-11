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
