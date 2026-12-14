# Phase 3: SIMD kernels

Same host and model as Phase 2 (`docs/bench/phase2.md`). Stock llama.cpp is the
`third_party/llama.cpp` submodule at `0bc838c`.

## SSSE3 MXFP4 × Q8_0 vec_dot (#39)

`pwl_vec_dot_mxfp4_q8_0` now runs an SSSE3 kernel (`kernels/src/mxfp4.rs`,
`vec_dot_ssse3`) instead of the scalar port. The symbol and its signature are unchanged, so the
patched build (#27) picks it up with no patch change. No GPU was used and there was no service
outage.

### The kernel

- **Int part, per block:** load the 16 bytes of E2M1 codes, split the nibbles (`pand`,
  `psrlw`), and look the 16 kvalues up with `pshufb`. That gives the 32 weights as signed bytes
  (−12..12). Then `pmaddubsw`, which multiplies unsigned bytes by signed ones, with the sign
  moved onto the weights: `|q8|` (`pabsb`, 0..128 as unsigned) times `kvalue · sign(q8)`
  (`psignb`). Finally `paddw` of the two halves and `pmaddwd` by 1 to i32. ggml's AVX helper
  does the sign trick the other way round (`|kvalue|` × `q8 · sign(kvalue)`), which negates
  q8 = −128 to itself and gets that product wrong. This way round is exact for every input. No
  i16 lane can saturate: the maximum is 2 · 2 · 128 · 12 = 6144.
- **Float part, unchanged:** four blocks per iteration. Their int sums are reduced together
  (`phaddd` ×3) and converted to float, which is exact since |sumi| ≤ 49 152 < 2^24. Then each
  block's `sumf += (fp16(d) * e8m0_half(e)) * (float)sumi` runs as scalar code, in block
  order, exactly as in stock. Leftover blocks (row length not a multiple of 4) take the same
  steps one at a time.
- **Prefetch:** one `prefetcht0` per iteration, 1 KiB ahead of the weights (see "Tuning").
- **SSSE3 only:** `#[target_feature(enable = "ssse3")]` on the functions, with no runtime
  detection. The crate is built for baseline x86-64. The SSSE3 requirement is in a `# Safety`
  section on `mxfp4::vec_dot` and in the README ("Kernel crate"). The patched build is compiled
  for SSE4.2 anyway. No SSE4.1 instruction would replace anything in the int path (SSE4.1 adds
  blends, `ptest`, `pmulld`, `pmovsx`, `pinsrd`/`pextrd`), so there was no SSE4.1 variant to
  measure, and the kernel uses none.
- **The scalar port stays** as `pwl_kernels::reference::vec_dot_mxfp4_q8_0_scalar`, which is
  a Rust symbol and not exported to C. The tests and the benchmark call it like the export. It
  is in the same compilation unit, so `pwl_kernels.o` carries it as local, dead code. The whole
  object is 3.6 KB of text.

### Differential tests

`cargo test --release` on the Mac Pro: 24 tests pass, 0 fail. `kernels/difftest/tests/mxfp4_q8_0.rs`:

| test | what |
|---|---|
| `matches_the_x86_function_the_stock_build_dispatches` | export (SSSE3) vs `ggml_vec_dot_mxfp4_q8_0` |
| `matches_the_generic_reference` | export vs `ggml_vec_dot_mxfp4_q8_0_generic` |
| `matches_the_scalar_port` | export vs the Rust scalar port |
| `the_scalar_port_matches_the_x86_function_the_stock_build_dispatches` | port vs ggml (#26's check, kept) |
| `the_largest_int_sums_are_exact` | q8 −128 against kvalue ±12 in every lane, 1–5 blocks, scales 1, 2^-127, 2^126 |
| `a_non_positive_n_gives_what_ggml_gives` | n = 0, −32, −64, export and port |

Each `check_vec_dot` covers the same data as #26: at least 20 000 random blocks in rows of
1, 2, 3, 4, 7, 8, 16, 31 and 90 blocks (90 is a gpt-oss-20b row; 1, 3, 7 and 31 leave
remainders of 1–3 blocks after the 4-block loop), every pair of #26's edge cases as one-block
rows (zero/−0/subnormal/max deltas, E8M0 0–2 and 253–255, all-zero blocks, ±127/−128 quants,
overflow to inf and the NaN case), and 2 000 rows mixing edge cases with random blocks. All
are bit for bit.

The tests catch the ggml-style sign trick: with `|kvalue|` × `q8 · sign(kvalue)` swapped in,
the three export checks failed with 258 of 3 346 rows different, and so did
`the_largest_int_sums_are_exact`.

### Westmere guard and disassembly

`scripts/build-kernels.sh`: `OK: 2 crate objects in libpwl_kernels.a and pwl_kernels.o are
Westmere-clean; exports: pwl_vec_dot_mxfp4_q8_0`. `cargo clippy --release --all-targets` is
clean. `objdump -d pwl_kernels.o`, `vec_dot_ssse3`: 14 `pshufb`, 14 `pmaddubsw`, 14 `pabsb`,
14 `psignb`, 7 `pmaddwd`, 3 `phaddd` and 1 `prefetcht0`. The 4-block body and the tail loop
are each inlined more than once. No SSE4.1 or later instruction appears anywhere in the object.

### Microbenchmark

`cargo bench -p pwl-difftest --bench kernels` (README, "Kernel crate", "Microbenchmark"), now
with three implementations per kernel: `rust` (the export, the SSSE3 kernel), `scalar` (the
port) and `ggml`. Their order rotates from sample to sample. The setup is otherwise #29's:
90-block rows, in-cache (8 rows, 15.3 KB) and streamed (64 MiB), CPU 23, 5 processes pooled,
`schedutil`. The live service was up and idle (llama-server at 0.2% CPU, load average
0.2–1.0). The two runs are back to back at `acca9eb`, 2026-12-13 19:59 and 20:00 UTC. Run 2 is
the Phase 3 baseline, `docs/bench/phase3-kernels.json`.

ns per MXFP4 block, median [process medians]:

| working set | impl | Phase 2 baseline | run 1 | run 2 | vs ggml |
|---|---|--:|--:|--:|--:|
| in-cache | rust | 40.16 [40.13–40.18] (scalar) | 7.32 [7.31–7.32] | 7.32 [7.30–7.32] | 0.184 |
| in-cache | scalar | – | 40.39 [40.30–40.57] | 40.37 [40.30–40.39] | 1.014 |
| in-cache | ggml | 39.80 [39.80–39.81] | 39.79 [39.70–39.81] | 39.80 [39.70–39.81] | |
| streamed | rust | 41.05 [41.04–41.06] (scalar) | 7.55 [7.55–7.55] | 7.55 [7.55–7.56] | 0.186 |
| streamed | scalar | – | 41.32 [41.22–41.52] | 41.30 [41.22–41.32] | 1.019 |
| streamed | ggml | 40.52 [40.52–40.53] | 40.54 [40.53–40.54] | 40.53 [40.53–40.54] | |

`tools/bench_compare.py docs/bench/phase2-kernels.json bench-results/kernels/run2.json`:

```
kernel        impl    working set   old ns/blk new ns/blk  speed-up  within spread
mxfp4_q8_0    rust    in-cache           40.16       7.32    5.488x  no
mxfp4_q8_0    ggml    in-cache           39.80      39.80    1.000x  yes
mxfp4_q8_0    rust    streamed           41.05       7.55    5.437x  no
mxfp4_q8_0    ggml    streamed           40.52      40.53    1.000x  yes
mxfp4_q8_0    scalar  in-cache               -      40.37         -  -
mxfp4_q8_0    scalar  streamed               -      41.30         -  -
```

Run 1 vs run 2: 1.000x on every row except scalar in-cache (1.001x), all within spread.

GB/s at the median, weight + activation bytes (51 per block) / weights only (17):

| working set | rust (SSSE3) | scalar | ggml |
|---|--:|--:|--:|
| in-cache | 6.969 / 2.323 | 1.263 / 0.421 | 1.281 / 0.427 |
| streamed | 6.754 / 2.251 | 1.235 / 0.412 | 1.258 / 0.419 |

- **5.4–5.5× faster than the Phase 2 baseline** on both working sets, far outside the spread
  (process-median ranges 0.01–0.02 ns wide). The SSSE3 kernel takes 18.4% (in cache) and 18.6%
  (streamed) of ggml's scalar time.
- **Against the bandwidth share:** one core now streams weights at **2.25 GB/s**. Phase 0's
  STREAM gives about 21.5 GB/s for both sockets, or about 1.8 GB/s per decode core with 12
  threads (12.6 GB/s ÷ 6 ≈ 2.1 for one socket). So one core alone is past its share, by 25%
  against both sockets and 7% against one. With 12 decode threads, memory rather than this
  kernel should set the pace. The gate ticket's end-to-end decode A/B decides that. If it
  disagrees, that's the trigger for a 12-thread streamed bench or Phase 5 (NUMA).
- **Streamed is within 3% of in-cache** (7.55 vs 7.32 ns), so the prefetch hides almost all of
  the RAM latency for a single core.
- The scalar port vs ggml is as in #29 (1.014 / 1.019), so the port is unchanged.

### Tuning

All variants were timed in one benchmark process set, beside the export and ggml. They were
scratch code on the Mac Pro (`~/src/pwl-issue39-variants`, not committed). Each variant
matched ggml bit for bit on the benchmark's first 64 rows. ns per block, median of 5
processes:

| variant | in-cache | streamed | note |
|---|--:|--:|---|
| 1 block per iteration, `phaddd` ×2 per block | 7.97 | 8.88 | |
| unroll 2 | 7.56 | 8.46 | |
| **unroll 4**, `phaddd` reduction | **7.17** | 9.69 | best in cache |
| unroll 8 (two groups of 4) | 9.40 | 10.31 | slower on both; not pursued |
| unroll 4, unpack/add transpose instead of `phaddd` | 7.20 | 9.69 | no gain |
| unroll 4, `pmaddwd` per half (no `paddw`) | 7.30 | 9.82 | worse |
| unroll 4 + prefetcht0 256 B ahead | 7.26 | 7.77 | |
| unroll 4 + prefetcht0 384 B | 7.21 | 7.51 | (round 2) |
| unroll 4 + prefetcht0 512 B | 7.26 / 7.22 | 7.48 / 7.48 | rounds 1 / 2 |
| unroll 4 + prefetcht0 768 B | 7.22 | 7.46 | (round 2) |
| **unroll 4 + prefetcht0 1024 B** | 7.26 / 7.23 | **7.45 / 7.46** | shipped |
| unroll 4 + prefetcht0 2048 B | 7.23 | 7.46 | (round 2) |
| unroll 4 + prefetchnta 1024 B | 7.24 | 7.46 | (round 2) |
| unroll 2 + prefetcht0 512 / 1024 B | 7.75 / 7.73 | 7.90 / 7.89 | (round 2) |
| unroll 8 + prefetcht0 512 B | 9.43 | 10.02 | |
| unroll 4, scales and `d · sumi` in SIMD (out of scope) | 6.19 | 8.79 | float-tail probe, not shipped |

- **Without prefetch, streamed ran 35% slower than in cache** (9.69 vs 7.17) at 1.75 GB/s
  weights-only. That was already within 10% of the 1.8 GB/s share. The hardware prefetcher
  kept up better at smaller unrolls (unroll 2 streamed at 8.46), which pointed at latency
  rather than bandwidth. A software prefetch 768–2048 B ahead brings streamed to 7.45–7.46,
  within 4% of in cache. Distance plateaus from 768 B and the hint (T0 / NTA) makes no
  difference, so the kernel uses T0 at 1 KiB, mid-plateau. In cache it costs 0.05–0.09 ns
  (about 1%).
- **Why tuning stopped:** the streamed row is past the per-core share (2.25 vs 1.8 GB/s) and
  within 3% of the in-cache ceiling, and nothing more in the int path helped (unroll 8,
  transposed reduction, split `pmaddwd`).
- **The scalar float tail is a real share.** Computing the four blocks' scales
  (fp16 → fp32 and E8M0 per lane, with the same IEEE operations) and the `d · sumi` products in
  SIMD, still summing in block order, took in-cache from 7.17 to 6.19 ns (−14%). That kept bit
  identity on the benchmark's rows, but it is outside this ticket's scope (the float step
  stays scalar). It is the follow-up if the decode A/B shows the kernel, not memory, still
  limits decode.

Raw outputs (`run1/run2.json`, `.log`) are on the Mac Pro in
`~/src/pwl-issue39/bench-results/kernels/`, and the variant logs are in
`~/src/pwl-issue39-variants/`.

## Phase 3 gate (#40)

The Phase 2 gate pipeline (#30, `docs/bench/phase2.md`, "Phase 2 gate") run on the patched build
with the SSSE3 kernel, against stock (`build/llama-stock`). The ship criteria from #4: the KL gate
passes, the microbenchmark wins (#39, above), and decode is faster beyond noise in an interleaved,
pinned A/B. There is no fixed speed-up target. All runs were on the Mac Pro on 2026-12-13.

- **Tree.** A fresh `git clone --recurse-submodules` of `main` at `57be2e2`, submodule at
  `0bc838c`, plus this ticket's script changes, synced in from the worktree.
  `bench/phase2/patched-vs-stock.sh` now also saves each server's top 20 perf symbols
  (`NAME.perf-top.txt`) and its per-library totals (`NAME.perf-dso.txt`; libgomp has no
  symbols, so its share is spread over many address rows). It runs llama-bench in `CPU_ONLY`
  mode too (tg32, `-dev none -ngl 0 -p 0 -n 32 -r 5`, #27's check, default mmap loading as
  #27 had it), and it summarizes the rounds with the new
  `tools/bench_rounds.py` into `rounds.md`: each round's mean ± sd, then all reps' mean ± sd and
  range, and per test stock vs patched. "Beyond spread" means every patched rep is faster than
  every stock rep. Code review after the runs added the per-library file, the round checks in
  `bench_rounds.py` (a round missing a test, builds with different rounds) and clearing old
  round files before a rerun. So the libgomp totals below were summed from the full symbol
  report, and the final `bench_rounds.py` was rerun on the outputs: same tables.
- **Builds** (service up): `cargo build --release`, `cargo test --release` (24 tests pass, 0
  fail), `cargo clippy --release --all-targets` (clean), `scripts/build-kernels.sh` (`OK: 2 crate
  objects in libpwl_kernels.a and pwl_kernels.o are Westmere-clean; exports:
  pwl_vec_dot_mxfp4_q8_0`), `scripts/build-llama-stock.sh` (365 s, `OK: all 122 binaries are
  Westmere-clean; llama.cpp 0bc838c75`) and `scripts/build-llama-patched.sh` (370 s, the same
  plus `pwl_vec_dot_mxfp4_q8_0 in libggml-cpu.so.1.2.0; llama.cpp 0bc838c75 + 2 patches`). The
  submodule stayed clean. The stock build is unchanged: same commit and the same guard result as
  #30.
- **Startup log line.** Every patched binary that ran (llama-server, llama-bench and
  llama-perplexity) logged `W ggml_cpu_init: MXFP4 vec_dot = pwl_vec_dot_mxfp4_q8_0
  (pwl-kernels)`. Stock logged nothing.

### Greedy identity and the decode profile

`bench/phase2/patched-vs-stock.sh` sends #27's request: 48 tokens, `temperature 0`, `seed 42`,
`-t 12 -C 0xfff --cpu-strict 1 --load-mode none -c 4096`. perf samples the server during the
request. The CPU-only run had the live service up and idle: its `/metrics` counters read 0
requests and 0 tokens before and after.

| split | stock vs patched tokens | server decode, stock → patched |
|---|---|--:|
| `-ngl 99 --n-cpu-moe 14` (service split) | identical, 48/48 | 4.17 → 13.73 tok/s |
| `-dev none` (CPU only) | identical, 48/48 | 2.69 → 6.54 tok/s |

Share of perf samples during the request (a 9-token prompt, then the 48-token decode). Phase 2's
rows are #27's profiles, re-read:

| split | build | MXFP4 vec_dot | libgomp (all addresses) | next-largest symbol |
|---|---|--:|--:|---|
| service split | Phase 2 patched (scalar port) | 81.6% | 13.6% | `ggml_vk_wait_for_fence` 1.2% |
| service split | stock | 78.7% | 16.6% | `ggml_vk_wait_for_fence` 1.1% |
| service split | patched (SSSE3) | **49.0%** | **39.9%** | `ggml_vk_wait_for_fence` 3.5% |
| CPU only | Phase 2 patched (scalar port) | 78.5% | 3.1% | `ggml_vec_dot_q8_0_q8_0` 14.7% |
| CPU only | stock | 76.1% | 4.0% | `ggml_vec_dot_q8_0_q8_0` 16.1% |
| CPU only | patched (SSSE3) | **45.9%** | 6.9% | **`ggml_vec_dot_q8_0_q8_0` 40.5%** |

- **Every CPU MXFP4 dot product ran through the SSSE3 kernel.** `ggml_vec_dot_mxfp4_q8_0` has
  no samples in the patched profiles. The samples land in `pwl_kernels::mxfp4::vec_dot_ssse3`,
  plus 0.14% in the exported wrapper `pwl_vec_dot_mxfp4_q8_0` (0.06–0.07% with the scalar port,
  #27).
- **Service split: vec_dot is still the largest CPU cost, but at 49% instead of 79–82%.** The
  next is not a kernel. It is libgomp, 40% of samples, up from 14–17%: the OpenMP worker threads
  spinning at barriers while the main thread waits for the GPU's part of each token
  (`ggml_vk_wait_for_fence` tripled to 3.5%) and for the other threads. CPU compute outside
  vec_dot is under 3%. `quantize_row_q8_0_ref` (Phase 4) is **0.28%**.
- **CPU only: the next-largest cost is `ggml_vec_dot_q8_0_q8_0`, at 40.5%** (16% on stock), almost
  as large as the MXFP4 kernel. That is the attention and other dense weights. They are Q8_0 in
  this GGUF, and ggml runs them as scalar C on Westmere (no SSSE3 path; `docs/plan.md`,
  "Findings"). In the service split those weights are on the GPU, so it doesn't show there.
  `quantize_row_q8_0_ref` is 0.21%.

### llama-bench, service split

#27's command: `-ngl 99 -ncmoe 14 -t 12 -C 0xfff --cpu-strict 1 -b 2048 -ub 2048 -lm none
-p 4,128 -n 64 -r 5`, with `GGML_OP_OFFLOAD_MIN_BATCH=4`. The service was stopped. Three rounds,
interleaved stock, patched, stock, ... Each round's mean ± sd over 5 reps, then all 15 reps
(`tools/bench_rounds.py`):

| test | stock (rounds) | patched (rounds) | stock, all 15 | patched, all 15 | patched/stock |
|---|---|---|--:|--:|--:|
| pp4 | 7.76 / 7.73 / 7.72 | 7.75 / 7.74 / 7.75 | 7.74 ± 0.41 (7.11–8.26) | 7.75 ± 0.42 (7.11–8.26) | 1.001x |
| pp128 | 72.67 / 72.71 / 72.67 | 72.74 / 72.98 / 72.96 | 72.68 ± 0.79 (70.94–73.46) | 72.89 ± 0.71 (71.49–73.75) | 1.003x |
| **tg64** | 4.55 ± 0.01 / 4.55 ± 0.03 / 4.55 ± 0.01 | 13.58 ± 0.05 / 14.34 ± 0.05 / 14.12 ± 0.09 | 4.55 ± 0.02 (4.51–4.59) | **14.01 ± 0.33 (13.53–14.40)** | **3.08x** |

### llama-bench, CPU only

`CPU_ONLY=1 bench/phase2/patched-vs-stock.sh`: `-dev none -ngl 0 -t 12 -C 0xfff --cpu-strict 1
-p 0 -n 32 -r 5`, three interleaved rounds, with the service up and idle:

| test | stock (rounds) | patched (rounds) | stock, all 15 | patched, all 15 | patched/stock |
|---|---|---|--:|--:|--:|
| **tg32** | 2.76 ± 0.00 / 2.78 ± 0.00 / 2.72 ± 0.00 | 7.47 ± 0.02 / 7.21 ± 0.21 / 7.05 ± 0.01 | 2.75 ± 0.03 (2.71–2.78) | **7.24 ± 0.21 (6.84–7.49)** | **2.63x** |

- **Decode is 3.1× faster with the service split and 2.6× CPU only, far beyond the spread.** The
  slowest patched rep is 2.9× (split) and 2.5× (CPU only) the fastest stock rep. Stock matches the
  Phase 1 baseline (4.48 ± 0.07) and #27 (4.55 ± 0.05; CPU only 2.74 ± 0.02).
- **Prefill is unchanged.** Every pp batch runs on the GPU (`GGML_OP_OFFLOAD_MIN_BATCH=4`).
- **Patched varies more between rounds than within them**: tg64 runs from 13.58 to 14.34 with
  each round's sd 0.05–0.09, and tg32 from 7.47 to 7.05. Stock's rounds agree to within 0.06. A
  memory-bound decode depends on where each process's weights land in the two sockets' memory
  (Phase 5, NUMA), and a compute-bound one does not. That fits #39's prediction that 12 threads
  of this kernel would be memory-bound.
- The CPU-only gain is smaller than the split's because the scalar Q8_0 vec_dot (above) is now
  40% of a CPU-only token.

### KL gate

`python3 tools/kl_gate.py --stock build/llama-stock --candidate build/llama-patched`, with the
service stopped. #28's stock reference was copied into this tree's cache from
`~/src/pwl-issue30`. The key matched (model, stock commit `0bc838c75`, corpus sha256
`17076bc1…`, args), the run logged `reusing the stock reference logits`, and only the candidate
pass ran. It took 743 s, the same as #30: llama-perplexity is prefill, on the GPU.

| candidate vs stock | mean KLD | 99% KLD | max KLD | same top p | PPL(Q)/PPL(base) | gate | exit |
|---|--:|--:|--:|--:|--:|---|--:|
| patched (SSSE3) | 0.000000 ± 0.000000 | 0.0000 | 0.000 | 100.00 ± 0.00% | 1.0000 ± 0.0000 | PASS | 0 |

**PASS, with KLD 0**, as a bit-identical kernel should give.

### Config A/B replay

`tools/config_ab.py --decode-pass --decode-requests 3` on the full Phase 0 session (20 requests).
Every arm is the live service config (`LLAMA_ARGS` and env file as deployed, now with
`--ctx-checkpoints 64`) with `LLAMA_BIN` set per arm, in the order stock, patched, patched-2,
stock-2. A watcher logged `/proc/<MainPID>/exe` for every server: each arm ran its own binary.
The cold-turn and warm columns are `tools/session_report.py` on each arm's replay.

| Config | session TTFT | TTFT median | p90 | cold turn | warm median | warm total | peak VRAM | spill | GTT growth | decode (3 req.) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Phase 1 baseline (#16) | 201 s | 7.4 s | 18.3 s | 56.1 s | 6.9 s | 137.4 s | 7699 MiB | 0 | – | 4.65 tok/s |
| stock | 201 s | 7.4 s | 18.4 s | 55.9 s | 6.9 s | 137.3 s | 7699 MiB | 0 | +594 MiB | 4.51 tok/s |
| patched | 194 s | 7.0 s | 18.0 s | 55.5 s | 6.5 s | 131.0 s | 7699 MiB | 0 | +594 MiB | **13.18 tok/s** |
| patched-2 | 193 s | 7.0 s | 18.0 s | 55.3 s | 6.5 s | 130.5 s | 7699 MiB | 0 | +594 MiB | **12.89 tok/s** |
| stock-2 | 201 s | 7.5 s | 18.4 s | 56.0 s | 6.9 s | 137.2 s | 7699 MiB | 0 | +594 MiB | 4.46 tok/s |

Uncapped decode per request (t/s): stock 4.30 / 4.51 / 4.52 and 4.29 / 4.50 / 4.46; patched
13.82 / 13.18 / 13.13 and 13.70 / 12.80 / 12.89.

- **Decode is 2.9× faster in the service itself.** The 3-request medians are 12.89–13.18 tok/s
  against 4.46–4.51, and every patched request is faster than every stock one.
- **Prefill is unchanged, and TTFT is a little lower.** The server's prompt-processing times match
  request by request: the cold turn's 11 625 tokens took 55.10 s on stock and 55.16 s on
  patched, and the warm prefill median is 85.4–85.8 t/s in all four arms. What drops, by about
  0.4 s a request, is the time between the end of prompt processing and the first streamed
  token: 0.7–0.8 s on stock, 0.3–0.4 s on patched. That is decode work, about three CPU decode
  steps at the old and new rates, most likely the Harmony header tokens that come before the
  first visible token. So session TTFT is 3.5% lower (201 → 193–194 s), the warm median 6.9 →
  6.5 s, and the cold turn 56 → 55.4 s, all of it from decode.
- **No spill.** `spilled_mib` is 0 in every arm, with the same peak VRAM as #16 and the usual
  594 MiB of GTT growth (#15).

### Outage

One window, 2026-12-13 12:25:20–13:06:32 PST (41 min): the KL gate (12:25–12:37), the replay
(12:37–12:59), then the service-split greedy run and llama-bench (12:59–13:06). `config_ab.py`
restored the env file and restarted the live unit at 12:58:54, and `patched-vs-stock.sh` stopped
it again 10 s later, before it had finished loading. The window's `EXIT` trap restored
`/etc/default/llama-server` from its backup and restarted the unit. Afterwards the server was
`~/src/pwl-deploy/build/llama-stock/bin/llama-server` again, `/health` answered `ok` on 8080 and
through `llama-prewarm` on 8081, both units were active, and the env file was byte-identical to
the backup (`cmp`; sha256 `893c95fc…738c` before and after). The CPU-only runs (12:20–12:25)
didn't touch the service. Raw outputs are on the Mac Pro in `~/src/pwl-issue40/out/`.

### Decision: ship

Every criterion is met:

| criterion | result |
|---|---|
| KL gate | PASS, mean KLD 0.000000, same top p 100% |
| microbenchmark (#39) | 5.4–5.5× the Phase 2 baseline |
| decode, tg64 service split | 4.55 ± 0.02 → 14.01 ± 0.33 tok/s (3.08×), beyond spread |
| decode, tg32 CPU only | 2.75 ± 0.03 → 7.24 ± 0.21 tok/s (2.63×), beyond spread |
| replay, service config | decode 4.46–4.51 → 12.89–13.18 tok/s; TTFT not worse (201 → 193–194 s); no spill |

**The patched build with the SSSE3 kernel ships.** Deploying it to the live service is a separate
ticket; this one deployed nothing.

The stopping rule: in the service split, vec_dot is still the largest CPU cost (49%), but the
rest of a decode token is mostly threads waiting (libgomp 40%, the Vulkan fence 3.5%), not
another kernel. `quantize_row_q8_0` (Phase 4) is under 0.3% of samples in both profiles, so Phase
4 as planned would gain almost nothing. The next CPU kernel by measured cost is the Q8_0 × Q8_0
vec_dot (40% CPU only; on the GPU in the service split). Follow-ups for #4:

- With the CPU path about 3× faster, re-run the `--n-cpu-moe` A/B and
  `bench/phase1/prefill-sweep.sh` (`GGML_OP_OFFLOAD_MIN_BATCH`), as the Phase 1 comments on #4
  say. Moving an expert layer to the GPU now gains much less decode.
- The round-to-round spread of the patched tg64 (13.6–14.3) points at memory placement, so
  Phase 5 (NUMA) is now worth measuring before Phase 4.
- The SIMD float tail (−14% kernel time in cache, #39) matters less now that half of a
  service-split decode token is waiting.

## Deployed (#41)

On 2026-12-13 the live `llama-server` moved to the patched build, built with
`scripts/build-llama-patched.sh` in the deploy clone `~/src/pwl-deploy` at `2062169` (submodule
`0bc838c`; 375 s, `OK: all 122 binaries are Westmere-clean; pwl_vec_dot_mxfp4_q8_0 in
libggml-cpu.so.1.2.0; llama.cpp 0bc838c75 + 2 patches`). The stock build in the same clone was
left as it was (`llama-server` sha256 unchanged). README, "Live service", has the commands.

- **Env file.** `/etc/default/llama-server` was copied to `.pre-41` first (sha256
  `893c95fc…738c`, the same as `.post-34`). The new file, also kept as `.post-41` (sha256
  `98956bd1…39a0`), differs in one line:
  `LLAMA_BIN=/home/aaron/src/pwl-deploy/build/llama-patched/bin/llama-server`, was
  `…/build/llama-stock/bin/llama-server`. `deploy/install-llama-server.sh`: `OK: llama-server is
  up and healthy at http://100.71.141.80:8080 (ready after 10s)`.
- **Checks.** `/proc/<MainPID>/exe` is the patched `llama-server`, and all 45 mapped llama/ggml
  objects come from `build/llama-patched`. `--version` gives `version: 1.1.1-dev (build 13150,
  commit 0bc838c75)` and `/props` `build_info` `b13150-0bc838c75`. The journal has `W ggml_cpu_init: MXFP4 vec_dot =
  pwl_vec_dot_mxfp4_q8_0 (pwl-kernels)` after every start. `/health` answers `ok` on 8080 and
  through `llama-prewarm` on 8081, and both units are active.
- **Rollback test.** Copy `.pre-41`, run the install script: stock `llama-server`, env
  `893c95fc…`, healthy after 10 s on 8080 and 8081. Then `.post-41` and the install script again:
  patched, env `98956bd1…`, healthy after 10 s, kernel line in the journal.
- **Replay.** `tools/config_ab.py --config deployed= --decode-pass --decode-requests 3` on the
  Phase 0 session, against the server on 8080, not with `--via` through the live proxy: #36's
  reply-speed measurement reads that proxy's journal. The env file was restored byte-identical
  afterwards.

| | session TTFT | TTFT median | p90 | cold turn | warm median | decode (3 req.) | peak VRAM | spill |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| #40 patched / patched-2 | 194 / 193 s | 7.0 s | 18.0 s | 55.5 / 55.3 s | 6.5 s | 13.18 / 12.89 tok/s | 7699 MiB | 0 |
| deployed (#41) | 193 s | 7.0 s | 18.0 s | 55.6 s | 6.5 s | **13.46 tok/s** | 7699 MiB | 0 |

Server decode per uncapped request: 14.03 / 13.46 / 13.30 tok/s (#40: 13.82 / 13.18 / 13.13 and
13.70 / 12.80 / 12.89). The cold turn's prefill took 55.2 s, the warm prefill median is 85.4
t/s, and GTT grew the usual 594 MiB.

Outage, 2026-12-13 PST: the deploy restart 13:21:19–13:21:30, the rollback test 13:21:49–13:22:14
(two restarts), and the replay 13:22:19–13:26:48, which restarts the unit at each end and holds
the server meanwhile. About 5.5 min in all. Raw outputs are on the Mac Pro in
`~/src/pwl-issue41/out/`.

## Offload threshold re-tuned (#42)

**Decision: `GGML_OP_OFFLOAD_MIN_BATCH` 4 → 40, deployed.** With the SSSE3 vec_dot the CPU expert
path beats an offloaded ubatch up to about 36 tokens, so the crossover moved from batch 4 (#13)
to batch 40. On the Phase 0 session, session TTFT drops 5% and replay decode rises 12–17%. The
decode gain is a side effect: at 4, Vulkan also offloaded decode's expert-bias adds (below).

### Prefill sweep

`bench/phase1/prefill-sweep.sh` with the deployed build's llama-bench
(`~/src/pwl-deploy/build/llama-patched`), service stopped, 5 reps, now pinned like the service
(`-t 12 -C 0xfff --cpu-strict 1`) and with the experts in the pinned buffer (`-lm none`) in both
columns: `load-mode-none-no-op-offload` (CPU path, new setting) against
`load-mode-none-min-batch-1` (offload at every size). Seconds per batch (one ubatch of N
tokens), from `tools/prefill_sweep.py --seconds`; the t/s are N / s. The second run (28–56)
narrows the crossover.

| batch | CPU path, s (t/s) | offloaded, s (t/s) | #13 CPU (scalar, mmap, unpinned), t/s |
|--:|--:|--:|--:|
| 1 | **0.06** (15.4) | 0.24 (4.1) | 4.7 |
| 2 | **0.10** (19.8) | 0.38 (5.2) | – |
| 4 | **0.17** (23.0) | 0.52 (7.7) | 5.5 |
| 8 | **0.33** (24.0) | 0.65 (12.4) | 5.8 |
| 12 | **0.52** (22.9) | 0.98 (12.3) | 5.7 |
| 16 | **0.65** (24.7) | 1.04 (15.4) | 5.8 |
| 24 | **0.90** (26.8) | 1.14 (21.0) | 5.9 |
| 28 | **1.02** (27.5) | 1.22 (23.0) | – |
| 32 | **1.13** (28.4) | 1.24 (25.9) | 6.0 |
| 36 | **1.27** (28.4) | 1.30 (27.7) | – |
| 40 | 1.39 (28.8) | **1.34** (29.9) | – |
| 48 | 1.63 (29.5) | **1.41** (34.0) | – |
| 64 | 2.10 (30.4) | **1.49** (43.0) | 6.1 |
| 128 | 4.05 (31.6) | **1.79** (71.5) | 6.1 |

CPU sd ≤ 0.7 t/s, offloaded ≤ 2.6 t/s. Sizes 3, 6, 20, 44 and 56 were measured too and fit the
curves.

- **The CPU path is 3–5× faster than #13's** (mostly the kernel; #13's column was also unpinned
  and mmapped) and no longer flat: 15 t/s at batch 1, ~24 at 4–16,
  rising to ~30 as a batch reuses each expert row for more tokens.
- **The offloaded side is unchanged** (#13: 32 tokens 1.25 s, 128 tokens 1.76 s). It is mostly
  the PCIe stream of the CPU experts a ubatch uses: 0.24 s for 1 token and 0.52 s for 4, then
  ~1.1–1.3 s from about 24 tokens, when nearly every expert is used, plus a few ms a token.
- **Crossover: batch 40** (`tools/prefill_sweep.py`: the smallest size from which offload is at
  least as fast at every larger one). At 36 the two are within 0.03 s, inside the offloaded
  side's spread, so the true crossover is about 36–39. #13's estimate for a 3× faster CPU path
  (~20) was low because the CPU path got faster with batch size too.

### What the threshold actually moves

`ggml_backend_vk_device_offload_op` compares `ggml_vk_get_op_batch_size(op)` with the threshold:
the token count for `MUL_MAT_ID` (`ne[2]`), but `ggml_nrows(op)` for any op without a case. The
expert biases (`blk.N.ffn_{gate,up,down}_exps.bias`) match `--n-cpu-moe`'s pattern, so they sit
on the CPU with the expert weights, and `build_moe_ffn` adds them with `ggml_add_id`. That op's
output is `[n_ff, n_expert_used, n_tokens]`, so its rows are 4 × tokens. So:
- **At 4, every decode token offloaded the bias adds of the 14 CPU layers to the GPU** (4 rows ≥ 4)
  while the matmuls ran on the CPU: extra graph splits and bias copies on every token.
- At 40, the bias adds go to the GPU from 10 tokens and the matmuls from 40. The 10–39 mixed range
  costs ≤ 0.04 s per batch against the pure CPU path (llama-bench below vs the sweep).

llama-bench, `-lm none`, service split and pinning, 5 reps, two rounds (4, 40, then 40, 4),
service stopped. Seconds per batch, both rounds agreeing to 0.01 s:

| test | min 4 | min 40 |
|---|--:|--:|
| pp4 | 0.52 s | **0.17 s** |
| pp8 | 0.64 s | **0.33 s** |
| pp16 | 1.08 s | **0.68 s** |
| pp24 | 1.13 s | **0.93 s** |
| pp32 | 1.25 s | **1.17 s** |
| pp39 | **1.34 s** | 1.41 s |
| pp40 / pp64 | 1.36 / 1.45 s | 1.36 / 1.45 s |
| tg64 (round 1 / round 2) | 13.46 ± 0.13 / 14.53 ± 0.04 | **16.63 ± 0.03 / 15.16 ± 0.02** |

The tg64 rounds vary as #40's did (memory placement), but 40 is faster in both, by 4–24%.

### Config A/B

`tools/config_ab.py` on the live service config, `GGML_OP_OFFLOAD_MIN_BATCH` set per arm
(`--config-env`). A watcher logged each server's binary (the deployed patched build) and its
environment's `GGML_OP_OFFLOAD_MIN_BATCH`: every arm ran its own value.

**Phase 0 session** (20 requests), `--decode-pass --decode-requests 3`, order 4, 40, 40-2, 4-2:

| MIN_BATCH | session TTFT | TTFT median | p90 | cold turn | warm median | warm total | decode (3 req.) | peak VRAM | spill |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| #41 deployed (4) | 193 s | 7.0 s | 18.0 s | 55.6 s | 6.5 s | – | 13.46 tok/s | 7699 MiB | 0 |
| 4 | 197 s* | 6.6 s | 18.0 s | 55.5 s | 6.3 s | 134.3 s | 12.72 tok/s | 7699 MiB | 0 |
| **40** | **187 s** | 6.4 s | 17.7 s | 55.2 s | **6.2 s** | **125.0 s** | **14.33 tok/s** | 7699 MiB | 0 |
| **40-2** | **186 s** | 6.4 s | 17.7 s | 55.0 s | **6.2 s** | **124.9 s** | **15.08 tok/s** | 7699 MiB | 0 |
| 4-2 | 193 s | 7.0 s | 18.0 s | 55.4 s | 6.5 s | 130.7 s | 12.87 tok/s | 7699 MiB | 0 |

\* The first arm's request 3 (tool-call-only) streamed a token (3.5 s) and no other arm's did;
without it the 4 arm is 193.7 s, the same as 4-2.

Uncapped decode per request (tok/s): 4: 13.31 / 12.44 / 12.72 and 13.43 / 12.64 / 12.87; 40:
15.03 / 14.24 / 14.33 and 15.74 / 15.08 / 14.89.

**Phase 1 live recording** (31 requests) through a pre-warm proxy of the harness's own
(`--prewarm`, on a loopback port; not the live `llama-prewarm` on 8081), `--turn-gap 275` (#37's
live gap), order 40, 4:

| MIN_BATCH | session TTFT | TTFT median | p90 | cold turn | warm median | warm total | req 28 (29 new tokens) | decode median | pre-warm | spill |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|
| 4 | 228 s | 4.0 s | 12.1 s | 56.4 s | 4.0 s | 171.2 s | 2.7 s | 11.93 tok/s | done, 79.4 s | 0 |
| **40** | **216 s** | **3.7 s** | 11.8 s | 55.8 s | **3.6 s** | **160.5 s** | **1.9 s** | **14.07 tok/s** | done, 78.8 s | 0 |

(#37 on the stock build: 240 s and 3.1 s for request 28.)

- **Every request is faster at 40**, in both sessions, cold and warm alike: typically by 0.3–0.4 s
  (range 0.1–0.9 s; Phase 0 requests 1 and 6 and Phase 1 request 28 gain 0.8–0.9 s). No request
  is slower. Most of it is the 4-token checkpoint batch at the end of each prompt (0.52 → 0.17 s in
  llama-bench), plus the faster decode steps before the first streamed token.
- **Session TTFT −5%** on both sessions (Phase 0 193–194 → 186–187 s, Phase 1 live 228 → 216 s),
  warm-turn total −5–7%. Requests with more than ~40 new tokens prefill on the GPU as before;
  the cold turn is within 0.5 s.
- **The pre-warmed reply** (Phase 1 request 28, 29 new tokens after the pre-warm) now prefills on
  the CPU: 2.7 → 1.9 s. With the pre-warm proxy, that is what a person waits for after reading.
- **Decode +12–17%** in the replays (12.7–12.9 → 14.3–15.1 tok/s), from keeping the bias adds on
  the CPU. #40 and #41 measured the patched build at threshold 4, so their replay decode
  (12.9–13.5) understated it.
- **No spill**: `spilled_mib` 0, peak VRAM 7699 / 7697 MiB, GTT growth 594 / 581 MiB in every arm,
  as before.

### Deployed

`/etc/default/llama-server` was copied to `.pre-42` first (sha256 `98956bd1…39a0`, the same file
as `.post-41`). The new file, also kept as `.post-42` (sha256 `873e2729…7cc1`), differs only in
the `GGML_OP_OFFLOAD_MIN_BATCH` block: the value 4 → 40 and its comment, as in
`deploy/llama-server.env.example`. `~/src/pwl-deploy/deploy/install-llama-server.sh`: `OK:
llama-server is up and healthy at http://100.71.141.80:8080 (ready after 10s)`. The server's
`/proc/<MainPID>/exe` is the patched build, its environment has `GGML_OP_OFFLOAD_MIN_BATCH=40`,
the journal has `MXFP4 vec_dot = pwl_vec_dot_mxfp4_q8_0 (pwl-kernels)`, and `/health` answers
`ok` on 8080 and through `llama-prewarm` on 8081. Rollback test: `.pre-42` and the install
script (threshold 4, healthy after 10 s), then `.post-42` again (40, healthy after 10 s). README,
"Live service", has the commands.

### Outage

2026-12-13 PST, with the service back up between runs for 10–30 s at a time:
- prefill sweeps 13:33:21–13:36:22 and 13:36:49–13:39:10;
- Phase 0 A/B 13:39:31–13:56:58 and Phase 1 live A/B 13:57:00–14:14:33 (each restores the env
  file and restarts the unit at the end; sha256 `98956bd1…39a0` after each);
- llama-bench 14:14:36–14:20:16;
- the deploy 14:21:09–14:21:21 and the rollback test 14:21:28–14:21:51.

About 48 minutes in all. Afterwards both units were active and `/health` answered `ok` on 8080
and 8081. Raw outputs are on the Mac Pro in `~/src/pwl-issue42/bench-results/` and `out/`.

## `--n-cpu-moe` / ubatch re-run (#43)

**Decision: no change. Keep `--n-cpu-moe 14 -ub 2048`.** #15/#16 kept n 14 because n 13 had to
drop to ub 1024 to fit, which cost TTFT for +2–10% decode. With the SSSE3 vec_dot an expert layer
on the CPU costs about 2 ms of a decode token instead of about 14, so the decode side of that
trade is now worth less, and the TTFT cost is unchanged. The other direction, n 15, gains nothing:
at ub 2048 it is slower in both TTFT and decode, and the larger ubatch it might have paid for
spills. `deploy/llama-server.env.example` is unchanged, and the live env file was left
byte-identical (sha256 `873e2729…7cc1`).

All runs used the deployed patched build (`~/src/pwl-deploy/build/llama-patched`) at the deployed
offload threshold, `GGML_OP_OFFLOAD_MIN_BATCH=40` (#42), pinned like the service
(`-t 12 -C 0xfff --cpu-strict 1`).

### Near-full-context fit

`LLAMA_SERVER=~/src/pwl-deploy/build/llama-patched/bin/llama-server PROMPT_TOKENS=56000
bench/phase1/vram-fit.sh`: one 60 845-token cold prefill per config. The script now takes the
offload threshold from `GGML_OP_OFFLOAD_MIN_BATCH` and defaults to the service's 40; #15 ran it
at 4. A larger ubatch needs `-b` raised with it (`-b` caps `-ub`).

| config | model + KV + compute (MiB) | peak VRAM | fdinfo gap | prefill t/s | fits |
|---|--:|--:|--:|--:|---|
| **n 14, ub 2048 (current)** | 5286 + 1590 + 692 | 7779 | 0 | 103.5 | yes |
| n 13, ub 1024 | 5691 + 1566 + 411 | 7866 | 0 | 96.7 | yes |
| n 15, ub 2048 | 4882 + 1590 + 692 | 7360 | 0 | 102.9 | yes |
| n 15, ub 3072 (`-b 3072`) | 4882 + 1614 + 1111 | 7779 | **1015** | 76.6 | spill |
| n 15, ub 4096 (`-b 4096`) | 4882 + 1638 + 1445 | 8085 | **945** | – | spill: `ErrorDeviceLost`, server aborted |

- The two configs #15 measured are where they were: n 14 peaked at 7779 MiB (#15: 7766) and
  n 13 / ub 1024 at 7866 MiB (#15: 7956), at the same prefill speed (#15: 103.7 and 96.8 t/s).
- **n 15 can't buy a larger ubatch.** Moving a layer's experts to the CPU frees 404 MiB, but
  each extra 1024 tokens of ubatch costs ~420 MiB of compute buffer plus KV padding, and at
  61k depth both larger ubatches spill. So n 15 only runs at ub 2048, where it frees VRAM
  nobody uses.

### Config A/B

`tools/config_ab.py --decode-pass --decode-requests 3` against the server on 8080 (not through
the live proxy on 8081), with `n14` = the live `LLAMA_ARGS`, `n13ub1024` =
`--n-cpu-moe 13 -ub 1024`, `n15` = `--n-cpu-moe 15`. Two interleaved rounds per session (n14,
n13ub1024, n15, then n15, n13ub1024, n14). Cold turn and warm median come from
`tools/session_report.py` on each capped replay. No arm spilled: `spilled_mib` 0 in all 12, GTT
growth 594 MiB (Phase 0) and 429 MiB (compaction) in every arm, as in #42.

**Phase 0 session** (20 requests), round 1 / round 2:

| Config | session TTFT | TTFT median | p90 | cold turn | warm median | warm total | decode (3 req.) | peak VRAM |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| **n14** | **190 / 186 s** | 6.3 / 6.4 s | 17.8 / 17.6 s | **55.4 / 55.1 s** | 6.0 / 6.2 s | 128.2 / 124.6 s | 14.81 / 15.06 tok/s | 7699 MiB |
| n13ub1024 | 198 / 198 s | 6.2 / 6.2 s | 18.5 / 18.5 s | 62.3 / 62.3 s | 6.0 / 6.0 s | 129.2 / 128.9 s | **15.47 / 15.40 tok/s** | 7799 MiB |
| n15 | 189 / 193 s | 6.6 / 6.4 s | 17.9 / 17.9 s | 55.9 / 56.0 s | 6.3 / 6.1 s | 126.9 / 130.2 s | 14.41 / 14.56 tok/s | 7293 MiB |

**Compaction session** (`compaction-issue33.jsonl`, 24 requests; request 11 is the summary
request):

| Config | session TTFT | TTFT median | p90 | cold turn | warm median | warm total | summary req. | decode (3 req.) | peak VRAM |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **n14** | **208 / 208 s** | 5.3 / 5.3 s | 17.3 / 17.3 s | **55.9 / 55.8 s** | 5.2 / 5.2 s | 134.1 / 134.6 s | **17.9 / 17.9 s** | 13.33 / 15.00 tok/s | 7687 MiB |
| n13ub1024 | 220 / 221 s | 5.2 / 5.2 s | 18.3 / 18.3 s | 62.9 / 63.0 s | 5.1 / 5.1 s | 136.9 / 137.2 s | 20.4 / 20.4 s | **15.65 / 15.64 tok/s** | 7787 MiB |
| n15 | 213 / 212 s | 5.5 / 5.5 s | 17.6 / 17.6 s | 56.6 / 56.6 s | 5.4 / 5.4 s | 137.7 / 137.4 s | 18.3 / 18.3 s | 13.34 / 13.79 tok/s | 7281 MiB |

Uncapped decode per request (tok/s), round 1 and round 2:

| Session | n14 | n13ub1024 | n15 |
|---|--:|--:|--:|
| Phase 0 | 15.61 / 14.81 / 14.72 and 15.76 / 15.06 / 14.89 | 16.35 / 15.47 / 15.45 and 16.29 / 15.40 / 15.38 | 15.20 / 14.41 / 14.37 and 15.20 / 14.56 / 14.47 |
| compaction | 15.19 / 13.28 / 13.33 and 15.18 / 14.69 / 15.00 | 15.74 / 15.36 / 15.65 and 15.95 / 14.97 / 15.64 | 13.43 / 13.01 / 13.34 and 13.79 / 13.58 / 13.81 |

The compaction session's decode varies more between rounds (n14's round 1 is 1.7 tok/s below its
round 2), the memory-placement spread #40 and #42 saw too. The Phase 0 rounds agree to 0.25 tok/s,
so the per-layer numbers below use those.

### Decode gain per layer

| | n 14 → n 13 (one layer to the GPU) | n 14 → n 15 (one layer to the CPU) |
|---|--:|--:|
| Phase 1 (#15, scalar vec_dot) | 4.57 → 4.88 tok/s: **+0.31 tok/s, −14 ms a token** | – |
| now, Phase 0 session | 14.94 → 15.44 tok/s: **+0.50 tok/s, −2.2 ms a token** | 14.94 → 14.49 tok/s: −0.45 tok/s, +2.1 ms a token |

(Means of the two rounds' 3-request medians.) In tok/s a layer is worth a bit more than Phase 1's
~0.3, because the rate is now 3× higher. In time, which is what a reply waits for, it is worth
6× less: 2 ms of a ~67 ms token instead of 14 ms of a ~219 ms one, so +3% decode instead of +7%.
The compaction session agrees on the direction (n13ub1024 +0.6 tok/s over n14's round 2).

### Why nothing changes

- **n 13 / ub 1024 still costs TTFT where it adds up.** Session TTFT +4–6% (Phase 0 186–190 →
  198 s, compaction 208 → 220–221 s), the cold turn +7 s in both sessions (55 → 62–63 s), the
  summary request +2.5 s (17.9 → 20.4 s). A 2k-token chunk takes two ubatches, and each streams
  the CPU experts over PCIe, which the SSSE3 kernel doesn't touch. The warm median gains
  0.0–0.2 s. Against that, +3% decode saves ~2 s on a 1000-token reply (65 vs 67 s), less than
  one cold turn loses. It also keeps 90 MiB less headroom at 61k.
- **n 15 / ub 2048 is slower in both.** Session TTFT −0.5 to +4% on the Phase 0 session and
  +2% on the compaction session, the cold turn +0.5–0.8 s and the summary request +0.4 s (one
  more layer of experts streams per ubatch), the warm median up to 0.25 s slower, and decode
  −3%. The ~420 MiB of peak VRAM it frees would only help a larger ubatch, which spills (above).
- So the trade-off from #15/#16 holds in the same direction, with less on the decode side. Phase
  7 (#8) could change it by making the PCIe stream per ubatch cheaper. Re-run this A/B and the
  fit check then.

### Outage

2026-12-13 PST, the service back up for about 20 s between runs:
- fit checks 14:30:28–15:03:29 (n 14, n 13 / ub 1024, n 15, n 15 / ub 4096) and 15:03:54–15:17:26
  (n 15 / ub 3072);
- A/B, Phase 0 session 15:17:42–15:45:01, compaction session 15:45:21–16:10:12.

About 100 minutes in all. `config_ab.py` restores the env file and restarts the unit at the end
of each session; sha256 was `873e2729…7cc1` after each and at the end. Afterwards both units
were active, `/health` answered `ok` on 8080 and 8081, the server ran the patched build with
`GGML_OP_OFFLOAD_MIN_BATCH=40`, and the journal had the `MXFP4 vec_dot =
pwl_vec_dot_mxfp4_q8_0` line. Raw outputs are on the Mac Pro in
`~/src/pwl-issue43/bench-results/` (`vram-fit-43*`, `ab43-*`).
