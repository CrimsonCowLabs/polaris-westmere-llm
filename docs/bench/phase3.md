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
