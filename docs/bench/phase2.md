# Phase 2: infrastructure

Same host and model as Phase 1 (`docs/bench/phase1.md`). Stock llama.cpp is the
`third_party/llama.cpp` submodule at `0bc838c`, built by `scripts/build-llama-stock.sh` (#25).

## KL gate between two builds (#28)

`tools/kl_gate.py` is the KL gate for kernel changes: it scores a candidate llama.cpp build's
logits against the stock build's, prints the report and exits 0 on PASS, 1 on FAIL and 2 if it
couldn't run.

```bash
python3 tools/kl_gate.py --stock build/llama-stock --candidate build/llama-patched
# a runtime flag on the candidate side only:
python3 tools/kl_gate.py --stock build/llama-stock --candidate build/llama-stock \
    --name q8_0-kv --candidate-args='-ctk q8_0 -ctv q8_0'
```

- **Setup = Phase 1's KV gate** (#15): the same code corpus (llama.cpp `src/*.cpp` +
  `src/*.h` at `0bc838c` in `git ls-files` order, 5 253 279 bytes; built from the
  submodule's committed files, so a patched working tree doesn't change it), 8k context, 10
  chunks, `-b 2048 -ub 512 -ngl 99 --n-cpu-moe 16 -t 12 -C 0xfff --cpu-strict 1 --load-mode
  none`, and `tools/kld_report.py`'s `GATE`: mean KLD ≤ 0.01, same top p ≥ 98%, PPL ratio
  ≤ 1.005.
- **Reference cache.** The stock run (`--kl-divergence-base`) is made once and kept under
  `bench-results/kl-gate/ref/<model>-<stock commit>-<hash>/ref.kld` (git-ignored), with its
  log and a `key.json`. The hash covers the model file (resolved path, size, mtime), the
  stock commit (read from `llama-perplexity --version`), the corpus's sha256 and the shared
  args. A later run with the same key reuses it, so a gate run costs one llama-perplexity
  pass, not two. A rebuild of the same stock commit counts as the same stock build. The
  reference is renamed into place only after its run succeeds.
- **The known-bad candidate is a runtime flag.** No kernel patch exists yet, and the only
  measured bad numerics on this setup are Phase 1's q8_0 KV cache, which is a flag, not a
  build. So `--candidate-args` adds llama-perplexity args to the candidate run only, and
  the FAIL case is the stock build with `-ctk q8_0 -ctv q8_0`. The same switch gates a
  kernel that ships behind a runtime flag. A deliberately broken build was the alternative,
  but it would only prove that the gate catches a bug we invented, and it wouldn't be
  checkable against Phase 1's table.
- **It needs the GPU.** The model doesn't fit beside the live `llama-server`, so stop the
  service for the run (as the Phase 1 bench scripts do) and run it in tmux.

### Proof runs (2026-12-11)

Stock = the submodule build at `0bc838c` (`build/llama-stock`, Westmere-clean). Every
candidate below is that same build, so the stock-vs-stock row is the gate's noise floor and the
q8_0 rows can be checked against Phase 1's KV table (`docs/bench/phase1.md`, "KV cache type").

| candidate vs stock | mean KLD | 99% KLD | max KLD | same top p | PPL(Q)/PPL(base) | gate | exit |
|---|--:|--:|--:|--:|--:|---|--:|
| stock (no extra args) | 0.000000 | 0.0000 | 0.000 | 100.00% | 1.0000 | PASS | 0 |
| `-ctk q8_0 -ctv q8_0` | 0.0342 ± 0.0014 | 0.810 | 14.88 | 97.03 ± 0.08% | 1.0135 ± 0.0019 | FAIL (all three) | 1 |
| `-ctv q8_0` (f16 K, q8_0 V) | 0.0174 ± 0.0009 | 0.349 | 8.38 | 98.04 ± 0.07% | 0.9960 ± 0.0013 | FAIL (KLD) | 1 |

- **Stock vs stock passes with KLD 0** to within the uint16 log-prob storage, as Phase 1's
  f16 repeat run did.
- **The q8_0 rows match Phase 1's to every printed digit** (q8_0 K + V: 0.0342 ± 0.0014,
  0.810, 14.88, 97.03 ± 0.08%, 1.0135 ± 0.0019; f16 K / q8_0 V: 0.0174 ± 0.0009, 0.349, 8.38,
  98.04 ± 0.07%, 0.9960 ± 0.0013). The gate reproduces #15's setup, the submodule build gives
  the same logits as the hand-built `~/src/llama.cpp`, and `GGML_OP_OFFLOAD_MIN_BATCH=4`, set
  for #15's runs but not here, makes no difference at `-ub 512`.
- **The reference is reused.** The first run made it (about 12 min); every later run logged
  `reusing the stock reference logits` and made just the candidate pass (744–746 s each).
- Cost: a gate run takes about 12.5 min with the reference cached, or 25 min without it,
  and the live service has to be stopped for that long.

## Patched build: MXFP4 vec_dot from the Rust crate (#27)

`scripts/build-llama-patched.sh` builds `build/llama-patched/` from the submodule plus
`patches/llama.cpp/` (README, "Patched build" and "Patch set"). The CPU backend's MXFP4 vec_dot
is `pwl_vec_dot_mxfp4_q8_0`, the scalar port from #26, so the build should behave exactly like
stock: any difference would be a plumbing bug. `bench/phase2/patched-vs-stock.sh` runs the
checks below. Stock is `build/llama-stock` from the same checkout.

### Build (2026-12-11)

- **From a fresh clone** of the branch (`git clone` + `git submodule update --init`), the
  patches apply to the submodule at `0bc838c` and `build-llama-patched.sh` builds from scratch:
  `OK: all 122 binaries are Westmere-clean; pwl_vec_dot_mxfp4_q8_0 in libggml-cpu.so.1.2.0;
  llama.cpp 0bc838c75 + 2 patches`. `build-llama-stock.sh` still builds and passes its guard
  (122 binaries), and the submodule and the outer repo are clean afterwards.
- **Linking.** Linking `libpwl_kernels.a` itself pulled compiler_builtins' weak `fmaxf`,
  `fminf`, `roundf` and `sqrtf` into `libggml-cpu.so` in place of libm's, even with `-lm` ahead
  of the archive on the link line. So `build-kernels.sh` now prelinks `pwl_kernels.o`
  (`ld -r -u pwl_vec_dot_mxfp4_q8_0`, every other symbol made local), and the patch links that.
  It contains the crate's own code only: no std, nothing undefined. Against stock, the patched
  `libggml-cpu.so` gains exactly two symbols (`pwl_vec_dot_mxfp4_q8_0` and the inner
  `pwl_kernels::mxfp4::vec_dot_mxfp4_q8_0`) plus the log line's statics, its `ldd` list is
  unchanged, and it is 4 KB smaller (1 078 304 vs 1 082 280 bytes). None of std's AVX2/FMA code lands in any binary, and the guard passes on all 122.

### Runtime confirmation and greedy identity

The patched build logs `W ggml_cpu_init: MXFP4 vec_dot = pwl_vec_dot_mxfp4_q8_0 (pwl-kernels)`
once at startup (llama-server, llama-completion and llama-bench all print it; stock prints
nothing). Each build's llama-server answered one `/completion`: 48 tokens, `temperature 0`,
`seed 42`, `-t 12 -C 0xfff --cpu-strict 1 --load-mode none -c 4096`. perf sampled the server
during the request.

| split | stock vs patched tokens | MXFP4 vec_dot in the perf profile (share of samples) |
|---|---|---|
| `-ngl 99 --n-cpu-moe 14` (service split) | identical, 48/48 | stock `ggml_vec_dot_mxfp4_q8_0` 81.0%; patched `pwl_kernels::mxfp4::vec_dot_mxfp4_q8_0` 81.6% + wrapper 0.07% |
| `-dev none` (CPU only), 4 runs | identical, 48/48 each | stock 77.3–78.3%; patched 78.2–78.7% + wrapper 0.06% |

In the patched profiles `ggml_vec_dot_mxfp4_q8_0` has no samples at all, so every MXFP4 dot
product on the CPU ran through the crate.

### llama-bench

Service split and Phase 1 thread settings: `-ngl 99 -ncmoe 14 -t 12 -C 0xfff --cpu-strict 1
-b 2048 -ub 2048 -lm none -p 4,128 -n 64 -r 5`, `GGML_OP_OFFLOAD_MIN_BATCH=4`, service stopped.
Three rounds, interleaved stock, patched, stock, ... Each cell is the round's mean ± sd over 5
reps, then the mean ± sd over all 15 reps.

| test | stock (rounds) | patched (rounds) | stock, all 15 | patched, all 15 |
|---|---|---|--:|--:|
| pp4 | 7.75 / 7.75 / 7.87 | 7.76 / 7.74 / 7.79 | 7.79 ± 0.43 | 7.76 ± 0.44 |
| pp128 | 72.60 / 72.87 / 72.84 | 72.81 / 72.88 / 72.90 | 72.77 ± 0.78 | 72.86 ± 0.93 |
| tg64 | 4.56 ± 0.07 / 4.57 ± 0.06 / 4.53 ± 0.02 | 4.51 ± 0.01 / 4.49 ± 0.01 / 4.51 ± 0.03 | 4.55 ± 0.05 (4.44–4.62) | 4.50 ± 0.02 (4.47–4.53) |

Prefill is the same: with `GGML_OP_OFFLOAD_MIN_BATCH=4`, every pp batch runs on the GPU. The
patched tg64 came out 1.2% lower in all three rounds, but the patched range sits inside stock's
4.44–4.62, and Phase 1 measured this setting at 4.48 ± 0.07 and 4.57 ± 0.03 on different runs.
To isolate the kernel, a CPU-only check (`-dev none -ngl 0`, same threads, `-p 0 -n 32 -r 5`,
three interleaved rounds, service up but idle with 0 decodes) shows no gap, and the patched build
is, if anything, faster:

| tg32, CPU only | rounds | all 15 |
|---|---|--:|
| stock | 2.75 / 2.75 / 2.73 | 2.743 ± 0.022 |
| patched | 2.74 / 2.82 / 2.75 | 2.768 ± 0.039 |

The single 48-token llama-server requests above lean the same way as the GPU llama-bench rows:
stock 2.77–2.80 vs patched 2.76–2.77 tok/s CPU-only (4 runs each), and 4.33 vs 4.28 tok/s with
the service split (1 run), all within the llama-bench spread. Both builds compile the kernel to an
unrolled scalar loop, gcc -O3 for ggml and rustc for the crate, with no SIMD in either (254 vs
284 instructions). **Decode matches stock within run-to-run noise.**

Outage for the GPU runs: 20:34:54–20:44:53 (10 min). The service came back on
`~/src/llama.cpp/build/bin/llama-server`, `/health` answered `ok`, and `/etc/default/llama-server`
was byte-identical to its backup.

## Kernel microbenchmark (#29)

`cargo bench -p pwl-difftest --bench kernels` times each kernel against its ggml reference,
on the same blocks (README, "Kernel crate", "Microbenchmark"). `tools/bench_compare.py OLD NEW`
compares two results files. The baseline for Phase 3 is `docs/bench/phase2-kernels.json`,
which is run 2 below.

- **Setup.** Rows of 90 blocks (2880 elements, a gpt-oss-20b row), each multiplied with one
  Q8_0 activation row. There are two working sets: **in-cache** is 8 MXFP4 rows (15.3 KB
  with the activation row, in L1), and **streamed** is 64 MiB of rows read once per pass.
  Single-threaded, pinned to **CPU 23** (`sched_setaffinity`). Every CPU in 12–23 is a
  hyperthread sibling of one of the llama-server's CPUs 0–11 (`lscpu -e`), so this one is the
  sibling of CPU 11, on socket 1. The service was up but idle (load average 0.7–0.9), with
  the `schedutil` governor. Each run is 5 processes in turn, each with 101 in-cache and 15
  streamed samples per implementation, interleaved kernel/reference. The two runs are back to
  back at `61cc704`, 2026-12-12 05:33 and 05:34 UTC.
- **The spread is the range of the 5 process medians**, shown in brackets. Within one
  process the IQR is about 0.05%, but a process's address-space layout moves the median by
  more than that. Seven single-process runs gave Rust in-cache medians of 40.06–40.16 and
  ggml in-cache medians of 39.69 or 39.80. So one process's IQR understated run-to-run
  variation tenfold, and two back-to-back runs didn't agree within it. Pooling processes fixes
  that.

ns per MXFP4 block (median [process medians]):

| working set | impl | run 1 | run 2 | rust/ggml |
|---|---|--:|--:|--:|
| in-cache | rust | 40.14 [40.08–41.62] | 40.16 [40.13–40.18] | 1.009 / 1.009 |
| in-cache | ggml | 39.80 [39.70–39.81] | 39.80 [39.80–39.81] | |
| streamed | rust | 41.05 [40.98–42.58] | 41.05 [41.04–41.06] | 1.013 / 1.013 |
| streamed | ggml | 40.53 [40.52–40.54] | 40.52 [40.52–40.53] | |

GB/s at the median, both runs: weight + activation bytes (51 per block) / weights only (17):

| working set | rust | ggml |
|---|--:|--:|
| in-cache | 1.270 / 0.423 | 1.281 / 0.427 |
| streamed | 1.242 / 0.414 | 1.258–1.259 / 0.419–0.420 |

- **Rust vs ggml: the Rust port is 0.9% (in cache) and 1.3% (streamed) slower than ggml's
  scalar loop**, the same in both runs. Both are unrolled scalar code, and rustc's version is
  284 instructions against gcc's 254 (#27). Decode showed no gap within its noise (#27,
  "llama-bench").
- **Run 1 vs run 2:** `bench_compare.py` gives 1.000x on all four rows, all within spread. In
  run 1, one of the five processes landed in a slower layout for the Rust kernel (41.62 /
  42.58 ns, +3.7%). The pooled median ignored it, and the process-median range shows it.
- **Streamed costs only 2% more than in-cache, so the scalar kernel is compute-bound, not
  memory-bound.** One core streams weights at 0.41 GB/s. Even all 12 decode cores at that
  rate would read about 5 GB/s, a quarter of the roughly 21 GB/s the two sockets deliver in
  decode. That headroom is what Phase 3's SSSE3 kernel targets. Its run is compared against
  `docs/bench/phase2-kernels.json`.
- Raw outputs (`run1/run2.json`, `.log`, `compare.txt`) are on the Mac Pro in
  `~/src/pwl-issue29/bench-results/kernels/`.

## Phase 2 gate (#30)

The whole Phase 2 pipeline, run once end to end on the patched build with the scalar port, from
the documented commands and a fresh tree. The expected result was parity everywhere, and that
is what it gave. This is the pipeline Phase 3's SSSE3 kernel plugs into.

- **Tree.** A fresh `git clone --recurse-submodules` of `main` at `fe8420b` on the Mac Pro,
  submodule at `0bc838c`. Every tracked file was identical to the MacBook worktree
  (`rsync -n --checksum`). It was cloned, not rsynced, because an rsynced worktree leaves the
  submodule without git, and `build-llama-patched.sh` and `kl_gate.py` need it (#31).
- **Builds** (service up, CPU only): `scripts/build-kernels.sh`, `scripts/build-llama-stock.sh`
  (363 s) and `scripts/build-llama-patched.sh` (369 s) built from scratch. Their guards passed:
  `OK: all 122 binaries are Westmere-clean; llama.cpp 0bc838c75` for stock, and the same plus
  `pwl_vec_dot_mxfp4_q8_0 in libggml-cpu.so.1.2.0; llama.cpp 0bc838c75 + 2 patches` for patched.
  `cargo clippy --release --all-targets` is clean.

### Step 1: differential test

`cargo test --release`: 19 tests pass, 0 fail. The port matches both
`ggml_vec_dot_mxfp4_q8_0` (the x86 function the stock build dispatches) and `_generic` bit for
bit, the E8M0 and FP16 conversions match ggml for every input, and the harness's own
should-fail tests (a kernel one ulp off, a kernel that writes nothing) fail as they should.

### Step 2: microbenchmark

`cargo bench -p pwl-difftest --bench kernels -- --out bench-results/kernels/gate.json`
(2026-12-12 05:52 UTC, CPU 23, service up and idle), then
`tools/bench_compare.py docs/bench/phase2-kernels.json bench-results/kernels/gate.json`.
ns per MXFP4 block, median [process medians]:

| working set | impl | baseline (#29) | gate | speed-up | within spread |
|---|---|--:|--:|--:|---|
| in-cache | rust | 40.16 [40.13–40.18] | 40.15 [40.12–40.16] | 1.000x | yes |
| in-cache | ggml | 39.80 [39.80–39.81] | 39.81 [39.70–39.82] | 1.000x | yes |
| streamed | rust | 41.05 [41.04–41.06] | 41.07 [41.05–41.07] | 1.000x | yes |
| streamed | ggml | 40.52 [40.52–40.53] | 40.54 [40.53–40.56] | 1.000x | no |

**No regression.** rust/ggml is 1.009 in cache and 1.013 streamed, as in #29. The one row
outside its spread is ggml's own reference, 0.02 ns (0.05%) slower, with process-median ranges
only 0.01–0.03 ns wide; the Rust rows are inside theirs.

### Step 3: KL gate

`python3 tools/kl_gate.py --stock build/llama-stock --candidate build/llama-patched`, service
stopped. The stock reference was #28's, copied into this tree's default cache: the key
(model, stock commit `0bc838c75`, corpus sha256 `17076bc1…`, args) matched, the run logged
`reusing the stock reference logits`, and only the candidate pass ran (743 s).

| candidate vs stock | mean KLD | 99% KLD | max KLD | same top p | PPL(Q)/PPL(base) | gate | exit |
|---|--:|--:|--:|--:|--:|---|--:|
| patched (scalar port) | 0.000000 ± 0.000000 | 0.0000 | 0.000 | 100.00 ± 0.00% | 1.0000 ± 0.0000 | PASS | 0 |

**PASS, with KLD 0**: the patched build's logits equal stock's, as stock vs stock did in #28.

### Step 4: config A/B replay

`tools/config_ab.py --decode-pass --decode-requests 3` on the full Phase 0 session (20
requests), both configs the live Phase 1 `LLAMA_ARGS` and env file, with
`--config-env stock=LLAMA_BIN=…/build/llama-stock/bin/llama-server` and
`--config-env patched=LLAMA_BIN=…/build/llama-patched/bin/llama-server`. A watcher logged
`/proc/<MainPID>/exe` for every server process: each arm ran its own binary, and the patched
servers logged `MXFP4 vec_dot = pwl_vec_dot_mxfp4_q8_0 (pwl-kernels)` at startup. Run 1 was
stock then patched; the paired decode rates in it leaned to stock (below), so run 2 repeated
it in the other order, for stock, patched, patched, stock.

| Config | session TTFT | TTFT median | p90 | cold turn | warm median | warm total | peak VRAM | fdinfo gap | GTT growth | decode (3 req.) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Phase 1 baseline (#16, hand-built) | 201 s | 7.4 s | 18.3 s | 56.1 s | 6.9 s | 137.4 s | 7699 MiB | 0 | – | 4.65 tok/s |
| stock, run 1 | 201 s | 7.4 s | 18.4 s | 56.0 s | 6.9 s | 137.4 s | 7699 MiB | 0 | +594 MiB | 4.45 tok/s |
| patched, run 1 | 201 s | 7.4 s | 18.3 s | 55.9 s | 6.9 s | 137.5 s | 7699 MiB | 0 | +594 MiB | 4.47 tok/s |
| patched, run 2 | 201 s | 7.4 s | 18.4 s | 55.8 s | 6.9 s | 137.2 s | 7699 MiB | 0 | +594 MiB | 4.54 tok/s |
| stock, run 2 | 201 s | 7.4 s | 18.5 s | 55.9 s | 6.9 s | 137.6 s | 7699 MiB | 0 | +594 MiB | 4.48 tok/s |

Uncapped decode per request (first 3 requests, t/s): stock 4.34 / 4.45 / 4.57 and
4.37 / 4.62 / 4.48; patched 4.28 / 4.47 / 4.48 and 4.32 / 4.59 / 4.54.

- **Prefill is identical**, to the tenth of a second, and so is the Phase 1 baseline: session
  TTFT 201 s, warm median 6.9 s and cold turn 56 s in all four arms. Prefill runs on the GPU,
  which the patch doesn't touch.
- **No spill.** The fdinfo gap is 0 in every arm, with the same peak VRAM as #16. GTT grows the
  usual 594 MiB (#15).
- **Decode is at parity within run-to-run noise.** The 3-request medians are 4.45 / 4.48 for
  stock and 4.47 / 4.54 for patched. Every arm is under #16's 4.65, stock as much as patched:
  replies aren't greedy, so their lengths and rates vary between runs (#25 saw 4.40–4.58 on
  the same setup). The 8-token decode rates of the capped pass, paired request by request,
  were 1.7% lower for patched in run 1 (16 of 20 requests), which is why run 2 was done. In
  run 2 the ratio was 1.001 (8 of 20 lower), and with each request's two runs averaged the paired median is −0.4%. That
  is what #27 saw (tg64 1.2% under, inside stock's range; CPU-only no gap), and in the
  direction of the port's 1.0–1.3% per-block cost in step 2, but not resolvable from noise
  here.

Outage: 2026-12-11 21:53:24–22:30:22 PST (37 min): the KL gate, run 1, and after a 35 s
return of the live service (22:17:35–22:18:11), run 2. Each run's `EXIT` trap restored
`/etc/default/llama-server` from its backup and restarted the unit. Afterwards `/health`
answered `ok`, the server was `~/src/llama.cpp/build/bin/llama-server` again, and the env file
was byte-identical to the backup (`cmp`). Raw outputs are on the Mac Pro in
`~/src/pwl-issue30/` (`out/`, `bench-results/`).

**Gate result: PASS.** Bit-identical kernel, KLD 0, no microbenchmark regression against
#29's baseline, and the replay at parity with stock and with the Phase 1 baseline.
