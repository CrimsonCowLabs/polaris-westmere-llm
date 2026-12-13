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

### Patched build

The patched build is the same llama.cpp with the CPU backend's MXFP4 vec_dot taken from the Rust
crate (see "Kernel crate" below). It builds on the Mac Pro, beside the stock one:

```sh
source ~/.cargo/env
scripts/build-llama-patched.sh  # -> build/llama-patched/bin/llama-server
```

It runs `scripts/build-kernels.sh`, clones the submodule's checked-out commit into
`build/llama-patched-src` (`git clone --shared`, so no objects are copied), applies the patch set
there, and builds it with the stock flags plus `-DGGML_CPU_PWL_KERNELS=ON`. The submodule itself
is never modified, so `build/llama-stock` and `tools/kl_gate.py`'s corpus stay stock. Each run
resets the copy to the submodule's commit before patching, so a rerun or a bump starts clean.
The guard scans every binary, as for stock, and also requires one of them (`libggml-cpu.so`) to
define `pwl_vec_dot_mxfp4_q8_0`. `scripts/build-llama-patched.sh <build dir>` builds somewhere
else.

llama.cpp links `target/release/pwl_kernels.o`, not the staticlib. `build-kernels.sh` prelinks
it (`ld -r -u <each export>`) so it holds the exports and only what they pull in, which today is
the crate's own code and nothing from std, and makes every other symbol local. Linking
`libpwl_kernels.a` directly would let compiler_builtins' weak `fmaxf`, `fminf`, `roundf` and
`sqrtf` replace libm's inside `libggml-cpu.so`, even with `-lm` ahead of it on the link line.
The guard scans the object whole, and fails if it leaves any symbol undefined (a panic path
into std, say), which would otherwise link and only fail when the library loads.

At startup the patched CPU backend logs, once, that its MXFP4 vec_dot is the crate's. It logs at
warning level, so it shows at the default verbosity in every tool:

```
0.00.078.056 W ggml_cpu_init: MXFP4 vec_dot = pwl_vec_dot_mxfp4_q8_0 (pwl-kernels)
```

The line is printed under the same `#ifdef` as the hook, so it says the build has the hook. That
the kernel actually runs is shown by the build's symbol check, and by the perf profile that
`bench/phase2/patched-vs-stock.sh` takes (`docs/bench/phase2.md`).

### Patch set

`patches/llama.cpp/NNNN-*.patch` are `git format-patch` files against the pinned commit, applied
in name order with `git apply`:

| Patch | What it does |
|---|---|
| `0001-ggml-cpu-build-option-...` | Build glue: the CMake option `GGML_CPU_PWL_KERNELS` (default OFF) plus `GGML_CPU_PWL_KERNELS_OBJ` / `_INCLUDE`. With the option ON, `ggml-cpu` adds `pwl_kernels.o` to its sources and defines `GGML_USE_CPU_PWL_KERNELS`. |
| `0002-ggml-cpu-route-the-MXFP4-...` | The hook: under `GGML_USE_CPU_PWL_KERNELS`, the `GGML_TYPE_MXFP4` entry of ggml-cpu.c's type-traits table points `.vec_dot` at `pwl_vec_dot_mxfp4_q8_0`, and `ggml_cpu_init` logs it once. |

With the option OFF the patched tree builds stock. Keep the patches minimal and gated, one
concern per patch.

**After a submodule bump** (or to change a patch), regenerate the set on the new commit:

```sh
git -C third_party/llama.cpp fetch origin && git -C third_party/llama.cpp checkout <new commit>
rm -rf /tmp/llama-patches
git clone --shared --no-checkout third_party/llama.cpp /tmp/llama-patches
cd /tmp/llama-patches && git checkout --detach <new commit>
git am -3 /path/to/repo/patches/llama.cpp/*.patch   # fix conflicts, `git am --continue`
# edit and `git commit --amend` here to change a patch
rm /path/to/repo/patches/llama.cpp/*.patch
git format-patch --no-signature --zero-commit -o /path/to/repo/patches/llama.cpp <new commit>
```

Then rebuild both trees (`scripts/build-llama-stock.sh`, `scripts/build-llama-patched.sh`), and
commit the submodule pointer and the refreshed patches together. `build-llama-patched.sh` fails
before cmake runs if a patch doesn't apply, naming the patch. Rerun the benchmarks, as for any
bump (`AGENTS.md`).

## Rust toolchain

The kernel crate builds with stable Rust, and its tests and benchmarks have to run on the Westmere
host itself: the MacBook is arm64. On the Mac Pro, Rust is installed per user with rustup
(stable **1.100.1**, `x86_64-unknown-linux-gnu`, installed 2026-12-11):

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
source ~/.cargo/env
rustc --version
```

## Kernel crate

The Westmere kernels are a Rust crate, `kernels/` (`pwl-kernels`, no dependencies). It builds a
staticlib, `libpwl_kernels.a`, and `scripts/build-kernels.sh` prelinks from it the object the
llama.cpp patch set links, `pwl_kernels.o` (see "Patched build"). Each kernel is exported over
the C ABI with the signature of the ggml-cpu slot it replaces (`kernels/include/pwl_kernels.h`):

| Export | Replaces | Signature | Runs |
|---|---|---|---|
| `pwl_vec_dot_mxfp4_q8_0` | `ggml_vec_dot_mxfp4_q8_0` | `ggml_vec_dot_t` | SSSE3 kernel (`mxfp4::vec_dot_ssse3`), bit-identical to stock |

**CPU requirement: SSSE3.** The crate builds for baseline x86-64 and enables SIMD per function
with `#[target_feature(enable = "ssse3")]`. Nothing checks the CPU at run time: the crate is
linked only into the host-only patched build, which is compiled for SSE4.2 (`GGML_SSE42=ON`)
and so already needs SSSE3 (see `# Safety` on `vec_dot` in `kernels/src/mxfp4.rs`). Nothing
past SSSE3 is used, and `build-kernels.sh`'s guard rejects AVX and newer. On a non-x86_64
target the export falls back to the scalar port.

The crate keeps each kernel's **scalar port** as an internal reference
(`pwl_kernels::reference::*`, ordinary Rust symbols, not exported to C): the differential
tests check the SIMD export against both ggml and the port, and the microbenchmark times all
three.

`kernels/difftest/` (`pwl-difftest`) is test-only. Its `build.rs` compiles ggml's own quants
sources from the submodule (`ggml-cpu/quants.c`, `ggml-cpu/arch/x86/quants.c`,
`ggml-quants.c`) with the stock build's flags (`-O3 -msse4.2`, no AVX/FMA/F16C, no fast-math),
and the tests require the kernels to match those references bit for bit, on random and
edge-case blocks.

Build and test on the Mac Pro, from the repo root (init the submodule first). The tests compare
against ggml's x86 build, so `pwl-difftest` only builds for x86_64: `cargo` fails on the MacBook.

```sh
source ~/.cargo/env
cargo build --release
cargo test --release              # includes the differential tests
cargo clippy --release --all-targets
scripts/build-kernels.sh          # libpwl_kernels.a + pwl_kernels.o, Westmere guard over both
```

`PWL_DIFFTEST_SEED=<u64> cargo test --release` reruns the differential tests on other random
data. A failure prints the seed and the first differing rows.

### Microbenchmark

`kernels/difftest/benches/kernels.rs` times each kernel's export (impl `rust`) and its internal
references (`scalar`, the scalar port) against its ggml reference (`ggml`), on the same blocks, with the same reference build as the differential tests. On the Mac Pro, from the repo
root:

```sh
cargo bench -p pwl-difftest --bench kernels -- --out bench-results/kernels/run1.json
python3 tools/bench_compare.py bench-results/kernels/run1.json bench-results/kernels/run2.json
```

- It runs single-threaded, pinned to one CPU (`--cpu N`, default 23). The live llama-server
  decodes on CPUs 0–11, and every CPU in 12–23 is a hyperthread sibling of one of those, so
  check that the service is idle. Each kernel runs on rows of 90 blocks (a gpt-oss-20b row) in
  two working sets. **in-cache** is 12 KiB of weight rows (8 MXFP4 rows) that stay in L1,
  which gives the compute ceiling. **streamed** is 64 MiB of weight rows, several times the
  L3, read once per pass, as in decode. Both sets multiply a single activation row, as decode
  does, so the activations stay in cache. The harness checks that every implementation agrees
  with the reference bit for bit on the data, warms up, then takes 101 in-cache and 15
  streamed samples per implementation, interleaved: forwards, then backwards, rotating by one
  every two samples (rust scalar ggml, ggml scalar rust, scalar ggml rust, ...). It does all
  of that in 5 child processes in turn and pools the samples (about a minute in all). A process's
  address-space layout moves a median by more than one process's IQR, so the **spread** to
  compare runs by is the range of the 5 process medians. It prints the median ns per weight
  block with that range, the IQR and min–max, and GB/s. **GB/s** counts the weight
  plus activation bytes the kernel reads per block (51 for MXFP4 × Q8_0). **weights only**
  counts the weight bytes (17), which in the streamed set are the only bytes that come from
  RAM. Compare that number with one core's share of the memory system: STREAM gives about
  21.5 GB/s across both sockets, so about 1.8 GB/s per decode core (12 threads).
- The results file is JSON (`pwl-kernel-bench/1`), with one line per kernel × implementation
  × working set, and records the host, CPU, governor, git sha and date. `--out` paths are
  relative to the repo root, and the default is `bench-results/kernels/<UTC date>.json`. Set
  `PWL_BENCH_GIT_SHA` when running from a copy without `.git`. `tools/bench_compare.py OLD NEW`
  prints the speed-up per row (old / new median) and whether the two runs' process-median
  ranges overlap. The Phase 2 scalar baseline is `docs/bench/phase2-kernels.json`; the Phase 3
  SSSE3 baseline, the one to compare a new kernel run with, is `docs/bench/phase3-kernels.json`
  (`docs/bench/phase3.md`).

Adding a kernel needs no harness change: export it from `kernels/src/lib.rs` (plus its line in
`pwl_kernels.h`), declare its ggml reference in `kernels/difftest/src/ggml_ref.rs`, add a test
in `kernels/difftest/tests/` that calls `check_vec_dot` or `check_quantize_row`, and add one
line to `kernels/difftest/benches/kernels.rs` with the same implementations
(`b.vec_dot::<X, Y>(name, &[("rust", export), ("scalar", port)], reference)`). A new block type also needs a `Block` impl (random blocks + edge cases)
in `kernels/difftest/src/blocks.rs`, which both the tests and the benchmark use.

### Syncing a MacBook working copy to the Mac Pro

Commits are signed on the MacBook, so code is often edited there and built on the Mac Pro.
Sync it onto a real clone, never into an empty directory:

```sh
# once, on the Mac Pro
git clone --recurse-submodules git@github.com:CrimsonCowLabs/polaris-westmere-llm.git ~/src/<dir>

# each sync, from the MacBook working copy (a git worktree works too)
rsync -rlp --checksum --delete --exclude .git --exclude /third_party/llama.cpp/ \
  --exclude /bench-results/ --exclude build/ --exclude target/ \
  ./ aaron@ubuntu-macpro:~/src/<dir>/
```

- **`--exclude .git`, with no trailing slash.** In a git worktree, `.git` is a *file* that
  points at a MacBook path, and `.git/` only matches directories. The pattern also stops
  `--delete` from removing the host clone's own `.git` (#31).
- **`--exclude /third_party/llama.cpp/`: the sync never touches the submodule.** The host
  clone's own submodule checkout is what builds use. The submodule is never edited in place
  (patches are applied to a copy), so there's nothing to carry. Without this exclude, syncing
  from a worktree whose submodule isn't initialised (an empty directory, which is the default
  for a new worktree) makes `--delete` wipe the host's submodule: about 5.6k files. Copying a
  worktree's submodule `.git` *file* would also leave it without a usable repository, and
  `scripts/build-llama-patched.sh` and `tools/kl_gate.py` both need that repository.
- **`--exclude /bench-results/`: host-only results survive.** `bench-results/` is ignored by
  git and holds recordings and benchmark output that exist only on the host. Without the
  exclude, `--delete` removes them on every sync.
- **`-rlp --checksum`, not `rsync -a`.** Keeping an older mtime on a changed file makes cargo
  keep a stale build.
- **If your branch moves the submodule pin,** check out the new commit in the host clone's
  submodule: the sync carries files, not the pin.

## Live service

The Mac Pro serves gpt-oss-20b to OpenCode with the `llama-server` systemd unit
(`deploy/llama-server.service`). Its settings are in `/etc/default/llama-server`, which is
host-local: `deploy/llama-server.env.example` is the reference copy, with the reasons for each
flag.

**Which build it runs (#41):** the repo's **patched** build with the SSSE3 MXFP4 vec_dot
(`scripts/build-llama-patched.sh`; Phase 3, `docs/bench/phase3.md`), from a dedicated clone that
exists only to serve it:

```
LLAMA_BIN=/home/aaron/src/pwl-deploy/build/llama-patched/bin/llama-server
```

The stock build of the same commit, `build/llama-stock` in the same clone, stays beside it as
the rollback (#34 deployed it). The patched build gives the same output as stock (KL gate KLD 0,
greedy token-identical) and decodes about 3× faster: llama-bench tg64 4.55 → 14.0 tok/s,
replay decode about 4.5 → 13 tok/s (#40). Prefill is unchanged. Three ways to tell which build
is running:

```sh
sudo readlink /proc/$(systemctl show -p MainPID --value llama-server)/exe
journalctl -u llama-server -b -o cat | grep 'MXFP4 vec_dot'   # patched only:
#   W ggml_cpu_init: MXFP4 vec_dot = pwl_vec_dot_mxfp4_q8_0 (pwl-kernels)
curl -s http://100.71.141.80:8080/props | python3 -c 'import json,sys; print(json.load(sys.stdin)["build_info"])'
```

The last prints the llama.cpp build (`b13150-0bc838c75`), the same for both builds.

**The patched build needs SSSE3, and nothing checks for it at run time.** There is no CPU
detection and no fallback to ggml's own vec_dot: on a CPU without SSSE3 the first MXFP4 dot
product dies with an illegal instruction (see "Kernel crate", "CPU requirement"). Both builds
are compiled for SSE4.2 (`GGML_SSE42=ON`), which already implies SSSE3, so on Westmere this adds
no requirement. Don't copy either build to another host without checking
`grep -wc ssse3 /proc/cpuinfo` (and `sse4_2`).

Don't build into `~/src/pwl-deploy` for experiments, and don't point the service at a working
copy or a scratch clone. The binaries in a CMake build dir find their `libggml*.so` and
`libllama.so` through an absolute RPATH into that same dir, so a build can't be moved or
renamed once built.

`deploy/install-llama-server.sh` installs the unit and the chat template, restarts the service
and waits for `/health` (`HEALTH_TIMEOUT`, default 300 s). It exits non-zero, with the reason
and the journal's tail, if the server doesn't come up. It never rewrites an existing
`/etc/default/llama-server`: it only creates one from the example on a first install. So a
change to `LLAMA_ARGS` or `LLAMA_BIN` is an edit of that file on the host, then a rerun of the
install script.

### Rebuilding after a submodule bump or a kernel change

Once the change is on `main` and its gate has passed (a kernel change: differential tests, KL
gate and decode A/B, as in `docs/bench/phase3.md`; a submodule bump: rerun the benchmarks,
`AGENTS.md`), on the Mac Pro:

```sh
cd ~/src/pwl-deploy
git pull --ff-only && git submodule update --init
source ~/.cargo/env
scripts/build-llama-patched.sh        # kernels + patch set, rebuilds build/llama-patched in place
scripts/build-llama-stock.sh          # after a submodule bump only: keeps the rollback on the same commit
deploy/install-llama-server.sh        # restarts on the new build, waits for /health
sudo readlink /proc/$(systemctl show -p MainPID --value llama-server)/exe
journalctl -u llama-server -n 200 -o cat | grep 'MXFP4 vec_dot'
```

`build-llama-patched.sh` rebuilds the kernel crate (`scripts/build-kernels.sh`), resets
`build/llama-patched-src` to the submodule's commit and reapplies the patch set, so the one
command covers both a kernel change and a bump. A patch that no longer applies after a bump
fails before cmake runs: refresh the patch set ("Patch set" above), and the service keeps
running the old build meanwhile. A kernel-only change leaves the stock build alone; rebuild it
after a bump so the rollback stays on the same llama.cpp commit.

Build first, then restart straight away. The running server keeps the files it loaded: the
linker writes each binary and library as a new file (a new inode) rather than over the old
one, so the build doesn't disturb it. But any start between the build and the restart (a
crash and `Restart=on-failure`, say) gets the new build, so don't leave a rebuilt tree
unrestarted. If the bump changes recommended flags, edit `/etc/default/llama-server` before
the install script runs. If the new build fails its health check, roll back (below), fix, and
rebuild.

### Rollback

**Offload threshold (#42).** `/etc/default/llama-server.pre-42` is the env file from before #42
(sha256 `98956bd1…39a0`, the same file as `.post-41`): `GGML_OP_OFFLOAD_MIN_BATCH=4`.
`/etc/default/llama-server.post-42` is the file #42 deployed (sha256 `873e2729…7cc1`):
`GGML_OP_OFFLOAD_MIN_BATCH=40` (`docs/bench/phase3.md`, "Offload threshold re-tuned"). The two
differ only in that line and its comment, and both run the patched build. To go back to 4:

```sh
sudo cp /etc/default/llama-server.pre-42 /etc/default/llama-server && ~/src/pwl-deploy/deploy/install-llama-server.sh
sudo cat /proc/$(systemctl show -p MainPID --value llama-server)/environ | tr '\0' '\n' | grep GGML_OP
```

and forward again with `.post-42`. Each direction was tested once in #42 (healthy after 10 s).

**Build.** `/etc/default/llama-server.pre-41` is the env file from before #41 (sha256
`893c95fc…738c`, the same file as `.post-34`): the stock build, `build/llama-stock`.
`/etc/default/llama-server.post-41` is the env file #41 deployed (sha256 `98956bd1…39a0`). The two differ only in `LLAMA_BIN`. Keep
both files and the stock build dir; they're the rollback. To roll back to stock, on the Mac Pro:

```sh
sudo cp /etc/default/llama-server.pre-41 /etc/default/llama-server && ~/src/pwl-deploy/deploy/install-llama-server.sh
```

and to roll forward again to the current config, the same with **`.post-42`** (not `.post-41`,
which is the patched build at #13's threshold of 4). `.pre-41` carries
`GGML_OP_OFFLOAD_MIN_BATCH=4` too, so rolling the build back also returns the threshold to the
value measured for the stock build; 40 was measured on the patched build only.
The install script's `OK: llama-server is up and healthy` line is the health check;
`curl -s http://100.71.141.80:8080/health` answers `{"status":"ok"}`, and the `readlink` above shows which binary runs. Each direction was tested
once in #41 (about 10 s to healthy each way).

The older rollback is still there: `/etc/default/llama-server.pre-34` is the env file from
before #34, the hand-built `~/src/llama.cpp` (the same llama.cpp commit, `0bc838c`) without
`--ctx-checkpoints 64`, and `.post-34` is the env file #34 deployed (the same as `.pre-41`).

### Pre-warm proxy (`llama-prewarm`, #38)

The `llama-prewarm` unit (`deploy/llama-prewarm.service`) runs `tools/prewarm.py` from the
deploy clone, on the same tailnet address, **port 8081**, in front of llama-server on 8080. When
an answer ends a turn, it prefills the next turn's prompt while you read, so turn 2 starts warm
(#37: request 28 of the Phase 1 live recording, 81.6 s → 3.1 s). A reply that arrives before the
pre-warm is done waits for it and reuses it, so replying early is never slower than going
straight to 8080. It runs as `aaron`, with recording off: it writes nothing to disk, and its only
output is numbers-only JSON events in its journal (`journalctl -u llama-prewarm`). It doesn't
depend on llama-server's unit, so restarting llama-server leaves it running (it answers 502
meanwhile).

**OpenCode should use port 8081.** Switching is a step on the MacBook, in your own environment:
wherever you set `MACPRO_PORT` for `deploy/opencode.json` (your shell profile, or the command
line you start OpenCode with), set

```sh
MACPRO_PORT=8081    # through the pre-warm proxy
```

and start a new OpenCode session. **To roll back**, set `MACPRO_PORT=8080` (llama-server
directly; it stays reachable there) and start a new session. To take the proxy out of service on
the host as well: `sudo systemctl disable --now llama-prewarm`.

Port 8081 is now taken, so a recording session (`tools/recproxy.py`) listens on 8082 with
`--upstream` set to the pre-warm proxy on 8081, and OpenCode uses `MACPRO_PORT=8082` for that
session only. `docs/bench/phase1-live.md` is the runbook.

**Install, or update after a pull**, on the Mac Pro:

```sh
cd ~/src/pwl-deploy
git pull --ff-only                       # plus the llama-server rebuild above if the pin or a kernel moved
deploy/install-llama-prewarm.sh          # restarts the proxy, waits for 200 on :8081/health
systemctl is-active llama-prewarm; systemctl is-enabled llama-prewarm
```

The install script never touches llama-server or `/etc/default/llama-server` (it only reads
`LLAMA_HOST` from it). It waits up to `PROXY_TIMEOUT` (default 60 s) for `/health` to answer
200 *through* the proxy, and exits non-zero with the journal's tail otherwise. A restart of the
proxy drops a pre-warm in progress, nothing else.

**Reply-speed report** (#36's Trigger). On the Mac Pro:

```sh
journalctl -u llama-prewarm -o cat --no-pager \
  | python3 ~/src/pwl-deploy/tools/prewarm_report.py --since <measurement start>
```

`--since` takes the measurement start posted on #36 (UTC, ISO-8601); it leaves out the deploy's
own test replay. Don't replay through the live proxy (`tools/config_ab.py --via`) during the
measurement: those turns land in the same journal. The report gives the turn boundaries seen (one per turn-ending answer: each
`prewarm_done`, `_failed`, `_cancelled` or `_skipped` event), the share of turns that reused an
unfinished pre-warm and their median wait, the skipped turns (a reply before the pre-warm was
even sent) and the fast-reply share (reused unfinished + skipped), which is what #36's 25% / 10%
thresholds use. `--json` prints the same figures as JSON. The journal's retention bounds how
far back it can see; `journalctl --disk-usage` and `journalctl -u llama-prewarm | head -n1`
show what's kept.

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
