# Mac Pro 5,1 local LLM — plan

Status: agreed 2026-12-09. Host installed 2026-12-10. Phases 0 and 1 are done. Phase 2's
pipeline passed its gate on the scalar port (2026-12-11, #30). Phase 3's SSSE3 MXFP4 vec_dot
(#39) passed its gate and ships (2026-12-13, #40): decode 3.1× with the service split (tg64
4.55 → 14.01 tok/s). The live service runs it since 2026-12-13 (#41; README, "Live service"),
with the offload threshold re-tuned for it (#42) and the `--n-cpu-moe 14 -ub 2048` split
re-checked (#43, no change). Next (2026-12-13): a decode thread/barrier re-tune (#44), then
Phase 7 starting with profiling (#45); see Roadmap.

## Goal

Run a homelab coding agent on the Mac Pro and build the software to make it as fast as this
hardware allows. Priority: **time-to-first-token (prefill)** first, **decode tok/s** second.

## Hardware (fixed — no upgrades in scope)

| Part | Spec | Notes |
|---|---|---|
| Machine | MacPro5,1, headless Ubuntu host | PCIe 2.0, SATA II |
| CPU | 2× Xeon E5645 (Westmere), 12C/24T | SSE4.2/SSSE3, **no AVX/AVX2/FMA/F16C** |
| RAM | 128 GB DDR3-1333 (8×16 GB, 4 per CPU on 3 channels) | **Measured ~21.5 GB/s total, ~12.6 GB/s per socket** (STREAM triad, Phase 0). The earlier estimate was 40–45 |
| GPU | Radeon RX 570 8 GB (Polaris, gfx803) | No ROCm support; use Vulkan (RADV). ~224 GB/s |
| Disks | Bay 1: Samsung 850 EVO 250 GB (Mojave 10.14.6, rescue + OpenCore). Bay 2: OWC Mercury Extreme Pro **960 GB** (Ubuntu). 1 TB WD HDD removed (has un-backed-up data). | |

## Boot setup (as built, 2026-12-10)

The RX 570 (Sapphire Nitro, unflashed) shows **nothing** before an OS or OpenCore loads, so the
Mac's own startup menu is invisible.

**Boot chain:**
1. Firmware `efi-boot-device` points to `\System\Library\CoreServices\boot.efi` on the
   **Samsung's EFI partition** (UUID recorded privately). It was set with
   `bless --mount … --setBoot` from **Mojave Recovery**; SIP blocks it in normal macOS.
2. `boot.efi` is OpenCore's Bootstrap, which loads `EFI\OC\OpenCore.efi`.
3. OpenCore is OCLP 3.0.0 (OC 1.0.6), **built on the Mac Pro itself**. Builds made on another Mac
   never booted. Settings:
   - AMD GOP Injection on (this gives the visible picker);
   - SMBIOS spoof **None** (Minimal spoofs the board-id, so Mojave shows 🚫);
   - OpenCore Debugging on (for now).
4. Manual config edits (backup in `~/config.plist.oclp-debug-original` on Mojave):
   - `Misc.Boot.LauncherOption = Disabled`. With OCLP's default `Full`, OpenCore re-registers itself
     in BootOrder pointing at `OpenCore.efi` on every boot; that survived renaming `boot.efi` and
     caused a boot loop.
   - `Misc.BlessOverride += \EFI\ubuntu\grubx64.efi`. OCLP ships no ext4 driver, and root is on
     LVM, so GRUB is used instead of OpenLinuxBoot.
5. The picker shows Mojave ("MacPro5,1") and Ubuntu (unnamed entry), and Ubuntu boots fine.

**Rescue:**
- Choose Mojave in the picker.
- If OpenCore itself breaks: pull the Ubuntu SSD and do a hardware NVRAM reset.
- Editing the EFI partition from Mojave needs `sudo diskutil mount disk0s1`.

**What didn't work** (don't retry):
- Wiping macOS and relying on native firmware boot.
- Blind Alt/C key selection of any USB stick (FAT, GUID, or blessed HFS+).
- Blessing GRUB directly from Recovery (black screen).
- OCLP builds made on a MacBook "for external machine".

**Access** (set up 2026-12-10):
- Static LAN IP via netplan (DHCP config backed up). Host-specific addresses live in the private homelab notes.
- Tailscale from the official repo, tagged for the homelab ACL.
- Temporary passwordless sudo for setup; narrow it after setup.

**Ubuntu facts** (checked 2026-12-10):
- 26.04.1, kernel 7.0.0-48.
- Wired NIC `enp9s0`.
- amdgpu loaded, `/dev/dri/renderD128`.
- Root LV extended online to the full 891 GB PV (877 GB ext4, ~829 GB free) on 2026-12-10.
- **Linux reports a single NUMA node (CPUs 0-23)**, so the firmware exposes no SRAT. This affects
  roadmap phase 5.

## Decisions

**Platform**
- Back up, then wipe both drives. Flash the **Ubuntu 26.04 LTS Server** ISO onto the existing USB.
  Boot it from **OpenCore's picker before wiping the SSD**, with the external disk unplugged.
- Headless. Ubuntu on the SSD; HDD as ext4 for `/srv/models` and data.
- Development happens on the Mac Pro itself, driven over SSH.
- Network:
  - llama-server reachable over **Tailscale only**.
  - SSH on LAN + Tailscale, key-only auth.
  - llama-server runs as a systemd service.

**Model and client**
- **gpt-oss-20b, MXFP4** (≈13 GB, ~3.6B active, SWA keeps the KV cache small). Do a quick
  bake-off first to confirm nothing newer in its class clearly beats it.
- 64k context.
- **OpenCode** on the MacBook → Tailscale → llama-server `/v1/chat/completions`.
  - Custom provider: `openai-compatible` with `baseURL: http://<macpro-tailscale-host>:8080/v1`, models listed
    explicitly.
  - OpenCode's title agent is disabled (`agent.title.disable` in `deploy/opencode.json`): with
    one server slot the title request delayed the first turn by 30–60 s, and a second slot halves
    decode while the title runs (#10).
  - T3 Code dropped: it only drives agent CLIs, and the Codex path needs the Responses API, which
    llama-server only translates and can't keep stateful.
- Prompt caching:
  - **Default SWA checkpoints, not `--swa-full`** (#12, `docs/bench/phase1.md`). The plan
    expected `--swa-full` to win because compaction would force a full reprocess under
    checkpoints. Measured on a session with an OpenCode compaction, it doesn't: llama.cpp
    checkpoints the start of the first user message, so after the rewrite only the summary
    turn is prefilled (11.2 s TTFT; `--swa-full` reprocessed all 11.6k tokens, 72.6 s).
    Checkpoints also win without compaction. The trade-off: `--swa-full`'s ~1.5 GB of extra
    KV would push 4 more expert layers to the CPU (`--n-cpu-moe 18`) and cost 19–34% of
    decode, while checkpoints only depend on llama.cpp's checkpoint placement. Recheck
    after llama.cpp upgrades, as with any upgrade.
  - **`--ctx-checkpoints 64`** (#33, `docs/bench/phase1.md`, "Checkpoint settings for turn 2").
    The default cap of 32 evicted the slot's oldest checkpoint during a long turn (#32), so the
    first request of the next user turn re-prefilled everything. With 64 it survives, and that
    request resumes from it. On the Phase 1 live recording: request 28 goes 123.1 → 81.3 s
    (cached 0 → 9 643 tokens), session TTFT 360 → 318 s, the other requests unchanged, no
    spill, and at most 44 checkpoints held (132 MiB of host RAM; 192 MiB at the cap).
    - The compaction reuse from #12 is unchanged: on a rebuilt compaction session the turn
      after compaction still restores the first-user-message checkpoint, 6.5 s, the same as
      the Phase 1 config on that file and as #12's roll-up.
    - `--checkpoint-min-step` stays at the default 8192. 2048 and 1024 kept turn 2's
      checkpoint too (same 81.4 s, fewer held), but thinned the first-user-message checkpoint
      early. After compaction the turn then resumed from 2k tokens earlier: 17.6 s vs 6.5 s.
    - `--ctx-checkpoints 128` measured the same as 64.
    - It isn't enough. Every candidate resumes from the same checkpoint (9644, before turn 2's
      divergence at 11 692), and even an exact one would leave ~9.7k tokens to prefill. 81 s
      is far from a ~5 s warm turn, because the template drops earlier reasoning. The
      template option is #36, and it needs a quality check.
    - It is in `deploy/llama-server.env.example`, and on the live service since #34.
  - **Pre-warm the next turn: ship `tools/prewarm.py` in front of the live service** (#37,
    `docs/bench/phase1.md`, "Pre-warming turn 2"). Deployed as the `llama-prewarm` unit on
    port 8081 (#38; README, "Pre-warm proxy"), which logs how often a reply arrives before
    its pre-warm is done. `tools/prewarm_report.py` turns that log into #36's Trigger figures.
    - What it does: when a response ends a turn, the proxy prefills the next prompt (the
      request's messages, the answer as OpenCode resends it, cut before the new user message)
      while the user reads. It uses `/apply-template` and `/completion` with `n_predict: 0`.
    - The prompt format is unchanged, so no quality gate is needed and context use doesn't grow.
    - Offline check: the pre-warm prompt shares all 21 345 tokens before request 28's new user
      message (21 374 tokens in all).
    - Replay of the Phase 1 live recording, with the live 275 s reading gap: request 28 goes
      81.6 → 3.1 s (cached 9 643 → 21 341, 29 new tokens), and session TTFT 318 → 240 s.
      Nothing else changes, and nothing spills.
    - If turn 2 arrives 10 s in, it waits for the pre-warm and reuses it: 72.0 s, still
      better than today.
    - Compaction is unchanged (6.5 s). A request that doesn't continue the pre-warmed messages
      cancels it first, and costs at most the prefill batch in progress (~4.4 s).
    - This makes the template option (#36) unnecessary whenever the user takes longer than
      the pre-warm (~80 s here) to reply. #36 would only help faster replies, at the cost of
      a quality gate and more context.
    - **Confirmed live (#35, 2026-12-13, OpenCode 2.5.1):** turn 2's first request found
      21 435 tokens cached and took 1.8 s (Phase 1 live: 0 cached, 123.7 s); decode 14.8 tok/s,
      warm median 2.7 s (`docs/bench/phase1.md`, "Live session on the deployed fix (#35)").
  - `--cache-ram` ≈ 32 GB.
- Small-batch prefill (#13, `docs/bench/phase1.md`):
  - **`--load-mode none`** keeps the CPU experts in a pinned `Vulkan_Host` buffer (6.2 GB)
    instead of mmapped pages. That halves the fixed PCIe cost of every offloaded ubatch
    (~2.3 s → ~1.2 s) and lifts pp1024 from 187 to 260 t/s, with no change to decode.
  - **`GGML_OP_OFFLOAD_MIN_BATCH`** (env file) is the smallest batch whose ops on the CPU
    experts run on the GPU. It matters because llama-server always runs a prompt's last 4
    tokens as their own batch (for a checkpoint).
    - **#13 set it to 4**: offloading beat the scalar CPU path from batch 4 once the weights
      were pinned; the default of 32 was too high. With `--load-mode none`, on the Phase 0
      session: warm-turn TTFT median 9.1 → 6.9 s, session TTFT total 259 → 202 s.
    - **#42 set it to 40** (`docs/bench/phase3.md`, "Offload threshold re-tuned"). With the
      SSSE3 vec_dot the CPU path takes 0.17 s for 4 tokens and 1.13 s for 32, against 0.52 s and
      1.24 s for an offloaded ubatch, so the crossover moved to about 36–40 (sweep: 40). The 4-token
      checkpoint batch and short replies (e.g. a pre-warmed turn's 29 new tokens: 2.7 → 1.9 s)
      now stay on the CPU. Session TTFT −5% on both recorded sessions (Phase 0 193 → 186 s,
      Phase 1 live through a pre-warm proxy 228 → 216 s), every request faster, no spill.
    - **The threshold also decides where decode's expert-bias adds run.** Vulkan sizes ops
      other than matmuls by their rows, and `ggml_add_id` on the CPU-resident `*_exps.bias` has
      4 (experts) × tokens of them, so at 4 every decode token sent those adds to the GPU. At 40
      they stay on the CPU: replay decode 12.7–12.9 → 14.3–15.1 tok/s. Keep the threshold above
      4 × the decode batch; recheck it after a llama.cpp bump changes `offload_op`.
  - The old explanation (100–600-token turns falling below the offload threshold) was wrong:
    they were already offloaded.
  - The chat template's `Current date:` line is pinned (#11), because the stock gpt-oss template
    calls `strftime_now` at every render and the new date invalidates the whole cache at midnight.
    No kwarg can override it, so `deploy/gpt-oss-pinned-date.jinja` is the stock GGUF template
    with that line reading `current_date` (falling back to today), set with
    `--chat-template-kwargs {"current_date":"…"}`. Apart from that line, the prompts
    llama-server renders are byte-identical to stock. The cost is that the model sees the pinned
    date, not today's, until someone bumps it.
- CPU runtime flags (#14, `docs/bench/phase1.md`):
  - **`-t 12 -C 0xfff --cpu-strict 1`**: one decode thread pinned to each of the 12 physical
    cores (CPUs 0–11 on this host). 12 threads beats 6/8/16/24, because decode is
    memory-bound and HT siblings only contend. Unpinned, the scheduler sometimes stacks two
    threads on one core, and decode swings between 3.8 and 4.6 tok/s. Pinned, it holds at
    ~4.5 (+7% median in interleaved A/Bs). Warm-turn TTFT is unchanged (6.9 s), since
    prefill runs on the GPU.
  - **No `--numa`**: Linux sees one node (no SRAT), and every ggml NUMA path is gated on
    more than one node, so `--numa distribute` is a no-op. Socket-local placement needs the
    firmware fix (Phase 5).
  - No `-tb`: with offload from batch 4, the CPU only ran batches of 1–3 tokens. Since #42
    (threshold 40) it runs the expert matmuls of batches up to 39 (from 10 tokens the bias adds
    go to the GPU); `-tb` wasn't re-measured.
  - `--load-mode none` (#13) confirmed: cold load 49 s vs 56 s with mmap, warm restart
    8.5 s vs 6.6 s. It costs 6.6 GiB of pinned GTT memory, which RSS doesn't show, against
    6.7 GiB of reclaimable page cache under mmap. No pressure on 124 GiB.
- VRAM fit (#15, `docs/bench/phase1.md`): **no change. Keep `--n-cpu-moe 14`, f16 KV, `-ub 2048`.**
  - **No q8_0 KV**: it fails the KL gate below (mean KLD 0.034 vs f16, 4× the
    flash-attention control; K-only 0.033, V-only 0.017).
  - `--n-cpu-moe 13` at ub 2048 fits the session (+5% decode), but VRAM keeps growing with
    context depth. At ~27k tokens of a 61k prompt it spills, and llama-server aborts
    (`GGML_ASSERT(id >= 0 && id < n_expert)` in `sched_copy_experts`). n 14 runs the same
    61k prompt cleanly (peak 7766 MiB). Check every fit at near-full context:
    `PROMPT_TOKENS=56000 bench/phase1/vram-fit.sh`.
  - `--n-cpu-moe 13 -ub 1024` fits at 61k, but trades **+7% decode (4.57 → 4.88 tok/s) for
    +5% session TTFT (201 → 211 s, cold turn +7 s)**. TTFT comes first, so it's not used.
    #16 weighed it on top of the combined config and on both sessions: +2–10% decode, +5%
    session TTFT, and a cold turn 7 s slower. The decision stands. Revisit after Phase 3 or
    Phase 7 changes the cost per ubatch.
  - **Re-run on the SSSE3 kernel (#43, `docs/bench/phase3.md`): no change.** Deployed patched
    build, `GGML_OP_OFFLOAD_MIN_BATCH=40`, both sessions, two interleaved rounds. A layer's
    experts on the GPU now save ~0.5 tok/s of decode (14.9 → 15.4) but only ~2 ms of a ~67 ms
    token (Phase 1: ~0.3 tok/s, ~14 ms), i.e. +3% instead of +7%. n 13 / ub 1024 still costs
    +4–6% session TTFT, +7 s on the cold turn and +2.5 s on the summary request. n 15 at
    ub 2048 is slower in TTFT (−0.5 to +4%) and decode (−3%), and the larger ubatch it could
    afford doesn't fit at 61k: ub 3072 (`-b 3072`) spills 1015 MiB, ub 4096 945 MiB (device
    lost). At 61k: n 14 7779 MiB, n 13 / ub 1024 7866, n 15 / ub 2048 7360, all fdinfo gap 0.
    Phase 7 (#8) is the next reason to revisit.
  - `--n-cpu-moe 12 -ub 512`: +14% decode, +22% session TTFT.
  - Spill check under `--load-mode none`: the amdgpu fdinfo gap (`amd-requested-vram` >
    `drm-memory-vram`). GTT grows ~594 MiB during every replay by request, the fitting
    baseline included, so GTT growth only decides when fdinfo is missing.
- KL gate for configuration changes (#15; `tools/kld_report.py`). Kernels have their own KL
  gate. A configuration change that alters numerics (e.g. the KV-cache type) must pass this
  one too:
  - Run stock `llama-perplexity --kl-divergence` against f16-reference logits on the **code
    corpus**: llama.cpp `src/*.cpp` + `src/*.h`, 8k context, 10 chunks.
  - Pass: **mean KLD ≤ 0.01, same top p ≥ 98%, PPL(Q)/PPL(base) ≤ 1.005.**
  - How it was set: the gate fixed before measuring was 0.005 / 97% / 1.005, after
    llama.cpp's KLD for near-lossless weight quants. The first control, f16 KV with flash
    attention off vs on, measured 0.0083 / 98.88% / 0.998, so it failed that gate. That is
    a change we already ship, so the gate sat below this setup's noise floor (runs are
    deterministic; a repeat gives KLD 0). The limits were moved to just past the control.
    q8_0 KV fails both versions.
  - wikitext-2 isn't the gate corpus: gpt-oss scores PPL ~1500 on it at 4k context, and
    even the control's top-1 agreement is only 96%.
- KL gate for kernel changes (#28; `tools/kl_gate.py`, `docs/bench/phase2.md`): the same
  corpus, context, chunks, flags and thresholds as the configuration gate above, with the
  candidate *build* scored against the stock build's logits instead of a config against f16
  KV. One command, exit 1 on FAIL. The stock reference is cached by model, stock commit,
  corpus and args. Stock vs stock gives KLD 0; stock with q8_0 KV fails it, matching Phase 1.
- Phase 1 roll-up (#16, `docs/bench/phase1.md`): **the service config is
  `deploy/llama-server.env.example` as it stands**, i.e. #10–#15 combined. No setting
  interferes with another:
  - a 61k-token prefill completes (peak VRAM 7766 MiB, fdinfo gap 0);
  - neither replay spills;
  - the pinned template renders correctly through systemd alongside the other flags;
  - checkpoints still survive compaction.

  The gains add up as #13 and #14 measured them alone. Replay vs the Phase 0 config:

  | Session | session TTFT | warm-turn median | cold turn |
  |---|--:|--:|--:|
  | Phase 0 | −20% | 9.6 → 6.9 s | 67 → 56 s |
  | compaction | −21% | 8.1 → 5.4 s | 66 → 55 s |

  Decode holds steady with no dips.

**Software architecture**
- A Rust kernel crate, written with `std::arch` SSSE3/SSE4.1 intrinsics and
  `#[target_feature]` on stable Rust, exposing a C ABI.
- It is linked into llama.cpp, which is a **pinned git submodule plus a small patch set**: hooks in
  the vec_dot/quantize dispatch, NUMA placement, and build glue. Upstream is pulled deliberately,
  e.g. monthly, with a benchmark rerun.
- llama.cpp keeps doing Vulkan prefill and offload, the server, loading and prompt caching.
- A standalone Rust bench harness keeps a pure-Rust engine possible later.
- Kernels are written to stay 1:1 portable to C, for possible upstreaming.
- Own public repo (MIT/Apache-2.0).
- Claude writes the kernels and the user reviews. Every kernel ships with:
  - differential tests vs ggml's scalar reference (random blocks);
  - a microbenchmark;
  - a KL-divergence gate.

**Measurement**
- Headline: replay of a recorded OpenCode session → TTFT per turn and decode tok/s.
- Tuning: `llama-bench` plus kernel microbenchmarks.
- Quality gate: KL divergence vs the reference build before any change ships.

## Roadmap

Phase 0 results: `docs/bench/phase0.md` in the project repo. Phase 1: `docs/bench/phase1.md`.
Phase 2: `docs/bench/phase2.md`. Phase 3: `docs/bench/phase3.md`.

Each phase is gated on benchmarks. Reorder if the data says so.

0. **Install + baseline**
   - Ubuntu; stock llama.cpp built with Vulkan and AVX off:
     `-DGGML_VULKAN=ON -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF` **plus
     `-DGGML_BMI2=OFF`** (it defaults ON and SIGILLs on Westmere). See `scripts/build-llama-stock.sh`,
     which now builds the submodule (Phase 2, #25).
   - STREAM bandwidth per socket.
   - Record an OpenCode session; baseline TTFT and tok/s.
   - Compare with/without `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT`, and `--swa-full` vs checkpoints.
   - Optional: model bake-off.
1. **Configuration wins only.** Done, live session included: the config is
   chosen and A/B'd. Rolled up in #16 (`docs/bench/phase1.md`, "Phase 1 roll-up").
   - Prompt cache, `--cache-ram`.
   - `--n-cpu-moe` split, `-t 12`, `--numa distribute`.
   - Batch/ubatch sizes, KV cache type.
   - Result: `deploy/llama-server.env.example` + `deploy/opencode.json`. Over a replay of
     the Phase 0 session it cuts session TTFT 252 → 201 s (−20%), the warm-turn median
     9.6 → 6.9 s and the cold turn 67 → 56 s, and decode holds at ~4.6 tok/s. The compaction
     session gives −21%.
   - Live session (2026-12-11), Phase 0 → Phase 1: warm-turn TTFT median 7.5 → 3.9 s, cold
     first turn 128.6 → 56.7 s, decode 4.56 → 4.60 tok/s. The first request of turn 2 re-prefilled
     the whole prompt (124 s), because the gpt-oss template drops earlier reasoning; see #23.
     Reproduced in a replay (#32, `docs/bench/phase1.md`, "Root cause"): the prompt diverges at
     token 11 692 (the end of request 1), and the 32-checkpoint cap had evicted every checkpoint
     at or before it by request 20 of turn 1. `--ctx-checkpoints 64` (#33) keeps one, which
     brings that request to 81 s in the replay. Pre-warming the next turn while the user
     reads (#37, `tools/prewarm.py`) brings it to 3.1 s with the live reading gap, without
     changing the template; deploying it is a separate ticket.
   - Summary posted on #2; #2 and #16 closed 2026-12-11. No step needed code. The follow-ups are linked from
     #3–#8 and #23.
2. **Infrastructure**
   - Rust crate, C ABI, submodule and patch hooks.
   - Submodule done (#25): llama.cpp is `third_party/llama.cpp`, pinned at `0bc838c`.
     `git submodule update --init`, then `scripts/build-llama-stock.sh` builds it into
     `build/llama-stock/` (outside the submodule, so patches for #27 can go on a clean tree and
     their build can sit beside it). Same cmake flags as the hand-built `~/src/llama.cpp`, the
     Westmere guard passes (122 binaries), and it now fails if it found no binaries to check.
     It is a drop-in for the hand-built `llama-server`. Config A/B with the Phase 1 config,
     first 10 requests of the Phase 0 session, three interleaved runs per binary (hand-built
     vs submodule): TTFT median 9.7/9.7/9.7 vs 9.6/9.6/9.6 s, session total 123/123/122 vs
     123/123/123 s, cold turn 56.0/56.0/55.8 vs 56.1/56.0/56.1 s, same peak VRAM (7685 MiB).
     Decode median (3 uncapped requests) 4.58/4.53/4.54 vs 4.40/4.54/4.53 tok/s; sampling isn't
     greedy, so reply lengths differ between runs, and per-request rates overlap (4.37–4.66 vs
     4.30–4.65), so the 4.40 is noise. From #34 to #41 the live service ran this stock build, from
     `~/src/pwl-deploy` (README, "Live service"), with `--ctx-checkpoints 64`; the hand-built
     `~/src/llama.cpp` and `/etc/default/llama-server.pre-34` are kept as the rollback. A replay
     of the Phase 1 live recording on the deployed service matched #33: request 28 81.3 s
     (9 643 cached / 11 731 new), session TTFT 318 s, no spill.
   - Kernel crate done (#26): `kernels/` (`pwl-kernels`, staticlib + rlib, no dependencies)
     exports `pwl_vec_dot_mxfp4_q8_0`, a `ggml_vec_dot_t`, as a scalar port of the MXFP4 × Q8_0
     vec_dot. The differential harness (`kernels/difftest/`) compiles ggml's quants sources
     from the submodule with the stock flags. The port matches both `ggml_vec_dot_mxfp4_q8_0`
     (x86, what the stock build dispatches) and `_generic` bit for bit: 20k random blocks
     plus edge cases (zero/−0/subnormal/max deltas, E8M0 0–2 and 253–255, all-zero blocks,
     ±127/−128 quants, overflow to inf). `scripts/build-kernels.sh` builds the staticlib and
     runs the Westmere guard (`scripts/lib/westmere-scan.sh`, shared with the stock build)
     over the crate's own objects. Commands are in the README, "Kernel crate".
   - Test and bench harness, replay tool.
   - KL gate between two builds (#28): `tools/kl_gate.py --stock DIR --candidate DIR`,
     results in `docs/bench/phase2.md`.
   - Patched build done (#27): `patches/llama.cpp/` (2 patches: a `GGML_CPU_PWL_KERNELS` CMake
     option, default OFF, plus the hook in ggml-cpu's MXFP4 type trait) applied to a shared clone
     of the submodule by `scripts/build-llama-patched.sh` → `build/llama-patched/`. The submodule
     stays clean. It links `pwl_kernels.o`, prelinked from the staticlib so that Rust's
     compiler_builtins can't replace libm's `fmaxf`/`roundf`/`sqrtf`. Westmere guard passes (122
     binaries), and a startup log line names the kernel. Greedy output is token-identical to stock,
     with perf showing every CPU MXFP4 dot product in the crate. Decode is within noise: llama-bench
     tg64 4.50 ± 0.02 vs 4.55 ± 0.05, CPU-only tg32 2.77 ± 0.04 vs 2.74 ± 0.02. Patch layout and
     the bump procedure are in the README, "Patch set".
   - Kernel microbenchmark done (#29): `cargo bench -p pwl-difftest --bench kernels`, compared
     with `tools/bench_compare.py`; the scalar baseline is `docs/bench/phase2-kernels.json`.
   - **Phase 2 gate passed (#30, `docs/bench/phase2.md`, "Phase 2 gate").** The whole pipeline,
     run once from the documented commands on a fresh clone, gave parity everywhere: the
     differential tests pass (bit-identical), the microbenchmark matches #29's baseline (1.000x
     on every row), the KL gate passes with KLD 0, and the replay of the Phase 0 session on the
     patched `llama-server` matches stock and the Phase 1 baseline: session TTFT 201 s, warm
     median 6.9 s, cold turn 56 s, no spill (fdinfo gap 0). Decode is at parity within noise
     over an interleaved repeat (3-request medians 4.45–4.48 stock, 4.47–4.54 patched).
     Phase 3's SSSE3 kernel plugs into this pipeline. Host sync from a worktree: #31.
3. **MXFP4 × Q8_0 SSSE3 vec_dot**: the decode hot path.
   - Kernel done (#39, `docs/bench/phase3.md`): `pwl_vec_dot_mxfp4_q8_0` runs an SSSE3 kernel
     (pshufb kvalue lookup, pabsb/psignb sign trick, pmaddubsw, pmaddwd; per-block float step
     scalar and in order, 4-block unroll, prefetch 1 KiB ahead). It is bit-identical to ggml and
     to the scalar port, which stays as an internal reference. Microbenchmark (baseline
     `docs/bench/phase3-kernels.json`): 7.32 ns/block in cache and 7.55 streamed, 5.4–5.5× the
     Phase 2 baseline, and 2.25 GB/s weights-only per core against a ~1.8 GB/s per-core share
     of STREAM. Computing the scales in SIMD would save another ~14% in cache.
   - **Phase 3 gate passed: ship (#40, `docs/bench/phase3.md`, "Phase 3 gate").** From a fresh
     clone, the patched build passes the Westmere guard (122 binaries) and logs the kernel at
     startup. Greedy output is token-identical to stock CPU only and with the service split, and
     the KL gate passes with KLD 0. **Decode baseline, Phase 3 patched build**, pinned, three
     interleaved rounds against stock:
     - llama-bench tg64, service split: 14.01 ± 0.33 tok/s (13.53–14.40) vs stock 4.55 ± 0.02
       (3.08×); prefill unchanged.
     - CPU-only tg32 (`-dev none`): 7.24 ± 0.21 vs 2.75 ± 0.03 (2.63×).
     - Replay of the Phase 0 session with the service config: decode 12.89–13.18 tok/s vs
       4.46–4.51 (3-request medians), session TTFT 193–194 s vs 201 s (prefill identical; the
       ~0.4 s a request saved is decode before the first streamed token), no spill.
     - perf: vec_dot is 49% of a service-split decode (79–82% before); libgomp barrier waiting is
       next at 40%, and `quantize_row_q8_0` is under 0.3%. CPU only, the scalar Q8_0 × Q8_0
       vec_dot (dense weights, on the GPU in the service split) is next at 40%.
     - Follow-ups: re-run the `--n-cpu-moe` A/B and the offload threshold sweep; measure NUMA
       placement (Phase 5) before Phase 4, which the profile says would gain almost nothing.
   - **Deployed (#41, 2026-12-13).** The live service runs the patched build,
     `~/src/pwl-deploy/build/llama-patched` (README, "Live service"); only `LLAMA_BIN` changed,
     and the stock build beside it plus `/etc/default/llama-server.pre-41` are the rollback,
     tested once each way. A replay of the Phase 0 session on the deployed service matched #40:
     session TTFT 193 s, warm median 6.5 s, cold turn 55.6 s, decode 13.46 tok/s (3-request
     median of the server's rate), peak VRAM 7699 MiB, no spill (`docs/bench/phase3.md`,
     "Deployed").
   - **Offload threshold re-tuned (#42, 2026-12-13): `GGML_OP_OFFLOAD_MIN_BATCH` 4 → 40,
     deployed.** The prefill sweep's crossover moved from 4 to 40. Phase 0 replay: session TTFT
     193–194 → 186–187 s, warm median 6.5 → 6.2 s, cold turn 55.4 → 55.1 s, decode 12.7–12.9 →
     14.3–15.1 tok/s (at 4 the expert-bias adds of every decode token were offloaded), no spill.
     So the Phase 3 decode baseline in the service is ~14–15 tok/s, not 13.
   - **`--n-cpu-moe` / ubatch re-run (#43): no change, n 14 / ub 2048 stays.** The decode a
     layer buys fell from ~14 to ~2 ms a token, while n 13's ub 1024 still costs 4–6% of session
     TTFT and 7 s per cold turn; n 15 is slower in both, and no larger ubatch fits beside it
     (Decisions, "VRAM fit").
4. ~~**SSE `quantize_row_q8_0`**~~: **dropped (#5, 2026-12-13).** After Phase 3 it is under 0.3%
   of decode samples (#40). Batched quantization for CPU-side batches moves into Phase 6.
5. **NUMA-aware weight placement**: socket-local experts/rows; llama.cpp only pins threads.
   **Parked, firmware-gated (#6):** Linux sees one NUMA node (no SRAT). The likely route is an
   SRAT injected by OpenCore, which touches the boot chain, so it is a human step at the
   machine, never an agent's. Revisit after Phase 7, and only if #44's perf data still points
   at memory placement.
6. **SSSE3 weight repack + medium-batch GEMM tile** for CPU-side batches, now every batch under
   40 tokens (#42), including batched `quantize_row_q8_0` (from #5).
7. **Polaris Vulkan tuning** for prefill. The current GCN tuning was picked on Vega 20.

**Order after Phase 3** (decided 2026-12-13 from #40–#43). TTFT comes first, and it is now all GPU
prefill (Phase 0 cold turn ~55 s, warm median ~6 s); decode is ~14–15 tok/s.
1. **Decode thread/barrier re-tune (#44).** libgomp barrier waiting is 40% of decode samples,
   next after vec_dot (49%). `-t 12` was chosen on the scalar kernel. Thread count, OpenMP vs
   ggml's threadpool, wait policy. Cheap config/build A/Bs.
2. **Phase 7, starting with profiling (#45).** Break a cold turn's prefill down by Vulkan op and
   PCIe transfer, then file tuning tickets from the ranking: per-device tuning patches first,
   shader rewrites only if one op dominates and tuning can't fix it. Phase 7 changes numerics,
   so the KL gate is a real check there.
3. **Phase 6** (#7), including batched quantization.
4. **Phase 5** (#6), firmware-gated as above.

Expectations (estimates, not measurements):
- Prefill is won mainly by the GPU plus prompt caching. A 4k-token prompt is about 2 min of CPU
  compute vs ~5–10 s on the RX 570 with weights streamed over PCIe.
- The Westmere kernels mainly improve decode. With the measured ~21 GB/s, the CPU ceiling for
  gpt-oss-20b experts in RAM is ~11 tok/s. Stock scalar code reaches 2.8 tok/s (Phase 0).
  Measured after Phase 3 (#40): 7.2 tok/s CPU only and 14.0 with the service split.

## Findings: llama.cpp on an SSE-only build

Source read at commit `0bc838c` (2026-12-10). Paths are under `ggml/src/`.

- **vec_dot** (`ggml-cpu/arch/x86/quants.c`):
  - Only **q4_0** (L852) and q1_0 have SSSE3 paths.
  - q8_0, **mxfp4** (L1000), iq4_nl, all K-quants (q4_K L2167, q5_K, q6_K) and all IQ types fall
    back to **scalar C**.
  - The MXFP4 fallback (#26) is the x86 function's own tail loop, not a call to
    `ggml_vec_dot_mxfp4_q8_0_generic`, but without AVX it is the same code: the E8M0 scale is
    `ggml_e8m0_to_fp32_half` (the lookup table is AVX-only), the FP16 delta is read from
    `ggml_table_f32_f16` (no F16C), and per block `sumf += (fp16(d) * e8m0_half(e)) *
    (float)(sumi1 + sumi2)`.
  - `quantize_row_q8_0/q8_1/q8_K` are scalar.
- **Repack** (`ggml-cpu/repack.cpp` L4930+): every x86 path needs AVX2, so it is disabled on
  Westmere.
- **llamafile sgemm/tinyBLAS**: every path needs AVX or newer, so it is disabled.
- **fp16→fp32**: a 256 KB lookup table, which is fine. F32 SIMD macros have an SSE3 branch.
- **NUMA**: thread pinning only. There is no `mbind`/`set_mempolicy`, so weights land wherever they
  are first touched.
- **Vulkan**:
  - No Polaris-specific code; the RX 570 falls into the `AMD_GCN` class.
  - Large-tile tuning was chosen on Vega 20.
  - Integer dot product: RADV exposes the extension on Polaris but marks nothing as accelerated, and
    llama.cpp reports `int dot: 0`. The A/B made no difference (Phase 0).
- **llama-server**:
  - Serves `/v1/chat/completions`, `/v1/responses` (a stateless translation) and `/v1/messages`.
  - `--jinja` is on by default, with a gpt-oss Harmony handler.
  - `cache_prompt` is on by default.
  - SWA models rely on `--ctx-checkpoints` unless `--swa-full` is set.
  - `--slot-save-path` is manual only.
  - Has `--cache-ram`.

Interim tip: until the custom kernels exist, Q4_0 is the only common format with CPU SIMD here.
