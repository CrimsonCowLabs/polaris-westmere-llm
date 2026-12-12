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
