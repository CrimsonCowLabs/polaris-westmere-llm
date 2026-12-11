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
