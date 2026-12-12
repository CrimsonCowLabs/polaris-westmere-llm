# Phase 1 live recording: checkpoint lifecycle (#32)

This is the output of `tools/checkpoint_log.py`. It was run on the service log from a replay of
the Phase 1 live recording (`phase1-live.jsonl`): Phase 1 config plus `-lv 4`, log saved with
`tools/config_ab.py --journal`, on 2026-12-12 at llama.cpp `0bc838c`.

- Turn 1 is requests 1–27. Turn 2 is requests 28–31.
- "cached" is the number of prompt tokens reused.
- "held after" is the count of checkpoints the slot held when the request finished, and the
  n_tokens span they covered.
- The reason given for each removal:
  - `cap`: the `--ctx-checkpoints` count cap, which removes the oldest first;
  - `thinned`: `--checkpoint-min-step` thinning;
  - `invalidated`: the checkpoint was past the point where the new prompt diverged.

The write-up is in `phase1.md`, under "Root cause: the checkpoint count cap evicts turn 1's early
checkpoints (#32)".

| # | task | cached | created (n_tokens) | removed (n_tokens, why) | held after |
|--:|--:|--:|---|---|---|
| 1 | 0 | 0 | 9644, 11627, 11688 | – | 3: 9644–11688 |
| 2 | 16 | 11699 | 11699, 11749 | – | 5: 9644–11749 |
| 3 | 26 | 11756 | 11756, 11843 | – | 7: 9644–11843 |
| 4 | 36 | 11854 | 11854, 13667 | – | 9: 9644–13667 |
| 5 | 46 | 13678 | 13987, 16031 | – | 11: 9644–16031 |
| 6 | 57 | 16042 | 16042, 16867 | – | 13: 9644–16867 |
| 7 | 67 | 16875 | 16875, 17429 | – | 15: 9644–17429 |
| 8 | 77 | 17436 | 17436, 17526 | – | 17: 9644–17526 |
| 9 | 87 | 17534 | 17534, 17699 | – | 19: 9644–17699 |
| 10 | 97 | 17708 | 17708, 18169 | – | 21: 9644–18169 |
| 11 | 107 | 18180 | 18180, 18357 | – | 23: 9644–18357 |
| 12 | 117 | 18367 | 18367, 18518 | – | 25: 9644–18518 |
| 13 | 127 | 18525 | 18525, 18885 | – | 27: 9644–18885 |
| 14 | 137 | 18892 | 18892, 19018 | – | 29: 9644–19018 |
| 15 | 147 | 19026 | 19026, 19188 | – | 31: 9644–19188 |
| 16 | 157 | 19198 | 19198, 19370 | 9644 cap | 32: 11627–19370 |
| 17 | 167 | 19377 | 19377, 20017 | 11627 cap, 11756 thinned, 11749 thinned, 11699 thinned | 30: 11688–20017 |
| 18 | 177 | 20024 | 20024, 20982 | 11854 thinned, 11843 thinned | 30: 11688–20982 |
| 19 | 187 | 20989 | 20989, 21175 | – | 32: 11688–21175 |
| 20 | 197 | 21183 | 21183, 21332 | 11688 cap, 13667 cap | 32: 13987–21332 |
| 21 | 207 | 21339 | 21339, 21465 | 13987 cap, 16031 cap | 32: 16042–21465 |
| 22 | 217 | 21475 | 21475, 21817 | 16042 cap, 16867 cap | 32: 16875–21817 |
| 23 | 227 | 21828 | 21828, 22149 | 16875 cap, 17429 cap | 32: 17436–22149 |
| 24 | 237 | 22157 | 22157, 24058 | 17436 cap, 17526 cap | 32: 17534–24058 |
| 25 | 247 | 24067 | 24067, 24365 | 17534 cap, 17699 cap | 32: 17708–24365 |
| 26 | 257 | 24374 | 24374, 24536 | 17708 cap, 18169 cap | 32: 18180–24536 |
| 27 | 267 | 24544 | 24544, 24618 | 18180 cap, 18357 cap | 32: 18367–24618 |
| 28 | 277 | 0 (full re-prefill) | 11627, 19326, 21345, 21370 | 18367 invalidated, 18518 invalidated, 18525 invalidated, 18885 invalidated, 18892 invalidated, 19018 invalidated, 19026 invalidated, 19188 invalidated, 19198 invalidated, 19370 invalidated, 19377 invalidated, 20017 invalidated, 20024 invalidated, 20982 invalidated, 20989 invalidated, 21175 invalidated, 21183 invalidated, 21332 invalidated, 21339 invalidated, 21465 invalidated, 21475 invalidated, 21817 invalidated, 21828 invalidated, 22149 invalidated, 22157 invalidated, 24058 invalidated, 24067 invalidated, 24365 invalidated, 24374 invalidated, 24536 invalidated, 24544 invalidated, 24618 invalidated | 4: 11627–21370 |
| 29 | 298 | 21377 | 21377, 21885 | – | 6: 11627–21885 |
| 30 | 308 | 21890 | 21890, 22467 | – | 8: 11627–22467 |
| 31 | 318 | 22472 | 22472, 22543 | – | 10: 11627–22543 |

Request 28 diverged at token 11692 (n_swa 128). Checkpoints at or before it:

| n_tokens | created in | removed in |
|--:|--:|---|
| 9644 | 1 | 16 (cap) |
| 11627 | 1 | 17 (cap) |
| 11688 | 1 | 20 (cap) |
