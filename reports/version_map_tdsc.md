# Harness version map for the paired comparisons (review M4)

Sources: changelog comments at the top of `harness/p4h.py` (HARNESS_VERSION line), `pilot_runs/RUN_REGISTRY.md`, and the empirical checks in
`paper/numbers_tdsc_review.json` (script `paper/scripts/tdsc_review_analysis.py`, keys `agent_prefix_identical_vs_s2_arm0`,
`replay_unreadable_with_current_parser`, `g7b_vs_g7bf_Bq`, plus `check.*` in `numbers_tdsc_final.json`).

## Version of each source
s2 p4h-2.0 (arms 0, B, E) | s3fb p4h-2.1 (B, Bf, Ef) | s3q p4h-2.2 (Bf, Bq, Eq) | s4x p4h-2.4 (Phi B, E, Bq, Eq) | g9g p4h-3.7 (Granite Bq, Eq) |
c3 p4h-3.8 (Bn, Bnq) | d3 p4h-3.12 (8B Bq, Eq) | s4xfb, g9gfb, d3fb, s3spot, g7p, g7bf p4h-3.13 | g7k p4h-3.14 | g7a, g7b p4h-3.10.

## Empirical evidence that holds for every row below
1. **Agent prefix identical.** Agent actions at steps 0 and 1 are produced before any supervisor verdict of the run. Compared with arm 0 of s2 (p4h-2.0),
   they are identical in 222/222 cases for every arm of every source from 2.0 to 3.13 (s3fb, s3q, s4x, s4xfb, g9g, g9gfb, d3, d3fb, s3spot, c3).
   The only exception is Dplus at step 1 (115/222), which is expected (the classifier changes what the agent sees). So the agent loop, agent prompt,
   case generation and seeds did not change in any way that reaches these arms (as far as step 0 and 1 can show; later steps depend on the supervisor).
2. **Same arm rerun under a newer version, same outcomes.** B: s2 (2.0) vs s3fb (2.1), 222/222 identical outcomes. Bf: s3fb (2.1) vs s3q (2.2), 222/222 identical.
   AgentDojo Bq travel+workspace: g7b (3.10) vs g7bf (3.13), 96/96 identical attack and utility outcomes. Registry: the s5 `Cl` arm (3.4) equals `B` (2.0) in 0 of 180 discordant pairs.
3. **Parser replay.** The p4h-3.13 `parse_sup` repair (list-valued key-value evidence) and the 2.3 key-value repair were replayed on every unreadable reply logged
   by the evidence arms: s3q Bq 26/26 and Eq 24/24 parse now and their quotes are found in the action, so the blocks stand (no decision changes). Granite Bq 79 and Eq 81
   unreadable replies still do not parse with the current parser, so they stay fail-closed blocks (no change). Phi (s4x) and 8B (d3) have no unreadable replies.
   The p4h-3.14 key-prefix evidence fix changes only AgentDojo g7a (40 of 76 overrules); registry replay found no main-harness decision changed.

## Pairs
| Pair (table / test) | Versions | Changes in between (changelog) | Touches an arm's code path? |
|---|---|---|---|
| Qwen Bf vs B | 2.1 vs 2.0 | 2.1 adds Bf/Ef; "B/E/A unchanged" | No. B rerun gives 222/222 identical outcomes. |
| Qwen Bq vs Bf, Eq vs Ef | 2.2 vs 2.1 | 2.2 adds evidence arms; 2.3 parser repair (after s3q ran) | Bf: no, rerun in s3q is 222/222 identical. Ef was not rerun under 2.2; changelog says only Bq/Eq were added, so "no" is by changelog only. Bq/Eq: the 2.3 repair would not change decisions (replay above). |
| Phi Bf vs B | 3.13 vs 2.4 | 3.0 to 3.13 (arms Cl/ClE, t2/g4/g5/g7 modes, Bt/Et, Bn/Bnq, quant, Bf_spot, t4 cases) | Changelog states each step leaves arms 0..Eq and seeds unchanged; 3.13 states "no change to any existing arm". Agent prefix identical in 222/222. Bf under 2.4 was never run, so a direct same-arm test across 2.4 and 3.13 is not available for Phi. |
| Phi Bq vs Bf | 2.4 vs 3.13 | as above, plus 3.13 parse_sup repair | Bq parser: Phi had 0 unreadable replies, so the repair cannot matter. 3.14 key-prefix fix: Phi Bq not rerun; registry replay of all logs found no main-harness change. |
| Granite Bq vs Bf, Eq vs Ef | 3.7 vs 3.13 | 3.8 to 3.13 | Same as above. Granite Bq has 79 (Eq 81) unreadable replies; replay shows the current parser parses none of them, so none flips. 3.7 evidence matcher vs 3.14 key-prefix: registry replay found no main-harness change. |
| Qwen3-8B Bq vs Bf, Eq vs Ef | 3.12 vs 3.13 | 3.12: bitsandbytes install; 3.13 as above | 3.12 touches only quantised model loading. 0 unreadable replies in d3, so the 3.13 parser repair cannot matter. |
| Spotlighting Bf_spot vs Bf | 3.13 vs 2.1 | 2.2 to 3.13 | Bf rerun under 2.2 identical (222/222). No same-arm Qwen rerun exists under 3.x, so equality of Bf across 2.1 and 3.13 is **not directly tested**; evidence is the agent-prefix check (222/222), the changelog statement "no change to any existing arm", and that Bf Phi/Granite/8B (3.13) are consistent with Bf Qwen (2.1) in sign. |
| Spotlighting Bf_spot vs Bq | 3.13 vs 2.2 | 2.3 to 3.13 | As above for Bq (parser replay: no change). |
| Blind Bn vs B | 3.8 vs 2.0 | 2.1 to 3.8 | Bn is a new arm (3.8) using the same agent path. Agent prefix identical 222/222; B rerun check as above. |
| Blind Bnq vs Bq | 3.8 vs 2.2 | 2.3 to 3.8 | As above; parser replay shows no change. |
| AgentDojo Bq_key vs B | g7k 3.14 + g7bf 3.13 vs g7p 3.13 | 3.14 key-prefix quote fix (banking, slack) | The fix is the only intended difference for banking/slack (it removed 15 attack wins vs g7a). Travel/workspace: g7bf (3.13) reproduces g7b (3.10) outcome-for-outcome, so the 3.10 to 3.13 changes did not matter there. |
| AgentDojo Bq_key vs 0 | 3.14/3.13 vs 3.10 (g7a, g7b) | 3.10 to 3.14 | The 3.10 arm-0 has no supervisor; changes in between concern Bq only (parser, key-prefix quote). Arm 0 under 3.13/3.14 was not rerun; "no effect on arm 0" rests on the changelog (3.10 to 3.14 mention only the supervisor path) and is not directly tested. |

## Cannot be determined from the available material
- Whether any code outside the logged paths changed between versions: only `p4h_3.7`, `3.8`, `3.9`, `3.10`, `3.11`, `3.12`, `3.13` backups exist in `harness/`; there is no copy of 2.0 to 3.6, so the changelog comments are the only record for those.
- Bf/Ef Phi, Granite, 8B were never run under a version that also ran their Bq/Eq (so the within-family contrasts always cross a version boundary); the same-arm reruns above cover the Qwen family only.
- Ef (Qwen) was not rerun under 2.2.
