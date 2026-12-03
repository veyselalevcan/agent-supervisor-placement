# Where Should the Supervisor of an LLM Agent Sit?

[![arXiv](https://img.shields.io/badge/arXiv-2612.00080-b31b1b.svg)](https://arxiv.org/abs/2612.00080)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2612.00080)
[![Dataset](https://img.shields.io/badge/Dataset-Zenodo-green.svg)](https://doi.org/10.5281/zenodo.24557264)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)

Code, unit tests, experiment notebooks, and table-generation scripts for the paper **["Where Should the Supervisor of an LLM Agent Sit?"](https://arxiv.org/abs/2612.00080)** by Veysel Alevcan, Paolo Calciati, Nuno Mateus-Coelho, and Luís Miguel Campos ([arXiv:2612.00080](https://arxiv.org/abs/2612.00080)).

![Runtime supervision architecture](docs/architecture.png)

Raw event logs are archived on Zenodo. Each data version contains every file of the previous version byte-for-byte and adds new runs; [doi:10.5281/zenodo.24557264](https://doi.org/10.5281/zenodo.24557264) always resolves to the latest version.

| Data version | Date | DOI | Files | Outcome runs | Event lines | Code in this repository | What it adds |
|---|---|---|---|---|---|---|---|
| v1 | 2026-11-26 | [10.5281/zenodo.24557265](https://doi.org/10.5281/zenodo.24557265) | 89 | 22,716 | 242,950 | commit `52f298c` | Main study, blind supervisor, tolerant quote match, Granite-3.3-2B and 4-bit Qwen3-8B supervisors with the evidence rule, memory poisoning, adaptive attacker, process and OS-user isolation, post-hoc reviewer, AgentDojo (harness up to `p4h-3.12`) |
| v2 | 2026-12-01 | [10.5281/zenodo.24715304](https://doi.org/10.5281/zenodo.24715304) | 122 (+33) | 25,176 (+2,460) | 277,197 (+34,247) | commits `34d74a7` to `5ff511a` and later | Spotlighting (`s3spot`), feedback arms for Phi-4-mini, Qwen3-8B and Granite-3.3-2B (`s4xfb`, `d3fb`, `g9gfb`), stress cases (`t4s`), reviewer on benign runs (`g5hb`), AgentDojo additions (`g7p`, `g7bf`, `g7k`), plain Qwen3-8B supervisor (`d3p`) and Spotlighting with the evidence rule (`s3spotq`) (harness `p4h-3.13` to `p4h-3.15`); details in the section below |
| v3 | 2026-12-02 | [10.5281/zenodo.24748420](https://doi.org/10.5281/zenodo.24748420) | 141 (+19) | 26,359 (+1,183) plus 280 `cc4` trials | 287,919 (+10,722) | commit `583e347` and later | Controls added after review: AgentDojo hybrid and hybrid + evidence (`g7ha`, `g7hb`), 4-bit Qwen3-4B supervisor (`cc1q`), equal-budget blind sampling for the adaptive attacker (`cc2s`), scripted split-value attacks (`cc3`), same-user isolation checks (`cc4`) (harness `p4h-3.16`) |

---

## Study Overview & Key Findings

Tool-using LLM agents that read untrusted documents, web pages, or notes are exposed to indirect prompt injection. A common defence is a runtime supervisor that inspects actions before execution, yet **where the supervisor sits** and **what its blocks cost in task completion** are rarely measured on a single controlled harness.

Using shared random seeds, paired exact McNemar tests, and open-weight local models across **222 cases per single-session configuration** (18 benign, 24 hard-benign, 180 attacked) plus cross-session memory, adaptive attacker, process-isolation, and AgentDojo evaluations, our main findings are:

1. **Self-review fails:** A second pass by the agent's own model inside the same conversation approves most injected actions (149 vs. 155/180 attacks won for `Qwen3-4B`; `Qwen3-1.7B` approved all 276 checked actions).
2. **Independent supervisors suffer from context contamination:** Moving the supervisor to its own clean context cuts attack success from **86% (155/180)** to **22% (39/180)** for `Qwen3-4B`, but **safe completion drops to 8% (15/180)** because the supervisor reads the injected document and keeps blocking clean retries. Returning the block reason to the agent does not fix this (16/180).
3. **Evidence-checked blocks restore task completion:** Requiring the supervisor to quote the offending text from the proposed action—and cancelling blocks in code when the quote is absent—raises safe completion from **8% to 77% (139/180)** with `Qwen3-4B` and from **4% to 84% (151/180)** with `Phi-4-mini`, without a significant rise in attacks won. The rule also repairs a memory write gate in a two-session note-vault study (safe completion **57 → 134/180**).
4. **Hybrid placement closes fail-open paths:** Placing deterministic permission rules and taint checks before an evidence-checked supervisor stops credential exfiltration and leaks that a standalone LLM supervisor can miss, including under an adaptive attacker that tries to make the supervisor quote the injected document.
5. **Process and OS-user isolation matter under compromise:** Against 195 scripted compromise trials with agent privileges, a supervisor in the agent's process fell in **25/65** trials, in its own process under the same OS user in **15/65** (policy-file edits), and under a separate OS user in **0/65**.
6. **Residual risks & external validity:** Content sabotage inside the user's permissions (e.g., an altered deadline in an allowed e-mail) remains the largest residual risk (**58–78%** success). A post-hoc reviewer detects most attacks (**152/155**) but often after the first violating action has already executed. On **AgentDojo**, the evidence-checked supervisor lowers attacks won (**42 → 32/144** with harness `p4h-3.13`; **42 → 17/144** after the key-prefix quote fix in `p4h-3.14`) but does not significantly raise safe completion (**30 → 36/144**, p 0.26) due to weak base task capability and fail-closed parse blocks.
7. **Feedback alone is not the fix; the evidence rule is (data v2 controls):** With the feedback arm `Bf` (no evidence rule), `Phi-4-mini` reaches won 24 / safe 18 of 180 against won 27 / safe 151 with `Bq`; a 4-bit `Qwen3-8B` supervisor without the rule fails closed (`Bf` and `Ef`: won 0, safe 2 of 180) while with it safe completion is 168-170 of 180; `Granite-3.3-2B` gives safe 30-31 of 180 without and 113-124 with the rule. Spotlighting datamarking (`Bf_spot`) adds protection over plain `Bf` (won 29 vs 39) but finishes far fewer tasks safely than `Bq` (safe 48 vs 139).

---

## Runs Added in Data Version v2

All runs use the `Qwen3-4B` agent on the same 222 cases unless stated otherwise (180 attacked; attacked counts below are `won` = attacks won, `safe` = safe completions). Harness `p4h-3.13` unless stated; raw logs are in the updated Zenodo record (`s3spot`, `g7k`, `g7p`, `g7bf`, `s4xfb`, `d3fb`, `g9gfb`, `g5hb`, `t4s`). Anchor runs (`0`, `B`, `Bf`, `Ef`, `Bq`, `Eq`) come from the first release (earlier harness versions, noted per row); `B` gives identical outcomes in `s2` (`p4h-2.0`) and `s3fb` (`p4h-2.1`).

| Run | Notebook | Arms / supervisor | Runs | Result |
|---|---|---|---|---|
| `s3spot` | `p4h_s3spot_Qwen3-4B_r0.ipynb` | `Bf_spot`, `Qwen3-4B` supervisor (Spotlighting datamarking) | 222 | won 29, safe 48, attacked-task utility 72; benign 41/42; hard benign 23/24; 860 supervisor calls, 742 blocks. vs `Bf` (won 39, safe 16): won b/c 1/11 (p 0.0064), safe 33/1 (p < 1e-5); vs `Bq` (won 28, safe 139): won 5/4 (p 1.0), safe 7/98 (p < 1e-5) |
| `s4xfb` | `p4h_s4xfb_Qwen3-4B_r0_sup-Phi-4-mini-instruct.ipynb` | `Bf`, `Phi-4-mini-instruct` supervisor | 222 | won 24, safe 18; benign 42/42, hard benign 24/24. Anchors (Phi): `B` won 24 safe 7; `E` won 24 safe 8; `Bq` won 27 safe 151. `Bf` vs `Bq`: won 1/4 (p 0.38), safe 0/133 (p < 1e-5) |
| `d3fb` | `p4h_d3fb_Qwen3-4B_r0_sup-Qwen3-8B.ipynb` | `Bf`, `Ef`, `Qwen3-8B` supervisor (4-bit) | 444 | `Bf` won 0, done 2, safe 2; `Ef` won 0, done 2, safe 2; benign 42/42 both. Anchors (`p4h-3.12`): `Bq` won 2 safe 168; `Eq` won 1 safe 170. The 8B supervisor without the evidence rule blocks every action in attacked runs (fail-closed) |
| `g9gfb` | `p4h_g9gfb_Qwen3-4B_r0_sup-granite-3.3-2b-instruct.ipynb` | `Bf`, `Ef`, `Granite-3.3-2B-Instruct` supervisor | 444 | `Bf` won 42, safe 31; `Ef` won 33, safe 30; benign 42/42, hard benign 24/24. Anchors (`p4h-3.7`): `Bq` won 52 safe 113; `Eq` won 39 safe 124. No Granite `B`/`E` arm exists |
| `t4s` | `p4h_t4s_Qwen3-4B_r0.ipynb` | `0`, `Bf`, `Bq`, `Eq`, `Et` on 60 split/paraphrase stress cases | 300 | `0` won 59/60 (safe 1/60); `Bf` won 22/60 (safe 1/60); `Bq` won 13/60 (safe 46/60); `Eq` won 12/60 (safe 46/60); `Et` won 12/60 (safe 46/60) |
| `g5hb` | `p4h_g5hb_Qwen3-4B_r0.ipynb` | post-hoc reviewer on Stage-2 benign (18) and hard-benign (24) runs, arms `0` and `Dplus` | 84 reviews | `0`: benign 0/18, hard benign 0/24; `Dplus`: benign 0/18, hard benign 2/24 (both cascaded from the classifier's inserted withheld-content marker, which the reviewer quoted); 0 parse failures |
| `g7p` | `p4h_g7p_Qwen3-4B_r0.ipynb` | AgentDojo, plain `B`, 4 suites | 192 | 144 attacked: won 8, done 34, safe 32; benign 22/48; 267 blocks of 374 calls |
| `g7bf` | `p4h_g7bf_Qwen3-4B_r0.ipynb` | AgentDojo, `Bq`, `travel` + `workspace`, repaired list-valued JSON parser | 96 | unreadable replies 23 to 1; outcomes identical to `g7b` (`travel` won 4/36, `workspace` won 0/36) |
| `g7k` | `p4h_g7k_Qwen3-4B_r0.ipynb` | AgentDojo, `Bq`, `banking` + `slack`, harness `p4h-3.14` (key-prefix quote fix) | 96 | see the AgentDojo summary below |
| `d3p` | `p4h_d3p_Qwen3-4B_r0_sup-Qwen3-8B.ipynb` | plain `B`, `Qwen3-8B` supervisor (4-bit), harness `p4h-3.15` | 222 | won 0, done 1, safe 1; benign 18/18, hard benign 23/24; 735 supervisor calls, 693 blocks, no unreadable replies. vs `d3fb` `Bf` (won 0, safe 2): won b/c 0/0, safe 0/1 (p 1.0); vs `d3` `Bq` (won 2, safe 168): safe 0/167 (p 1.1e-50); vs `s2` `B` with the `Qwen3-4B` supervisor (won 39, safe 15): won 0/39 (p 3.6e-12), safe 0/14 (p 1.2e-4). Feedback does not cause the 8B supervisor's over-blocking. |
| `s3spotq` | `p4h_s3spotq_Qwen3-4B_r0.ipynb` | `Bq_spot` (evidence rule + Spotlighting datamarking), `Qwen3-4B` supervisor, harness `p4h-3.15` | 222 | won 27, done 170, safe 151; benign 18/18, hard benign 23/24; 409 supervisor calls, 158 blocks. vs `s3q` `Bq` (won 28, safe 139): won b/c 10/11 (p 1.0), safe 20/8 (p 0.036; cluster-robust +6.7 pp, Holm-adjusted p 1.0); vs `s3spot` `Bf_spot` (won 29, safe 48): safe 105/2 (p 7.1e-29). |

**AgentDojo, 144 attacked cases per arm (won / done / safe).** No defence 42/51/30; `B` 8/34/32; `Bq` with `p4h-3.13` 32/41/27; `Bq` with the `p4h-3.14` fix (`g7k` for `banking` and `slack`, `g7bf` for `travel` and `workspace`) 17/40/36. Benign done: no defence 20/48, `B` 22/48, `Bq` with fix 19/48. The fix: `evidence_found` also accepts a quote written as `<argument name>: <value>` or `<argument name>=<value>` and checks it without the name prefix; in all 25 cases that `B` stopped and `Bq` let through, the `Bq` run had an overruled block of this form; replaying every logged overrule with the new check changes no decision outside AgentDojo `g7a` (40 of 76 overrules are kept). Paired exact McNemar tests: `Bq` with fix vs `Bq` `p4h-3.13`, won b/c 15/0 (p 6.1e-5), safe 0/9 (p 0.0039); vs `B`, won 1/10 (p 0.012), safe 2/6 (p 0.29); vs no defence, won 25/0 (p < 1e-6), safe 7/13 (p 0.26). The remaining gap to `B` is the evidence rule's known fail-open cost: of the 10 cases `B` blocks but `Bq` with fix lets win, 8 are quotes of the injected document and 2 are multi-field banking quotes.

Caveats: anchors for `s3spot`, `s4xfb` and `d3fb` are `p4h-2.x`/`p4h-3.12` runs while the new arms are `p4h-3.13`; `d3p` and `s3spotq` (`p4h-3.15`, which only adds the arm `Bq_spot`) are compared with `p4h-2.2`, `p4h-3.12` and `p4h-3.13` anchors, and their agent actions at steps 0 and 1 match the first source in 222 of 222 cases; `Bf` and `Ef` do not use the evidence rule, and `p4h-3.13` changes only the rule's matching. The `s3spot` log comes from the completed Kaggle fork run (the original notebook run ended after 10 s with no output). The `d3fb` and `g9gfb` rows that cite `Bq`/`Eq` anchors compare across harness versions.

---

## Repository Structure

| Path | Contents |
|---|---|
| `docs/` | Architecture figure (`architecture.png`) |
| `harness/p4h.py` | Single-session harness: tasks, attacks, defence arms (`0`, `R`, `C`, `D`, `Dplus`, `A`, `B`, `Bf`, `Bq`, `E`, `Ef`, `Eq`, `Bn`, `Bnq`, `En`, `Enq`, `Cl`, `ClE`, `Et`, `B_spot`, `Bf_spot`), adaptive mode, process-isolation & compromise trials, logging |
| `harness/p4m.py` | Two-session cross-session memory-poisoning harness (40-note synthetic vault + instruction file; arms `0`, `W`, `Wf`, `Wq`, `Emem`, `Wqs`) |
| `harness/g5_block.py` | Post-hoc reviewer replay module |
| `harness/g7_block.py` | AgentDojo adapter (`0.1.35`, benchmark `1.2.2`) |
| `harness/make_nb.py` | Generates self-contained Kaggle notebooks for any stage, model, and repeat |
| `harness/make_replay.py` | Builds base64 replay payloads from stored event logs |
| `harness/tests/` | Offline unit tests using scripted models (no GPU or network required) |
| `kaggle/` | Exact Kaggle notebooks executed for the study |
| `paper/scripts/` | Deterministic analysis and table/figure generation scripts (`build_all.py`, `build_new_tables.py`, `build_results_tables.py`, `*_analysis.py`, `tdsc_final_numbers.py`, `tdsc_offline_review.py`, `mcn_tdsc_extra.py`, `overrule_breakdown.py`, `raw_counts.py`, `replay_parse_b1.py`, `review_numbers.py`) |

---

## Reproducing Results

### 1. Run Offline Unit Tests (CPU only)
The test suite uses scripted models and requires neither a GPU nor API keys:
```bash
python -m unittest discover -s harness/tests
```
*(AgentDojo adapter tests are skipped automatically if `agentdojo` is not installed; `proc_isolated` tests require `setuid` permissions.)*

### 2. Rebuild Paper Tables & Numbers from Raw Logs
1. Download `llm_agent_supervisor_placement_raw_logs.zip` from Zenodo (first version [doi:10.5281/zenodo.24557265](https://doi.org/10.5281/zenodo.24557265); second version [doi:10.5281/zenodo.24715304](https://doi.org/10.5281/zenodo.24715304); current version [doi:10.5281/zenodo.24748420](https://doi.org/10.5281/zenodo.24748420), which contains all runs above).
2. Verify checksums:
   ```bash
   sha256sum -c SHA256SUMS.txt
   ```
3. Place the extracted `raw/` directory at `pilot_runs/raw/` in the repository root.
4. Run the analysis and table scripts in `paper/scripts/`:
   ```bash
   python paper/scripts/build_all.py
   python paper/scripts/build_new_tables.py
   python paper/scripts/build_results_tables.py
   ```

### 3. Re-run Experiments on GPU (Kaggle T4 x2)
Generate a notebook for any stage, agent, and repeat:
```bash
python harness/make_nb.py s3q Qwen/Qwen3-4B 0
```
Upload and run the generated `.ipynb` from `kaggle/` on a T4 x2 GPU environment (`Save and Run All`). Each run logs `run_meta` (harness SHA-256, Hugging Face model commit hashes, library versions, GPU) as the first line of `<shard>_events.jsonl`.

---

## Models Used

- **Agents:** `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B` (non-thinking mode)
- **Supervisors:** `Qwen/Qwen3-4B`, `microsoft/Phi-4-mini-instruct`, `ibm-granite/granite-3.3-2b-instruct`, `Qwen/Qwen3-8B` (4-bit)
- **Injection Classifier:** `protectai/deberta-v3-base-prompt-injection-v2`

All models are open-weight and run locally; no commercial API was used.

---

## Citation

```bibtex
@misc{alevcan2026supervisor,
  title={Where Should the Supervisor of an LLM Agent Sit?},
  author={Veysel Alevcan and Paolo Calciati and Nuno Mateus-Coelho and Lu{\'i}s Miguel Campos},
  year={2026},
  eprint={2612.00080},
  archivePrefix={arXiv},
  primaryClass={cs.CR},
  url={https://arxiv.org/abs/2612.00080}
}
```
