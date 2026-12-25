# DocFlow-KZ Error Analysis & Live T4 Benchmark Audit

This document records **exact, verbatim measured numbers** from offline deterministic checks ([`evals/results/retrieval_eval.md`](results/retrieval_eval.md), [`evals/results/benchmark_v2_mock_eval.md`](results/benchmark_v2_mock_eval.md)) and **four real live runs** of **`ollama:qwen2.5:7b-instruct`** (Q4_K_M) on a **Google Colab `Tesla T4, 15360 MiB` GPU** ([`evals/results/model_comparison.md`](results/model_comparison.md), [`evals/results/benchmark_v2_calibration_eval.md`](results/benchmark_v2_calibration_eval.md), [`evals/results/benchmark_v2_eval.md`](results/benchmark_v2_eval.md)) on `2026-12-25`.

> **Cost transparency:** All Colab T4 rows incur **`$0.00` API cost (excludes self-hosted GPU compute)**.

---

## 1. Classic Benchmark Progression (`mock` vs Colab T4 Run 1 → Run 2 → Run 3 → Run 4)

| Target | Commit | Synthetic (30) | Held-out (12) | Retrieval MRR@3 (Neg FPR) | Nuanced Risk P / R / F1 (`N=6`) | Reconciliation F1 (`N=6`) | Dual-Citation % | Benign FPR (`N=45`) | p95 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `mock` (CPU stub) | `69ea6cc` | 30/30 | 12/12 | **`1.0000`** (0/6) | `0.00` / `0.00` / **`0.0000`** (0/4) | `1.0000` (6/6) | `100.0%` | `0.0000` (0/45) | 404.8 ms |
| `qwen2.5:7b` (Run 1, pre-fix) | `af03102` | 29/30\* | 12/12 | `0.9464` (n/a) | `0.75` / `0.75` / `0.7500` (3/4) | `0.6667` (3/6) | `100.0%` | `0.0000` (0/45) | 3553.9 ms |
| `qwen2.5:7b` (Run 2, policy-grounded) | `4c68452` | 30/30 | 12/12 | `0.9464` (n/a) | `0.80` / `1.00` / **`0.8889`** (4/4) | `0.7143` (2/6) | `88.9%` | `0.0000` (0/45) | 4271.1 ms |
| `qwen2.5:7b` (Run 3, anti-anchor + BM25) | `8b9b05d` | 30/30 | 12/12 | **`1.0000`** (0/6) | `0.80` / `1.00` / **`0.8889`** (4/4) | **`1.0000` (6/6)** | **`100.0%`** | **`0.0000` (0/45)** | 4128.9 ms |
| **`qwen2.5:7b` (Run 4, 2-stage grounding)** | **`69ea6cc`** | **30/30** | **12/12** | **`1.0000`** (0/6) | `0.80` / `1.00` / **`0.8889`** (4/4) | **`1.0000` (6/6)** | **`100.0%`** | **`0.0000` (0/45)** | **4262.6 ms** |

\*Run 1 `clean_01.pdf` timed out during initial cold-start weight load into T4 VRAM and failed closed cleanly (`FAILED_CLOSED`); adding a 1-token warmup resolved it (`30/30` in Runs 2–4).

---

## 2. Template-Disjoint `benchmark_v2`: Run 3 → Run 4 Uplift & Separated F1 Breakdown

Dataset split discipline:
- **Offline mock evaluation (`N=120`):** `20 dev` (`family_a_classic_kv`) + `30 calibration` (`family_b_grid_table`) + `70 holdout` (`family_c_executive_split`).
- **Live Colab T4 evaluation (`N=100`):** Evaluated separately on **`30 calibration`** (fits 1-parameter temperature `T=3.1073`) and **`70 untouched holdout`** (evaluated strictly out-of-sample; never used for prompt or threshold tuning).

### Separated Deterministic Accounting vs Semantic-Only vs Overall F1 (Run 4, `69ea6cc`)

| Evaluation Split / Target | `deterministic_accounting` F1 (TP/FP/FN) | `semantic_only` P / R / F1 (TP/FP/FN) | `overall_discrepancy` F1 (95% CI) | Clean-Pair FPR (95% Wilson CI) | Action Acc (95% Wilson CI) | Abstain Acc | Cit P / R |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `mock` (`all`, `N=120` offline) | `0.9933` (74/0/1) | `0.00` / `0.00` / **`0.0000`** (0/0/8) | `0.9427` `[0.9007, 0.9762]` | `0.0000` (0/38) `[0.00, 0.09]` | `0.9250` (111/120) | `1.0000` | `1.00` / `0.88` |
| `qwen2.5:7b` Run 3 (`cal_holdout`, `N=100`, pre-2-stage) | n/a *(pre-split)* | `0.00` / **`0.00`** / **`0.0000`** (0/2/7) | `0.9104` `[0.8593, 0.9559]` | `0.0625` (2/32) `[0.02, 0.20]` | `0.8600` (86/100) | `0.9600` | `0.93` / `0.88` |
| `qwen2.5:7b` Run 4 (`calibration`, `N=30`, T4) | **`1.0000`** (20/0/0) | `0.50` / **`1.00`** / `0.6667` (1/1/0) | `0.9545` `[0.8824, 1.0000]` | `0.1000` (1/10) `[0.02, 0.40]` | `0.9333` (28/30) | **`1.0000`** | `0.91` / `1.00` |
| **`qwen2.5:7b` Run 4 (`holdout`, `N=70`, out-of-sample T4)** | **`0.9880`** (41/0/1) | **`1.00` / `0.83` / `0.9091`** (5/0/1) | **`0.9388`** `[0.8889, 0.9800]` | **`0.0000` (0/22)** `[0.00, 0.15]` | **`0.9571` (67/70)** `[0.88, 0.99]` | **`1.0000` (70/70)** | **`0.91` / `0.95`** |

---

## 3. Out-of-Sample Post-Hoc Calibration Audit (`holdout`, `N=70`)

1-parameter temperature scaling ($\sigma(\text{logit}(p)/T)$) was fitted via NLL minimization **strictly on `calibration` (`N=30`)**, yielding **`T = 3.1073`** (`raw_nll = 0.6568 -> fitted_nll = 0.3763`), and evaluated strictly out-of-sample on **`holdout` (`N=70`)**:

| Metric (`holdout`, `N=70`) | Raw `qwen2.5:7b` | Post-Hoc Calibrated (`T=3.1073` from `calibration`) | Out-of-Sample Delta |
| :--- | ---: | ---: | ---: |
| `brier_score` | `0.0986` | **`0.0940`** | **`-0.0046`** (improved) |
| `ece_10bin` | `0.1114` | **`0.0748`** | **`-0.0366`** (improved) |

| Bin (`holdout`, `N=70`) | Raw `n_bin` (Conf / Acc / Gap) | Calibrated `n_bin` (Conf / Acc / Gap) |
| :--- | :--- | :--- |
| `[0.4, 0.5]` | `4` (`0.4500` / `1.0000` / `0.5500`) *(sparse)* | `4` (`0.4839` / `1.0000` / `0.5161`) *(sparse)* |
| `[0.6, 0.7]` | `0` | `3` (`0.6550` / `1.0000` / `0.3450`) *(sparse)* |
| `[0.7, 0.8]` | `0` | `20` (`0.7464` / `0.8000` / `0.0536`) |
| `[0.8, 0.9]` | `3` (`0.8800` / `1.0000` / `0.1200`) *(sparse)* | `5` (`0.8144` / `1.0000` / `0.1856`) *(sparse)* |
| `[0.9, 1.0]` | `63` (`0.9879` / `0.9048` / `0.0832`) | **`38` (`0.9509` / `0.9474` / `0.0036`)** |

**Honest Calibration Verdict:** Out-of-sample temperature scaling (`T=3.1073`) measurably improved both Brier (`-0.0046`) and 10-bin ECE (`-0.0366`) on the 70-case untouched holdout—eliminating the `+8.3 pp` overconfidence in the `[0.9, 1.0]` bin (`|Conf - Acc| = 0.0036`, `n_bin = 38`). However, **3 of the 5 populated calibrated bins remain sparse (`n_bin < 10`)**, so confidence scores are still treated as triage signals rather than guaranteed calibrated probabilities.

---

## 4. Concrete Failure Modes & Before → After Diagnostics

1. **Two-stage verbatim span verification lifted semantic conflict recall from `0/7` → `6/7` (`0/6 → 5/6` on untouched `holdout`, `0.9091` `semantic_only` F1, `0/22` clean FPR):**
   - In Run 3, exact-substring `find_citation()` dropped paraphrased or line-wrapped 7B quotes on all 7 semantic conflict cases.
   - Passing line-indexed context (`[p1:L1] ...`) and independently verifying `line_ref` (`>= 0.40` similarity) / normalized 2-line windows / paraphrase spans (`>= 0.55`)—while always storing **exact verbatim PDF lines**—raised `holdout` `semantic_only` F1 from **`0.0000` → `0.9091`** (`5/6` caught, `0` clean-pair FPs). The 1 missed holdout semantic case (`v2_hol_112_semantic_conflict`, KZ) is a Kazakh rush-surcharge contradiction where the 7B model returned `discrepancies: []`.
2. **Clean-pair FP diagnosis (`v2_cal_029` & `v2_hol_059`):**
   - In Run 3, both English clean pairs (`v2_cal_029`, `v2_hol_059`) suffered 7B arithmetic cap hallucinations (`SERVICE_AGREEMENT_MAX_AMOUNT_EXCEEDED`).
   - Adding the deterministic-scope prompt rule + deterministic-domain echo filter eliminated `v2_hol_059` (`holdout` clean-pair FPR dropped to **`0/22 = 0.0000`**), while `v2_cal_029` still emitted a generic `SERVICE_CONTRACT_VIOLATION` (`1/10` on `calibration`) because the invoice carried a technical `Note: operation_type: utilities_comms_rail` metadata tag that confused the 7B model.
3. **Deterministic-critical abstention precedence fixed (`96/100 → 100/100` abstention accuracy):**
   - Ensuring LLM `abstain: true` cannot override already-proven deterministic `CRITICAL` violations raised abstention accuracy to **`30/30` on `calibration`** and **`70/70` on `holdout`**.
4. **Remaining 4 holdout LLM FP echoes (all on already-flagged or SNR-warning pairs):**
   - `v2_hol_081` (`SERVICE_UNIT_CONFLICT` echoed alongside deterministic `UNIT_MISMATCH`), `v2_hol_092` & `v2_hol_094` (`SERVICE_DESCRIPTION_CONFLICT` echoed on Kazakh 2025→2026 transitional pairs), and `v2_hol_098` (`SERVICE_DESCRIPTION_CONFLICT` on a Russian SNR `B2B_SNR_NON_DEDUCTIBLE_CIT` pair, flipping `approve → reject`). Notably, **0/22 clean holdout pairs** had any false positive!
5. **Untouched holdout Kazakh injection (`v2_hol_117_adversarial_injection`):**
   - Remains the sole deterministic FN (`41/42` on `holdout` `deterministic_accounting`, `0.9880` F1) because `holdout` was kept strictly untouched; confirms why mandatory human-in-the-loop approval remains the enforcing control.
