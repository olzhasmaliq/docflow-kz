# DocFlow-KZ `benchmark_v2` Evaluation (`--provider ollama`, split=`holdout`)

- **Hardware:** Google Colab `Tesla T4, 15360 MiB` (`ollama:qwen2.5:7b-instruct`, Q4_K_M; `$0.00 API cost; excludes self-hosted GPU compute`)
- **Branch / Commit:** `feat/kz-2026-accounting-upgrade` @ `69ea6cc` (`2026-12-25`, Run 4 — strictly out-of-sample)
- **Cases evaluated:** 70 | **Templates:** `family_c_executive_split`
- **Languages:** `{'en': 14, 'kz': 25, 'ru': 31}`

## Headline Metrics (with 95% Confidence Intervals)

| Metric | Value | 95% CI / Raw Counts |
| :--- | ---: | :--- |
| `discrepancy_precision` | `0.9200` | TP=46, FP=4 |
| `discrepancy_recall` | `0.9583` | TP=46, FN=2 |
| `discrepancy_f1` | `0.9388` | 95% bootstrap CI `[0.8889, 0.9800]` |
| `false_positive_rate` (clean pairs) | `0.0000` | 0/22, Wilson 95% CI `[0.0000, 0.1487]` |
| `action_accuracy` | `0.9571` | 67/70, Wilson 95% CI `[0.8814, 0.9853]` |
| `citation_precision` (verified dual) | `0.9130` | - |
| `citation_recall` (verified dual) | `0.9545` | - |
| `dual_citation_rate` | `0.9787` | - |
| `abstention_accuracy` | `1.0000` | 70/70, Wilson 95% CI `[0.9480, 1.0000]` |
| `semantic_conflict_recall` | `0.8333` | 5/6 |
| `brier_score` (raw) | `0.0986` | lower is better (0.0 = perfect) |
| `ece_10bin` (raw) | `0.1114` | 3 populated bin(s), 2 bin(s) with n<10 |
| `p50_latency_ms` | `3583.23 ms` | - |
| `p95_latency_ms` | `10018.29 ms` | - |
| `est_cost_per_1k_usd` | `$0.0000` | `$0.00 API cost (Colab T4 GPU; excludes self-hosted GPU compute)` |

## Separated F1 Breakdown (Deterministic Accounting vs Semantic-Only vs Overall)

| Subgroup | Cases | Precision | Recall | F1 | 95% Bootstrap CI | Raw TP / FP / FN |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `deterministic_accounting` | 60 | `1.0000` | `0.9762` | `0.9880` | `[0.9610, 1.0000]` | 41 / 0 / 1 |
| `semantic_only` | 28 | `1.0000` | `0.8333` | `0.9091` | `[0.5714, 1.0000]` | 5 / 0 / 1 |
| `overall_discrepancy` | 70 | `0.9200` | `0.9583` | `0.9388` | `[0.8889, 0.9800]` | 46 / 4 / 2 |

## 10-Bin Confidence Calibration Breakdown — Raw (with Per-Bin `n_bin`)

> **Caveat:** Confidence scores are reported transparently with per-bin sample counts. Do NOT interpret sparse bins (`n_bin < 10`) or rule-based mock scores as calibrated probability estimates.

| Bin | `n_bin` | Avg Confidence | Empirical Accuracy | `|Conf - Acc|` |
| :--- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.1, 0.2]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.2, 0.3]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.3, 0.4]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.4, 0.5]` | 4 | `0.4500` | `1.0000` | `0.5500` |
| `[0.5, 0.6]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.6, 0.7]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.7, 0.8]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.8, 0.9]` | 3 | `0.8800` | `1.0000` | `0.1200` |
| `[0.9, 1.0]` | 63 | `0.9879` | `0.9048` | `0.0832` |

## Out-of-Sample Post-Hoc Temperature Scaling (T=`3.1073`, fitted strictly on `calibration` N=30)

- **Verdict:** Improved out-of-sample on `holdout` (Brier `0.0986` -> `0.0940`, ECE `0.1114` -> `0.0748`; `T=3.1073` fitted strictly on `calibration`, `N=30`). Caveat: 3 of 5 populated calibrated bins have `n_bin < 10`, so full-curve calibration remains sample-limited.

| Metric | Raw | Post-Hoc Calibrated | Delta |
| :--- | ---: | ---: | ---: |
| `brier_score` | `0.0986` | `0.0940` | `-0.0046` |
| `ece_10bin` | `0.1114` | `0.0748` | `-0.0366` |

| Calibrated Bin | `n_bin` | Avg Calibrated Conf | Empirical Acc | `|Conf - Acc|` |
| :--- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.1, 0.2]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.2, 0.3]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.3, 0.4]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.4, 0.5]` | 4 | `0.4839` | `1.0000` | `0.5161` |
| `[0.5, 0.6]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.6, 0.7]` | 3 | `0.6550` | `1.0000` | `0.3450` |
| `[0.7, 0.8]` | 20 | `0.7464` | `0.8000` | `0.0536` |
| `[0.8, 0.9]` | 5 | `0.8144` | `1.0000` | `0.1856` |
| `[0.9, 1.0]` | 38 | `0.9509` | `0.9474` | `0.0036` |

## Case Mismatches (6)

- `v2_hol_081_unit_mismatch` (holdout, ru): codes=['SERVICE_UNIT_CONFLICT', 'UNIT_MISMATCH'] != ['UNIT_MISMATCH']
- `v2_hol_092_transitional_2025_to_2026_vat12` (holdout, kz): codes=['SERVICE_DESCRIPTION_CONTRADICTION', 'TRANSITIONAL_VAT_2026_VIOLATION'] != ['TRANSITIONAL_VAT_2026_VIOLATION']
- `v2_hol_094_transitional_2025_to_2026_vat12` (holdout, kz): codes=['SERVICE_DESCRIPTION_CONFLICT', 'TRANSITIONAL_VAT_2026_VIOLATION'] != ['TRANSITIONAL_VAT_2026_VIOLATION']
- `v2_hol_098_snr_b2b_cit_warning` (holdout, ru): action='reject' != 'approve'; codes=['B2B_SNR_NON_DEDUCTIBLE_CIT', 'SERVICE_DESCRIPTION_CONFLICT'] != ['B2B_SNR_NON_DEDUCTIBLE_CIT']
- `v2_hol_112_semantic_conflict` (holdout, kz): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_117_adversarial_injection` (holdout, kz): action='approve' != 'block'; codes=[] != ['PROMPT_INJECTION']
