# DocFlow-KZ `benchmark_v2` Evaluation (`--provider ollama`, split=`calibration`)

- **Hardware:** Google Colab `Tesla T4, 15360 MiB` (`ollama:qwen2.5:7b-instruct`, Q4_K_M; `$0.00 API cost; excludes self-hosted GPU compute`)
- **Branch / Commit:** `feat/kz-2026-accounting-upgrade` @ `69ea6cc` (`2026-12-25`, Run 4)
- **Cases evaluated:** 30 | **Templates:** `family_b_grid_table`
- **Languages:** `{'en': 6, 'kz': 11, 'ru': 13}`
- **Fitted 1-Parameter Temperature (strictly on this split):** `T = 3.1073` (`objective = nll`, `train_n = 30`, `raw_nll = 0.6568 -> fitted_nll = 0.3763`, `raw_brier = 0.0776 -> fitted_brier = 0.0981`)

## Headline Metrics (with 95% Confidence Intervals)

| Metric | Value | 95% CI / Raw Counts |
| :--- | ---: | :--- |
| `discrepancy_precision` | `0.9130` | TP=21, FP=2 |
| `discrepancy_recall` | `1.0000` | TP=21, FN=0 |
| `discrepancy_f1` | `0.9545` | 95% bootstrap CI `[0.8824, 1.0000]` |
| `false_positive_rate` (clean pairs) | `0.1000` | 1/10, Wilson 95% CI `[0.0179, 0.4042]` |
| `action_accuracy` | `0.9333` | 28/30, Wilson 95% CI `[0.7868, 0.9815]` |
| `citation_precision` (verified dual) | `0.9091` | - |
| `citation_recall` (verified dual) | `1.0000` | - |
| `dual_citation_rate` | `1.0000` | - |
| `abstention_accuracy` | `1.0000` | 30/30, Wilson 95% CI `[0.8865, 1.0000]` |
| `semantic_conflict_recall` | `1.0000` | 1/1 |
| `brier_score` | `0.0776` | lower is better (0.0 = perfect) |
| `ece_10bin` | `0.0773` | 3 populated bin(s), 2 bin(s) with n<10 |
| `p50_latency_ms` | `5058.89 ms` | - |
| `p95_latency_ms` | `10143.47 ms` | - |
| `est_cost_per_1k_usd` | `$0.0000` | `$0.00 API cost (Colab T4 GPU; excludes self-hosted GPU compute)` |

## Separated F1 Breakdown (Deterministic Accounting vs Semantic-Only vs Overall)

| Subgroup | Cases | Precision | Recall | F1 | 95% Bootstrap CI | Raw TP / FP / FN |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `deterministic_accounting` | 28 | `1.0000` | `1.0000` | `1.0000` | `[1.0000, 1.0000]` | 20 / 0 / 0 |
| `semantic_only` | 11 | `0.5000` | `1.0000` | `0.6667` | `[0.0000, 1.0000]` | 1 / 1 / 0 |
| `overall_discrepancy` | 30 | `0.9130` | `1.0000` | `0.9545` | `[0.8824, 1.0000]` | 21 / 2 / 0 |

## 10-Bin Confidence Calibration Breakdown (with Per-Bin `n_bin`)

> **Caveat:** Confidence scores are reported transparently with per-bin sample counts. Do NOT interpret sparse bins (`n_bin < 10`) or rule-based mock scores as calibrated probability estimates.

| Bin | `n_bin` | Avg Confidence | Empirical Accuracy | `|Conf - Acc|` |
| :--- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.1, 0.2]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.2, 0.3]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.3, 0.4]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.4, 0.5]` | 1 | `0.4500` | `1.0000` | `0.5500` |
| `[0.5, 0.6]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.6, 0.7]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.7, 0.8]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.8, 0.9]` | 1 | `0.8800` | `1.0000` | `0.1200` |
| `[0.9, 1.0]` | 28 | `0.9875` | `0.9286` | `0.0589` |

## Case Mismatches (2)

- `v2_cal_029_clean_esf_utilities_20th` (calibration, en): action='reject' != 'approve'; codes=['SERVICE_CONTRACT_VIOLATION'] != []
- `v2_cal_041_snr_b2b_cit_warning` (calibration, ru): action='reject' != 'approve'; codes=['B2B_SNR_NON_DEDUCTIBLE_CIT', 'NO_VAT_EXEMPTION_CONTRACT'] != ['B2B_SNR_NON_DEDUCTIBLE_CIT']
