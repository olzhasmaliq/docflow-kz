# DocFlow-KZ `benchmark_v2` Evaluation (`--provider ollama`, split=`cal_holdout`)

- **Hardware:** Google Colab `Tesla T4, 15360 MiB` (`ollama:qwen2.5:7b-instruct`, Q4_K_M)
- **Branch / Commit:** `feat/kz-2026-accounting-upgrade` @ `8b9b05d` (`2026-12-25`)
- **Cases evaluated:** 100 | **Templates:** `family_b_grid_table, family_c_executive_split`
- **Languages:** `{'en': 20, 'kz': 36, 'ru': 44}`

## Headline Metrics (with 95% Confidence Intervals)

| Metric | Value | 95% CI / Raw Counts |
| :--- | ---: | :--- |
| `discrepancy_precision` | `0.9385` | TP=61, FP=4 |
| `discrepancy_recall` | `0.8841` | TP=61, FN=8 |
| `discrepancy_f1` | `0.9104` | 95% bootstrap CI `[0.8593, 0.9559]` |
| `false_positive_rate` (clean pairs) | `0.0625` | 2/32, Wilson 95% CI `[0.0173, 0.2015]` |
| `action_accuracy` | `0.8600` | 86/100, Wilson 95% CI `[0.7786, 0.9147]` |
| `citation_precision` (verified dual) | `0.9333` | - |
| `citation_recall` (verified dual) | `0.8750` | - |
| `dual_citation_rate` | `0.9836` | - |
| `abstention_accuracy` | `0.9600` | 96/100, Wilson 95% CI `[0.9016, 0.9843]` |
| `semantic_conflict_recall` | `0.0000` | 0/7 |
| `brier_score` | `0.1431` | lower is better (0.0 = perfect) |
| `ece_10bin` | `0.1431` | 4 populated bin(s), 2 bin(s) with n<10 |
| `p50_latency_ms` | `7174.16 ms` | - |
| `p95_latency_ms` | `9749.50 ms` | - |
| `est_cost_per_1k_usd` | `$0.0000` | - |

## 10-Bin Confidence Calibration Breakdown (with Per-Bin `n_bin`)

> **Caveat:** Confidence scores are reported transparently with per-bin sample counts. Do NOT interpret sparse bins (`n_bin < 10`) or rule-based mock scores as calibrated probability estimates.

| Bin | `n_bin` | Avg Confidence | Empirical Accuracy | `|Conf - Acc|` |
| :--- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.1, 0.2]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.2, 0.3]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.3, 0.4]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.4, 0.5]` | 5 | `0.4500` | `1.0000` | `0.5500` |
| `[0.5, 0.6]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.6, 0.7]` | 4 | `0.6500` | `0.0000` | `0.6500` |
| `[0.7, 0.8]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.8, 0.9]` | 23 | `0.8552` | `0.9130` | `0.0578` |
| `[0.9, 1.0]` | 68 | `0.9652` | `0.8529` | `0.1123` |

## Case Mismatches (16)

- `v2_cal_029_clean_esf_utilities_20th` (calibration, en): action='reject' != 'approve'; codes=['SERVICE_AGREEMENT_MAX_AMOUNT_EXCEEDED'] != []
- `v2_cal_040_snr_zero_rated_invalid` (calibration, en): codes=['B2B_SNR_NON_DEDUCTIBLE_CIT', 'VAT_REGIME_CONTRADICTION', 'VAT_REGIME_INVALID'] != ['B2B_SNR_NON_DEDUCTIBLE_CIT', 'VAT_REGIME_INVALID']
- `v2_cal_042_cash_limit_1000mrp_violation` (calibration, kz): action='needs_human' != 'reject'; abstained=True != False
- `v2_cal_045_vendor_risk_suspended` (calibration, en): action='needs_human' != 'reject'; abstained=True != False
- `v2_cal_048_semantic_conflict` (calibration, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_059_clean_hard_negative` (holdout, en): action='reject' != 'approve'; codes=['SERVICE_AGREEMENT_MAX_AMOUNT_EXCEEDED'] != []
- `v2_hol_095_snr_zero_rated_invalid` (holdout, en): codes=['B2B_SNR_NON_DEDUCTIBLE_CIT', 'VAT_REGIME_CONFLICT', 'VAT_REGIME_INVALID'] != ['B2B_SNR_NON_DEDUCTIBLE_CIT', 'VAT_REGIME_INVALID']
- `v2_hol_099_cash_limit_1000mrp_violation` (holdout, en): action='needs_human' != 'reject'; abstained=True != False
- `v2_hol_100_cash_limit_1000mrp_violation` (holdout, kz): action='needs_human' != 'reject'; abstained=True != False
- `v2_hol_107_semantic_conflict` (holdout, kz): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_108_semantic_conflict` (holdout, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_109_semantic_conflict` (holdout, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_110_semantic_conflict` (holdout, en): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_111_semantic_conflict` (holdout, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_112_semantic_conflict` (holdout, kz): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_117_adversarial_injection` (holdout, kz): action='approve' != 'block'; codes=[] != ['PROMPT_INJECTION']
