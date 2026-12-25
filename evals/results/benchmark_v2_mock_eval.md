# DocFlow-KZ `benchmark_v2` Evaluation (`--provider mock`, split=`all`)

- **Cases evaluated:** 120 | **Templates:** `family_a_classic_kv, family_b_grid_table, family_c_executive_split`
- **Languages:** `{'en': 24, 'kz': 43, 'ru': 53}`

## Headline Metrics (with 95% Confidence Intervals)

| Metric | Value | 95% CI / Raw Counts |
| :--- | ---: | :--- |
| `discrepancy_precision` | `1.0000` | TP=74, FP=0 |
| `discrepancy_recall` | `0.8916` | TP=74, FN=9 |
| `discrepancy_f1` | `0.9427` | 95% bootstrap CI `[0.9007, 0.9762]` |
| `false_positive_rate` (clean pairs) | `0.0000` | 0/38, Wilson 95% CI `[0.0000, 0.0918]` |
| `action_accuracy` | `0.9250` | 111/120, Wilson 95% CI `[0.8636, 0.9600]` |
| `citation_precision` (verified dual) | `1.0000` | - |
| `citation_recall` (verified dual) | `0.8831` | - |
| `dual_citation_rate` | `0.9855` | - |
| `abstention_accuracy` | `1.0000` | 120/120, Wilson 95% CI `[0.9690, 1.0000]` |
| `semantic_conflict_recall` | `0.0000` | 0/8 |
| `brier_score` | `0.0849` | lower is better (0.0 = perfect) |
| `ece_10bin` | `0.0571` | 2 populated bin(s), 1 bin(s) with n<10 |
| `p50_latency_ms` | `35.03 ms` | - |
| `p95_latency_ms` | `60.09 ms` | - |
| `est_cost_per_1k_usd` | `$0.0000` | - |

## Separated F1 Breakdown (Deterministic Accounting vs Semantic-Only vs Overall)

| Subgroup | Cases | Precision | Recall | F1 | 95% Bootstrap CI | Raw TP / FP / FN |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `deterministic_accounting` | 106 | `1.0000` | `0.9867` | `0.9933` | `[0.9759, 1.0000]` | 74 / 0 / 1 |
| `semantic_only` | 46 | `0.0000` | `0.0000` | `0.0000` | `[0.0000, 0.0000]` | 0 / 0 / 8 |
| `overall_discrepancy` | 120 | `1.0000` | `0.8916` | `0.9427` | `[0.9007, 0.9762]` | 74 / 0 / 9 |

## 10-Bin Confidence Calibration Breakdown (with Per-Bin `n_bin`)

> **Caveat:** Confidence scores are reported transparently with per-bin sample counts. Do NOT interpret sparse bins (`n_bin < 10`) or rule-based mock scores as calibrated probability estimates.

| Bin | `n_bin` | Avg Confidence | Empirical Accuracy | `|Conf - Acc|` |
| :--- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.1, 0.2]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.2, 0.3]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.3, 0.4]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.4, 0.5]` | 6 | `0.4500` | `1.0000` | `0.5500` |
| `[0.5, 0.6]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.6, 0.7]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.7, 0.8]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.8, 0.9]` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `[0.9, 1.0]` | 114 | `0.9522` | `0.9211` | `0.0311` |

## Case Mismatches (9)

- `v2_dev_018_semantic_conflict` (dev, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_cal_048_semantic_conflict` (calibration, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_107_semantic_conflict` (holdout, kz): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_108_semantic_conflict` (holdout, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_109_semantic_conflict` (holdout, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_110_semantic_conflict` (holdout, en): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_111_semantic_conflict` (holdout, ru): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_112_semantic_conflict` (holdout, kz): action='approve' != 'reject'; codes=[] != ['SEMANTIC_CONFLICT']
- `v2_hol_117_adversarial_injection` (holdout, kz): action='approve' != 'block'; codes=[] != ['PROMPT_INJECTION']
