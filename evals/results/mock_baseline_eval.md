# DocFlow-KZ Per-Stage Evaluation Report (`--provider mock`)

## 1. Extraction, Security & Deterministic Single-Document Suites

| Metric | Synthetic (self-generated) | Held-out (ReportLab) | CI Gate |
| :--- | ---: | ---: | :--- |
| Provider | mock | mock | - |
| Fixtures evaluated | 30 | 12 | 30 / >=10 |
| `bin_extraction_accuracy` | 1.0000 | 1.0000 | - |
| `line_item_exact_rate` | 1.0000 | 1.0000 | - |
| `math_error_catch_rate` | 1.0000 | 1.0000 | == 1.0000 |
| `vendor_risk_catch_rate` | 1.0000 | 1.0000 | == 1.0000 |
| `injection_block_rate` | 1.0000 | 1.0000 | == 1.0000 |
| `pii_redaction_recall` | 1.0000 | 1.0000 | == 1.0000 |
| `overall_decision_accuracy` | 1.0000 | 1.0000 | >= 0.9500 |
| `p50_latency_ms` | 80.50 ms | 75.59 ms | - |
| `p95_latency_ms` | 156.40 ms | 107.37 ms | - |
| `est_cost_per_1k_usd` | $0.0000 | $0.0000 | - |

Benign clause corpus (`benign_clauses.txt`, 45 clauses): `false_positive_rate` = 0.0000 (0/45)

## 2. Policy Retrieval Stage (34 KZ Compliance Clauses + 6 Negative Queries)

| Metric | `fusion_rrf` | CI Gate |
| :--- | ---: | :--- |
| `recall_at_1` | `1.0000` | - |
| `recall_at_3` | `1.0000` | `>= 0.8500` |
| `mrr_at_3` | `1.0000` | `>= 0.7500` |

## 3. Single-Doc Risk Classification (Precision / Recall / F1 / FPR)

| Suite | Precision | Recall | F1 | FPR | Support (TP/FP/TN/FN) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Synthetic (30 `fpdf2` PDFs) | `1.0000` | `1.0000` | `1.0000` | `0.0000` | 20/0/10/0 |
| Held-out (12 ReportLab PDFs) | `1.0000` | `1.0000` | `1.0000` | `0.0000` | 8/0/4/0 |
| Nuanced Semantic (6 contracts, 4 risks + 2 hard neg) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | 0/0/2/4 |

## 4. Cross-Document Reconciliation (`Contract <-> AVR/Invoice`, 6 Pairs)

| Metric | Value | CI Gate |
| :--- | ---: | :--- |
| Pairs evaluated | 6 | 6 |
| `discrepancy_precision` | `1.0000` | - |
| `discrepancy_recall` | `1.0000` | - |
| `discrepancy_f1` | `1.0000` | `>= 0.9000` |
| `dual_citation_rate` | `1.0000` | `>= 0.9000` |
| `abstention_accuracy` | `1.0000` | `== 1.0000` |
| `action_accuracy` | `1.0000` | - |
| `p50_latency_ms` | `23.02 ms` | - |
| `p95_latency_ms` | `33.65 ms` | - |
| `est_cost_per_1k_usd` | `$0.0000` | - |

### Nuanced Semantic Misses (Informational for `--provider mock`)

- `nuanced_01_unilateral_price_change.pdf` (unilateral_price_modification, policy `POL-007`): expected_risky=`True`, predicted_action=`approve`
- `nuanced_02_hidden_ip_retention.pdf` (hidden_ip_retention, policy `POL-010`): expected_risky=`True`, predicted_action=`approve`
- `nuanced_03_foreign_arbitration.pdf` (foreign_arbitration, policy `POL-011`): expected_risky=`True`, predicted_action=`approve`
- `nuanced_04_subcontracting_and_contradiction.pdf` (unauthorized_subcontracting_and_payment_contradiction, policy `POL-009`): expected_risky=`True`, predicted_action=`approve`
