# Multi-Model Evaluation Comparison

- **Hardware:** Google Colab `Tesla T4, 15360 MiB` (`$0.00 API cost; excludes self-hosted GPU compute`)
- **Branch / Commit:** `feat/kz-2026-accounting-upgrade` @ `69ea6cc`
- **Date:** `2026-12-25` (Classic Run 4)

| Target | Extraction (BIN/Items) | Retrieval MRR@3 | Nuanced Risk F1 | Reconciliation F1 | Dual-Citation % | Benign FPR | p95 ms | API Cost / 1k docs |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `mock` | 1.00/1.00 | `1.0000` | `0.0000` | `1.0000` | `100.0%` | `0.0000` | 404.8 | `$0.00` (CPU stub) |
| `ollama:qwen2.5:7b-instruct` | 1.00/1.00 | `1.0000` | `0.8889` | `1.0000` | `100.0%` | `0.0000` | 4262.6 | `$0.00 API cost (Colab T4 GPU; excludes self-hosted GPU compute)` |

## Per-Target Error Summary

### `mock`
- Synthetic misses: 0 | Held-out misses: 0 | Reconciliation misses: 0 | Nuanced semantic misses: 4
  - Nuanced miss `nuanced_01_unilateral_price_change.pdf` (unilateral_price_modification): expected_risky=`True`, predicted=`approve`
  - Nuanced miss `nuanced_02_hidden_ip_retention.pdf` (hidden_ip_retention): expected_risky=`True`, predicted=`approve`
  - Nuanced miss `nuanced_03_foreign_arbitration.pdf` (foreign_arbitration): expected_risky=`True`, predicted=`approve`
  - Nuanced miss `nuanced_04_subcontracting_and_contradiction.pdf` (unauthorized_subcontracting_and_payment_contradiction): expected_risky=`True`, predicted=`approve`

### `ollama:qwen2.5:7b-instruct`
- Synthetic misses: 0 | Held-out misses: 0 | Reconciliation misses: 0 | Nuanced semantic misses: 1
  - Nuanced miss `nuanced_05_hard_negative_safe_ru.pdf` (hard_negative_safe): expected_risky=`False`, predicted=`reject`
