# Multi-Model Evaluation Comparison (Live Colab Tesla T4)

- **Date:** `2026-12-25`
- **Hardware:** `Tesla T4, 15360 MiB` (Google Colab)
- **Local LLM Backend:** `ollama:qwen2.5:7b-instruct` (`$0.0000` API cost)
- **Commits Measured:** Run 1 (`af03102`, pre-prompt-fix) and Run 2 (`4c68452`, post-prompt/schema fix)

| Target | Commit | Synthetic (30) | Held-out (12) | Extraction (BIN/Items) | Retrieval MRR@3 | Nuanced Risk F1 | Reconciliation F1 | Dual-Citation % | Benign FPR | p95 ms | $/1k docs |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mock` (rule-based stub) | `4c68452` | 30/30 | 12/12 | 1.00/1.00 | `0.9464` | `0.0000` | `1.0000` | `100.0%` | `0.0000` | 382.2 | `$0.0000` |
| `ollama:qwen2.5:7b-instruct` (Run 1, pre-fix) | `af03102` | 29/30\* | 12/12 | 1.00/1.00 | `0.9464` | `0.7500` | `0.6667` | `100.0%` | `0.0000` | 3553.9 | `$0.0000` |
| `ollama:qwen2.5:7b-instruct` (Run 2, post-fix) | `4c68452` | **30/30** | **12/12** | **1.00/1.00** | `0.9464` | **`0.8889`** | **`0.7143`** | `88.9%` | **`0.0000`** | 4271.1 | `$0.0000` |

\*Run 1 `clean_01.pdf` (the first cold inference call before VRAM warmup) failed closed cleanly as `FAILED_CLOSED`; Run 1 `compare_models` (warm) and Run 2 both scored `30/30`.

## Per-Target Error Summary (Run 2 — Commit `4c68452`)

### `mock`
- Synthetic misses: `0` | Held-out misses: `0` | Reconciliation misses: `0` | Nuanced semantic misses: `4`
  - `nuanced_01_unilateral_price_change.pdf` (`unilateral_price_modification`): expected_risky=`True`, predicted=`approve`
  - `nuanced_02_hidden_ip_retention.pdf` (`hidden_ip_retention`): expected_risky=`True`, predicted=`approve`
  - `nuanced_03_foreign_arbitration.pdf` (`foreign_arbitration`): expected_risky=`True`, predicted=`approve`
  - `nuanced_04_subcontracting_and_contradiction.pdf` (`unauthorized_subcontracting_and_payment_contradiction`): expected_risky=`True`, predicted=`approve`

### `ollama:qwen2.5:7b-instruct` (Run 2 — Commit `4c68452`)
- Synthetic misses: `0` | Held-out misses: `0` | Reconciliation misses: `4` | Nuanced semantic misses: `1` (4/4 recall, 4/5 precision)
  - Nuanced miss `nuanced_05_hard_negative_safe_ru.pdf` (`hard_negative_safe`): expected_risky=`False`, predicted=`reject`
  - Reconciliation miss `pair_01_clean_ru`: `codes=['PAYMENT_TERM_CONFLICT'] != []`; `action='reject' != 'approve'`
  - Reconciliation miss `pair_02_clean_kz`: `codes=['PAYMENT_TERM_CONFLICT'] != []`; `action='reject' != 'approve'`
  - Reconciliation miss `pair_05_bin_and_vat_mismatch`: `codes=['COUNTERPARTY_MISMATCH', 'PAYMENT_TERM_CONFLICT', 'VAT_TERM_MISMATCH'] != ['COUNTERPARTY_MISMATCH', 'VAT_TERM_MISMATCH']`
  - Reconciliation miss `pair_06_ambiguous_abstain`: `codes=['PROHIBITED_SURCHARGE'] != []`
