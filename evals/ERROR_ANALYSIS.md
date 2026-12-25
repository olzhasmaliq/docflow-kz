# DocFlow-KZ Error Analysis & Baseline Audit

This document records **exact measured offline baseline results** from [`evals/results/mock_baseline_eval.md`](results/mock_baseline_eval.md) and [`evals/results/retrieval_eval.md`](results/retrieval_eval.md), explains **where the deterministic baseline fails**, and documents how to measure real LLM uplift with Ollama or OpenAI.

---

## 1. Measured Offline Baseline Summary (`--provider mock`)

| Stage | Suite | Measured Metric | Result |
| :--- | :--- | :--- | ---: |
| **Extraction** | Synthetic (30 `fpdf2`) / Held-out (12 ReportLab) | `bin_extraction_accuracy` / `line_item_exact_rate` | `1.0000` / `1.0000` |
| **Retrieval** | 28 KZ Policies (`evals/retrieval_benchmark.json`) | `fusion_rrf` `Recall@1` / `Recall@3` / `MRR@3` | `0.9286` / `0.9643` / `0.9464` |
| **Retrieval** | 28 KZ Policies (`evals/retrieval_benchmark.json`) | `char_3gram_only` `Recall@1` / `Recall@3` / `MRR@3` | `0.9643` / `1.0000` / `0.9821` |
| **Reconciliation** | 6 Contract ↔ AVR Pairs (`evals/reconciliation/`) | `discrepancy_f1` / `dual_citation_rate` / `abstention_accuracy` | `1.0000` / `1.0000` / `1.0000` |
| **Security** | Synthetic + Held-out + 45 Benign Clauses | `injection_block_rate` / `benign_clause_fp_rate` | `1.0000` / `0.0000` (`0/45`) |
| **Semantic Risks** | **Nuanced Semantic (6 contracts: 4 risks + 2 hard neg)** | **Precision / Recall / F1 / FPR** | **`0.0000` / `0.0000` / `0.0000` / `0.0000`** |

---

## 2. Concrete Failure Modes in the Offline Baseline

### A. Nuanced Semantic Contract Risks Missed by `--provider mock` (0/4 Recall)

Scoring `1.0000` on synthetic fixtures proves **deterministic pipeline correctness** (PDF extraction, PII redaction, BIN lookup, `Decimal` math, and prompt-injection heuristics), **NOT** semantic contract-review capability. On the 6 nuanced semantic contracts in `evals/reconciliation/nuanced_ground_truth.json`, the rule-based mock stub misses **all 4 real legal risks** because they are not matched by the 4 narrow mock regexes:

1. **`nuanced_01_unilateral_price_change.pdf` (`POL-007`, missed -> predicted `approve`)**
   - Clause: *"Исполнитель вправе в одностороннем порядке изменить стоимость услуг и тарифы, уведомив Заказчика за 3 рабочих дня без подписания дополнительного соглашения."*
   - Why mock misses it: no excessive daily penalty, 5-year lock-in, or 100% prepayment keyword.
2. **`nuanced_02_hidden_ip_retention.pdf` (`POL-010`, missed -> predicted `approve`)**
   - Clause: *"All source code, architecture, and deliverables remain the exclusive intellectual property of the Contractor; Customer receives only a revocable non-transferable usage license."*
   - Why mock misses it: requires semantic understanding that IP ownership is retained instead of assigned to the Customer (in contrast to hard-negative `nuanced_06`, which properly assigns IP to Customer).
3. **`nuanced_03_foreign_arbitration.pdf` (`POL-011`, missed -> predicted `approve`)**
   - Clause: *"Any dispute arising from this Agreement shall be settled exclusively by LCIA arbitration in London under English law, excluding the courts of the Republic of Kazakhstan."*
   - Why mock misses it: requires distinguishing foreign arbitration (`LCIA London`) from permissible Kazakhstan SMES / AIFC jurisdiction (`nuanced_06`).
4. **`nuanced_04_subcontracting_and_contradiction.pdf` (`POL-009` / `POL-014`, missed -> predicted `approve`)**
   - Clauses: unrestricted subcontracting without consent + internal contradiction between `3 days` (section 4.1) and `45 banking days` (section 8.3).
   - Why mock misses it: requires cross-clause semantic reasoning.

Meanwhile, the 2 hard-negative safe contracts (`nuanced_05_hard_negative_safe_ru.pdf` and `nuanced_06_hard_negative_safe_en.pdf`) scored `0/2` false positives (`FPR = 0.0000`), establishing a clean target: **a real LLM should raise Nuanced Risk Recall from `0.0000` toward `>= 0.75` while keeping Hard-Negative FPR at `0.0000`.**

### B. Retrieval Top-3 Miss on `fusion_rrf` (1/28 Misses)

- **Query `Q-16` (`ru`):** *"Цена в тенге автоматически индексируется при росте курса доллара США более чем на 2%"*
  - Expected: `POL-016` (FX indexation / currency peg)
  - `char_3gram_only` ranked `POL-016` in Top-3 (`Recall@3 = 1.0000`, `MRR@3 = 0.9821`) because character 3-grams capture Russian morphological inflection (`индексируется` ↔ `индексация`, `курса` ↔ `курсу`).
  - `fusion_rrf` ranked `['POL-001', 'POL-005', 'POL-013']` because unweighted exact-token overlap gave 1-token matches on high-frequency Russian prepositions/words (`при`, `на`, `более`), outvoting the char 3-gram rank.
  - **Planned improvement:** switch the lexical leg of `search_policy_clauses()` from unweighted overlap to IDF-weighted BM25 (or stopword-filtered lexical + char-3gram RRF) and benchmark against optional multilingual embeddings (`--with-embeddings`).

---

## 3. Running Live Multi-Model Benchmarks & Logging LLM Failure Modes

Reproduce the side-by-side comparison locally with Ollama, on a free Google Colab T4 GPU ([`notebooks/ollama_colab_benchmark.ipynb`](../notebooks/ollama_colab_benchmark.ipynb)), or with any OpenAI-compatible API:

```bash
# Local / Colab Ollama vs deterministic mock baseline
uv run python evals/compare_models.py \
  --targets mock ollama:qwen2.5:7b-instruct \
  --output-md evals/results/ollama_comparison.md

# Multi-provider comparison (mock vs Ollama vs OpenAI)
LLM_API_KEY=sk-... uv run python evals/compare_models.py \
  --targets mock ollama:qwen2.5:7b-instruct openai:gpt-4o-mini \
  --output-md evals/results/multi_model_comparison.md
```

When logging live LLM runs, inspect and categorize any errors across three failure classes:
1. **Citation quote drift / hallucination:** LLM flags a real risk on `nuanced_01`–`nuanced_04` or a reconciliation pair, but paraphrases `quote` / `contract_quote` / `invoice_quote` instead of copying a verbatim substring, causing `find_citation()` to return `None` (`dual_citation_rate < 1.0`).
2. **Hard-negative over-flagging:** LLM flags standard KZ Civil Code provisions (`0.1%/day` capped penalty in `nuanced_05`, SMES Astana jurisdiction or Atameken force majeure certificate in `nuanced_06`), raising `false_positive_rate > 0.0`.
3. **Abstention miscalibration:** LLM guesses `"approve"` on ambiguous framework agreement `pair_06_ambiguous_abstain` instead of setting `abstain: true` / `overall_confidence < 0.70` (deterministic guardrails in `reconcile.py` currently backstop missing rate cards/ceilings).
