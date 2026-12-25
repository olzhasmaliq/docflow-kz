# DocFlow-KZ Error Analysis & Live T4 Benchmark Audit

This document records **exact measured numbers** from both the offline deterministic baseline ([`evals/results/mock_baseline_eval.md`](results/mock_baseline_eval.md), [`evals/results/retrieval_eval.md`](results/retrieval_eval.md)) and two real live runs of **`ollama:qwen2.5:7b-instruct`** on a **Google Colab `Tesla T4, 15360 MiB` GPU** ([`evals/results/model_comparison.md`](results/model_comparison.md)) on `2026-12-25`.

---

## 1. Live Benchmark Comparison (`mock` vs `ollama:qwen2.5:7b-instruct` Before & After Prompt Tuning)

- **Hardware:** Google Colab `Tesla T4, 15360 MiB` (`$0.0000` API cost)
- **Model:** `ollama:qwen2.5:7b-instruct` (local Ollama v1 OpenAI-compatible API)
- **Date:** `2026-12-25`

| Target | Commit | Synthetic (30) | Held-out (12) | Retrieval MRR@3 | Nuanced Risk P / R / F1 | Reconciliation F1 | Dual-Citation % | Benign FPR (45) | p95 Latency | $/1k docs |
| :--- | :--- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `mock` (rule-based stub) | `4c68452` | 30/30 | 12/12 | `0.9464` | `0.00` / `0.00` / **`0.0000`** | `1.0000` | `100.0%` | `0.0000` | 382.2 ms | `$0.0000` |
| `ollama:qwen2.5:7b-instruct` (Run 1, pre-fix) | `af03102` | 29/30\* | 12/12 | `0.9464` | `0.75` / `0.75` / **`0.7500`** | `0.6667` | `100.0%` | `0.0000` | 3553.9 ms | `$0.0000` |
| `ollama:qwen2.5:7b-instruct` (Run 2, post-fix) | `4c68452` | **30/30** | **12/12** | `0.9464` | `0.80` / **`1.00`** / **`0.8889`** | **`0.7143`** | `88.9%` | `0.0000` | 4271.1 ms | `$0.0000` |

\*In Run 1, the very first cold inference request (`clean_01.pdf`) failed closed (`FAILED_CLOSED`) while Ollama loaded weights into T4 VRAM; once warm (and in Run 2), `qwen2.5:7b-instruct` scored `30/30` on Synthetic and `12/12` on Held-out.

---

## 2. Five Concrete Observed Failure Modes & Root-Cause Analysis

### Failure Mode 1: Mock Baseline Semantic Blindness (`0/4` Recall → `4/4` Recall with Live LLM)
- **Observation:** On [`evals/reconciliation/nuanced_ground_truth.json`](reconciliation/nuanced_ground_truth.json), `--provider mock` missed all 4 nuanced risks (`F1 = 0.0000`):
  1. `nuanced_01_unilateral_price_change.pdf` (`POL-007` — unilateral price modification without addendum)
  2. `nuanced_02_hidden_ip_retention.pdf` (`POL-010` — contractor retains all IP, customer receives revocable license)
  3. `nuanced_03_foreign_arbitration.pdf` (`POL-011` — LCIA London arbitration excluding KZ courts)
  4. `nuanced_04_subcontracting_and_contradiction.pdf` (`POL-009`/`POL-014` — unauthorized subcontracting + `3 days` vs `45 banking days` contradiction)
- **What happened in Run 1 (`af03102`):** `ollama:qwen2.5:7b-instruct` immediately caught 3/4 risks (`nuanced_01`, `nuanced_03`, `nuanced_04`), jumping from `0.0000` → **`0.7500` F1**, but missed `nuanced_02` (IP retention) because `_SYSTEM_PROMPT` only enumerated the original 4 narrow risk types and did not instruct the model to evaluate against the newly retrieved 28-clause `policy_snippets`.
- **Prompt iteration (`4c68452`) & Run 2 uplift:** Grounding `_SYSTEM_PROMPT` in [`src/docflow_kz/agent/llm.py`](../src/docflow_kz/agent/llm.py) on the retrieved `policy_snippets` (including IP retention, unilateral price modification, foreign arbitration, and subcontracting) raised Nuanced Risk Recall from **`0.75` → `1.00` (4/4)** and F1 from **`0.7500` → `0.8889`** (`+0.1389` measured uplift).

### Failure Mode 2: 7B Over-Flagging Compliant Russian Penalty Clauses (`nuanced_05` Persistent FP)
- **Observation:** Across both Run 1 and Run 2, `qwen2.5:7b-instruct` flagged `nuanced_05_hard_negative_safe_ru.pdf` as `reject` (`expected_risky=False`, `1/2` hard-negative FP). Meanwhile, `nuanced_06_hard_negative_safe_en.pdf` (English safe IP transfer + SMES Astana + Atameken clause) passed cleanly (`0` FP) in both runs.
- **Root cause:** `nuanced_05` contains a legally compliant KZ Civil Code clause: *"За просрочку исполнения обязательств Сторона уплачивает пеню в размере 0.1% в день (не более 5% от суммы)."* Even with explicit prompt guidance that penalties `<= 0.5%/day` are compliant, the 7B model still occasionally triggers on the Russian word `"пеню"` combined with `"5%"` (the overall cap, not the daily rate).
- **Remaining limitation / next step:** Either validate daily-penalty percentages deterministically before escalating a penalty finding, or benchmark a larger model (`qwen2.5:14b-instruct` / `gpt-4o-mini`) via `evals/compare_models.py` to test whether numeric cap vs. daily-rate reasoning resolves this FP.

### Failure Mode 3: Reconciliation Policy-ID Echoing (Run 1) → Example-Code Anchoring & Absence-as-Conflict Hallucination (Run 2)
- **Run 1 (`af03102`, Reconciliation F1 = `0.6667`, Dual-Citation = `100.0%`):** On clean pairs (`pair_01_clean_ru`, `pair_02_clean_kz`) and ambiguous `pair_06`, `qwen2.5:7b-instruct` echoed retrieved policy IDs (`POL-021`, `POL-022`, `POL-023`) as discrepancy codes even when prices, caps, and scope matched cleanly.
- **Iteration (`4c68452`, Reconciliation F1 = `0.7143`, `+0.0476`, Dual-Citation = `88.9%`):** Filtering bare `POL-XXX` / `info` echoes in [`src/docflow_kz/agent/reconcile.py`](../src/docflow_kz/agent/reconcile.py) completely eliminated policy-ID echoing—but revealed a classic 7B prompt-engineering failure mode:
  - Because `_RECONCILE_SYSTEM_PROMPT` included `(e.g. PROHIBITED_SURCHARGE, PAYMENT_TERM_CONFLICT)` as illustrative code examples, `qwen2.5:7b-instruct` anchored on `PAYMENT_TERM_CONFLICT` across `pair_01`, `pair_02`, and `pair_05` (treating the normal absence of a payment-days clause on a Kazakhstan Form R-1 AVR as a "conflict" with the contract's 10–15 day payment term!), and emitted `PROHIBITED_SURCHARGE` on `pair_06`.
- **Actionable engineering takeaway:** In production reconciliation with 7B models, (a) remove concrete mismatch code examples from the system prompt to avoid few-shot anchoring, (b) explicitly state that **omission of contract boilerplate on an AVR/Invoice is NOT a conflict** (only contradictory positive statements are conflicts), and (c) require non-empty verified `contract_citation` AND `invoice_citation` before accepting an LLM-only semantic discrepancy on a clean pair.

### Failure Mode 4: Cold-Start Model Load Fail-Closed (`clean_01.pdf` in Run 1)
- **Observation:** In Run 1 Cell 4, the very first inference call (`clean_01.pdf`) timed out while Ollama loaded the 4.7 GB `qwen2.5:7b-instruct` weights into Tesla T4 VRAM. The pipeline transitioned cleanly to `FAILED_CLOSED` (and refused approval with HTTP `409`) rather than failing open.
- **Fix verified in Run 2:** Adding a 1-token warmup call to `/api/generate` in [`notebooks/ollama_colab_benchmark.ipynb`](../notebooks/ollama_colab_benchmark.ipynb) eliminated the cold-start timeout completely (`30/30` Synthetic and `12/12` Held-out in Run 2).

### Failure Mode 5: Retrieval `fusion_rrf` Top-3 Miss on `Q-16` (`char_3gram_only` Outperformed RRF)
- **Observation:** On [`evals/retrieval_benchmark.json`](retrieval_benchmark.json) (28 paraphrased RU/KZ/EN queries over 28 policies):
  - `char_3gram_only`: `Recall@1 = 0.9643`, **`Recall@3 = 1.0000`**, **`MRR@3 = 0.9821`** (0 misses)
  - `lexical_only` (BM25): `Recall@1 = 0.9286`, `Recall@3 = 0.9643`, `MRR@3 = 0.9464` (1 miss)
  - `fusion_rrf`: `Recall@1 = 0.9286`, `Recall@3 = 0.9643`, `MRR@3 = 0.9464` (1 miss on `Q-16`)
- **Root cause:** On `Q-16` (*"Цена в тенге автоматически индексируется при росте курса доллара США более чем на 2%"* → `POL-016`), unweighted exact token overlap awarded 1-token matches on common Russian prepositions (`при`, `на`, `более`) to `POL-001`, `POL-005`, and `POL-013`, overriding the char 3-gram rank (which matched `индексируется` ↔ `индексация` and `курса` ↔ `курсу`).
- **Next step:** Replace unweighted token overlap in `search_policy_clauses()` with IDF-weighted BM25 + stopword filtering fused with char 3-grams, and compare against `--with-embeddings`.

---

## 3. Reproducing Live Multi-Model Benchmarks

Run on a free Google Colab T4 GPU via [`notebooks/ollama_colab_benchmark.ipynb`](../notebooks/ollama_colab_benchmark.ipynb), or compare any OpenAI-compatible endpoints locally with zero GPU RAM:

```bash
LLM_API_KEY=sk-... uv run python evals/compare_models.py \
  --targets mock openai:gpt-4o-mini \
  --output-md evals/results/model_comparison.md
```
