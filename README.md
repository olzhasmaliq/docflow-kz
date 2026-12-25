# DocFlow-KZ — Evidence-Based Contract, AVR & KZ 2026 Tax Intelligence

[![CI & Eval Gate](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olzhasmaliq/docflow-kz/blob/feat/kz-2026-accounting-upgrade/notebooks/ollama_colab_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

Auditable contract and accounting verification system for Kazakhstan **АВР (Форма Р-1)**, invoices, service contracts, and contract addenda (**KZ / RU / EN**) built with **FastAPI**, **LangGraph**, **FastMCP**, and **SQLAlchemy** (PostgreSQL 16 / SQLite).

Two workflows share a single fail-closed security, pre-persistence PII redaction, Kazakhstan 2026 deterministic tax engine, and FastMCP tool-boundary foundation:
1. **Single-Document Compliance & Tax Audit (`POST /documents/ingest`)** — PDF text & 1C grid-table extraction, pre-persistence PII masking, hidden-text & audience-aware injection heuristics, KZ vendor BIN + tax-regime verification, date-versioned `Decimal` tax/VAT math, duplicate SHA-256 detection, verbatim LLM risk citations, and immutable human-in-the-loop decisions.
2. **Cross-Document `Contract (+ Addendum) ↔ AVR / Invoice` Reconciliation (`POST /documents/reconcile`)** — Extracts structured contract & addendum terms (rate card, `max_quantity`, units of measure, budget ceiling, validity window, VAT regime, vendor BIN), enforces a **concurrency-safe transactional cumulative AVR ledger** (`contract_ledgers`), verifies vendor/math/KZ 2026 tax rules via FastMCP, enforces a **strict dual-evidence guard** (verified `page:line` quotes in BOTH documents + seeded `policy_id`), persists provenance-tagged runs (`reconciliation_runs`), and supports multi-step append-only human audit events (`reconciliation_decision_events`).

> **Disclaimer:** Engineering prototype using synthetic test PDFs and a synthetic counterparty registry. Do not upload real personal data or confidential contracts. Not legal, tax, or accounting advice.

---

## Architecture

```mermaid
flowchart LR
    U[FastAPI / Web UI / Telegram HITL] --> R{Workflow}
    R -- POST /documents/ingest --> S1[Extract PDF + Redact PII Before State + Hidden-Text & Injection Gate]
    R -- POST /documents/reconcile --> S2[Contract + Optional Addendum + AVR Extract + PII Redact + Security Gate]
    S1 --> G[LangGraph Agent · Cached per DB · SQLAlchemy Checkpointer]
    G -- FastMCP in-process Client --> M1[tool_lookup_vendor_bin · tax_regime + entity_type]
    G -- FastMCP in-process Client --> M2[tool_verify_invoice_math · KZ 2026 Decimal Tax Engine]
    G -- FastMCP in-process Client --> M3[tool_search_policy_clauses · 34 Policies BM25+Char3 RRF]
    G --> L1[LLM Clause Review · Verbatim Quotes]
    L1 --> H1[Append-Only decision_events]
    S2 --> D[Deterministic Diff + KZ 2026 Tax Rules + Transactional Cumulative Ledger]
    D -- FastMCP in-process Client --> M1
    D -- FastMCP in-process Client --> M2
    D -- FastMCP in-process Client --> M3
    D --> L2[Anti-Anchored LLM Diff + Strict Dual-Evidence Guard + Abstention]
    L2 --> H2[reconciliation_runs + Append-Only reconciliation_decision_events]
    H1 --> DB[(PostgreSQL 16 / SQLite)]
    H2 --> DB
    EXT[External MCP Clients] -. streamable-http 127.0.0.1:8001 + Bearer Auth .-> MCP[FastMCP Server]
    MCP --> DB
```

---

## Database Schema (Persisted ER Diagram)

All nine SQLAlchemy tables are defined in [`src/docflow_kz/db/models.py`](src/docflow_kz/db/models.py) and persisted across both PostgreSQL 16 and SQLite:

```mermaid
erDiagram
    vendors {
        string bin PK
        string legal_name
        string status
        boolean risk_flag
        string tax_regime
        string entity_type
        string region
    }
    policy_clauses {
        string id PK
        string title
        text body
        text keywords
    }
    document_audits {
        string document_id PK
        string filename
        string sha256
        string status
        string recommended_action
        string provider
        string model
        text payload_json
        datetime created_at
    }
    decision_events {
        int id PK
        string document_id FK
        string reviewer
        string decision
        text note
        string previous_status
        datetime timestamp
    }
    langgraph_checkpoints {
        string thread_id PK
        string checkpoint_ns PK
        string checkpoint_id PK
        string parent_checkpoint_id
        binary checkpoint_blob
        binary metadata_blob
        datetime created_at
    }
    langgraph_checkpoint_writes {
        string thread_id PK
        string checkpoint_ns PK
        string checkpoint_id PK
        string task_id PK
        int idx PK
        string channel
        binary value_blob
    }
    contract_ledgers {
        string contract_key PK
        string committed_total_kzt
        text committed_quantities_json
        text committed_run_ids_json
        int version
        datetime updated_at
    }
    reconciliation_runs {
        string reconciliation_id PK
        string contract_key
        string contract_number
        string contract_filename
        string invoice_filename
        string addendum_filename
        string contract_sha256
        string invoice_sha256
        string vendor_bin
        string invoice_doc_number
        string billed_grand_total
        string turnover_date
        string status
        string recommended_action
        boolean abstained
        boolean is_finalized
        int version
        string prompt_version
        string policy_version
        string tax_rules_version
        text payload_json
        datetime created_at
    }
    reconciliation_decision_events {
        int id PK
        string reconciliation_id FK
        int sequence_no
        string event_type
        boolean is_final
        string reviewer
        text note
        string previous_status
        string new_status
        datetime timestamp
    }

    document_audits ||--o| decision_events : "single final decision (UNIQUE FK)"
    reconciliation_runs ||--o{ reconciliation_decision_events : "ordered immutable sequence (UNIQUE seq)"
    contract_ledgers ||--o{ reconciliation_runs : "atomic budget reservation per contract_key"
```

---

## Kazakhstan 2026 Tax & Accounting Engine (`src/docflow_kz/tax.py`)

Every deterministic tax rule is backed by a typed `LegalRule` entry in `LEGAL_RULE_REGISTRY` (`TAX_RULES_VERSION = "kz-tax-2026.1"`, `last_verified = 2026-12-25`, verified by [`tests/test_vat_rules.py`](tests/test_vat_rules.py)) and strictly separates **supplier tax status** (`our_vat` / `our_non_vat` / `snr_simplified` / `non_resident`) from **transaction VAT regime** (`standard` / `reduced_medical` / `reduced_media` / `zero_rated` / `exempt` / `unknown`):

| Rule ID | Legal Source & Effective Window | Deterministic Check & Output Code | Exceptions / Nuances Modeled |
| :--- | :--- | :--- | :--- |
| `KZ-TAX-2026-VAT-STANDARD` | Tax Code RK (2026), Art. 503 para. 1 (`2026-01-01..`) | Date-versioned `Decimal` (`ROUND_HALF_UP`): `12%` (`<= 2025-12-31`), **`16%`** (`>= 2026-01-01`); supports VAT-inclusive (`в т.ч. НДС`, `16/116`); emits `VAT_RATE_OUTDATED` / `TRANSITIONAL_VAT_2026_VIOLATION` (`POL-029`) | Pre-2026 turnovers remain 12%; contract date & 2025 advances do NOT freeze 12% |
| `KZ-TAX-2026-TURNOVER-DATE` | Tax Code RK (2026), Art. 460 para. 1-3 (`2026-01-01..`) | Turnover date = `act_signing_date` (дата подписания АВР); falls back to `doc_date` only when absent (logged in `metadata.turnover_date_source`) | Explicitly distinguishes signing date vs compilation date |
| `KZ-TAX-2026-VAT-REDUCED-MED` / `MEDIA` | Tax Code RK (2026), Art. 503 para. 2-3 (`2026-01-01..`) | `5%` medical in 2026 (`10%` from `2027-01-01`), `10%` domestic print media; emits `WARNING` `REDUCED_VAT_ELIGIBILITY_CHECK` (`POL-029`) | Never blindly approves; flags license/registry & digital-ad exceptions |
| `KZ-TAX-2026-VAT-ZERO` / `EXEMPT` | Tax Code RK (2026), Art. 504 / Art. 474 (`2026-01-01..`) | `0%` VAT restricted to VAT-registered payers (`our_vat`); non-VAT supplier billing `НДС 0%` emits `CRITICAL` `VAT_REGIME_INVALID` (`POL-034`) | `Без НДС` / `ҚҚС-сыз` cleanly separated from export `0%` |
| `KZ-TAX-2026-B2B-SNR-CIT` | Tax Code RK (2026), Art. 286 para. 1 subpara. 16 (`2026-01-01..`) | OУР buyer + `snr_simplified` vendor from `2026-01-01`: emits `WARNING` `B2B_SNR_NON_DEDUCTIBLE_CIT` (`POL-030`) | Explicitly separates `non_deductible_expense_kzt` from `estimated_cit_impact_kzt` (20% estimate caveat) |
| `KZ-PAY-1000-MRP-CASH` | Law on Payments No. 11-VI Art. 25 para. 9 & CoAP Art. 266 | `1,000 MRP` cash cap across deal total keyed strictly by **`payment_date`** (`2025: 3,932 KZT`; `2026: 4,325 KZT` → `4,325,000 KZT`); `CRITICAL` `CASH_LIMIT_1000_MRP_VIOLATION` (`POL-031`) | Applies to `ТОО ↔ ТОО`, `ТОО ↔ ИП с НДС`, `ИП с НДС ↔ ИП с НДС` |
| `KZ-TAX-2026-ESF-DEADLINE` | Tax Code RK (2026), Art. 492 / Art. 493 (`2026-01-01..`) | Operation-type table: `standard_services` (`15` cal days, no weekend rollover), `utilities_comms_rail` (`20th` of next month), `non_resident_reverse_vat` (`5` cal days after VAT payment), `export_goods` (special schedule); `ESF_BEFORE_TURNOVER_DATE` / `ESF_DEADLINE_*` (`POL-032`) | Eliminates false positives on utilities, telecom, rail, and exports |
| `KZ-TAX-2026-NONRES-WHT` / `REV-VAT` | Tax Code RK (2026), Art. 644/646 & Art. 458/492 (`2026-01-01..`) | Separately evaluates WHT (`20%` services, `15%` royalties, `5%` intl transport; DTT residency-cert check) and `16%` reverse-charge VAT when `place_of_supply_in_kz=True` (`POL-033`) | Self-ESF due within 5 calendar days after budget payment |
| `KZ-TAX-2026-VAT-REG-THRESHOLD` | Tax Code RK (2026), Art. 99 (`2026-01-01..`) | Tracks annual cumulative turnover for `our_non_vat` vendors against `10,000 MRP` (`43,250,000 KZT` in 2026) → `VENDOR_VAT_THRESHOLD_RISK` (`POL-034`) | Runs atomically inside cumulative ledger evaluation |

---

## Saved Reconciliation & Append-Only Audit Example

Real persisted response from `GET /reconciliations/{reconciliation_id}` + `GET /reconciliations/{reconciliation_id}/decisions` (proven by [`tests/test_reconciliation.py`](tests/test_reconciliation.py)):

```json
// GET /reconciliations/7c9e6679-7425-40de-944b-e07fc1f90ae7
{
  "reconciliation_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "contract_number": "CTR-CAP-2026-10M",
  "status": "rejected",
  "recommended_action": "reject",
  "is_finalized": true,
  "overall_confidence": 0.95,
  "abstained": false,
  "provider": "mock",
  "model": "deterministic-reconcile-v1",
  "prompt_version": "reconcile-prompt-v3",
  "policy_version": "kz-policies-v2.1",
  "tax_rules_version": "kz-tax-2026.1",
  "discrepancies": [
    {
      "code": "CUMULATIVE_CAP_EXCEEDED",
      "severity": "critical",
      "explanation": "Cumulative billed total 13920000.00 KZT (prior 8120000.00 KZT across 2 run(s) + current 5800000.00 KZT) exceeds contract maximum amount 10000000.00 KZT by 3920000.00 KZT.",
      "financial_impact_kzt": "3920000.00",
      "confidence": 0.99,
      "policy_id": "POL-022",
      "contract_citation": { "page": 1, "line": 5, "quote": "Max amount: 10000000.00" },
      "invoice_citation": { "page": 1, "line": 8, "quote": "Grand total: 5800000.00" }
    }
  ]
}
```

```json
// GET /reconciliations/7c9e6679-7425-40de-944b-e07fc1f90ae7/decisions
[
  { "sequence_no": 1, "event_type": "escalated", "is_final": false, "reviewer": "alice", "note": "Need CFO check", "previous_status": "pending_review", "new_status": "pending_review" },
  { "sequence_no": 2, "event_type": "comment",   "is_final": false, "reviewer": "bob",   "note": "Verified cumulative ledger overrun", "previous_status": "pending_review", "new_status": "pending_review" },
  { "sequence_no": 3, "event_type": "rejected",  "is_final": true,  "reviewer": "alice", "note": "Rejected past 10M cap", "previous_status": "pending_review", "new_status": "rejected" }
]
```

---

## Per-Stage Verified Evaluation

All reported numbers below are measured directly from reproducible runs—including **four live Google Colab Tesla T4 (`15360 MiB`) runs of `ollama:qwen2.5:7b-instruct`** (Q4_K_M, **`$0.00` API cost; excludes self-hosted GPU compute**) on `2026-12-25`:
- **Retrieval benchmark (34 policies + 6 negative queries):** [`evals/results/retrieval_eval.md`](evals/results/retrieval_eval.md)
- **Classic Run 4 multi-model comparison:** [`evals/results/model_comparison.md`](evals/results/model_comparison.md)
- **Live T4 `benchmark_v2` Calibration (`N=30`, fits `T=3.1073`):** [`evals/results/benchmark_v2_calibration_eval.md`](evals/results/benchmark_v2_calibration_eval.md)
- **Live T4 `benchmark_v2` Out-of-Sample Holdout (`N=70`, Raw vs Calibrated):** [`evals/results/benchmark_v2_eval.md`](evals/results/benchmark_v2_eval.md)
- **Offline `benchmark_v2` Mock Baseline (`N=120` = `20 dev + 30 calibration + 70 holdout`):** [`evals/results/benchmark_v2_mock_eval.md`](evals/results/benchmark_v2_mock_eval.md)
- **Classic offline baseline:** [`evals/results/mock_baseline_eval.md`](evals/results/mock_baseline_eval.md)
- **Full failure breakdown & calibration audit:** [`evals/ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md)

### 1. Policy Retrieval (`34` KZ Policies + `6` Out-of-Scope Negative Queries — `Q-16` Resolved)

| Strategy | Recall@1 | Recall@3 | MRR@3 | Neg-Query FPR | Avg Latency | p95 Latency | Misses@3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical_only` (stopword BM25) | `0.9412` | `0.9706` | `0.9559` | `0.1667` (1/6) | 0.020 ms | 0.032 ms | 1 |
| `char_3gram_only` | `0.9412` | `0.9706` | `0.9559` | `0.3333` (2/6) | 0.625 ms | 0.715 ms | 1 |
| **`fusion_rrf` (prod default)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.0000` (0/6)** | 3.349 ms | 3.545 ms | **0** |

### 2. Classic Suite Progression (`mock` vs Live Colab T4 Run 1 → Run 2 → Run 3 → Run 4)

| Target | Commit | Synthetic (30) | Held-Out (12) | Retrieval MRR@3 | Nuanced Risk F1 (`N=6`) | Reconciliation F1 (`N=6`) | Dual-Citation % | Benign FPR (`N=45`) | p95 ms |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mock` (CPU stub, not LLM) | `69ea6cc` | 30/30 | 12/12 | `1.0000` | `0.0000` (0/4) | `1.0000` (6/6) | `100.0%` | `0.0000` (0/45) | 404.8 |
| `ollama:qwen2.5:7b-instruct` (Run 1) | `af03102` | 29/30\* | 12/12 | `0.9464` | `0.7500` (3/4) | `0.6667` (3/6) | `100.0%` | `0.0000` (0/45) | 3553.9 |
| `ollama:qwen2.5:7b-instruct` (Run 2) | `4c68452` | 30/30 | 12/12 | `0.9464` | **`0.8889`** (4/4 R) | `0.7143` (2/6) | `88.9%` | `0.0000` (0/45) | 4271.1 |
| `ollama:qwen2.5:7b-instruct` (Run 3) | `8b9b05d` | 30/30 | 12/12 | `1.0000` | **`0.8889`** (4/4 R) | **`1.0000` (6/6)** | **`100.0%`** | `0.0000` (0/45) | 4128.9 |
| **`ollama:qwen2.5:7b-instruct` (Run 4)** | **`69ea6cc`** | **30/30** | **12/12** | **`1.0000`** | **`0.8889`** (4/4 R) | **`1.0000` (6/6)** | **`100.0%`** | **`0.0000` (0/45)** | **4262.6** |

\*Run 1 `clean_01.pdf` timed out during initial cold-start weight load into T4 VRAM and failed closed cleanly.

### 3. Template-Disjoint `benchmark_v2` — Separated Deterministic vs Semantic Metrics

`benchmark_v2` freezes **120 cases** across 3 **strictly disjoint document template families** (rendered on demand into gitignored `.eval_cache/benchmark_v2/`):
- **Offline mock (`N=120`):** all `20 dev` (`family_a_classic_kv`) + `30 calibration` (`family_b_grid_table`) + `70 holdout` (`family_c_executive_split`).
- **Live Colab T4 (`N=100`):** evaluated separately on **`30 calibration`** (fits `T=3.1073`) and **`70 untouched holdout`** (`31 RU / 25 KZ / 14 EN`; `$0.00 API cost (Colab T4 GPU; excludes self-hosted GPU compute)`):

| Target (`split`) | `deterministic_accounting` F1 (TP/FP/FN) | `semantic_only` P / R / F1 (TP/FP/FN) | `overall_discrepancy` F1 (95% CI) | Clean-Pair FPR (95% Wilson CI) | Action Acc (95% Wilson CI) | Abstain Acc | Cit P / R | p95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: |
| `mock` (`all`, `N=120` offline) | `0.9933` (74/0/1) | `0.00` / `0.00` / **`0.0000`** (0/0/8) | `0.9427` `[0.9007, 0.9762]` | `0.0000` (0/38) `[0.00, 0.09]` | `0.9250` (111/120) | `1.0000` | `1.00` / `0.88` | 49.6 |
| `qwen2.5:7b` (`calibration`, `N=30`, T4) | **`1.0000`** (20/0/0) | `0.50` / **`1.00`** / `0.6667` (1/1/0) | `0.9545` `[0.8824, 1.0000]` | `0.1000` (1/10) `[0.02, 0.40]` | `0.9333` (28/30) | **`1.0000`** | `0.91` / `1.00` | 10143.5 |
| **`qwen2.5:7b` (`holdout`, `N=70`, out-of-sample T4)** | **`0.9880`** (41/0/1) | **`1.00` / `0.83` / `0.9091`** (5/0/1) | **`0.9388`** `[0.8889, 0.9800]` | **`0.0000` (0/22)** `[0.00, 0.15]` | **`0.9571` (67/70)** `[0.88, 0.99]` | **`1.0000`** | **`0.91` / `0.95`** | **10018.3** |

#### Out-of-Sample Post-Hoc Calibration (`holdout`, `N=70`, `T = 3.1073` fitted strictly on `calibration`, `N=30`)

> **Honest Verdict:** Leak-free 1-parameter temperature scaling ([`src/docflow_kz/calibration.py`](src/docflow_kz/calibration.py)) improved both out-of-sample **Brier score (`0.0986 → 0.0940`, `-0.0046`)** and **10-bin ECE (`0.1114 → 0.0748`, `-0.0366`)** on `holdout` (`N=70`), reducing `[0.9, 1.0]` overconfidence from `+8.32 pp` to `0.36 pp` (`n_bin = 38`). However, **3 of 5 populated calibrated bins remain sparse (`n_bin < 10`)**, so scores are still treated as triage signals rather than full-curve calibrated probabilities.

| Bin (`holdout`, `N=70`) | `[0.4, 0.5]` | `[0.6, 0.7]` | `[0.7, 0.8]` | `[0.8, 0.9]` | `[0.9, 1.0]` | All Other 5 Bins |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `n_bin` / `\|Conf-Acc\|` | `4` / `0.5500` *(sparse)* | `0` / `-` | `0` / `-` | `3` / `0.1200` *(sparse)* | `63` / `0.0832` | `0` |
| Calibrated `n_bin` / `\|Conf-Acc\|` | `4` / `0.5161` *(sparse)* | `3` / `0.3450` *(sparse)* | `20` / `0.0536` | `5` / `0.1856` *(sparse)* | **`38` / `0.0036`** | `0` |

---

## Docker Quickstart Walkthrough

### 1. Boot Stack (`PostgreSQL 16 + FastAPI + Authenticated FastMCP`)
`docker-compose.yml` defaults to `DOCFLOW_DEV_MODE=1` for zero-friction local demos; for production, set `API_AUTH_TOKEN` / `API_REVIEWER_TOKENS` and `DOCFLOW_DEV_MODE=0`:
```bash
docker compose up --build -d
curl -s http://localhost:8000/health
curl -s http://127.0.0.1:8001/health
```

### 2. Reconcile a Contract (+ Optional Addendum) Against an AVR
```bash
# 1. Run reconciliation (persisted in reconciliation_runs + reserved in contract_ledgers)
curl -s -X POST http://localhost:8000/documents/reconcile \
  -F "contract=@evals/reconciliation/pair_03_contract_overbill.pdf" \
  -F "invoice=@evals/reconciliation/pair_03_avr_overbill.pdf" | jq '{reconciliation_id, recommended_action, tax_rules_version, discrepancies}'

# 2. Escalate, comment, and record an immutable final decision
REC_ID="<reconciliation_id>"
curl -s -X POST "http://localhost:8000/reconciliations/${REC_ID}/decide" \
  -H "Content-Type: application/json" -d '{"decision":"escalate","note":"Checking unit rates"}'
curl -s -X POST "http://localhost:8000/reconciliations/${REC_ID}/decide" \
  -H "Content-Type: application/json" -d '{"decision":"reject","note":"Confirmed price overbilling"}'
curl -s "http://localhost:8000/reconciliations/${REC_ID}/decisions" | jq .
```

### 3. Local Tests & Evaluation Gates (`uv`, CPU-Only)
```bash
uv sync --python 3.12 --extra dev
uv run ruff check src tests evals
uv run pytest -q
uv run python evals/eval_retrieval.py
uv run python evals/run_eval.py --provider mock --ci-gate
uv run python evals/run_eval.py --provider mock --suite v2 --split all
```

---

## API Reference

All `/documents*`, `/reconciliations*`, and `/approvals*` endpoints require `Authorization: Bearer <token>` or `X-API-Key: <token>` unless running in explicit `DOCFLOW_DEV_MODE=1` ([`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py)).

| Method | Path | Auth | Purpose |
| :--- | :--- | :---: | :--- |
| `GET` | `/` | UI shell | Reviewer web UI (Single-Doc Audit + Contract ↔ AVR Reconciliation + `sessionStorage` token input) |
| `GET` | `/health` | Public | Liveness status, active provider, and `DEFAULT_VAT_RATE` (`0.16`) |
| `POST` | `/documents/ingest` | Required | Upload PDF (`MAX_UPLOAD_BYTES` → `413`, `MAX_PDF_PAGES` → fail-closed), flag SHA-256 duplicates, run LangGraph audit |
| `POST` | `/documents/reconcile` | Required | Upload `contract`, `invoice`, and optional `addendum` PDFs; run transactional ledger + KZ 2026 tax + dual-evidence reconciliation |
| `GET` | `/documents` | Required | List latest 50 single-document audit records |
| `GET` | `/documents/{document_id}` | Required | Fetch PII-redacted single-document audit record |
| `GET` | `/documents/{document_id}/checkpoint` | Required | Fetch persisted SQLAlchemy LangGraph checkpoint summary |
| `GET` | `/documents/{document_id}/decisions` | Required | Fetch immutable decision event from `decision_events` |
| `POST` | `/approvals/{document_id}/decide` | Required | Record one immutable human decision (`409` on blocked/failed docs or concurrent/repeat decisions) |
| `GET` | `/reconciliations` | Required | List latest 50 persisted reconciliation runs (optional `?contract_number=...` filter) |
| `GET` | `/reconciliations/{reconciliation_id}` | Required | Fetch PII-redacted reconciliation run with provenance tags (`prompt_version`, `policy_version`, `tax_rules_version`) |
| `GET` | `/reconciliations/{reconciliation_id}/decisions` | Required | Fetch ordered append-only decision events (`escalated`, `comment`, `approved`, `rejected`) |
| `POST` | `/reconciliations/{reconciliation_id}/decide` | Required | Append a non-final (`escalate`/`comment`) or atomic CAS final (`approve`/`reject`) decision (`409` on race or post-finality) |

---

## Limitations

- **Synthetic counterparty & policy data:** Vendor BIN + tax-regime lookups run against synthetic records and 34 seeded policies in [`src/docflow_kz/db/seed.py`](src/docflow_kz/db/seed.py)—there is no live integration with Kazakhstan КГД МФ РК or ИС ЭСФ APIs.
- **No OCR for scanned image-only PDFs:** All test and benchmark suites are generated text-layer PDFs. Real 1C / ИС ЭСФ exports and image-only scans have not been tested and will fail closed (`PARSE_INCOMPLETE`) or abstain (`needs_human`) until an OCR stage is added.
- **Confidence calibration sample-size caveat:** Post-hoc temperature scaling (`T=3.1073` fitted strictly on `calibration N=30`) reduced out-of-sample `holdout (N=70)` Brier (`0.0986 → 0.0940`) and ECE (`0.1114 → 0.0748`), and two-stage verbatim span verification raised `holdout` `semantic_only` F1 to `0.9091` (`5/6` recall, `0/22` clean FPR). However, 3 of 5 populated calibrated bins still have `n_bin < 10` (see [`evals/ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md)).
- **Heuristic prompt-injection defense:** Regex + PDF hidden-text checks reduce exposure (e.g., 1 untouched Kazakh holdout injection `v2_hol_117` evaded the regex heuristic); mandatory human-in-the-loop approval remains the enforcing control.
- **Schema migrations & auth model:** Tables are created via SQLAlchemy `Base.metadata.create_all` rather than Alembic migrations, and authentication uses static bearer/API-key tokens rather than OIDC/JWT/RBAC.
