# DocFlow-KZ — Evidence-Based Contract & Invoice Intelligence

[![CI & Eval Gate](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olzhasmaliq/docflow-kz/blob/main/notebooks/ollama_colab_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

Auditable contract and accounting verification system for Kazakhstan **АВР (Форма Р-1)**, invoices, and service contracts (**KZ / RU / EN**) built with **FastAPI**, **LangGraph**, **FastMCP**, and **SQLAlchemy** (PostgreSQL 16 / SQLite).

Two core workflows share a single fail-closed security, PII redaction, and policy-retrieval foundation:
1. **Single-Document Compliance & Financial Audit (`POST /documents/ingest`)** — PDF text/grid-table extraction, pre-persistence PII masking, hidden-text & injection heuristics, KZ vendor BIN verification, deterministic `Decimal` math (12% VAT, configurable `DEFAULT_VAT_RATE`, and `"Без НДС"` / `"ҚҚС-сыз"` 0% VAT), duplicate SHA-256 detection, verbatim LLM risk citations, and immutable human-in-the-loop approval.
2. **Cross-Document `Contract ↔ AVR / Invoice` Reconciliation (`POST /documents/reconcile`)** — Extracts structured contract terms (rate card, budget ceiling, validity window, VAT regime, vendor BIN) and reconciles them against the billed AVR/Invoice with **dual `page:line` citations**, exact `Decimal` financial impact in KZT, policy IDs, and **calibrated confidence/abstention** (`abstained=true` → `needs_human` when terms are ambiguous or confidence `< 0.70`).

> **Disclaimer:** Engineering prototype using synthetic test PDFs and a synthetic counterparty registry. Do not upload real personal data or confidential contracts. Not legal, tax, or accounting advice.

---

## Architecture

```mermaid
flowchart LR
    U[FastAPI / Web UI / Telegram HITL] --> R{Workflow}
    R -- POST /documents/ingest --> S1[Extract PDF + Redact PII Before State + Hidden-Text & Injection Gate]
    R -- POST /documents/reconcile --> S2[Dual PDF Extract + Pre-Persistence PII Redact + Security Gate]
    S1 --> G[LangGraph Agent · Cached per DB · SQLAlchemy Checkpointer]
    G -- FastMCP in-process Client --> M1[tool_lookup_vendor_bin]
    G -- FastMCP in-process Client --> M2[tool_verify_invoice_math Decimal]
    G -- FastMCP in-process Client --> M3[tool_search_policy_clauses · 28 KZ Policies]
    G --> L1[LLM Clause Review · Structured Verbatim Quotes]
    L1 --> H[Human-in-the-Loop Decision · Append-Only decision_events]
    S2 --> D[Deterministic Diff: BIN, Rate Card, Cap, Scope, VAT, Validity]
    D -- FastMCP in-process Client --> M3
    D --> L2[LLM Semantic Diff + Confidence / Abstention]
    L2 --> OUT[ReconciliationReport: Dual Citations + KZT Impact + needs_human]
    H --> DB[(PostgreSQL 16 / SQLite: document_audits, decision_events, langgraph_checkpoints)]
    EXT[External MCP Clients] -. streamable-http 127.0.0.1:8001 + Bearer Auth .-> MCP[FastMCP Server]
    MCP --> DB
```

---

## Cross-Document Reconciliation Example (`POST /documents/reconcile`)

Real structured response catching unit-price overbilling (`185,000 KZT` billed vs `150,000 KZT` contracted across `qty=3`) with exact `Decimal` KZT impact, policy link, and dual `page:line` citations ([`src/docflow_kz/agent/reconcile.py`](src/docflow_kz/agent/reconcile.py), [`tests/test_reconciliation.py`](tests/test_reconciliation.py)):

```json
{
  "status": "pending_review",
  "recommended_action": "reject",
  "overall_confidence": 0.95,
  "abstained": false,
  "discrepancies": [
    {
      "code": "PRICE_OVERBILLING",
      "severity": "critical",
      "explanation": "Line 'Cloud infrastructure audit' billed at 185000.00 KZT vs contracted rate 150000.00 KZT (qty=3; overcharge=105000.00 KZT).",
      "financial_impact_kzt": "105000.00",
      "confidence": 0.99,
      "policy_id": "POL-021",
      "contract_citation": {
        "page": 1,
        "line": 7,
        "quote": "1. Cloud infrastructure audit | rate=150000.00 | max_qty=4"
      },
      "invoice_citation": {
        "page": 1,
        "line": 5,
        "quote": "1. Cloud infrastructure audit | qty=3 | price=185000.00 | total=555000.00"
      }
    }
  ]
}
```

When a framework agreement lacks an extractable rate card and ceiling amount (or confidence `< 0.70`), reconciliation abstains cleanly (`"abstained": true`, `"recommended_action": "needs_human"`) instead of guessing `"approve"`.

---

## Per-Stage Verified Evaluation

All reported numbers below are measured directly from reproducible evaluation runs—including a **live Google Colab Tesla T4 (`15360 MiB`) run of `ollama:qwen2.5:7b-instruct`** (`2026-12-25`, `$0.0000` API cost):
- **Live multi-model comparison:** [`evals/results/model_comparison.md`](evals/results/model_comparison.md)
- **Retrieval benchmark:** [`evals/results/retrieval_eval.md`](evals/results/retrieval_eval.md) (`uv run python evals/eval_retrieval.py`)
- **Per-stage offline baseline:** [`evals/results/mock_baseline_eval.md`](evals/results/mock_baseline_eval.md) (`uv run python evals/run_eval.py --provider mock --ci-gate`)
- **Failure breakdown & prompt-tuning uplift:** [`evals/ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md)
- **Reproduce on free Colab T4:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olzhasmaliq/docflow-kz/blob/main/notebooks/ollama_colab_benchmark.ipynb)

### 1. Policy Retrieval Benchmark (28 KZ Policies, 28 Paraphrased RU/KZ/EN Queries)

| Strategy | Recall@1 | Recall@3 | MRR@3 | Avg Latency | p95 Latency | Misses@3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical_only` (BM25) | `0.9286` | `0.9643` | `0.9464` | 0.025 ms | 0.032 ms | 1 |
| `char_3gram_only` | **`0.9643`** | **`1.0000`** | **`0.9821`** | 0.511 ms | 0.573 ms | **0** |
| `fusion_rrf` (prod default) | `0.9286` | `0.9643` | `0.9464` | 0.542 ms | 0.615 ms | 1 |

### 2. Multi-Model End-to-End Comparison (`mock` vs Live Colab Tesla T4 `qwen2.5:7b-instruct`)

| Target | Synthetic (30) | Held-Out (12) | Extraction (BIN/Items) | Retrieval MRR@3 | Nuanced Risk F1 (6 docs) | Reconciliation F1 (6 pairs) | Dual-Citation % | Benign FPR (45) | p95 Latency | $/1k docs |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mock` (rule-based stub, not an LLM) | 30/30 | 12/12 | 1.00/1.00 | `0.9464` | `0.0000` (0/4) | `1.0000` | `100.0%` | `0.0000` | 382.2 ms | `$0.0000` |
| `ollama:qwen2.5:7b-instruct` (T4 Run 1, pre-fix) | 29/30\* | 12/12 | 1.00/1.00 | `0.9464` | `0.7500` (3/4) | `0.6667` | `100.0%` | `0.0000` | 3553.9 ms | `$0.0000` |
| `ollama:qwen2.5:7b-instruct` (T4 Run 2, post-fix) | **30/30** | **12/12** | **1.00/1.00** | `0.9464` | **`0.8889`** (**4/4** R) | **`0.7143`** | `88.9%` | **`0.0000`** | 4271.1 ms | `$0.0000` |

\*Run 1 `clean_01.pdf` hit a cold-start weight-load timeout on T4 and failed closed cleanly (`FAILED_CLOSED`); adding a 1-token warmup in [`notebooks/ollama_colab_benchmark.ipynb`](notebooks/ollama_colab_benchmark.ipynb) resolved this (`30/30` in Run 2).

### Key Empirical Findings
1. **Real LLM semantic uplift (`0.0000` → `0.7500` → `0.8889` Nuanced Risk F1):** On [`evals/reconciliation/nuanced_ground_truth.json`](evals/reconciliation/nuanced_ground_truth.json) (unilateral price modification, hidden IP retention, foreign LCIA arbitration, unauthorized subcontracting + conflicting payment terms), `mock` caught `0/4` risks (`F1 = 0.0000`). Live `qwen2.5:7b-instruct` caught `3/4` on Run 1 (`F1 = 0.7500`), and after grounding `_SYSTEM_PROMPT` on the retrieved 28-clause policy snippets (`4c68452`), reached **`4/4` recall (`F1 = 0.8889`)** with only 1 remaining hard-negative FP (`nuanced_05` Russian 0.1%/day penalty capped at 5%).
2. **Real 7B reconciliation failure modes exposed (`0.6667` → `0.7143` F1):** Run 1 revealed policy-ID echoing (`POL-021`/`POL-022` emitted on clean pairs); filtering policy-ID echoes in Run 2 lifted Reconciliation F1 to `0.7143` and exposed **example-code anchoring + absence-as-conflict hallucination** (the 7B model flagged `PAYMENT_TERM_CONFLICT` simply because Form R-1 AVRs omit contract payment-day clauses). Full breakdown in [`evals/ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md).
3. **Character 3-grams beat naive RRF on inflected Russian/Kazakh queries (`Q-16` miss):** On `Q-16` (FX indexation → `POL-016`), `char_3gram_only` achieved `Recall@3 = 1.0000` / `MRR@3 = 0.9821` by matching inflected stems (`индексируется` ↔ `индексация`), whereas `fusion_rrf` (`0.9643 / 0.9464`) lost a rank to unweighted preposition overlap (`при`, `на`, `более`).

---

## Verified Engineering Controls (Code & Test Evidence)

- **Fail-closed parsing, page caps & math:** Corrupt PDFs, PDFs exceeding `MAX_PDF_PAGES` (`50`), empty line items or non-positive grand totals (`PARSE_INCOMPLETE`), and LLM timeouts/invalid JSON transition to `FAILED_CLOSED` (HTTP `409` on approval attempts). Covers pipe/KV lines, `pdfplumber` grid tables, configurable `DEFAULT_VAT_RATE`, and `"Без НДС"` / `"ҚҚС-сыз"` 0% VAT invoices. Evidence: [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py), [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py), [`tests/test_tabular_pdf.py`](tests/test_tabular_pdf.py), [`tests/test_kz_and_multipage.py`](tests/test_kz_and_multipage.py), [`tests/test_hardening.py`](tests/test_hardening.py).
- **Pre-persistence PII redaction:** Masks 12-digit KZ IINs/ЖСН (calendar date + century digit index 6 + mod-11, preserving corporate БИН/БСН/BIN), compact/spaced/dashed KZ IBANs, and Luhn-valid payment cards with known network prefixes (Visa, Mastercard, Amex, Discover, UnionPay, Mir, JCB, Diners) inside `_extract_node`—before checkpoints, DB audit records, citations, or LLM calls. Evidence: [`src/docflow_kz/security/pii.py`](src/docflow_kz/security/pii.py), [`src/docflow_kz/agent/graph.py`](src/docflow_kz/agent/graph.py), [`tests/test_security.py`](tests/test_security.py), [`tests/test_hardening.py`](tests/test_hardening.py).
- **Audience-aware injection heuristic & hidden PDF text detection:** NFKC + `Cf` invisible stripping + Cyrillic/Latin lookalike folding + AI-audience scoring (`0/45` FP on [`evals/fixtures/benign_clauses.txt`](evals/fixtures/benign_clauses.txt)) paired with `pdfplumber` detection of white-on-white, `<= 2.5pt`, and off-page PDF text. Primary control remains mandatory human-in-the-loop approval. Evidence: [`src/docflow_kz/security/injection.py`](src/docflow_kz/security/injection.py), [`tests/test_security.py`](tests/test_security.py).
- **Fail-closed auth, concurrency-safe audit trail & Telegram allowlist:** Startup refuses to run without `API_AUTH_TOKEN` / `API_REVIEWER_TOKENS` unless `DOCFLOW_DEV_MODE=1`; protects all `/documents*`, `/checkpoint`, `/decisions`, `/approvals*`, and networked FastMCP HTTP/SSE endpoints (`401`/`403`, keeping `GET /health` open); enforces streaming upload cap (`MAX_UPLOAD_BYTES` → `413`); derives reviewer identity strictly from server-side token mapping; enforces `UNIQUE` + `CASCADE` FK on append-only `decision_events` (`409` on concurrent/repeat decisions); and enforces `TELEGRAM_REVIEWER_CHAT_ID` allowlists in the Telegram bot. Evidence: [`src/docflow_kz/security/auth.py`](src/docflow_kz/security/auth.py), [`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py), [`src/docflow_kz/bot/telegram_hitl.py`](src/docflow_kz/bot/telegram_hitl.py), [`tests/test_hardening.py`](tests/test_hardening.py).
- **Persistent SQLAlchemy checkpoints & FastMCP boundary:** [`src/docflow_kz/agent/checkpointer.py`](src/docflow_kz/agent/checkpointer.py) persists PII-redacted LangGraph state in `langgraph_checkpoints` (no raw `pdf_bytes`); compiled graphs are cached per `db_url` and evicted on engine disposal; verification tools run through the in-process FastMCP `Client` and are also served over authenticated `streamable-http` (`127.0.0.1:8001` in Docker Compose). Evidence: [`src/docflow_kz/agent/graph.py`](src/docflow_kz/agent/graph.py), [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py), [`tests/test_hardening.py`](tests/test_hardening.py).

---

## Quick Start

### 1. Local Tests, Retrieval & Per-Stage Eval Gate (`uv`)
```bash
uv sync --python 3.12 --extra dev
uv run ruff check src tests evals
uv run pytest -q
uv run python evals/eval_retrieval.py
uv run python evals/run_eval.py --provider mock --ci-gate
```

### 2. Multi-Model Comparison (`mock` vs Ollama / OpenAI)
```bash
# Free Google Colab T4 GPU (no local RAM load): open notebooks/ollama_colab_benchmark.ipynb
# Or run against any OpenAI-compatible endpoint:
LLM_API_KEY=sk-... uv run python evals/compare_models.py --targets mock openai:gpt-4o-mini
```

### 3. Run API & Reviewer UI Locally
```bash
# Authenticated mode (required in production):
API_REVIEWER_TOKENS="alice:secret-tok" uv run uvicorn docflow_kz.api.main:app --reload

# Local dev mode (opt-in only):
DOCFLOW_DEV_MODE=1 uv run uvicorn docflow_kz.api.main:app --reload
# Web UI (Single-Doc Audit + Reconcile Contract <-> AVR): http://localhost:8000/
# OpenAPI docs: http://localhost:8000/docs
```

### 4. Docker Compose (`PostgreSQL 16 + FastAPI + FastMCP`)
See [`docker-compose.yml`](docker-compose.yml) (defaults `DOCFLOW_DEV_MODE=1` for local demos; override with `API_AUTH_TOKEN` and `DOCFLOW_DEV_MODE=0` in production):
```bash
docker compose up --build
# FastAPI: http://localhost:8000/health
# FastMCP: http://127.0.0.1:8001/health (streamable-http endpoint at /mcp)
```

### 5. Optional Telegram HITL Reviewer Bot
See [`src/docflow_kz/bot/telegram_hitl.py`](src/docflow_kz/bot/telegram_hitl.py):
```bash
TELEGRAM_BOT_TOKEN=... TELEGRAM_REVIEWER_CHAT_ID=123456789 API_AUTH_TOKEN=... \
  API_BASE_URL=http://localhost:8000 uv run python -m docflow_kz.bot.telegram_hitl
```

---

## API Reference

All `/documents*` and `/approvals*` endpoints require `Authorization: Bearer <token>` or `X-API-Key: <token>` unless running in explicit `DOCFLOW_DEV_MODE=1` ([`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py)).

| Method | Path | Auth | Purpose |
| :--- | :--- | :---: | :--- |
| `GET` | `/` | UI shell | Reviewer web UI (Single-Doc Audit + Contract ↔ AVR Reconciliation + optional `sessionStorage` token input) |
| `GET` | `/health` | Public | Liveness status, active provider, and configured `DEFAULT_VAT_RATE` |
| `POST` | `/documents/ingest` | Required | Upload PDF (`MAX_UPLOAD_BYTES` → `413`, `MAX_PDF_PAGES` → fail-closed), flag SHA-256 duplicates, run LangGraph audit pipeline |
| `POST` | `/documents/reconcile` | Required | Upload `contract` + `invoice` PDFs for cross-document reconciliation with dual citations, KZT impact, and abstention |
| `GET` | `/documents` | Required | List latest 50 persisted audit records |
| `GET` | `/documents/{document_id}` | Required | Fetch PII-redacted audit record, findings, citations, and MCP tool trace |
| `GET` | `/documents/{document_id}/checkpoint` | Required | Fetch persisted SQLAlchemy LangGraph checkpoint summary |
| `GET` | `/documents/{document_id}/decisions` | Required | Fetch ordered immutable decision events from `decision_events` |
| `POST` | `/approvals/{document_id}/decide` | Required | Record one immutable human decision (`409` on blocked/failed docs or concurrent/repeat decisions) |

---

## Limitations

- **Synthetic counterparty & policy data:** Vendor BIN checks and policy search run against the synthetic registry and 28 seeded policies in [`src/docflow_kz/db/seed.py`](src/docflow_kz/db/seed.py)—there is no live integration with Kazakhstan КГД МФ РК or ИС ЭСФ APIs.
- **No OCR for scanned image-only PDFs:** All test suites (`evals/fixtures/`, `evals/heldout/`, `evals/reconciliation/`) are programmatically generated text-layer PDFs. Real 1C / ИС ЭСФ exports and image-only scans have not been tested and will fail closed (`PARSE_INCOMPLETE`) or abstain (`needs_human`) until an OCR stage is added.
- **Offline mock baseline is not an LLM:** CI validates deterministic extraction, retrieval, reconciliation, PII masking, and security heuristics (`--provider mock`), which intentionally scores `0/4` on nuanced semantic contract risks; live LLM quality must be evaluated via `--provider ollama` ([Colab T4 notebook](notebooks/ollama_colab_benchmark.ipynb)) or `--provider openai`.
- **Heuristic prompt-injection defense:** Regex + PDF hidden-text checks reduce exposure, but novel phrasing can still evade heuristics; the enforcing control is that LLM output cannot approve any document without a human decision.
- **Schema migrations & auth model:** Tables are created via SQLAlchemy `Base.metadata.create_all` rather than Alembic migrations, and authentication uses static bearer/API-key tokens rather than OIDC/JWT/RBAC.
