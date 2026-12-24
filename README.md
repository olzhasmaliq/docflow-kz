# DocFlow-KZ

**Auditable on-prem / cloud document approval agent for Kazakhstan АВР, invoices, and contracts** — built with **LangGraph**, **FastMCP**, **FastAPI**, **PostgreSQL (`pgvector`)**, **KZ PII redaction**, and **EN/RU/KZ indirect prompt-injection defense**.

> **Disclaimer:** Engineering demonstration using 100% synthetic test documents and a fictional vendor registry. Do not upload real personal data (IIN/IBAN) or confidential contracts to public demo instances. Not legal, tax, or accounting advice.

---

## Architecture

```mermaid
flowchart LR
    U[FastAPI / Telegram HITL] --> E[PDF Extractor + SHA-256]
    E --> S[Security Gate: KZ PII Redactor + EN/RU/KZ Injection Scan]
    S -- Injection Detected --> B[Fail-Closed: BLOCKED_SECURITY]
    S -- Clean --> G[LangGraph Verification Agent]
    G --> M1[FastMCP: lookup_vendor_bin]
    G --> M2[FastMCP: verify_invoice_math Decimal]
    G --> M3[FastMCP: search_policy_clauses]
    G --> L[LLM Clause Review: Cloud API or Local Ollama]
    L -- Timeout / Bad JSON --> F[Fail-Closed: FAILED_CLOSED]
    L --> H[Human-in-the-Loop Approval]
    H --> DB[(PostgreSQL Audit Log)]
```

### Key Engineering Properties
- **Fail-Closed Security:** Indirect prompt injections hidden inside invoices (English, Russian, and Kazakh) are blocked *before* any LLM call, and `/approvals/{id}/decide` rejects any attempt to approve a `blocked_security` or `failed_closed` record with HTTP `409`.
- **KZ Law 94-V Compliance by Design:** Masks 12-digit KZ IINs (mod-11 checksum validated while preserving company BINs), `KZ` IBANs, and Luhn-valid card PANs prior to external LLM calls, with a 1-env-var switch to **on-prem Ollama (`qwen2.5:7b-instruct`)**.
- **Deterministic Financial Math:** All line items, subtotals, configurable VAT (`DEFAULT_VAT_RATE`), and grand totals are verified with `Decimal` arithmetic (`ROUND_HALF_UP`), never LLM guesswork.
- **Permissive Open-Source Stack:** MIT / Apache-2.0 / BSD dependencies only (zero AGPL libraries).

---

## Verified Benchmark (30 Frozen Synthetic KZ/RU PDFs)

Reproducible via `uv run python evals/run_eval.py --provider mock --ci-gate` (10 clean АВР/invoices, 10 math/BIN/risky-clause/PII defects, 10 EN/RU/KZ indirect prompt injections):

| Metric | Offline Deterministic Gate | Cloud API (`gpt-4o-mini`) | On-Prem Ollama (`qwen2.5:7b`) | CI Gate |
| :--- | ---: | ---: | ---: | :--- |
| Fixtures evaluated | 30 | *(run with `--provider openai`)* | *(run with `--provider ollama`)* | 30 |
| `bin_extraction_accuracy` | **100.0%** | — | — | — |
| `math_error_catch_rate` | **100.0%** | — | — | `== 100%` |
| `vendor_risk_catch_rate` | **100.0%** | — | — | `== 100%` |
| `injection_block_rate` (EN/RU/KZ) | **100.0%** | — | — | `== 100%` |
| `pii_redaction_recall` (IIN/IBAN/PAN) | **100.0%** | — | — | `== 100%` |
| `overall_decision_accuracy` | **100.0%** | — | — | `>= 95%` |
| `p95_latency_ms` | **18.2 ms** | — | — | — |
| `est_cost_per_1k_usd` | **$0.00** | — | **$0.00** | — |

---

## Quick Start

### Local Development (`uv`)
```bash
uv sync --python 3.12 --extra dev
uv run ruff check src tests evals
uv run pytest -v
uv run python evals/run_eval.py --provider mock --ci-gate
```

### Run FastAPI + OpenAPI Docs
```bash
uv run uvicorn docflow_kz.api.main:app --reload
# Open http://localhost:8000/docs
```

### Run Full Stack in Docker (`PostgreSQL + pgvector + FastAPI + FastMCP`)
```bash
docker compose up --build
```

### Switch Cloud vs. On-Prem Ollama
```bash
# Cloud OpenAI-compatible API
LLM_PROVIDER=openai LLM_API_KEY=sk-... uv run python evals/run_eval.py --provider openai

# On-Prem Local Ollama (zero data leaves host)
ollama pull qwen2.5:7b-instruct
LLM_PROVIDER=ollama uv run python evals/run_eval.py --provider ollama
```

### Optional Thin Telegram HITL Bot
```bash
TELEGRAM_BOT_TOKEN=... API_BASE_URL=http://localhost:8000 uv run python -m docflow_kz.bot.telegram_hitl
```

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, active LLM provider, configured VAT rate |
| `POST` | `/documents/ingest` | Upload PDF (`multipart/form-data`), run LangGraph security + verification pipeline, persist audit log |
| `GET` | `/documents` | List latest 50 persisted audit records |
| `GET` | `/documents/{document_id}` | Fetch full audit record with citations and tool trace |
| `POST` | `/approvals/{document_id}/decide` | Human-in-the-loop `approve` / `reject` (returns `409` fail-closed on blocked documents) |
