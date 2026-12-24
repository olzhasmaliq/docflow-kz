# DocFlow-KZ

[![CI & Eval Gate](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olzhasmaliq/docflow-kz/blob/main/notebooks/ollama_colab_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

**Auditable on-prem / cloud document approval agent for Kazakhstan АВР, invoices, and contracts (KZ / RU / EN)** — built with **LangGraph**, **FastMCP**, **FastAPI**, **PostgreSQL (`pgvector`)**, **KZ PII redaction**, and **multilingual indirect prompt-injection defense**.

> **Disclaimer:** Engineering demonstration using 100% synthetic test documents and a fictional vendor registry. Do not upload real personal data (IIN/IBAN) or confidential contracts to public demo instances. Not legal, tax, or accounting advice.

---

## Architecture

```mermaid
flowchart LR
    U[FastAPI / Reviewer Web UI / Telegram HITL] --> E[Trilingual PDF Extractor + SHA-256]
    E -- Corrupt PDF --> F1[Fail-Closed: FAILED_CLOSED]
    E --> S[Security Gate: KZ PII Redactor + EN/RU/KZ Injection Scan]
    S -- Injection Detected --> B[Fail-Closed: BLOCKED_SECURITY]
    S -- Clean --> G[LangGraph Checkpointed Agent]
    G --> M1[FastMCP: lookup_vendor_bin]
    G --> M2[FastMCP: verify_invoice_math Decimal]
    G --> M3[FastMCP: search_policy_clauses Hybrid RRF]
    G --> L[LLM Clause Review: Cloud API or On-Prem Ollama]
    L -- Timeout / Bad JSON --> F2[Fail-Closed: FAILED_CLOSED]
    L --> H[Human-in-the-Loop Approval]
    H --> DB[(PostgreSQL 16 + pgvector Audit Log)]
```

### Key Engineering Properties
- **Fail-Closed Security:** Indirect prompt injections hidden inside invoices (English, Russian, and Kazakh) are blocked *before* any LLM call; corrupt PDFs and LLM timeouts fail closed; `/approvals/{id}/decide` rejects any attempt to approve a `blocked_security` or `failed_closed` record with HTTP `409`.
- **KZ Law 94-V Compliance by Design:** Masks 12-digit KZ IINs/ЖСН (mod-11 checksum validated while preserving corporate БИН/БСН/BIN), `KZ` IBANs, and Luhn-valid card PANs prior to external LLM calls — plus a 1-env-var switch to **on-prem Ollama (`qwen2.5:7b-instruct`)**.
- **Deterministic Financial Math & Exact Citations:** All line items, subtotals, configurable VAT (`DEFAULT_VAT_RATE`), and grand totals are checked via `Decimal` (`ROUND_HALF_UP`), with exact `page:line` citations across multi-page KZ/RU/EN documents.
- **Hybrid Policy Retrieval (RRF):** Combines lexical token matching and character 3-gram cosine similarity fused via Reciprocal Rank Fusion (`RRF`, `k=60`) to handle Russian/Kazakh morphology offline.
- **Permissive Open-Source Stack:** MIT / Apache-2.0 / BSD dependencies only (zero AGPL libraries).

---

## Verified CI Benchmark (30 Frozen Synthetic KZ/RU PDFs)

Reproducible via `uv run python evals/run_eval.py --provider mock --ci-gate` (10 clean АВР/invoices, 10 math/BIN/risky-clause/PII defects, 10 EN/RU/KZ indirect prompt injections) and tested against **real PostgreSQL 16 + `pgvector`** in GitHub Actions:

| Metric | Offline Deterministic Gate | Cloud / Colab Ollama T4 GPU | CI Gate |
| :--- | ---: | :--- | :--- |
| Fixtures evaluated | 30 | Run [Colab GPU notebook](notebooks/ollama_colab_benchmark.ipynb) | 30 |
| `bin_extraction_accuracy` | **100.0%** | Verified on KZ/RU/EN PDFs | — |
| `math_error_catch_rate` | **100.0%** | Deterministic `Decimal` | `== 100%` |
| `vendor_risk_catch_rate` | **100.0%** | Synthetic Postgres registry | `== 100%` |
| `injection_block_rate` (EN/RU/KZ) | **100.0%** | Pre-LLM fail-closed gate | `== 100%` |
| `pii_redaction_recall` (IIN/IBAN/PAN) | **100.0%** | Pre-LLM KZ Law 94-V mask | `== 100%` |
| `overall_decision_accuracy` | **100.0%** | — | `>= 95%` |
| `p95_latency_ms` | **19.5 ms** | — | — |
| `est_cost_per_1k_usd` | **$0.00** | **$0.00** (Ollama) | — |

---

## Quick Start

### 1. Local Development & Full Test Suite (`uv`)
```bash
uv sync --python 3.12 --extra dev
uv run ruff check src tests evals
uv run pytest -v
uv run python evals/run_eval.py --provider mock --ci-gate
```

### 2. Launch FastAPI + Interactive Dark Reviewer Console
```bash
uv run uvicorn docflow_kz.api.main:app --reload
# Reviewer Console UI: http://localhost:8000/
# OpenAPI Swagger UI:  http://localhost:8000/docs
```

### 3. Full Stack in Docker (`PostgreSQL 16 + pgvector + FastAPI + FastMCP`)
```bash
docker compose up --build
```

### 4. Run On-Prem Ollama Benchmark on Free Google Colab GPU (Zero Local GPU Load)
Click **Open In Colab** above or run [notebooks/ollama_colab_benchmark.ipynb](notebooks/ollama_colab_benchmark.ipynb) on a T4 GPU, or pass any OpenAI-compatible endpoint:
```bash
LLM_PROVIDER=openai LLM_API_KEY=sk-... uv run python evals/run_eval.py --provider openai
```

### 5. Optional Thin Telegram HITL Reviewer Bot
```bash
TELEGRAM_BOT_TOKEN=... API_BASE_URL=http://localhost:8000 uv run python -m docflow_kz.bot.telegram_hitl
```

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Dark Reviewer Console (drag-and-drop PDF upload, findings, citations, tool trace, Approve/Reject) |
| `GET` | `/health` | Service status, active LLM provider, configured VAT rate |
| `POST` | `/documents/ingest` | Upload PDF (`multipart/form-data`), run LangGraph security + verification pipeline, persist audit log |
| `GET` | `/documents` | List latest 50 persisted audit records |
| `GET` | `/documents/{document_id}` | Fetch full audit record with citations and tool trace |
| `GET` | `/documents/{document_id}/checkpoint` | Inspect LangGraph persisted checkpoint state for the document thread |
| `POST` | `/approvals/{document_id}/decide` | Human-in-the-loop `approve` / `reject` (returns HTTP `409` fail-closed on blocked documents) |
