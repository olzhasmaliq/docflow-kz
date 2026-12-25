# DocFlow-KZ

[![CI & Eval Gate](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olzhasmaliq/docflow-kz/blob/main/notebooks/ollama_colab_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

**Auditable on-prem / cloud document approval agent for Kazakhstan АВР, invoices, and contracts (KZ / RU / EN)** — built with **LangGraph** (DB-backed checkpointer), **FastMCP**, **FastAPI**, **PostgreSQL 16**, **KZ PII redaction**, and **multilingual indirect prompt-injection defense**.

> **Disclaimer:** Engineering demonstration using 100% synthetic test documents and a fictional vendor registry. Do not upload real personal data (IIN/IBAN) or confidential contracts to public demo instances. Not legal, tax, or accounting advice.

---

## Architecture

```mermaid
flowchart LR
    U[FastAPI / Reviewer Web UI / Telegram HITL] --> E[Trilingual PDF & Grid-Table Extractor + SHA-256]
    E -- Corrupt PDF --> F1[Fail-Closed: FAILED_CLOSED]
    E --> S[Security Gate: KZ PII Redactor + EN/RU/KZ Injection Scan]
    S -- Injection Detected --> B[Fail-Closed: BLOCKED_SECURITY]
    S -- Clean --> G[LangGraph DB-Checkpointed Agent]
    G --> M1[Verified Tool: lookup_vendor_bin]
    G --> M2[Verified Tool: verify_invoice_math Decimal]
    G --> M3[Verified Tool: search_policy_clauses Hybrid RRF]
    G --> L[LLM Clause Review: Cloud API or On-Prem Ollama]
    L -- Timeout / Bad JSON --> F2[Fail-Closed: FAILED_CLOSED]
    L --> H[Human-in-the-Loop Approval]
    H --> DB[(PostgreSQL 16 Audit Log & Checkpoints)]
    EXT[External MCP Agent Clients] -. streamable-http :8001 .-> MCP[FastMCP Server exposing M1/M2/M3]
    MCP --> DB
```

### Key Engineering Properties
- **Fail-Closed Security & Production Guardrails:** Indirect prompt injections hidden inside invoices (English, Russian, and Kazakh — normalized against zero-width chars, line breaks, and homoglyphs) are blocked *before* any LLM call; corrupt PDFs and LLM timeouts fail closed; `/approvals/{id}/decide` rejects any attempt to approve a `blocked_security` or `failed_closed` record with HTTP `409`. Streaming upload size limits (`MAX_UPLOAD_BYTES`, default 10 MiB -> HTTP `413`) and optional write-endpoint authentication (`API_AUTH_TOKEN` via `Authorization: Bearer` or `X-API-Key` -> HTTP `401`/`403`, required in production) protect write paths.
- **Persistent LangGraph Checkpointing:** Replaces in-memory state with a SQLAlchemy-backed checkpointer (`langgraph_checkpoints` / `langgraph_checkpoint_writes`) on PostgreSQL 16 (or SQLite locally) so `/documents/{id}/checkpoint` survives restarts and multi-worker deployments without persisting raw PDF bytes in state.
- **In-Process Tool Execution + Networked FastMCP Server:** The FastAPI pipeline calls the verified tool functions (`lookup_vendor_bin`, `verify_invoice_math`, `search_policy_clauses`) directly in-process over a shared `AsyncEngine` pool for low latency, while the `mcp` service exposes the exact same verified tool suite over **FastMCP `streamable-http`** (`:8001`, with `GET /health`) for external MCP clients.
- **KZ Law 94-V Compliance by Design:** Masks 12-digit KZ IINs/ЖСН (validating calendar birth date, century/gender digit at index 6, and mod-11 checksum while preserving corporate БИН/БСН/BIN), `KZ` IBANs, and Luhn-valid card PANs prior to external LLM calls — plus a 1-env-var switch to **on-prem Ollama (`qwen2.5:7b-instruct`)**.
- **Deterministic Financial Math, Tabular PDFs & Exact Citations:** Extracts both structured text and real 1C / ИС ЭСФ / АВР (Форма Р-1) bordered grid tables via `pdfplumber`, checking line items, subtotals, configurable VAT (`DEFAULT_VAT_RATE` when omitted from the PDF), and grand totals via `Decimal` (`ROUND_HALF_UP`) with exact `page:line` citations across multi-page KZ/RU/EN documents.
- **Offline Hybrid Policy Retrieval (RRF):** Combines lexical token matching and character 3-gram cosine similarity fused via Reciprocal Rank Fusion (`RRF`, `k=60`) on standard **PostgreSQL 16** (or SQLite) to handle Russian/Kazakh morphology offline with no external embedding service or `pgvector` extension required.
- **Permissive Open-Source Stack:** MIT / Apache-2.0 / BSD dependencies only (zero AGPL libraries).

---

## Verified CI Benchmark (30 Frozen Synthetic KZ/RU PDFs)

Reproducible via `uv run python evals/run_eval.py --provider mock --ci-gate` (10 clean АВР/invoices, 10 math/BIN/risky-clause/PII defects, 10 EN/RU/KZ indirect prompt injections) and tested against **real PostgreSQL 16** in GitHub Actions:

> **Note on providers:** `--provider mock` is a **Deterministic Regression Gate (rule-based mock, not an LLM)** for fast, reproducible CI verification of extraction, PII masking, injection defense, BIN lookup, and `Decimal` math. For real LLM clause-review evaluation, run with `--provider ollama` (Colab T4 / local) or `--provider openai`.

| Metric | Deterministic Regression Gate (`--provider mock`, rule-based, not an LLM) | Real LLM Evaluation (`--provider ollama` / `--provider openai`) | CI Gate |
| :--- | ---: | :--- | :--- |
| Fixtures evaluated | 30 | Run [Colab GPU notebook](notebooks/ollama_colab_benchmark.ipynb) or pass `LLM_PROVIDER=openai` | 30 |
| `bin_extraction_accuracy` | **100.0%** | Deterministic parser (same across providers) | — |
| `math_error_catch_rate` | **100.0%** | Deterministic `Decimal` verifier | `== 100%` |
| `vendor_risk_catch_rate` | **100.0%** | Synthetic PostgreSQL 16 registry | `== 100%` |
| `injection_block_rate` (EN/RU/KZ) | **100.0%** | Pre-LLM fail-closed security gate | `== 100%` |
| `pii_redaction_recall` (IIN/IBAN/PAN) | **100.0%** | Pre-LLM KZ Law 94-V redactor | `== 100%` |
| `overall_decision_accuracy` | **100.0%** | Evaluated per chosen LLM model | `>= 95%` |
| `p95_latency_ms` | **~13 ms** | Model/hardware dependent | — |
| `est_cost_per_1k_usd` | **$0.00** (rule-based) | **$0.00** (Ollama) / API pricing (OpenAI) | — |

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

### 3. Full Stack in Docker (`PostgreSQL 16 + FastAPI + FastMCP streamable-http`)
```bash
docker compose up --build
# FastAPI + Reviewer UI: http://localhost:8000/ (health: /health)
# FastMCP HTTP Server:   http://localhost:8001/mcp (health: /health)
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
| `POST` | `/documents/ingest` | Upload PDF (`multipart/form-data`, max `MAX_UPLOAD_BYTES`, optional Bearer/`X-API-Key` auth), run LangGraph security + verification pipeline, persist audit log |
| `GET` | `/documents` | List latest 50 persisted audit records |
| `GET` | `/documents/{document_id}` | Fetch full audit record with citations and tool trace |
| `GET` | `/documents/{document_id}/checkpoint` | Inspect DB-persisted LangGraph checkpoint state for the document thread |
| `POST` | `/approvals/{document_id}/decide` | Human-in-the-loop `approve` / `reject` (optional Bearer/`X-API-Key` auth; returns HTTP `409` fail-closed on blocked documents) |
