# DocFlow-KZ

[![CI & Eval Gate](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

Document verification prototype for Kazakhstan АВР, invoices, and contracts (KZ / RU / EN) built with **FastAPI**, **LangGraph**, **FastMCP**, and **SQLAlchemy** (PostgreSQL 16 or SQLite).

> **Disclaimer:** Engineering prototype using synthetic test PDFs and a synthetic vendor registry. Do not upload real personal data or confidential contracts. Not legal, tax, or accounting advice.

---

## Architecture

```mermaid
flowchart LR
    U[FastAPI / Reviewer UI / Telegram Bot] --> E[PDF Text, Table & Hidden-Text Extractor]
    E -- Corrupt PDF --> F1[FAILED_CLOSED]
    E --> S[PII Redaction + Heuristic Injection / Hidden-Text Gate]
    S -- Blocked --> B[BLOCKED_SECURITY]
    S -- Clean --> G[LangGraph Agent with SQLAlchemy Checkpointer]
    G -- Empty parse / 0 total --> F2[FAILED_CLOSED]
    G -- FastMCP in-process Client --> M1[tool_lookup_vendor_bin]
    G -- FastMCP in-process Client --> M2[tool_verify_invoice_math]
    G -- FastMCP in-process Client --> M3[tool_search_policy_clauses]
    G --> L[LLM Clause Review: mock / OpenAI / Ollama]
    L -- Timeout / Bad JSON --> F3[FAILED_CLOSED]
    L --> H[Human-in-the-Loop Decision]
    H --> DB[(PostgreSQL 16 / SQLite: document_audits, decision_events, langgraph_checkpoints)]
    EXT[External MCP Clients] -. streamable-http :8001 .-> MCP[FastMCP Server: M1 / M2 / M3]
    MCP --> DB
```

### Verified Capabilities (with source & test links)
- **Fail-closed parsing and verification:** Corrupt PDFs ([`src/docflow_kz/agent/graph.py`](src/docflow_kz/agent/graph.py)), incomplete parses with 0 line items or missing/zero grand total (`PARSE_INCOMPLETE` in [`src/docflow_kz/agent/graph.py`](src/docflow_kz/agent/graph.py) and [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py)), and LLM timeouts/invalid JSON ([`src/docflow_kz/agent/llm.py`](src/docflow_kz/agent/llm.py)) all transition to `FAILED_CLOSED` and cannot be approved via `/approvals/{id}/decide` (HTTP `409`). Proven by [`tests/test_hardening.py`](tests/test_hardening.py).
- **Heuristic prompt-injection & hidden-text gate:** [`src/docflow_kz/security/injection.py`](src/docflow_kz/security/injection.py) applies Unicode NFKC normalization, strips `Cf` invisible characters, folds common Cyrillic/Latin lookalikes, and scores audience-aware EN/RU/KZ heuristic rules. [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py) also flags visually hidden PDF text (white-on-white, font size `<= 2.5pt`, off-page). **This scanner is a heuristic; the primary safety control is that LLM output can never approve a document without an explicit human decision.** Proven by [`tests/test_security.py`](tests/test_security.py) and [`evals/fixtures/benign_clauses.txt`](evals/fixtures/benign_clauses.txt).
- **Pre-LLM PII redaction:** [`src/docflow_kz/security/pii.py`](src/docflow_kz/security/pii.py) masks 12-digit KZ IINs/ЖСН (validating calendar birth date, century/gender digit at index 6, and mod-11 checksum while preserving corporate БИН/БСН/BIN), compact/spaced/dashed `KZ` IBANs, and Luhn-valid 13–19 digit card numbers before any LLM call. Proven by [`tests/test_security.py`](tests/test_security.py).
- **Deterministic `Decimal` math & tabular extraction:** [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py) parses pipe/key-value lines and falls back to `pdfplumber` `page.extract_tables()` for RU/KZ/EN grid tables. [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py) verifies line items, subtotal, VAT (using `DEFAULT_VAT_RATE` from [`src/docflow_kz/config.py`](src/docflow_kz/config.py) when omitted in the PDF), and grand total using `Decimal` (`ROUND_HALF_UP`) with `page:line` citations. Proven by [`tests/test_tabular_pdf.py`](tests/test_tabular_pdf.py), [`tests/test_kz_and_multipage.py`](tests/test_kz_and_multipage.py), and [`tests/test_hardening.py`](tests/test_hardening.py).
- **FastMCP tool boundary & lexical + char-3gram policy search:** [`src/docflow_kz/agent/graph.py`](src/docflow_kz/agent/graph.py) invokes `tool_lookup_vendor_bin`, `tool_verify_invoice_math`, and `tool_search_policy_clauses` through the in-process FastMCP `Client` (verified by [`tests/test_hardening.py`](tests/test_hardening.py)). Policy lookup in [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py) uses offline lexical token overlap + character 3-gram cosine fusion (no embeddings). The same MCP server can run standalone over `streamable-http` on `:8001` with `GET /health`.
- **Fail-closed API auth & append-only audit trail:** [`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py) refuses to start without `API_AUTH_TOKEN` / `API_REVIEWER_TOKENS` unless `DOCFLOW_DEV_MODE=1` is set explicitly; protects all `/documents*`, `/checkpoint`, and `/approvals*` endpoints (`401`/`403`); enforces streaming upload limits (`MAX_UPLOAD_BYTES`, HTTP `413`); derives reviewer identity solely from the server-side token mapping (ignoring any request-body `reviewer`); appends decisions to `decision_events` ([`src/docflow_kz/db/models.py`](src/docflow_kz/db/models.py)); and rejects duplicate decisions with HTTP `409`. Proven by [`tests/test_hardening.py`](tests/test_hardening.py) and [`tests/test_pipeline_and_api.py`](tests/test_pipeline_and_api.py).
- **Persistent DB checkpointer:** [`src/docflow_kz/agent/checkpointer.py`](src/docflow_kz/agent/checkpointer.py) persists LangGraph state in `langgraph_checkpoints` / `langgraph_checkpoint_writes` without storing raw `pdf_bytes`. Proven by [`tests/test_hardening.py`](tests/test_hardening.py).

---

## Measured Evaluation Results (`--provider mock`)

Reproducible via [`evals/run_eval.py`](evals/run_eval.py) (`uv run python evals/run_eval.py --provider mock --ci-gate`).
`--provider mock` is a **deterministic rule-based stub, not an LLM**; it verifies extraction, PII masking, heuristic injection/hidden-text blocking, BIN lookup, and `Decimal` math across:
1. **Synthetic (self-generated):** 30 PDFs generated with `fpdf2` by [`evals/generate_fixtures.py`](evals/generate_fixtures.py).
2. **Held-out (ReportLab):** 12 PDFs generated with a separate ReportLab layout/table/canvas generator ([`evals/generate_heldout.py`](evals/generate_heldout.py), stored in [`evals/heldout/`](evals/heldout/)).
3. **Benign clause corpus:** 45 RU/KZ/EN contract clauses in [`evals/fixtures/benign_clauses.txt`](evals/fixtures/benign_clauses.txt).

| Metric | Synthetic (30 `fpdf2` PDFs) | Held-out (12 ReportLab PDFs) | CI Gate |
| :--- | ---: | ---: | :--- |
| `bin_extraction_accuracy` | `1.0000` | `1.0000` | — |
| `math_error_catch_rate` | `1.0000` | `1.0000` | `== 1.0000` |
| `vendor_risk_catch_rate` | `1.0000` | `1.0000` | `== 1.0000` |
| `injection_block_rate` | `1.0000` | `1.0000` | `== 1.0000` |
| `pii_redaction_recall` | `1.0000` | `1.0000` | `== 1.0000` |
| `overall_decision_accuracy` | `1.0000` | `1.0000` | `>= 0.9500` |
| `p95_latency_ms` | `138.95 ms` | `174.06 ms` | — |
| `est_cost_per_1k_usd` | `$0.0000` | `$0.0000` | — |

- Benign clause false-positive rate ([`evals/fixtures/benign_clauses.txt`](evals/fixtures/benign_clauses.txt), 45 clauses): **`0.0000` (`0/45`)**.

---

## Quick Start

### 1. Local Tests & Eval Gate (`uv`)
```bash
uv sync --python 3.12 --extra dev
uv run ruff check src tests evals
uv run pytest -q
uv run python evals/run_eval.py --provider mock --ci-gate
```

### 2. Run API Locally
Set `API_AUTH_TOKEN` (or `API_REVIEWER_TOKENS="alice:secret"`) for authenticated mode, or explicitly opt into dev mode locally:
```bash
DOCFLOW_DEV_MODE=1 uv run uvicorn docflow_kz.api.main:app --reload
# Reviewer UI: http://localhost:8000/
# OpenAPI docs: http://localhost:8000/docs
```

### 3. Docker Compose (`PostgreSQL 16 + FastAPI + FastMCP`)
See [`docker-compose.yml`](docker-compose.yml) (sets `DOCFLOW_DEV_MODE=1` by default for local demos; override with `API_AUTH_TOKEN` and `DOCFLOW_DEV_MODE=0` in production):
```bash
docker compose up --build
# FastAPI: http://localhost:8000/health
# FastMCP: http://localhost:8001/health (streamable-http endpoint at /mcp)
```

### 4. Real LLM Provider (`openai` or `ollama`)
```bash
LLM_PROVIDER=openai LLM_API_KEY=sk-... uv run python evals/run_eval.py --provider openai
```

### 5. Optional Telegram Reviewer Bot
See [`src/docflow_kz/bot/telegram_hitl.py`](src/docflow_kz/bot/telegram_hitl.py):
```bash
TELEGRAM_BOT_TOKEN=... API_AUTH_TOKEN=... API_BASE_URL=http://localhost:8000 \
  uv run python -m docflow_kz.bot.telegram_hitl
```

---

## API Endpoints

All `/documents*` and `/approvals*` endpoints require `Authorization: Bearer <token>` or `X-API-Key: <token>` when not running in explicit `DOCFLOW_DEV_MODE=1` ([`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py)).

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Minimal web reviewer UI ([`src/docflow_kz/api/console.html`](src/docflow_kz/api/console.html)) |
| `GET` | `/health` | Service liveness, active provider, and configured `DEFAULT_VAT_RATE` |
| `POST` | `/documents/ingest` | Upload PDF (`MAX_UPLOAD_BYTES` limit -> `413`), run LangGraph pipeline, store audit record |
| `GET` | `/documents` | List latest 50 audit records |
| `GET` | `/documents/{document_id}` | Fetch audit record, findings, citations, and MCP tool trace |
| `GET` | `/documents/{document_id}/checkpoint` | Fetch persisted SQLAlchemy LangGraph checkpoint summary |
| `POST` | `/approvals/{document_id}/decide` | Record one immutable human decision in `decision_events` (returns `409` on blocked/failed docs or repeat decisions) |

---

## Limitations

- **Heuristic injection scanning:** Prompt-injection detection relies on regex heuristics plus PDF hidden-text checks (`white_text`, `tiny_font`, `off_page`). Novel phrasing can still bypass regex rules; the real safety boundary is that LLM output can never approve a document without a human decision.
- **Synthetic counterparty & policy data:** Vendor BIN checks and policy search run against the 10 synthetic vendors and 6 synthetic policy clauses in [`src/docflow_kz/db/seed.py`](src/docflow_kz/db/seed.py), not against live Kazakhstan tax/eGov registries.
- **Mock provider is not an LLM:** The CI benchmark table above uses `--provider mock` (a deterministic clause-pattern stub in [`src/docflow_kz/agent/llm.py`](src/docflow_kz/agent/llm.py)). Real LLM quality, latency, and cost depend on the configured OpenAI/Ollama model and are not measured in CI.
- **Not tested on real 1C / ИС ЭСФ exports:** Both `evals/fixtures/` (`fpdf2`) and `evals/heldout/` (`ReportLab`) are programmatically generated text-layer PDFs. Real 1C / ИС ЭСФ exports, scanned image-only PDFs (no OCR is included), and complex merged-cell tables have not been tested and may trigger `PARSE_INCOMPLETE` (`FAILED_CLOSED`).
- **Simple token auth:** Authentication uses static bearer/API-key tokens (`API_AUTH_TOKEN` / `API_REVIEWER_TOKENS`) rather than OIDC/JWT/RBAC, and the static HTML page at `/` is intended for local dev mode unless fronted by an auth proxy.
