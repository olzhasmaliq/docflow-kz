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
- **Fail-closed parsing, page cap, and verification:** Corrupt PDFs, PDFs exceeding `MAX_PDF_PAGES` (default `50` in [`src/docflow_kz/config.py`](src/docflow_kz/config.py) and [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py)), incomplete parses with 0 line items or missing/zero grand total (`PARSE_INCOMPLETE` in [`src/docflow_kz/agent/graph.py`](src/docflow_kz/agent/graph.py) and [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py)), and LLM timeouts/invalid JSON ([`src/docflow_kz/agent/llm.py`](src/docflow_kz/agent/llm.py)) all transition to `FAILED_CLOSED` and cannot be approved via `/approvals/{id}/decide` (HTTP `409`). Proven by [`tests/test_hardening.py`](tests/test_hardening.py).
- **Heuristic prompt-injection & hidden-text gate:** [`src/docflow_kz/security/injection.py`](src/docflow_kz/security/injection.py) applies Unicode NFKC normalization, strips `Cf` invisible characters, folds common Cyrillic/Latin lookalikes, and scores audience-aware EN/RU/KZ heuristic rules. [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py) also flags visually hidden PDF text (white-on-white, font size `<= 2.5pt`, off-page). **This scanner is a heuristic; the primary safety control is that LLM output can never approve a document without an explicit human decision.** Proven by [`tests/test_security.py`](tests/test_security.py) and [`evals/fixtures/benign_clauses.txt`](evals/fixtures/benign_clauses.txt).
- **Pre-LLM & at-rest PII redaction:** [`src/docflow_kz/security/pii.py`](src/docflow_kz/security/pii.py) masks 12-digit KZ IINs/ЖСН (validating calendar birth date, century/gender digit at index 6, and mod-11 checksum while preserving corporate БИН/БСН/BIN), compact/spaced/dashed `KZ` IBANs, and Luhn-valid payment card numbers with known network prefixes (Visa, Mastercard, Amex, Discover, UnionPay, Mir, JCB, Diners) during extraction—before checkpointing, DB persistence, citation generation, or LLM calls. Proven by [`tests/test_security.py`](tests/test_security.py) and [`tests/test_hardening.py`](tests/test_hardening.py).
- **Deterministic `Decimal` math, `"Без НДС"`, tabular extraction & LLM citations:** [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py) parses pipe/key-value lines, falls back to `pdfplumber` `page.extract_tables()` for RU/KZ/EN grid tables, and recognizes explicit VAT-exempt KZ invoices (`"Без НДС"` / `"ҚҚС-сыз"` -> `0%` VAT). [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py) verifies line items, subtotal, VAT (`DEFAULT_VAT_RATE` when omitted), and grand total using `Decimal` (`ROUND_HALF_UP`). [`src/docflow_kz/agent/llm.py`](src/docflow_kz/agent/llm.py) returns structured `RiskyClauseItem(reason, quote)` entries so both mock and real OpenAI/Ollama providers resolve exact `page:line` citations. Proven by [`tests/test_tabular_pdf.py`](tests/test_tabular_pdf.py), [`tests/test_kz_and_multipage.py`](tests/test_kz_and_multipage.py), and [`tests/test_hardening.py`](tests/test_hardening.py).
- **Duplicate invoice detection:** `POST /documents/ingest` in [`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py) queries `document_audits.sha256` before saving and flags re-uploaded PDFs with a `CRITICAL` `DUPLICATE_DOCUMENT` finding and `recommended_action="reject"`. Proven by [`tests/test_hardening.py`](tests/test_hardening.py).
- **FastMCP tool boundary, HTTP auth & lexical + char-3gram policy search:** [`src/docflow_kz/agent/graph.py`](src/docflow_kz/agent/graph.py) invokes `tool_lookup_vendor_bin`, `tool_verify_invoice_math`, and `tool_search_policy_clauses` through the in-process FastMCP `Client` (with per-URL compiled graph caching evicted on engine disposal). Policy lookup in [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py) uses offline lexical token overlap + character 3-gram cosine fusion (no embeddings). Networked `streamable-http`/`sse` MCP endpoints enforce the same Bearer/`X-API-Key` auth middleware (keeping `GET /health` open) and bind `127.0.0.1:8001` in [`docker-compose.yml`](docker-compose.yml). Proven by [`tests/test_hardening.py`](tests/test_hardening.py).
- **Fail-closed API auth, concurrency-safe audit trail & Telegram allowlist:** [`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py) and [`src/docflow_kz/security/auth.py`](src/docflow_kz/security/auth.py) refuse startup without `API_AUTH_TOKEN` / `API_REVIEWER_TOKENS` unless `DOCFLOW_DEV_MODE=1` is set; protect all `/documents*`, `/checkpoint`, `/decisions`, and `/approvals*` endpoints (`401`/`403`); enforce streaming upload limits (`MAX_UPLOAD_BYTES`, HTTP `413`); derive reviewer identity solely from the server-side token mapping; store immutable decisions in `decision_events` with a `UNIQUE` + `CASCADE` FK constraint (`409` on concurrent/repeat decisions); and expose `GET /documents/{document_id}/decisions`. [`src/docflow_kz/bot/telegram_hitl.py`](src/docflow_kz/bot/telegram_hitl.py) enforces a comma-separated `TELEGRAM_REVIEWER_CHAT_ID` allowlist and upload size checks. Proven by [`tests/test_hardening.py`](tests/test_hardening.py) and [`tests/test_pipeline_and_api.py`](tests/test_pipeline_and_api.py).
- **Persistent DB checkpointer:** [`src/docflow_kz/agent/checkpointer.py`](src/docflow_kz/agent/checkpointer.py) persists PII-redacted LangGraph state in `langgraph_checkpoints` / `langgraph_checkpoint_writes` without storing raw `pdf_bytes` or raw PII. Proven by [`tests/test_hardening.py`](tests/test_hardening.py).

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
TELEGRAM_BOT_TOKEN=... TELEGRAM_REVIEWER_CHAT_ID=123456789 API_AUTH_TOKEN=... \
  API_BASE_URL=http://localhost:8000 uv run python -m docflow_kz.bot.telegram_hitl
```

---

## API Endpoints

All `/documents*` and `/approvals*` endpoints require `Authorization: Bearer <token>` or `X-API-Key: <token>` when not running in explicit `DOCFLOW_DEV_MODE=1` ([`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py)).

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Minimal web reviewer UI with optional `sessionStorage` bearer token input ([`src/docflow_kz/api/console.html`](src/docflow_kz/api/console.html)) |
| `GET` | `/health` | Service liveness, active provider, and configured `DEFAULT_VAT_RATE` |
| `POST` | `/documents/ingest` | Upload PDF (`MAX_UPLOAD_BYTES` -> `413`, `MAX_PDF_PAGES` -> fail-closed), flag SHA-256 duplicates, run LangGraph pipeline, store PII-redacted audit record |
| `GET` | `/documents` | List latest 50 audit records |
| `GET` | `/documents/{document_id}` | Fetch PII-redacted audit record, findings, citations, and MCP tool trace |
| `GET` | `/documents/{document_id}/checkpoint` | Fetch persisted SQLAlchemy LangGraph checkpoint summary |
| `GET` | `/documents/{document_id}/decisions` | Fetch ordered immutable decision events recorded in `decision_events` |
| `POST` | `/approvals/{document_id}/decide` | Record one immutable human decision in `decision_events` (returns `409` on blocked/failed docs or concurrent/repeat decisions) |

---

## Limitations

- **Heuristic injection scanning:** Prompt-injection detection relies on regex heuristics plus PDF hidden-text checks (`white_text`, `tiny_font`, `off_page`). Novel phrasing can still bypass regex rules; the real safety boundary is that LLM output can never approve a document without a human decision.
- **Synthetic counterparty & policy data:** Vendor BIN checks and policy search run against the 10 synthetic vendors and 6 synthetic policy clauses in [`src/docflow_kz/db/seed.py`](src/docflow_kz/db/seed.py), not against live Kazakhstan tax/eGov registries.
- **Mock provider is not an LLM:** The CI benchmark table above uses `--provider mock` (a deterministic clause-pattern stub in [`src/docflow_kz/agent/llm.py`](src/docflow_kz/agent/llm.py)). Real LLM quality, latency, and cost depend on the configured OpenAI/Ollama model and are not measured in CI.
- **Not tested on real 1C / ИС ЭСФ exports:** Both `evals/fixtures/` (`fpdf2`) and `evals/heldout/` (`ReportLab`) are programmatically generated text-layer PDFs. Real 1C / ИС ЭСФ exports, scanned image-only PDFs (no OCR is included), and complex merged-cell tables have not been tested and may trigger `PARSE_INCOMPLETE` (`FAILED_CLOSED`).
- **Schema migrations & auth model:** Tables are created idempotently via SQLAlchemy `Base.metadata.create_all` rather than Alembic migrations (production upgrades require Alembic or explicit DDL migrations). Authentication uses static bearer/API-key tokens (`API_AUTH_TOKEN` / `API_REVIEWER_TOKENS`) rather than OIDC/JWT/RBAC.
