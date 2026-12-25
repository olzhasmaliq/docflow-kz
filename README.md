# DocFlow-KZ

[![CI & Eval Gate](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/docflow-kz/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olzhasmaliq/docflow-kz/blob/main/notebooks/ollama_colab_benchmark.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

**Evidence-Based Contract & Invoice Intelligence** for Kazakhstan АВР (Форма Р-1), invoices, and contracts (KZ / RU / EN) — combining **Single-Document Audit** (`POST /documents/ingest`) and **Cross-Document Contract ↔ AVR Reconciliation** (`POST /documents/reconcile`) with dual `page:line` citations, `Decimal` financial impact, calibrated confidence/abstention, and per-stage evaluation.

> **Disclaimer:** Engineering prototype using synthetic test PDFs and a synthetic vendor registry. Do not upload real personal data or confidential contracts. Not legal, tax, or accounting advice.

---

## Architecture

```mermaid
flowchart LR
    U[FastAPI / Web UI / Telegram HITL] --> R{Workflow}
    R -- POST /documents/ingest --> S1[Single-Doc Audit: PDF Extract + PII Mask + Injection/Hidden-Text Gate]
    R -- POST /documents/reconcile --> S2[Cross-Doc Reconciliation: Contract ↔ AVR Dual Extract + PII Mask + Security Gate]
    S1 --> G[LangGraph Agent + SQLAlchemy Checkpointer]
    G -- FastMCP Client --> M1[tool_lookup_vendor_bin]
    G -- FastMCP Client --> M2[tool_verify_invoice_math]
    G -- FastMCP Client --> M3[tool_search_policy_clauses · 28 KZ Policies]
    G --> L1[LLM Clause Review: Verbatim Citations]
    L1 --> H[Human-in-the-Loop Decision]
    S2 --> D[Deterministic Diff: BIN, Rate Card, Cap, Scope, VAT, Term]
    D -- FastMCP Client --> M3
    D --> L2[LLM Semantic Diff + Confidence / Abstention]
    L2 --> OUT[ReconciliationReport: Dual Citations + KZT Impact + needs_human]
    H --> DB[(PostgreSQL 16 / SQLite: document_audits, decision_events, langgraph_checkpoints)]
    EXT[External MCP Clients] -. streamable-http 127.0.0.1:8001 + Bearer Auth .-> MCP[FastMCP Server]
    MCP --> DB
```

### Example: Cross-Document Reconciliation (`POST /documents/reconcile`)

Catching unit-price overbilling (`185,000 KZT` billed vs `150,000 KZT` contracted across `qty=3`) with exact `Decimal` impact, policy reference, and dual citations ([`src/docflow_kz/agent/reconcile.py`](src/docflow_kz/agent/reconcile.py), [`tests/test_reconciliation.py`](tests/test_reconciliation.py)):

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
      "contract_citation": { "page": 1, "line": 7, "quote": "1. Cloud infrastructure audit | rate=150000.00 | max_qty=4" },
      "invoice_citation": { "page": 1, "line": 5, "quote": "1. Cloud infrastructure audit | qty=3 | price=185000.00 | total=555000.00" }
    }
  ]
}
```

When contract terms lack an extractable rate card and ceiling amount (or confidence falls below `0.70`), reconciliation sets `"abstained": true` and `"recommended_action": "needs_human"` instead of guessing `"approve"`.

---

### Verified Capabilities (with source & test links)
- **Cross-Document Contract ↔ AVR Reconciliation:** [`src/docflow_kz/agent/reconcile.py`](src/docflow_kz/agent/reconcile.py) and `POST /documents/reconcile` ([`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py)) compare parsed contract terms (`parse_contract_terms`) against AVR/Invoice line items for `COUNTERPARTY_MISMATCH`, `PRICE_OVERBILLING`, `OUT_OF_SCOPE_WORK`, `AMOUNT_CAP_EXCEEDED`, `VAT_TERM_MISMATCH`, and `TERM_EXPIRED` with dual citations, exact `Decimal` KZT impact, policy references, and confidence-based abstention. Proven by [`tests/test_reconciliation.py`](tests/test_reconciliation.py).
- **28-Clause KZ Policy Corpus & Measurable Retrieval:** [`src/docflow_kz/db/seed.py`](src/docflow_kz/db/seed.py) seeds 28 trilingual KZ procurement, tax, accounting, and Civil Code policies (`POL-001`..`POL-028`). [`evals/eval_retrieval.py`](evals/eval_retrieval.py) benchmarks `lexical_only` (BM25), `char_3gram_only`, `fusion_rrf`, and optional `--with-embeddings` on 28 paraphrased queries ([`evals/retrieval_benchmark.json`](evals/retrieval_benchmark.json)). Proven by [`tests/test_retrieval_eval.py`](tests/test_retrieval_eval.py) and [`evals/results/retrieval_eval.md`](evals/results/retrieval_eval.md).
- **Fail-closed parsing, page cap, and verification:** Corrupt PDFs, PDFs exceeding `MAX_PDF_PAGES` (default `50` in [`src/docflow_kz/config.py`](src/docflow_kz/config.py) and [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py)), incomplete parses with 0 line items or missing/zero grand total (`PARSE_INCOMPLETE`), and LLM timeouts/invalid JSON ([`src/docflow_kz/agent/llm.py`](src/docflow_kz/agent/llm.py)) all transition to `FAILED_CLOSED` and cannot be approved via `/approvals/{id}/decide` (HTTP `409`). Proven by [`tests/test_hardening.py`](tests/test_hardening.py).
- **Heuristic prompt-injection & hidden-text gate:** [`src/docflow_kz/security/injection.py`](src/docflow_kz/security/injection.py) applies Unicode NFKC normalization, strips `Cf` invisible characters, folds common Cyrillic/Latin lookalikes, and scores audience-aware EN/RU/KZ heuristic rules. [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py) flags visually hidden PDF text (white-on-white, font size `<= 2.5pt`, off-page). **This scanner is a heuristic; the primary safety control is that LLM output can never approve a document without an explicit human decision.** Proven by [`tests/test_security.py`](tests/test_security.py) and [`evals/fixtures/benign_clauses.txt`](evals/fixtures/benign_clauses.txt).
- **Pre-LLM & at-rest PII redaction:** [`src/docflow_kz/security/pii.py`](src/docflow_kz/security/pii.py) masks 12-digit KZ IINs/ЖСН (calendar date + century digit index 6 + mod-11 while preserving corporate БИН/БСН/BIN), compact/spaced/dashed `KZ` IBANs, and Luhn-valid payment cards with known network prefixes (Visa, Mastercard, Amex, Discover, UnionPay, Mir, JCB, Diners) during extraction—before checkpointing, DB persistence, citation generation, or LLM calls. Proven by [`tests/test_security.py`](tests/test_security.py) and [`tests/test_hardening.py`](tests/test_hardening.py).
- **Deterministic `Decimal` math, `"Без НДС"`, tabular extraction & real-LLM citations:** [`src/docflow_kz/extract/pdf_parser.py`](src/docflow_kz/extract/pdf_parser.py) parses pipe/key-value lines, falls back to `pdfplumber` `page.extract_tables()` for RU/KZ/EN grid tables, and supports VAT-exempt KZ invoices (`"Без НДС"` / `"ҚҚС-сыз"` -> `0%` VAT). [`src/docflow_kz/agent/llm.py`](src/docflow_kz/agent/llm.py) returns structured `RiskyClauseItem(reason, quote)` entries so both mock and real OpenAI/Ollama providers resolve exact `page:line` citations. Duplicate SHA-256 uploads receive a `CRITICAL` `DUPLICATE_DOCUMENT` finding. Proven by [`tests/test_tabular_pdf.py`](tests/test_tabular_pdf.py), [`tests/test_kz_and_multipage.py`](tests/test_kz_and_multipage.py), and [`tests/test_hardening.py`](tests/test_hardening.py).
- **Fail-closed API/MCP auth, concurrency-safe audit trail & Telegram allowlist:** [`src/docflow_kz/api/main.py`](src/docflow_kz/api/main.py), [`src/docflow_kz/mcp_server/server.py`](src/docflow_kz/mcp_server/server.py), and [`src/docflow_kz/security/auth.py`](src/docflow_kz/security/auth.py) refuse startup without `API_AUTH_TOKEN` / `API_REVIEWER_TOKENS` unless `DOCFLOW_DEV_MODE=1`; protect all `/documents*`, `/checkpoint`, `/decisions`, `/approvals*`, and networked MCP HTTP routes (`401`/`403`); enforce `UNIQUE` + `CASCADE` FK on `decision_events` (`409` on concurrent/repeat decisions); and expose `GET /documents/{document_id}/decisions`. [`src/docflow_kz/bot/telegram_hitl.py`](src/docflow_kz/bot/telegram_hitl.py) enforces `TELEGRAM_REVIEWER_CHAT_ID` allowlists and upload size checks. Proven by [`tests/test_hardening.py`](tests/test_hardening.py) and [`tests/test_pipeline_and_api.py`](tests/test_pipeline_and_api.py).

---

## Per-Stage Evaluation Results (`--provider mock` Baseline)

Full reproducible reports:
- [`evals/results/retrieval_eval.md`](evals/results/retrieval_eval.md) — Policy retrieval benchmark (`Recall@1`, `Recall@3`, `MRR@3`)
- [`evals/results/mock_baseline_eval.md`](evals/results/mock_baseline_eval.md) — Full per-stage offline baseline
- [`evals/ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md) — Failure breakdown & live multi-model comparison protocol

`--provider mock` is a **deterministic rule-based baseline, not an LLM**. Separating per-stage suites makes clear what deterministic logic solves vs. where real LLM reasoning (`--provider ollama` / `--provider openai`) is required:

| Stage / Suite | Key Metrics (`--provider mock`) | CI Gate | Notes |
| :--- | :--- | :--- | :--- |
| **Extraction & Deterministic Gate** (Synthetic 30 `fpdf2` + Held-out 12 ReportLab) | BIN `1.0000` · Items `1.0000` · Math `1.0000` · Vendor `1.0000` · PII `1.0000` · Injection `1.0000` | `== 1.0000` / `>= 0.95` | Deterministic parser, PII, math & security checks |
| **Policy Retrieval** (28 KZ policies, 28 paraphrased RU/KZ/EN queries) | `fusion_rrf`: `Recall@1=0.9286`, `Recall@3=0.9643`, `MRR@3=0.9464` (`char_3gram_only`: `1.0000` / `0.9821`) | `Recall@3 >= 0.85`, `MRR@3 >= 0.75` | 1 miss on `Q-16` analyzed in [`ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md) |
| **Cross-Document Reconciliation** (6 held-out Contract ↔ AVR pairs) | `discrepancy_f1=1.0000` · `dual_citation_rate=1.0000` · `abstention_accuracy=1.0000` | `F1 >= 0.90`, `Dual >= 0.90`, `Abstain == 1.0` | Includes ambiguous framework abstention (`pair_06`) |
| **Benign Clause Corpus** (45 RU/KZ/EN safe clauses) | `false_positive_rate=0.0000` (`0/45`) | `== 0.0000` | Guards against injection scanner over-blocking |
| **Nuanced Semantic Risks** (6 contracts: 4 nuanced risks + 2 hard negatives) | `Precision=0.0000` · `Recall=0.0000` (`0/4`) · `F1=0.0000` · `FPR=0.0000` (`0/2`) | Informational for `mock` | **Intentionally unhacked** — measures real LLM uplift ([`ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md)) |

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
# Side-by-side comparison table (run locally or via notebooks/ollama_colab_benchmark.ipynb on T4 GPU)
uv run python evals/compare_models.py --targets mock ollama:qwen2.5:7b-instruct
LLM_API_KEY=sk-... uv run python evals/compare_models.py --targets mock openai:gpt-4o-mini
```

### 3. Run API Locally
Set `API_AUTH_TOKEN` (or `API_REVIEWER_TOKENS="alice:secret"`) for authenticated mode, or explicitly opt into dev mode locally:
```bash
DOCFLOW_DEV_MODE=1 uv run uvicorn docflow_kz.api.main:app --reload
# Reviewer UI (Single-Doc Audit + Reconcile Contract <-> AVR): http://localhost:8000/
# OpenAPI docs: http://localhost:8000/docs
```

### 4. Docker Compose (`PostgreSQL 16 + FastAPI + FastMCP`)
See [`docker-compose.yml`](docker-compose.yml) (defaults `DOCFLOW_DEV_MODE=1` for local demos; override with `API_AUTH_TOKEN` and `DOCFLOW_DEV_MODE=0` in production):
```bash
docker compose up --build
# FastAPI: http://localhost:8000/health
# FastMCP: http://127.0.0.1:8001/health (streamable-http endpoint at /mcp)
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
| `GET` | `/` | Web reviewer UI (Single-Doc Audit + Contract ↔ AVR Reconciliation + `sessionStorage` bearer token input) ([`src/docflow_kz/api/console.html`](src/docflow_kz/api/console.html)) |
| `GET` | `/health` | Service liveness, active provider, and configured `DEFAULT_VAT_RATE` |
| `POST` | `/documents/ingest` | Upload PDF (`MAX_UPLOAD_BYTES` -> `413`, `MAX_PDF_PAGES` -> fail-closed), flag SHA-256 duplicates, run LangGraph pipeline, store PII-redacted audit record |
| `POST` | `/documents/reconcile` | Upload `contract` + `invoice` PDFs for cross-document reconciliation with dual citations, `Decimal` financial impact, and confidence/abstention |
| `GET` | `/documents` | List latest 50 audit records |
| `GET` | `/documents/{document_id}` | Fetch PII-redacted audit record, findings, citations, and MCP tool trace |
| `GET` | `/documents/{document_id}/checkpoint` | Fetch persisted SQLAlchemy LangGraph checkpoint summary |
| `GET` | `/documents/{document_id}/decisions` | Fetch ordered immutable decision events recorded in `decision_events` |
| `POST` | `/approvals/{document_id}/decide` | Record one immutable human decision in `decision_events` (returns `409` on blocked/failed docs or concurrent/repeat decisions) |

---

## Limitations

- **Mock baseline is not an LLM:** The offline CI baseline scores `0/4` recall on [`evals/reconciliation/nuanced_ground_truth.json`](evals/reconciliation/nuanced_ground_truth.json) by design; real semantic contract review requires running `--provider ollama` or `--provider openai` (see [`evals/ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md)).
- **Heuristic injection scanning:** Prompt-injection detection relies on regex heuristics plus PDF hidden-text checks (`white_text`, `tiny_font`, `off_page`). Novel phrasing can still bypass regex rules; the real safety boundary is that LLM output can never approve a document without a human decision.
- **Synthetic counterparty & policy data:** Vendor BIN checks and policy search run against the synthetic registry and 28 policy clauses in [`src/docflow_kz/db/seed.py`](src/docflow_kz/db/seed.py), not against live Kazakhstan tax/eGov registries.
- **Not tested on real 1C / ИС ЭСФ exports:** `evals/fixtures/` (`fpdf2`), `evals/heldout/` (`ReportLab`), and `evals/reconciliation/` (`ReportLab`) are programmatically generated text-layer PDFs. Real 1C / ИС ЭСФ exports, scanned image-only PDFs (no OCR is included), and complex merged-cell tables have not been tested and may trigger `PARSE_INCOMPLETE` or `abstained=true` (`needs_human`).
- **Schema migrations & auth model:** Tables are created idempotently via SQLAlchemy `Base.metadata.create_all` rather than Alembic migrations (production upgrades require Alembic or explicit DDL migrations). Authentication uses static bearer/API-key tokens (`API_AUTH_TOKEN` / `API_REVIEWER_TOKENS`) rather than OIDC/JWT/RBAC.
