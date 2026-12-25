from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastmcp import Client
from fpdf import FPDF
from sqlalchemy import select

from docflow_kz.agent import graph as agent_graph
from docflow_kz.agent.graph import get_checkpoint_state, run_document_pipeline
from docflow_kz.agent.llm import LLMFailClosedError
from docflow_kz.api.main import create_app
from docflow_kz.config import settings
from docflow_kz.db import models as db_models
from docflow_kz.db.models import (
    DecisionEventRow,
    DocumentAuditRow,
    LangGraphCheckpointRow,
    LangGraphCheckpointWriteRow,
)
from docflow_kz.db.seed import seed_database
from docflow_kz.mcp_server.server import (
    create_mcp_http_app,
    lookup_vendor_bin,
    mcp,
    search_policy_clauses,
    verify_invoice_math,
)
from docflow_kz.schemas import DocumentStatus, ParsedInvoice

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "evals" / "fixtures"


@pytest.mark.asyncio
async def test_fastmcp_protocol_tools_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'mcp.db'}"
    await seed_database(db_url)
    monkeypatch.setattr("docflow_kz.mcp_server.server.settings.database_url", db_url)

    async with Client(mcp) as client:
        tools = await client.list_tools()
        names = {t.name for t in tools}
        assert {
            "tool_lookup_vendor_bin",
            "tool_verify_invoice_math",
            "tool_search_policy_clauses",
        }.issubset(names)

        vendor_res = await client.call_tool(
            "tool_lookup_vendor_bin", {"bin_code": "240140000101"}
        )
        raw_text = vendor_res.content[0].text
        vendor_payload = json.loads(raw_text)
        assert vendor_payload["found"] is True
        assert vendor_payload["status"] == "active"

        policy_res = await client.call_tool(
            "tool_search_policy_clauses",
            {"query": "неустойки штраф 5% в день", "top_k": 2},
        )
        assert policy_res.content


@pytest.mark.asyncio
async def test_hybrid_rrf_policy_retrieval_russian_morphology(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'rrf.db'}"
    await seed_database(db_url)

    results = await search_policy_clauses(
        "неустойки и односторонние штрафы за просрочку", top_k=3, db_url=db_url
    )
    assert len(results) == 3
    assert "rrf_score" in results[0]
    assert float(results[0]["rrf_score"]) > 0.0
    combined_top = f"{results[0]['title']} {results[0]['body']}".lower()
    assert "penalty" in combined_top or "неустойк" in combined_top


@pytest.mark.asyncio
async def test_corrupt_pdf_fails_closed_without_500(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'corrupt.db'}"
    await seed_database(db_url)
    app = create_app(db_url=db_url, provider="mock", dev_mode=True)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await client.post(
            "/documents/ingest",
            files={"file": ("broken.pdf", b"not-a-real-pdf-binary-garbage", "application/pdf")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == DocumentStatus.FAILED_CLOSED.value
        assert body["recommended_action"] == "reject"
        assert any(f["code"] == "PDF_EXTRACT_ERROR" for f in body["findings"])

        # Fail-closed approval check
        approve_res = await client.post(
            f"/approvals/{body['document_id']}/decide",
            json={"decision": "approve", "reviewer": "qa", "note": "force"},
        )
        assert approve_res.status_code == 409


@pytest.mark.asyncio
async def test_llm_timeout_fails_closed(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'timeout.db'}"
    await seed_database(db_url)
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()

    with patch(
        "docflow_kz.agent.graph.review_redacted_document",
        new=AsyncMock(side_effect=LLMFailClosedError("upstream timeout")),
    ):
        record = await run_document_pipeline(
            clean_bytes, "clean_01.pdf", db_url=db_url, provider="openai"
        )

    assert record.status == DocumentStatus.FAILED_CLOSED
    assert record.recommended_action == "reject"
    assert any(f.code == "LLM_FAIL_CLOSED" for f in record.findings)
    checkpoint = await get_checkpoint_state(record.document_id, db_url=db_url)
    assert checkpoint is not None
    assert checkpoint["thread_id"] == record.document_id


@pytest.mark.asyncio
async def test_reviewer_ui_and_checkpoint_endpoint(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'ui.db'}"
    await seed_database(db_url)
    app = create_app(db_url=db_url, provider="mock", dev_mode=True)
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        ui_res = await client.get("/")
        assert ui_res.status_code == 200
        assert "DocFlow-KZ" in ui_res.text
        assert "dropZone.addEventListener('drop'" in ui_res.text
        assert "dragover" in ui_res.text
        assert "data-doc-id=" in ui_res.text
        assert "onclick=" not in ui_res.text
        assert "onchange=" not in ui_res.text
        assert 'type="password"' in ui_res.text
        assert 'id="apiTokenInput"' in ui_res.text
        assert "sessionStorage" in ui_res.text
        assert "headers['Authorization'] = `Bearer ${token}`" in ui_res.text
        assert "res.status === 401 || res.status === 403" in ui_res.text

        ing = await client.post(
            "/documents/ingest",
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert ing.status_code == 200
        doc_id = ing.json()["document_id"]

        cp = await client.get(f"/documents/{doc_id}/checkpoint")
        assert cp.status_code == 200
        assert cp.json()["thread_id"] == doc_id


@pytest.mark.asyncio
async def test_shared_engine_reuse_and_clean_disposal(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'pool_reuse.db'}"
    created_count = 0
    real_create = db_models.create_async_engine_for_url

    def counting_create(url: str):
        nonlocal created_count
        created_count += 1
        return real_create(url)

    with patch.object(db_models, "create_async_engine_for_url", side_effect=counting_create):
        await seed_database(db_url)
        e1 = db_models.get_engine(db_url)
        e2 = db_models.get_engine(db_url)
        assert e1 is e2
        assert db_models.get_session_factory(db_url) is db_models.get_session_factory(db_url)

        vendor = await lookup_vendor_bin("240140000101", db_url=db_url)
        policies = await search_policy_clauses("НДС 12%", top_k=2, db_url=db_url)
        assert vendor.found is True
        assert len(policies) == 2
        assert created_count == 1

    await db_models.dispose_engine(db_url)
    assert db_url not in db_models._ENGINES
    assert not db_models.is_db_seeded(db_url)


@pytest.mark.asyncio
async def test_fastapi_lifespan_seeds_and_disposes_engine(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'lifespan.db'}"
    app = create_app(db_url=db_url, provider="mock", dev_mode=True)

    async with app.router.lifespan_context(app):
        assert db_models.is_db_seeded(db_url)
        assert db_url in db_models._ENGINES
        vendor = await lookup_vendor_bin("240140000101", session_factory=app.state.session_factory)
        assert vendor.found is True

    assert db_url not in db_models._ENGINES
    assert not db_models.is_db_seeded(db_url)


@pytest.mark.asyncio
async def test_checkpoint_does_not_persist_raw_pdf_bytes_and_survives_restart(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'no_pdf_bytes.db'}"
    await seed_database(db_url)
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()

    record = await run_document_pipeline(
        clean_bytes, "clean_01.pdf", db_url=db_url, provider="mock"
    )
    assert record.document_id not in agent_graph._TRANSIENT_PDF_BYTES

    # Simulate a full process restart / new worker by disposing engines and rebuilding the graph
    await db_models.dispose_engine(db_url)
    fresh_graph = agent_graph._build_graph(db_url)
    snapshot = await fresh_graph.aget_state({"configurable": {"thread_id": record.document_id}})
    assert snapshot is not None
    assert "pdf_bytes" not in snapshot.values
    assert snapshot.values.get("sha256") == record.sha256
    assert snapshot.values.get("filename") == "clean_01.pdf"

    # Also verify via a fresh FastAPI app instance
    restarted_app = create_app(db_url=db_url, provider="mock", dev_mode=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=restarted_app), base_url="http://test"
    ) as client:
        cp = await client.get(f"/documents/{record.document_id}/checkpoint")
        assert cp.status_code == 200
        body = cp.json()
        assert body["thread_id"] == record.document_id
        assert body["recommended_action"] == "approve"
        assert body["tool_steps"] >= 5


@pytest.mark.asyncio
async def test_upload_exceeding_max_bytes_returns_413(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'limit.db'}"
    await seed_database(db_url)
    app = create_app(db_url=db_url, provider="mock", dev_mode=True, max_upload_bytes=1024)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        oversized = b"%PDF-1.4\n" + (b"A" * 2048)
        res = await client.post(
            "/documents/ingest",
            files={"file": ("huge.pdf", oversized, "application/pdf")},
        )
        assert res.status_code == 413
        assert "1024" in res.json()["detail"]


@pytest.mark.asyncio
async def test_write_endpoints_enforce_api_auth_token(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'auth.db'}"
    await seed_database(db_url)
    token = "super-secret-prod-token"
    app = create_app(db_url=db_url, provider="mock", api_auth_token=token)
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get("/health")).status_code == 200

        no_auth = await client.post(
            "/documents/ingest",
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert no_auth.status_code == 401

        bad_auth = await client.post(
            "/documents/ingest",
            headers={"Authorization": "Bearer wrong-token"},
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert bad_auth.status_code == 403

        ok_ingest = await client.post(
            "/documents/ingest",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert ok_ingest.status_code == 200
        doc_id = ok_ingest.json()["document_id"]

        assert (
            await client.post(
                f"/approvals/{doc_id}/decide",
                json={"decision": "approve", "reviewer": "alice", "note": "ok"},
            )
        ).status_code == 401
        assert (
            await client.post(
                f"/approvals/{doc_id}/decide",
                headers={"X-API-Key": "nope"},
                json={"decision": "approve", "reviewer": "alice", "note": "ok"},
            )
        ).status_code == 403
        ok_decide = await client.post(
            f"/approvals/{doc_id}/decide",
            headers={"X-API-Key": token},
            json={"decision": "approve", "reviewer": "alice", "note": "verified"},
        )
        assert ok_decide.status_code == 200
        assert ok_decide.json()["status"] == DocumentStatus.APPROVED.value


def _make_ascii_pdf(lines: list[str]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in lines:
        pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


@pytest.mark.asyncio
async def test_default_vat_rate_setting_controls_verification_when_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'vat_rate.db'}"
    await seed_database(db_url)

    # Invoice omits explicit "(16%)" VAT percentage; VAT amount is 16% of 100000.00
    pdf_no_pct = _make_ascii_pdf(
        [
            "INVOICE # INV-VAT16-001",
            "Date: 2026-12-25",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "Buyer: Synthetic Buyer LLP",
            "1. Cloud audit | qty=1 | price=100000.00 | total=100000.00",
            "Subtotal: 100000.00",
            "VAT: 16000.00",
            "Grand total: 116000.00",
        ]
    )

    # Under default 12% VAT, 16000.00 fails verification
    monkeypatch.setattr(settings, "default_vat_rate", Decimal("0.12"))
    rec_12 = await run_document_pipeline(
        pdf_no_pct, "vat_no_pct.pdf", db_url=db_url, provider="mock"
    )
    assert rec_12.parsed is not None
    assert rec_12.parsed.stated_vat_rate is None
    assert rec_12.math_check is not None
    assert rec_12.math_check.passed is False
    assert any(d.code == "VAT_MISMATCH" for d in rec_12.math_check.discrepancies)

    # Switching DEFAULT_VAT_RATE to 0.16 makes the same PDF pass
    monkeypatch.setattr(settings, "default_vat_rate", Decimal("0.16"))
    rec_16 = await run_document_pipeline(
        pdf_no_pct, "vat_no_pct.pdf", db_url=db_url, provider="mock"
    )
    assert rec_16.parsed is not None
    assert rec_16.parsed.stated_vat_rate is None
    assert rec_16.math_check is not None
    assert rec_16.math_check.passed is True
    assert rec_16.math_check.computed_vat == Decimal("16000.00")
    assert rec_16.recommended_action == "approve"

    # Explicit VAT % in the PDF still takes precedence over DEFAULT_VAT_RATE
    pdf_explicit_12 = _make_ascii_pdf(
        [
            "INVOICE # INV-VAT12-002",
            "Date: 2026-12-25",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "Buyer: Synthetic Buyer LLP",
            "1. Cloud audit | qty=1 | price=100000.00 | total=100000.00",
            "Subtotal: 100000.00",
            "VAT (12%): 12000.00",
            "Grand total: 112000.00",
        ]
    )
    rec_explicit = await run_document_pipeline(
        pdf_explicit_12, "vat_explicit_12.pdf", db_url=db_url, provider="mock"
    )
    assert rec_explicit.parsed is not None
    assert rec_explicit.parsed.stated_vat_rate == Decimal("0.12")
    assert rec_explicit.math_check is not None
    assert rec_explicit.math_check.passed is True


@pytest.mark.asyncio
async def test_fastmcp_streamable_http_health_route():
    http_app = mcp.http_app(transport="streamable-http")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=http_app), base_url="http://mcp-test"
    ) as client:
        res = await client.get("/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok", "service": "docflow-kz-mcp"}


@pytest.mark.asyncio
async def test_unparseable_table_with_valid_bin_fails_closed(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'empty_parse.db'}"
    await seed_database(db_url)

    # Valid active registry BIN, but garbled/unparseable table and missing totals
    pdf_bytes = _make_ascii_pdf(
        [
            "INVOICE # INV-UNPARSED-001",
            "Date: 2026-12-25",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "Buyer: Synthetic Buyer LLP",
            "Scanned line items: Cloud infrastructure maintenance - see attached image.",
        ]
    )

    rec = await run_document_pipeline(
        pdf_bytes, "unparseable_table.pdf", db_url=db_url, provider="mock"
    )
    assert rec.status == DocumentStatus.FAILED_CLOSED
    assert rec.recommended_action != "approve"
    assert rec.recommended_action == "reject"
    parse_findings = [f for f in rec.findings if f.code == "PARSE_INCOMPLETE"]
    assert len(parse_findings) == 1
    assert parse_findings[0].severity.value == "critical"

    # Also verify direct verify_invoice_math fails closed on empty invoice
    math_res = verify_invoice_math(ParsedInvoice())
    assert math_res.passed is False
    assert any(d.code == "PARSE_INCOMPLETE" for d in math_res.discrepancies)

    # Also verify line items present but stated grand total missing/zero fails closed
    pdf_zero_total = _make_ascii_pdf(
        [
            "INVOICE # INV-ZERO-002",
            "Date: 2026-12-25",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "1. Consulting | qty=1 | price=100000.00 | total=100000.00",
        ]
    )
    rec_zero = await run_document_pipeline(
        pdf_zero_total, "zero_total.pdf", db_url=db_url, provider="mock"
    )
    assert rec_zero.status == DocumentStatus.FAILED_CLOSED
    assert any(f.code == "PARSE_INCOMPLETE" for f in rec_zero.findings)


@pytest.mark.asyncio
async def test_startup_refuses_without_auth_token_unless_dev_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'no_auth_start.db'}"
    monkeypatch.setattr(settings, "api_auth_token", "")
    monkeypatch.setattr(settings, "api_reviewer_tokens", "")
    monkeypatch.setattr(settings, "docflow_dev_mode", False)

    app = create_app(db_url=db_url, provider="mock")
    with pytest.raises(RuntimeError, match="DOCFLOW_DEV_MODE=1"):
        async with app.router.lifespan_context(app):
            pass

    # Even without lifespan, every data endpoint returns 401 when not in dev mode
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get("/documents")).status_code == 401
        assert (await client.get("/documents/nonexistent")).status_code == 401
        assert (await client.get("/documents/nonexistent/checkpoint")).status_code == 401
        assert (
            await client.post(
                "/approvals/nonexistent/decide",
                json={"decision": "approve", "note": "attempt"},
            )
        ).status_code == 401


@pytest.mark.asyncio
async def test_all_document_endpoints_require_auth_and_enforce_immutable_audit_trail(
    tmp_path: Path,
):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'audit_trail.db'}"
    await seed_database(db_url)
    app = create_app(
        db_url=db_url,
        provider="mock",
        reviewer_tokens={"tok-alice": "alice_cfo", "tok-bob": "bob_auditor"},
    )
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()
    alice_headers = {"Authorization": "Bearer tok-alice"}
    bob_headers = {"X-API-Key": "tok-bob"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # All GET endpoints reject missing token with 401 and bad token with 403
        assert (await client.get("/documents")).status_code == 401
        assert (await client.get("/documents", headers={"X-API-Key": "bad"})).status_code == 403

        ing = await client.post(
            "/documents/ingest",
            headers=alice_headers,
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert ing.status_code == 200
        doc_id = ing.json()["document_id"]

        # GET /documents, GET /documents/{id}, GET /documents/{id}/checkpoint enforce 401/403/200
        for path in ("/documents", f"/documents/{doc_id}", f"/documents/{doc_id}/checkpoint"):
            assert (await client.get(path)).status_code == 401
            bad_res = await client.get(path, headers={"Authorization": "Bearer bad"})
            assert bad_res.status_code == 403
            assert (await client.get(path, headers=alice_headers)).status_code == 200

        # Attempt to spoof reviewer in JSON body: server MUST ignore body and use token mapping
        decide_1 = await client.post(
            f"/approvals/{doc_id}/decide",
            headers=alice_headers,
            json={
                "decision": "approve",
                "reviewer": "forged_ceo",
                "note": "Checked totals",
            },
        )
        assert decide_1.status_code == 200
        body_1 = decide_1.json()
        assert body_1["status"] == DocumentStatus.APPROVED.value
        assert "[alice_cfo]" in body_1["reviewer_note"]
        assert "forged_ceo" not in body_1["reviewer_note"]

        # Second decision MUST return 409 and leave decision_events unchanged
        decide_2 = await client.post(
            f"/approvals/{doc_id}/decide",
            headers=bob_headers,
            json={"decision": "reject", "note": "Trying to overwrite"},
        )
        assert decide_2.status_code == 409

    # Verify append-only decision_events row in DB
    factory = db_models.get_session_factory(db_url)
    async with factory() as session:
        events = list(
            (
                await session.execute(
                    select(DecisionEventRow).where(DecisionEventRow.document_id == doc_id)
                )
            )
            .scalars()
            .all()
        )
    assert len(events) == 1
    assert events[0].reviewer == "alice_cfo"
    assert events[0].decision == "approve"
    assert events[0].note == "Checked totals"
    assert events[0].previous_status == DocumentStatus.PENDING_REVIEW.value
    assert events[0].timestamp is not None


@pytest.mark.asyncio
async def test_pipeline_invokes_all_verification_tools_through_fastmcp_client(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'mcp_pipeline.db'}"
    await seed_database(db_url)
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()

    called_tools: list[str] = []
    real_call_tool = Client.call_tool

    async def spy_call_tool(self, name: str, *args, **kwargs):
        called_tools.append(name)
        return await real_call_tool(self, name, *args, **kwargs)

    with patch.object(Client, "call_tool", new=spy_call_tool):
        record = await run_document_pipeline(
            clean_bytes, "clean_01.pdf", db_url=db_url, provider="mock"
        )

    assert record.status == DocumentStatus.PENDING_REVIEW
    assert record.recommended_action == "approve"
    assert called_tools == [
        "tool_lookup_vendor_bin",
        "tool_verify_invoice_math",
        "tool_search_policy_clauses",
    ]
    traced = {entry.tool for entry in record.tool_trace}
    assert {
        "mcp:tool_lookup_vendor_bin",
        "mcp:tool_verify_invoice_math",
        "mcp:tool_search_policy_clauses",
    }.issubset(traced)


@pytest.mark.asyncio
async def test_heldout_reportlab_suite_and_benign_fp_metrics():
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from evals.run_eval import evaluate_benign_clauses, evaluate_fixtures

    heldout_dir = repo_root / "evals" / "heldout"
    metrics, failures = await evaluate_fixtures(heldout_dir, provider="mock")
    assert metrics.total_fixtures >= 10
    assert failures == []
    assert metrics.overall_decision_accuracy == 1.0

    total, fp_count, fp_rate = evaluate_benign_clauses(
        repo_root / "evals" / "fixtures" / "benign_clauses.txt"
    )
    assert total >= 40
    assert fp_count == 0
    assert fp_rate == 0.0


@pytest.mark.asyncio
async def test_startup_matches_documented_env_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'env_defaults.db'}"

    # Documented .env.example defaults: empty token + DOCFLOW_DEV_MODE=0 -> refuses to start
    monkeypatch.setattr(settings, "api_auth_token", "")
    monkeypatch.setattr(settings, "api_reviewer_tokens", "")
    monkeypatch.setattr(settings, "docflow_dev_mode", False)
    app_default = create_app(db_url=db_url, provider="mock")
    with pytest.raises(RuntimeError, match="DOCFLOW_DEV_MODE=1"):
        async with app_default.router.lifespan_context(app_default):
            pass

    # Local docker-compose default: DOCFLOW_DEV_MODE=1 -> boots cleanly
    monkeypatch.setattr(settings, "docflow_dev_mode", True)
    app_dev = create_app(db_url=db_url, provider="mock")
    async with app_dev.router.lifespan_context(app_dev):
        assert db_models.is_db_seeded(db_url)

    # Production config: API_AUTH_TOKEN set + DOCFLOW_DEV_MODE=0 -> boots cleanly
    monkeypatch.setattr(settings, "docflow_dev_mode", False)
    monkeypatch.setattr(settings, "api_auth_token", "prod-secret-token")
    app_prod = create_app(db_url=db_url, provider="mock")
    async with app_prod.router.lifespan_context(app_prod):
        assert db_models.is_db_seeded(db_url)


@pytest.mark.asyncio
async def test_concurrent_decisions_enforce_unique_constraint_and_expose_decisions_endpoint(
    tmp_path: Path,
):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'race_decisions.db'}"
    await seed_database(db_url)
    app = create_app(
        db_url=db_url,
        provider="mock",
        reviewer_tokens={"tok-alice": "alice_cfo", "tok-bob": "bob_auditor"},
    )
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()
    alice_headers = {"Authorization": "Bearer tok-alice"}
    bob_headers = {"Authorization": "Bearer tok-bob"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        ing = await client.post(
            "/documents/ingest",
            headers=alice_headers,
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert ing.status_code == 200
        doc_id = ing.json()["document_id"]

        # Auth & 404 checks on GET /documents/{id}/decisions
        assert (await client.get(f"/documents/{doc_id}/decisions")).status_code == 401
        assert (
            await client.get("/documents/does-not-exist/decisions", headers=alice_headers)
        ).status_code == 404
        initial = await client.get(f"/documents/{doc_id}/decisions", headers=alice_headers)
        assert initial.status_code == 200
        assert initial.json() == []

        # Fire concurrent approve and reject requests on the same document
        res_a, res_b = await asyncio.gather(
            client.post(
                f"/approvals/{doc_id}/decide",
                headers=alice_headers,
                json={"decision": "approve", "note": "Approved first"},
            ),
            client.post(
                f"/approvals/{doc_id}/decide",
                headers=bob_headers,
                json={"decision": "reject", "note": "Rejected simultaneously"},
            ),
        )
        assert sorted([res_a.status_code, res_b.status_code]) == [200, 409]

        decisions_res = await client.get(f"/documents/{doc_id}/decisions", headers=alice_headers)
        assert decisions_res.status_code == 200
        events = decisions_res.json()
        assert len(events) == 1
        assert events[0]["document_id"] == doc_id
        assert events[0]["reviewer"] in {"alice_cfo", "bob_auditor"}
        assert events[0]["previous_status"] == DocumentStatus.PENDING_REVIEW.value


@pytest.mark.asyncio
async def test_no_raw_pii_persisted_in_audit_records_checkpoints_or_api(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'pii_at_rest.db'}"
    await seed_database(db_url)
    app = create_app(db_url=db_url, provider="mock", dev_mode=True)

    raw_iin = "900105300128"
    raw_iban = "KZ86 125K ZT50 0410 0100"
    raw_amex = "3782 822463 10005"
    raw_visa = "4242-4242-4242-4242"

    # Embed PII in vendor/buyer/line-item/clause lines (including a risky clause that gets cited!)
    pdf_bytes = _make_ascii_pdf(
        [
            "INVOICE # INV-PII-AT-REST-01",
            "Date: 2026-12-25",
            f"Vendor: SteppeTech Service LLP (contact {raw_iin})",
            "BIN: 240140000101",
            f"Buyer: Client Corp (IBAN {raw_iban})",
            f"1. Card terminal {raw_amex} setup | qty=1 | price=100000.00 | total=100000.00",
            "Subtotal: 100000.00",
            "VAT (12%): 12000.00",
            "Grand total: 112000.00",
            f"Clause: Unilateral penalty of 5% per day; backup card {raw_visa}.",
        ]
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        ing = await client.post(
            "/documents/ingest",
            files={"file": ("pii_doc.pdf", pdf_bytes, "application/pdf")},
        )
        assert ing.status_code == 200
        doc_id = ing.json()["document_id"]
        assert ing.json()["pii_masked_count"] == 4
        assert ing.json()["parsed"]["vendor_bin"] == "240140000101"

        fetched = await client.get(f"/documents/{doc_id}")
        assert fetched.status_code == 200
        api_text = fetched.text

    factory = db_models.get_session_factory(db_url)
    async with factory() as session:
        audit_row = await session.get(DocumentAuditRow, doc_id)
        assert audit_row is not None
        cp_rows = list(
            (
                await session.execute(
                    select(LangGraphCheckpointRow).where(
                        LangGraphCheckpointRow.thread_id == doc_id
                    )
                )
            )
            .scalars()
            .all()
        )
        write_rows = list(
            (
                await session.execute(
                    select(LangGraphCheckpointWriteRow).where(
                        LangGraphCheckpointWriteRow.thread_id == doc_id
                    )
                )
            )
            .scalars()
            .all()
        )

    assert len(cp_rows) >= 1
    assert doc_id not in agent_graph._TRANSIENT_RAW_TEXT

    for secret in (raw_iin, raw_iban, raw_amex, raw_visa):
        assert secret not in api_text
        assert secret not in audit_row.payload_json
        secret_bytes = secret.encode("utf-8")
        for cp in cp_rows:
            assert secret_bytes not in cp.checkpoint_blob
            assert secret_bytes not in cp.metadata_blob
        for wr in write_rows:
            assert secret_bytes not in wr.value_blob


@pytest.mark.asyncio
async def test_telegram_bot_enforces_allowlist_size_cap_and_payload_alignment(
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from aiogram.types import Message

    from docflow_kz.bot import telegram_hitl

    # 1. Refuses startup without allowlist unless DOCFLOW_DEV_MODE=1
    monkeypatch.setattr(settings, "telegram_bot_token", "123456:fake-token")
    monkeypatch.setattr(settings, "telegram_reviewer_chat_id", "")
    monkeypatch.setattr(settings, "docflow_dev_mode", False)
    with pytest.raises(RuntimeError, match="TELEGRAM_REVIEWER_CHAT_ID"):
        await telegram_hitl.run_bot()

    # Configure allowlist with two chat IDs
    monkeypatch.setattr(settings, "telegram_reviewer_chat_id", "1001, -2002")
    monkeypatch.setattr(settings, "max_upload_bytes", 1024)
    monkeypatch.setattr(settings, "api_auth_token", "bot-api-token")
    assert telegram_hitl.parse_allowed_chat_ids("1001, -2002") == {1001, -2002}

    dp = telegram_hitl.create_dispatcher()
    doc_handler = dp.message.handlers[1].callback
    decide_handler = dp.callback_query.handlers[0].callback

    # 2. Unauthorized chat is rejected without downloading or calling API
    unauth_msg = SimpleNamespace(
        chat=SimpleNamespace(id=9999),
        document=SimpleNamespace(file_name="clean.pdf", file_size=100),
        answer=AsyncMock(),
    )
    fake_bot = SimpleNamespace(download=AsyncMock())
    await doc_handler(unauth_msg, fake_bot)
    fake_bot.download.assert_not_awaited()
    assert "Unauthorized" in unauth_msg.answer.await_args.args[0]

    # 3. Oversized document is rejected before bot.download()
    big_msg = SimpleNamespace(
        chat=SimpleNamespace(id=1001),
        document=SimpleNamespace(file_name="huge.pdf", file_size=2048),
        answer=AsyncMock(),
    )
    await doc_handler(big_msg, fake_bot)
    fake_bot.download.assert_not_awaited()
    assert "1024" in big_msg.answer.await_args.args[0]

    # 4. Unauthorized callback is rejected without calling API
    unauth_cb = SimpleNamespace(
        data="approve:doc-1",
        from_user=SimpleNamespace(id=9999, username="stranger"),
        message=SimpleNamespace(chat=SimpleNamespace(id=9999)),
        answer=AsyncMock(),
    )
    await decide_handler(unauth_cb)
    assert "Unauthorized" in unauth_cb.answer.await_args.args[0]

    # 5. Authorized callback omits dead 'reviewer' field and displays API reviewer_note
    captured_payload: dict[str, object] = {}

    class _FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "document_id": "doc-42",
                "filename": "clean_01.pdf",
                "status": "approved",
                "recommended_action": "approve",
                "reviewer_note": (
                    "[token:abcdef123456] Submitted via Telegram HITL (tg:@cfo_user)"
                ),
            }

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, *, headers=None, json=None):
            captured_payload["url"] = url
            captured_payload["headers"] = headers
            captured_payload["json"] = json
            return _FakeResponse()

    fake_message = MagicMock(spec=Message)
    fake_message.chat = SimpleNamespace(id=1001)
    fake_message.edit_text = AsyncMock()
    auth_cb = SimpleNamespace(
        data="approve:doc-42",
        from_user=SimpleNamespace(id=1001, username="cfo_user"),
        message=fake_message,
        answer=AsyncMock(),
    )
    with patch("docflow_kz.bot.telegram_hitl.httpx.AsyncClient", _FakeAsyncClient):
        await decide_handler(auth_cb)

    sent_json = captured_payload["json"]
    assert isinstance(sent_json, dict)
    assert "reviewer" not in sent_json
    assert sent_json["decision"] == "approve"
    assert "tg:@cfo_user" in str(sent_json["note"])
    edited_text = fake_message.edit_text.await_args.args[0]
    assert "[token:abcdef123456] Submitted via Telegram HITL (tg:@cfo_user)" in edited_text


@pytest.mark.asyncio
async def test_real_llm_structured_risky_clause_resolves_exact_page_line_citation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace

    from docflow_kz.agent.llm import _LLMJsonPayload

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'llm_cite.db'}"
    await seed_database(db_url)
    monkeypatch.setattr(settings, "llm_api_key", "sk-test-fake")

    # Build a 2-page PDF with a risky penalty clause on page 2
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in [
        "INVOICE # INV-LLM-CITE-01",
        "Date: 2026-12-25",
        "Vendor: SteppeTech Service LLP",
        "BIN: 240140000101",
        "1. Cloud migration | qty=1 | price=100000.00 | total=100000.00",
        "Subtotal: 100000.00",
        "VAT (12%): 12000.00",
        "Grand total: 112000.00",
    ]:
        pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
    pdf.add_page()
    pdf.cell(0, 7, "APPENDIX B: SPECIAL LIABILITY TERMS", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(
        0,
        7,
        "Clause: Unilateral penalty of 5% per day applies to late payment.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf_bytes = bytes(pdf.output())

    fake_json = json.dumps(
        {
            "risky_clauses": [
                {
                    "reason": "Unilateral 5%/day penalty exceeds 0.5%/day policy limit.",
                    "quote": "Unilateral penalty of 5% per day applies to late payment.",
                }
            ],
            "summary": "Excessive daily penalty detected on page 2.",
            "recommended_action": "reject",
        }
    )
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=fake_json))],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=60),
    )

    class _FakeOpenAIClient:
        def __init__(self, *args, **kwargs) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(return_value=fake_completion))
            )

    with patch("docflow_kz.agent.llm.AsyncOpenAI", _FakeOpenAIClient):
        record = await run_document_pipeline(
            pdf_bytes, "llm_cite.pdf", db_url=db_url, provider="openai"
        )

    assert record.status == DocumentStatus.PENDING_REVIEW
    assert record.recommended_action == "reject"
    risky = [f for f in record.findings if f.code == "RISKY_CLAUSE"]
    assert len(risky) == 1
    assert risky[0].citation is not None
    assert risky[0].citation.page == 2
    assert risky[0].citation.line == 2
    assert "Unilateral penalty of 5% per day" in risky[0].citation.quote

    # Also confirm legacy plain-string coercion still works for resilient JSON parsing
    legacy = _LLMJsonPayload.model_validate(
        {
            "risky_clauses": ["Penalty risk. Matched: '5% per day'"],
            "summary": "Legacy format",
            "recommended_action": "reject",
        }
    )
    assert legacy.risky_clauses[0].reason == "Penalty risk."
    assert legacy.risky_clauses[0].quote == "5% per day"


@pytest.mark.asyncio
async def test_duplicate_pdf_reupload_flags_duplicate_document_and_recommends_reject(
    tmp_path: Path,
):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'dup_doc.db'}"
    await seed_database(db_url)
    app = create_app(db_url=db_url, provider="mock", dev_mode=True)
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = await client.post(
            "/documents/ingest",
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["recommended_action"] == "approve"
        assert not any(f["code"] == "DUPLICATE_DOCUMENT" for f in first_body["findings"])

        second = await client.post(
            "/documents/ingest",
            files={"file": ("clean_01_copy.pdf", clean_bytes, "application/pdf")},
        )
        assert second.status_code == 200
        second_body = second.json()
        assert second_body["status"] == DocumentStatus.PENDING_REVIEW.value
        assert second_body["recommended_action"] == "reject"
        dup_findings = [f for f in second_body["findings"] if f["code"] == "DUPLICATE_DOCUMENT"]
        assert len(dup_findings) == 1
        assert dup_findings[0]["severity"] == "critical"
        assert first_body["document_id"] in dup_findings[0]["message"]


@pytest.mark.asyncio
async def test_pdf_exceeding_max_pdf_pages_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'page_cap.db'}"
    await seed_database(db_url)
    monkeypatch.setattr(settings, "max_pdf_pages", 3)

    pdf = FPDF()
    for page_num in range(1, 5):
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.cell(0, 7, f"Page {page_num}", new_x="LMARGIN", new_y="NEXT")
    pdf_bytes = bytes(pdf.output())

    rec = await run_document_pipeline(
        pdf_bytes, "too_many_pages.pdf", db_url=db_url, provider="mock"
    )
    assert rec.status == DocumentStatus.FAILED_CLOSED
    assert rec.recommended_action == "reject"
    assert any(f.code == "PDF_EXTRACT_ERROR" for f in rec.findings)


@pytest.mark.asyncio
async def test_compiled_graph_is_cached_per_db_url_and_evicted_on_dispose(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'graph_cache.db'}"
    await seed_database(db_url)

    g1 = agent_graph.get_compiled_graph(db_url)
    g2 = agent_graph.get_compiled_graph(db_url)
    assert g1 is g2
    assert db_url in agent_graph._COMPILED_GRAPHS

    await db_models.dispose_engine(db_url)
    assert db_url not in agent_graph._COMPILED_GRAPHS


@pytest.mark.asyncio
async def test_fastmcp_http_app_enforces_bearer_auth_while_keeping_health_open():
    http_app = create_mcp_http_app(
        transport="streamable-http",
        api_auth_token="mcp-secret-token",
        dev_mode=False,
    )
    async with http_app.router.lifespan_context(http_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=http_app), base_url="http://mcp-test"
        ) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok", "service": "docflow-kz-mcp"}

            no_auth = await client.post(
                "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}
            )
            assert no_auth.status_code == 401

            bad_auth = await client.post(
                "/mcp",
                headers={"Authorization": "Bearer wrong-token"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )
            assert bad_auth.status_code == 403

            ok_auth = await client.post(
                "/mcp",
                headers={
                    "Authorization": "Bearer mcp-secret-token",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1.0"},
                    },
                },
            )
            assert ok_auth.status_code == 200
