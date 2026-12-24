from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastmcp import Client

from docflow_kz.agent.graph import get_checkpoint_state, run_document_pipeline
from docflow_kz.agent.llm import LLMFailClosedError
from docflow_kz.api.main import create_app
from docflow_kz.db.seed import seed_database
from docflow_kz.mcp_server.server import mcp, search_policy_clauses
from docflow_kz.schemas import DocumentStatus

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
    app = create_app(db_url=db_url, provider="mock")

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
    checkpoint = get_checkpoint_state(record.document_id)
    assert checkpoint is not None
    assert checkpoint["thread_id"] == record.document_id


@pytest.mark.asyncio
async def test_reviewer_ui_and_checkpoint_endpoint(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'ui.db'}"
    await seed_database(db_url)
    app = create_app(db_url=db_url, provider="mock")
    clean_bytes = (FIXTURES_DIR / "clean_01.pdf").read_bytes()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        ui_res = await client.get("/")
        assert ui_res.status_code == 200
        assert "DocFlow-KZ" in ui_res.text

        ing = await client.post(
            "/documents/ingest",
            files={"file": ("clean_01.pdf", clean_bytes, "application/pdf")},
        )
        assert ing.status_code == 200
        doc_id = ing.json()["document_id"]

        cp = await client.get(f"/documents/{doc_id}/checkpoint")
        assert cp.status_code == 200
        assert cp.json()["thread_id"] == doc_id
