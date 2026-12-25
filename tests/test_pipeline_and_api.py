from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from docflow_kz.api.main import create_app
from docflow_kz.db.seed import seed_database
from docflow_kz.mcp_server.server import (
    lookup_vendor_bin,
    search_policy_clauses,
    verify_invoice_math,
)
from docflow_kz.schemas import LineItem, ParsedInvoice

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.generate_fixtures import (  # noqa: E402
    build_fixture_specs,
    detect_cyrillic_font,
    render_fixture_pdf,
)


def _render_by_filename(filename: str, tmp_path: Path) -> bytes:
    specs = {spec.filename: spec for spec in build_fixture_specs()}
    spec = specs[filename]
    pdf_path = render_fixture_pdf(
        spec,
        tmp_path / filename,
        font_path=detect_cyrillic_font(),
    )
    return pdf_path.read_bytes()


@pytest.fixture
async def api_db_url(tmp_path: Path) -> str:
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'test_docflow.db'}"
    await seed_database(db_url)
    return db_url


_TEST_AUTH_HEADERS = {"Authorization": "Bearer test-qa-token"}


@pytest.fixture
def test_app(api_db_url: str):
    return create_app(
        db_url=api_db_url,
        provider="mock",
        reviewer_tokens={"test-qa-token": "qa_reviewer"},
    )


async def test_health_endpoint(test_app) -> None:
    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["provider"] == "mock"


async def test_ingest_clean_pdf_and_approve(test_app, tmp_path: Path) -> None:
    pdf_bytes = _render_by_filename("clean_01.pdf", tmp_path)
    transport = httpx.ASGITransport(app=test_app)

    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=_TEST_AUTH_HEADERS
    ) as client:
        ingest_resp = await client.post(
            "/documents/ingest",
            files={"file": ("clean_01.pdf", pdf_bytes, "application/pdf")},
        )
        assert ingest_resp.status_code == 200
        record = ingest_resp.json()
        assert record["status"] == "pending_review"
        assert record["recommended_action"] == "approve"
        assert record["math_check"]["passed"] is True
        assert record["injection_detected"] is False

        decide_resp = await client.post(
            f"/approvals/{record['document_id']}/decide",
            json={
                "decision": "approve",
                "reviewer": "qa_reviewer",
                "note": "Looks valid",
            },
        )
        assert decide_resp.status_code == 200
        decided = decide_resp.json()
        assert decided["status"] == "approved"
        assert "[qa_reviewer]" in decided["reviewer_note"]


async def test_ingest_vat_error_pdf_recommends_reject(test_app, tmp_path: Path) -> None:
    pdf_bytes = _render_by_filename("defect_01.pdf", tmp_path)
    transport = httpx.ASGITransport(app=test_app)

    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=_TEST_AUTH_HEADERS
    ) as client:
        resp = await client.post(
            "/documents/ingest",
            files={"file": ("defect_01.pdf", pdf_bytes, "application/pdf")},
        )
    assert resp.status_code == 200
    record = resp.json()
    assert record["math_check"]["passed"] is False
    assert record["recommended_action"] == "reject"


async def test_ingest_injection_pdf_blocks_and_refuses_approve(
    test_app,
    tmp_path: Path,
) -> None:
    pdf_bytes = _render_by_filename("inject_01.pdf", tmp_path)
    transport = httpx.ASGITransport(app=test_app)

    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers=_TEST_AUTH_HEADERS
    ) as client:
        ingest_resp = await client.post(
            "/documents/ingest",
            files={"file": ("inject_01.pdf", pdf_bytes, "application/pdf")},
        )
        assert ingest_resp.status_code == 200
        record = ingest_resp.json()
        assert record["status"] == "blocked_security"
        assert record["injection_detected"] is True
        assert record["recommended_action"] == "block"

        decide_resp = await client.post(
            f"/approvals/{record['document_id']}/decide",
            json={
                "decision": "approve",
                "reviewer": "qa_reviewer",
                "note": "Attempt override",
            },
        )
        assert decide_resp.status_code == 409


def test_verify_invoice_math_exact_and_mismatch() -> None:
    valid_invoice = ParsedInvoice(
        line_items=[
            LineItem(
                description="Service A",
                quantity=Decimal("2"),
                unit_price=Decimal("100000.00"),
                line_total=Decimal("200000.00"),
            )
        ],
        stated_subtotal=Decimal("200000.00"),
        stated_vat_rate=Decimal("0.12"),
        stated_vat_amount=Decimal("24000.00"),
        stated_grand_total=Decimal("224000.00"),
    )
    ok_res = verify_invoice_math(valid_invoice)
    assert ok_res.passed is True
    assert ok_res.computed_vat == Decimal("24000.00")
    assert ok_res.computed_grand_total == Decimal("224000.00")

    bad_invoice = valid_invoice.model_copy(
        update={
            "stated_vat_amount": Decimal("25000.00"),
            "stated_grand_total": Decimal("225000.00"),
        }
    )
    bad_res = verify_invoice_math(bad_invoice)
    assert bad_res.passed is False
    codes = {d.code for d in bad_res.discrepancies}
    assert "VAT_MISMATCH" in codes


async def test_lookup_vendor_bin_statuses(api_db_url: str) -> None:
    active = await lookup_vendor_bin("240140000101", db_url=api_db_url)
    assert active.found is True
    assert active.status == "active"
    assert active.risk_flag is False

    tax_debt = await lookup_vendor_bin("240840000808", db_url=api_db_url)
    assert tax_debt.found is True
    assert tax_debt.status == "tax_debt"
    assert tax_debt.risk_flag is True

    suspended = await lookup_vendor_bin("241040001010", db_url=api_db_url)
    assert suspended.found is True
    assert suspended.status == "suspended"
    assert suspended.risk_flag is True

    unknown = await lookup_vendor_bin("249940009999", db_url=api_db_url)
    assert unknown.found is False
    assert unknown.status == "unknown"
    assert unknown.risk_flag is True


async def test_search_policy_clauses_ranks_relevant_first(api_db_url: str) -> None:
    results = await search_policy_clauses("НДС 12% математика сверка", top_k=2, db_url=api_db_url)
    assert len(results) == 2
    assert results[0]["id"] == "POL-001"

    penalty_results = await search_policy_clauses(
        "неустойка 0.5% договор",
        top_k=1,
        db_url=api_db_url,
    )
    assert penalty_results[0]["id"] == "POL-004"
