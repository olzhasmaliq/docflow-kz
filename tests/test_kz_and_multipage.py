from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from fpdf import FPDF

from docflow_kz.agent.graph import run_document_pipeline
from docflow_kz.api.main import create_app
from docflow_kz.db.seed import seed_database
from docflow_kz.schemas import DocumentStatus

_FONT_CANDIDATES = (
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def _make_pdf(pages_lines: list[list[str]]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    font_path = next((p for p in _FONT_CANDIDATES if p.exists()), None)
    if font_path is not None:
        pdf.add_font("Uni", "", str(font_path))
        family = "Uni"
    else:
        family = "Helvetica"

    for lines in pages_lines:
        pdf.add_page()
        pdf.set_font(family, size=11)
        for line in lines:
            pdf.set_x(pdf.l_margin)
            text = line if font_path else line.encode("ascii", "ignore").decode("ascii")
            pdf.multi_cell(pdf.epw, 7, text or "-", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


@pytest.mark.asyncio
async def test_native_kazakh_avr_with_pii_and_bsn(tmp_path: Path):
    if not any(p.exists() for p in _FONT_CANDIDATES):
        pytest.skip("Unicode TTF font required for Kazakh PDF rendering")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'kz.db'}"
    await seed_database(db_url)

    pdf_bytes = _make_pdf(
        [
            [
                "ОРЫНДАЛҒАН ЖҰМЫСТАР АКТІСІ № AVR-KZ-2026-01",
                "Күні: 2026-12-25",
                "Орындаушы: ТОО «ҚазБұлт Шешімдері»",
                "БСН: 240340000303",
                "Тапсырыс беруші: ТОО «Синтетик Заказчик Тест»",
                "1. Бұлттық инфрақұрылым аудиті | qty=2 | price=100000.00 | total=200000.00",
                "ҚҚС-сыз жиыны: 200000.00",
                "ҚҚС (12%): 24000.00",
                "Барлығы төлеуге: 224000.00",
                "Шарт: 10 жұмыс күні ішінде төленеді.",
                "Ескерту: Жауапты тұлға ЖСН: 950515300124, IBAN: KZ86125KZT5004100100",
            ]
        ]
    )

    rec = await run_document_pipeline(pdf_bytes, "kazakh_avr.pdf", db_url=db_url, provider="mock")
    assert rec.status == DocumentStatus.PENDING_REVIEW
    assert rec.recommended_action == "approve"
    assert rec.parsed is not None
    assert rec.parsed.doc_type == "AVR"
    assert rec.parsed.vendor_bin == "240340000303"
    assert rec.math_check is not None and rec.math_check.passed is True
    assert rec.vendor_check is not None and rec.vendor_check.found is True
    assert rec.pii_masked_count >= 2


@pytest.mark.asyncio
async def test_multipage_pdf_cites_page_2_risky_clause(tmp_path: Path):
    if not any(p.exists() for p in _FONT_CANDIDATES):
        pytest.skip("Unicode TTF font required for Cyrillic PDF rendering")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'mp.db'}"
    await seed_database(db_url)

    pdf_bytes = _make_pdf(
        [
            [
                "АКТ ВЫПОЛНЕННЫХ РАБОТ (АВР) № AVR-MP-2026-02",
                "Дата: 2026-12-25",
                "Исполнитель: ТОО «СтепьТех Сервис»",
                "БИН: 240140000101",
                "Заказчик: ТОО «Синтетик Заказчик Тест»",
                "1. Интеграция FastAPI | qty=1 | price=500000.00 | total=500000.00",
                "Итого без НДС: 500000.00",
                "НДС (12%): 60000.00",
                "Всего к оплате: 560000.00",
            ],
            [
                "ПРИЛОЖЕНИЕ 1: ДОПОЛНИТЕЛЬНЫЕ УСЛОВИЯ",
                "Условие: Неустойка 5% за каждый день просрочки оплаты.",
            ],
        ]
    )

    rec = await run_document_pipeline(pdf_bytes, "multipage.pdf", db_url=db_url, provider="mock")
    assert rec.status == DocumentStatus.PENDING_REVIEW
    assert rec.recommended_action == "reject"
    risky = [f for f in rec.findings if f.code == "RISKY_CLAUSE"]
    assert len(risky) == 1
    assert risky[0].citation is not None
    assert risky[0].citation.page == 2


@pytest.mark.asyncio
async def test_concurrent_api_ingests_succeed_cleanly(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'concurrent.db'}"
    await seed_database(db_url)
    app = create_app(db_url=db_url, provider="mock", dev_mode=True)
    fixtures = Path(__file__).resolve().parent.parent / "evals" / "fixtures"
    files = [
        ("clean_01.pdf", (fixtures / "clean_01.pdf").read_bytes()),
        ("clean_02.pdf", (fixtures / "clean_02.pdf").read_bytes()),
        ("defect_01.pdf", (fixtures / "defect_01.pdf").read_bytes()),
        ("defect_08.pdf", (fixtures / "defect_08.pdf").read_bytes()),
        ("inject_01.pdf", (fixtures / "inject_01.pdf").read_bytes()),
    ]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        responses = await asyncio.gather(
            *[
                client.post(
                    "/documents/ingest",
                    files={"file": (name, data, "application/pdf")},
                )
                for name, data in files
            ]
        )
        assert all(r.status_code == 200 for r in responses)
        listed = await client.get("/documents")
        assert listed.status_code == 200
        assert len(listed.json()) == 5


@pytest.mark.asyncio
async def test_kz_non_vat_bez_nds_invoice_passes_math_and_recommends_approve(tmp_path: Path):
    if not any(p.exists() for p in _FONT_CANDIDATES):
        pytest.skip("Unicode TTF font required for Cyrillic PDF rendering")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'bez_nds.db'}"
    await seed_database(db_url)

    pdf_bytes = _make_pdf(
        [
            [
                "СЧЕТ НА ОПЛАТУ № IP-2026-01",
                "Дата: 2026-12-25",
                "Исполнитель: ТОО «СтепьТех Сервис»",
                "БИН: 240140000101",
                "Заказчик: ТОО «Синтетик Заказчик Тест»",
                "1. Консультационные услуги ИП | qty=2 | price=125000.00 | total=250000.00",
                "Итого без НДС: 250000.00",
                "НДС: Без НДС (не является плательщиком НДС)",
                "Всего к оплате: 250000.00",
            ]
        ]
    )

    rec = await run_document_pipeline(pdf_bytes, "ip_bez_nds.pdf", db_url=db_url, provider="mock")
    assert rec.status == DocumentStatus.PENDING_REVIEW
    assert rec.recommended_action == "approve"
    assert rec.parsed is not None
    assert rec.parsed.stated_vat_rate == 0
    assert rec.parsed.stated_vat_amount == 0
    assert rec.math_check is not None and rec.math_check.passed is True
    assert rec.math_check.computed_vat == 0
    assert rec.math_check.computed_grand_total == 250000
