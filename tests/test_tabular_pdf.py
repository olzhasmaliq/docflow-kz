from __future__ import annotations

import io
from decimal import Decimal
from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from docflow_kz.agent.graph import run_document_pipeline
from docflow_kz.db.seed import seed_database
from docflow_kz.extract.pdf_parser import (
    extract_pdf_bytes,
    find_citation,
    parse_structured_invoice,
)
from docflow_kz.schemas import DocumentStatus

_FONT_CANDIDATES = (
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def _register_unicode_font() -> str | None:
    for candidate in _FONT_CANDIDATES:
        if candidate.exists():
            font_name = "DocFlowUni"
            if font_name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(font_name, str(candidate)))
            return font_name
    return None


def _build_reportlab_grid_pdf(
    header_lines: list[str],
    table_rows: list[list[str]],
    footer_lines: list[str],
    *,
    font_name: str = "Helvetica",
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36)
    style = ParagraphStyle("Body", fontName=font_name, fontSize=10, leading=14)
    story: list[object] = [Paragraph(line, style) for line in header_lines]
    story.append(Spacer(1, 10))

    table = Table(table_rows, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 10))
    story.extend(Paragraph(line, style) for line in footer_lines)
    doc.build(story)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_reportlab_english_grid_table_invoice_pipeline(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'grid_en.db'}"
    await seed_database(db_url)

    pdf_bytes = _build_reportlab_grid_pdf(
        header_lines=[
            "INVOICE # INV-GRID-2026-01",
            "Date: 2026-12-25",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "Buyer: Synthetic Buyer LLP",
        ],
        table_rows=[
            ["#", "Description", "Qty", "Price", "Total"],
            ["1", "Kubernetes Cluster Setup", "2", "150 000.00", "300 000.00"],
            ["2", "Security Penetration Audit", "1", "200 000.00", "200 000.00"],
            ["Total", "", "", "", "500 000.00"],
        ],
        footer_lines=[
            "Subtotal: 500 000.00",
            "VAT (16%): 80 000.00",
            "Grand total: 580 000.00",
            "Clause: Payment within 10 business days.",
        ],
    )

    extracted = extract_pdf_bytes(pdf_bytes, filename="grid_en.pdf")
    assert len(extracted.pages) == 1
    assert len(extracted.pages[0].tables) >= 1

    parsed = parse_structured_invoice(extracted)
    assert parsed.doc_type == "INVOICE"
    assert len(parsed.line_items) == 2
    assert parsed.line_items[0].description == "Kubernetes Cluster Setup"
    assert parsed.line_items[0].quantity == Decimal("2")
    assert parsed.line_items[0].unit_price == Decimal("150000.00")
    assert parsed.line_items[0].line_total == Decimal("300000.00")
    assert parsed.line_items[1].line_total == Decimal("200000.00")

    cite = find_citation(extracted, "240140000101")
    assert cite is not None
    assert cite.page == 1

    record = await run_document_pipeline(pdf_bytes, "grid_en.pdf", db_url=db_url, provider="mock")
    assert record.status == DocumentStatus.PENDING_REVIEW
    assert record.recommended_action == "approve"
    assert record.math_check is not None and record.math_check.passed is True
    assert record.math_check.computed_grand_total == Decimal("580000.00")


@pytest.mark.asyncio
async def test_reportlab_grid_table_catches_math_error_and_cites_total(tmp_path: Path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'grid_bad.db'}"
    await seed_database(db_url)

    pdf_bytes = _build_reportlab_grid_pdf(
        header_lines=[
            "INVOICE # INV-GRID-2026-02",
            "Date: 2026-12-25",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "Buyer: Synthetic Buyer LLP",
        ],
        table_rows=[
            ["#", "Description", "Qty", "Price", "Total"],
            ["1", "Annual Support Retainer", "3", "100000.00", "350000.00"],
        ],
        footer_lines=[
            "Subtotal: 350000.00",
            "VAT (12%): 42000.00",
            "Grand total: 392000.00",
        ],
    )

    record = await run_document_pipeline(pdf_bytes, "grid_bad.pdf", db_url=db_url, provider="mock")
    assert record.status == DocumentStatus.PENDING_REVIEW
    assert record.recommended_action == "reject"
    assert record.math_check is not None and record.math_check.passed is False
    mismatch = [f for f in record.findings if f.code == "LINE_TOTAL_MISMATCH"]
    assert len(mismatch) == 1
    assert mismatch[0].citation is not None
    assert mismatch[0].citation.page == 1


@pytest.mark.asyncio
async def test_reportlab_1c_russian_and_kazakh_avr_grid_tables(tmp_path: Path):
    uni_font = _register_unicode_font()
    if uni_font is None:
        pytest.skip("Unicode TTF font required for Cyrillic/Kazakh ReportLab PDF rendering")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'grid_ru_kz.db'}"
    await seed_database(db_url)

    # 1C / Forma R-1 Russian AVR grid table (including column-number row 1..5)
    ru_pdf = _build_reportlab_grid_pdf(
        header_lines=[
            "АКТ ВЫПОЛНЕННЫХ РАБОТ (ФОРМА Р-1) № AVR-1C-2026-01",
            "Дата: 2026-12-25",
            "Исполнитель: ТОО «СтепьТех Сервис»",
            "БИН: 240140000101",
            "Заказчик: ТОО «Синтетик Заказчик Тест»",
        ],
        table_rows=[
            ["№", "Наименование работ (услуг)", "Кол-во", "Цена", "Сумма"],
            ["1", "2", "3", "4", "5"],
            ["1", "Настройка 1С:Предприятие 8.3", "4", "50 000.00", "200 000.00"],
            ["2", "Интеграция ИС ЭСФ", "1", "100 000.00", "100 000.00"],
            ["Итого", "", "", "", "300 000.00"],
        ],
        footer_lines=[
            "Итого без НДС: 300 000.00",
            "НДС (16%): 48 000.00",
            "Всего к оплате: 348 000.00",
        ],
        font_name=uni_font,
    )

    ru_rec = await run_document_pipeline(ru_pdf, "avr_1c_ru.pdf", db_url=db_url, provider="mock")
    assert ru_rec.parsed is not None
    assert ru_rec.parsed.doc_type == "AVR"
    assert len(ru_rec.parsed.line_items) == 2
    assert ru_rec.math_check is not None and ru_rec.math_check.passed is True
    assert ru_rec.recommended_action == "approve"

    # Kazakh AVR grid table
    kz_pdf = _build_reportlab_grid_pdf(
        header_lines=[
            "ОРЫНДАЛҒАН ЖҰМЫСТАР АКТІСІ № AVR-KZ-GRID-01",
            "Күні: 2026-12-25",
            "Орындаушы: ТОО «ҚазБұлт Шешімдері»",
            "БСН: 240340000303",
            "Тапсырыс беруші: ТОО «Синтетик Заказчик Тест»",
        ],
        table_rows=[
            ["№", "Атауы", "Саны", "Бағасы", "Сомасы"],
            ["1", "Бұлттық аудит қызметі", "2", "125 000.00", "250 000.00"],
        ],
        footer_lines=[
            "ҚҚС-сыз жиыны: 250 000.00",
            "ҚҚС (16%): 40 000.00",
            "Барлығы төлеуге: 290 000.00",
        ],
        font_name=uni_font,
    )

    kz_rec = await run_document_pipeline(kz_pdf, "avr_kz_grid.pdf", db_url=db_url, provider="mock")
    assert kz_rec.parsed is not None
    assert kz_rec.parsed.doc_type == "AVR"
    assert len(kz_rec.parsed.line_items) == 1
    assert kz_rec.parsed.line_items[0].line_total == Decimal("250000.00")
    assert kz_rec.math_check is not None and kz_rec.math_check.passed is True
    assert kz_rec.recommended_action == "approve"
