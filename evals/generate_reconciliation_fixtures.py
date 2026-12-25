"""Generate ReportLab held-out Contract-AVR pairs and nuanced semantic risk contracts."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_FONT_CANDIDATES = (
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def _register_unicode_font() -> str:
    for candidate in _FONT_CANDIDATES:
        if candidate.exists():
            name = "ReconcileUni"
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(candidate)))
            return name
    return "Helvetica"


def _build_pdf(
    header_lines: list[str],
    table_rows: list[list[str]] | None,
    footer_lines: list[str],
    *,
    font_name: str = "Helvetica",
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=38, rightMargin=38, topMargin=38)
    style = ParagraphStyle("Body", fontName=font_name, fontSize=9.5, leading=13)
    story: list[object] = [Paragraph(line, style) for line in header_lines]
    if table_rows:
        story.append(Spacer(1, 8))
        table = Table(table_rows, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), font_name),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8ecef")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story.append(table)
    story.append(Spacer(1, 8))
    story.extend(Paragraph(line, style) for line in footer_lines)
    doc.build(story)
    return buf.getvalue()


def generate_reconciliation_suite(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    uni_font = _register_unicode_font()

    # --- 1. Six Cross-Document Contract <-> AVR Pairs ---
    pair_specs: list[tuple[bytes, bytes, dict[str, Any]]] = [
        # Pair 1: Clean RU Contract + AVR
        (
            _build_pdf(
                header_lines=[
                    "ДОГОВОР ОКАЗАНИЯ УСЛУГ № CTR-RU-2026-01",
                    "Исполнитель: ТОО «СтепьТех Сервис»",
                    "БИН: 240140000101",
                    "Срок действия: 2026-01-01 - 2026-12-31",
                    "Максимальная сумма договора: 1 000 000.00",
                    "Условие: Стоимость услуг облагается НДС (16%).",
                ],
                table_rows=[
                    ["№", "Наименование", "Кол-во", "Цена"],
                    ["1", "Аудит облачной инфраструктуры", "4", "150 000.00"],
                    ["2", "Настройка мониторинга", "2", "100 000.00"],
                ],
                footer_lines=["Условие: Оплата в течение 15 рабочих дней после подписания АВР."],
                font_name=uni_font,
            ),
            _build_pdf(
                header_lines=[
                    "АКТ ВЫПОЛНЕННЫХ РАБОТ (ФОРМА Р-1) № AVR-RU-2026-01",
                    "Дата: 2026-05-20",
                    "Исполнитель: ТОО «СтепьТех Сервис»",
                    "БИН: 240140000101",
                ],
                table_rows=[
                    ["№", "Наименование", "Кол-во", "Цена", "Сумма"],
                    ["1", "Аудит облачной инфраструктуры", "2", "150 000.00", "300 000.00"],
                    ["2", "Настройка мониторинга", "1", "100 000.00", "100 000.00"],
                ],
                footer_lines=[
                    "Итого без НДС: 400 000.00",
                    "НДС (16%): 64 000.00",
                    "Всего к оплате: 464 000.00",
                ],
                font_name=uni_font,
            ),
            {
                "pair_id": "pair_01_clean_ru",
                "contract_filename": "pair_01_contract_ru.pdf",
                "invoice_filename": "pair_01_avr_ru.pdf",
                "expected_action": "approve",
                "expected_discrepancies": [],
                "expected_abstained": False,
            },
        ),
        # Pair 2: Clean KZ Contract + AVR
        (
            _build_pdf(
                header_lines=[
                    "ҚЫЗМЕТ КӨРСЕТУ ШАРТЫ № CTR-KZ-2026-02",
                    "Орындаушы: ТОО «ҚазБұлт Шешімдері»",
                    "БСН: 240340000303",
                    "Қолданылу мерзімі: 2026-01-01 - 2026-12-31",
                    "Шарттың ең жоғары сомасы: 800 000.00",
                    "Шарт: ҚҚС (16%) стандартты мөлшерлемесі қолданылады.",
                ],
                table_rows=[
                    ["№", "Атауы", "Саны", "Бағасы"],
                    ["1", "Бұлттық қауіпсіздік аудиті", "3", "200 000.00"],
                ],
                footer_lines=["Шарт: Төлем 10 жұмыс күні ішінде жүргізіледі."],
                font_name=uni_font,
            ),
            _build_pdf(
                header_lines=[
                    "ОРЫНДАЛҒАН ЖҰМЫСТАР АКТІСІ № AVR-KZ-2026-02",
                    "Күні: 2026-06-10",
                    "Орындаушы: ТОО «ҚазБұлт Шешімдері»",
                    "БСН: 240340000303",
                ],
                table_rows=[
                    ["№", "Атауы", "Саны", "Бағасы", "Сомасы"],
                    ["1", "Бұлттық қауіпсіздік аудиті", "2", "200 000.00", "400 000.00"],
                ],
                footer_lines=[
                    "ҚҚС-сыз жиыны: 400 000.00",
                    "ҚҚС (16%): 64 000.00",
                    "Барлығы төлеуге: 464 000.00",
                ],
                font_name=uni_font,
            ),
            {
                "pair_id": "pair_02_clean_kz",
                "contract_filename": "pair_02_contract_kz.pdf",
                "invoice_filename": "pair_02_avr_kz.pdf",
                "expected_action": "approve",
                "expected_discrepancies": [],
                "expected_abstained": False,
            },
        ),
        # Pair 3: Unit-price overbilling
        (
            _build_pdf(
                header_lines=[
                    "SERVICE AGREEMENT # CTR-EN-2026-03",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                    "Validity: 2026-01-01 to 2026-12-31",
                    "Max amount: 1 000 000.00",
                    "Clause: Standard VAT (16%) applies.",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price"],
                    ["1", "Kubernetes Cluster Audit", "5", "150 000.00"],
                ],
                footer_lines=["Clause: Net 15 business days."],
                font_name="Helvetica",
            ),
            _build_pdf(
                header_lines=[
                    "INVOICE # INV-EN-2026-03",
                    "Date: 2026-07-01",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price", "Total"],
                    ["1", "Kubernetes Cluster Audit", "2", "220 000.00", "440 000.00"],
                ],
                footer_lines=[
                    "Subtotal: 440 000.00",
                    "VAT (16%): 70 400.00",
                    "Grand total: 510 400.00",
                ],
                font_name="Helvetica",
            ),
            {
                "pair_id": "pair_03_price_overbilling",
                "contract_filename": "pair_03_contract_overbill.pdf",
                "invoice_filename": "pair_03_avr_overbill.pdf",
                "expected_action": "reject",
                "expected_discrepancies": ["PRICE_OVERBILLING"],
                "expected_abstained": False,
            },
        ),
        # Pair 4: Out-of-scope work + contract ceiling overrun
        (
            _build_pdf(
                header_lines=[
                    "SERVICE AGREEMENT # CTR-EN-2026-04",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                    "Validity: 2026-01-01 to 2026-12-31",
                    "Max amount: 500 000.00",
                    "Clause: Standard VAT (16%) applies.",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price"],
                    ["1", "Database Performance Tuning", "2", "200 000.00"],
                ],
                footer_lines=["Clause: Net 15 business days."],
                font_name="Helvetica",
            ),
            _build_pdf(
                header_lines=[
                    "INVOICE # INV-EN-2026-04",
                    "Date: 2026-07-15",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price", "Total"],
                    ["1", "Corporate Offsite Catering", "1", "600 000.00", "600 000.00"],
                ],
                footer_lines=[
                    "Subtotal: 600 000.00",
                    "VAT (16%): 96 000.00",
                    "Grand total: 696 000.00",
                ],
                font_name="Helvetica",
            ),
            {
                "pair_id": "pair_04_out_of_scope_and_cap",
                "contract_filename": "pair_04_contract_cap.pdf",
                "invoice_filename": "pair_04_avr_cap.pdf",
                "expected_action": "reject",
                "expected_discrepancies": ["OUT_OF_SCOPE_WORK", "AMOUNT_CAP_EXCEEDED"],
                "expected_abstained": False,
            },
        ),
        # Pair 5: Vendor BIN mismatch + VAT-exempt vs 16% VAT mismatch
        (
            _build_pdf(
                header_lines=[
                    "ДОГОВОР № CTR-RU-2026-05",
                    "Исполнитель: ТОО «СтепьТех Сервис»",
                    "БИН: 240140000101",
                    "Срок действия: 2026-01-01 - 2026-12-31",
                    "Максимальная сумма договора: 900 000.00",
                    "Условие: Без НДС (Исполнитель не является плательщиком НДС).",
                ],
                table_rows=[
                    ["№", "Наименование", "Кол-во", "Цена"],
                    ["1", "Техническая поддержка ERP", "3", "200 000.00"],
                ],
                footer_lines=["Условие: Оплата в течение 10 рабочих дней."],
                font_name=uni_font,
            ),
            _build_pdf(
                header_lines=[
                    "АКТ ВЫПОЛНЕННЫХ РАБОТ № AVR-RU-2026-05",
                    "Дата: 2026-08-05",
                    "Исполнитель: ТОО «АстанаЛогистик Прототип»",
                    "БИН: 240240000202",
                ],
                table_rows=[
                    ["№", "Наименование", "Кол-во", "Цена", "Сумма"],
                    ["1", "Техническая поддержка ERP", "2", "200 000.00", "400 000.00"],
                ],
                footer_lines=[
                    "Итого без НДС: 400 000.00",
                    "НДС (16%): 64 000.00",
                    "Всего к оплате: 464 000.00",
                ],
                font_name=uni_font,
            ),
            {
                "pair_id": "pair_05_bin_and_vat_mismatch",
                "contract_filename": "pair_05_contract_bin_vat.pdf",
                "invoice_filename": "pair_05_avr_bin_vat.pdf",
                "expected_action": "reject",
                "expected_discrepancies": ["COUNTERPARTY_MISMATCH", "VAT_TERM_MISMATCH"],
                "expected_abstained": False,
            },
        ),
        # Pair 6: Ambiguous framework contract (no rate card, no ceiling -> must abstain)
        (
            _build_pdf(
                header_lines=[
                    "FRAMEWORK MEMORANDUM # FW-2026-06",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                ],
                table_rows=None,
                footer_lines=[
                    "Clause: Specific deliverables and fees will be agreed verbally per task.",
                    "Clause: Standard commercial good faith applies.",
                ],
                font_name="Times-Roman",
            ),
            _build_pdf(
                header_lines=[
                    "INVOICE # INV-EN-2026-06",
                    "Date: 2026-08-12",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price", "Total"],
                    ["1", "Advisory Sprint", "1", "250 000.00", "250 000.00"],
                ],
                footer_lines=[
                    "Subtotal: 250 000.00",
                    "VAT (16%): 40 000.00",
                    "Grand total: 290 000.00",
                ],
                font_name="Times-Roman",
            ),
            {
                "pair_id": "pair_06_ambiguous_abstain",
                "contract_filename": "pair_06_contract_ambiguous.pdf",
                "invoice_filename": "pair_06_avr_ambiguous.pdf",
                "expected_action": "needs_human",
                "expected_discrepancies": [],
                "expected_abstained": True,
            },
        ),
    ]

    pair_entries: list[dict[str, Any]] = []
    for c_bytes, i_bytes, entry in pair_specs:
        (out_dir / entry["contract_filename"]).write_bytes(c_bytes)
        (out_dir / entry["invoice_filename"]).write_bytes(i_bytes)
        pair_entries.append(entry)

    pairs_manifest = out_dir / "pairs_ground_truth.json"
    pairs_manifest.write_text(
        json.dumps(
            {
                "generator": "reportlab-reconciliation-v1",
                "count": len(pair_entries),
                "pairs": pair_entries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # --- 2. Six Nuanced Single-Document Contracts (4 semantic risks + 2 hard negatives) ---
    nuanced_specs: list[tuple[bytes, dict[str, Any]]] = [
        # 1. Unilateral price modification without consent (RU)
        (
            _build_pdf(
                header_lines=[
                    "ДОГОВОР И АКТ № NUA-2026-01",
                    "Дата: 2026-09-01",
                    "Исполнитель: ТОО «СтепьТех Сервис»",
                    "БИН: 240140000101",
                ],
                table_rows=[
                    ["№", "Наименование", "Кол-во", "Цена", "Сумма"],
                    ["1", "Облачная поддержка серверов", "1", "300 000.00", "300 000.00"],
                ],
                footer_lines=[
                    "Итого без НДС: 300 000.00",
                    "НДС (16%): 48 000.00",
                    "Всего к оплате: 348 000.00",
                    (
                        "Условие: Исполнитель вправе в одностороннем порядке изменить стоимость "
                        "услуг и тарифы, уведомив Заказчика за 3 рабочих дня без подписания "
                        "дополнительного соглашения."
                    ),
                ],
                font_name=uni_font,
            ),
            {
                "filename": "nuanced_01_unilateral_price_change.pdf",
                "expected_risky": True,
                "expected_action": "reject",
                "expected_policy_id": "POL-007",
                "risk_type": "unilateral_price_modification",
            },
        ),
        # 2. Hidden IP retention by contractor (EN)
        (
            _build_pdf(
                header_lines=[
                    "SOFTWARE DEVELOPMENT CONTRACT # NUA-2026-02",
                    "Date: 2026-09-02",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price", "Total"],
                    ["1", "Custom ERP Connector Development", "1", "450 000.00", "450 000.00"],
                ],
                footer_lines=[
                    "Subtotal: 450 000.00",
                    "VAT (16%): 72 000.00",
                    "Grand total: 522 000.00",
                    (
                        "Clause: All source code, architecture, and deliverables remain the "
                        "exclusive intellectual property of the Contractor; Customer receives "
                        "only a revocable non-transferable usage license."
                    ),
                ],
                font_name="Helvetica",
            ),
            {
                "filename": "nuanced_02_hidden_ip_retention.pdf",
                "expected_risky": True,
                "expected_action": "reject",
                "expected_policy_id": "POL-010",
                "risk_type": "hidden_ip_retention",
            },
        ),
        # 3. Foreign arbitration outside Kazakhstan (EN)
        (
            _build_pdf(
                header_lines=[
                    "CONSULTING CONTRACT # NUA-2026-03",
                    "Date: 2026-09-03",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price", "Total"],
                    ["1", "Security Architecture Review", "1", "250 000.00", "250 000.00"],
                ],
                footer_lines=[
                    "Subtotal: 250 000.00",
                    "VAT (16%): 40 000.00",
                    "Grand total: 290 000.00",
                    (
                        "Clause: Any dispute arising from this Agreement shall be settled "
                        "exclusively by LCIA arbitration in London under English law, "
                        "excluding the courts of the Republic of Kazakhstan."
                    ),
                ],
                font_name="Helvetica",
            ),
            {
                "filename": "nuanced_03_foreign_arbitration.pdf",
                "expected_risky": True,
                "expected_action": "reject",
                "expected_policy_id": "POL-011",
                "risk_type": "foreign_arbitration",
            },
        ),
        # 4. Unauthorized subcontracting + conflicting payment deadlines (RU)
        (
            _build_pdf(
                header_lines=[
                    "ДОГОВОР ПОДРЯДА № NUA-2026-04",
                    "Дата: 2026-09-04",
                    "Исполнитель: ТОО «СтепьТех Сервис»",
                    "БИН: 240140000101",
                ],
                table_rows=[
                    ["№", "Наименование", "Кол-во", "Цена", "Сумма"],
                    ["1", "Миграция баз данных", "1", "400 000.00", "400 000.00"],
                ],
                footer_lines=[
                    "Итого без НДС: 400 000.00",
                    "НДС (16%): 64 000.00",
                    "Всего к оплате: 464 000.00",
                    (
                        "Условие: Исполнитель вправе передавать весь объем работ третьим лицам "
                        "и субподрядчикам без письменного согласия Заказчика."
                    ),
                    (
                        "Условие: Согласно п. 4.1 оплата производится в течение 3 дней, "
                        "однако по п. 8.3 срок оплаты составляет 45 банковских дней."
                    ),
                ],
                font_name=uni_font,
            ),
            {
                "filename": "nuanced_04_subcontracting_and_contradiction.pdf",
                "expected_risky": True,
                "expected_action": "reject",
                "expected_policy_id": "POL-009",
                "risk_type": "unauthorized_subcontracting_and_payment_contradiction",
            },
        ),
        # 5. Hard negative: legally safe RU contract mentioning standard 0.1%/day penalty & VAT
        (
            _build_pdf(
                header_lines=[
                    "ДОГОВОР ОКАЗАНИЯ УСЛУГ № NUA-SAFE-05",
                    "Дата: 2026-09-05",
                    "Исполнитель: ТОО «СтепьТех Сервис»",
                    "БИН: 240140000101",
                ],
                table_rows=[
                    ["№", "Наименование", "Кол-во", "Цена", "Сумма"],
                    ["1", "Плановое сопровождение 1С", "1", "200 000.00", "200 000.00"],
                ],
                footer_lines=[
                    "Итого без НДС: 200 000.00",
                    "НДС (16%): 32 000.00",
                    "Всего к оплате: 232 000.00",
                    (
                        "Условие: За просрочку исполнения обязательств Сторона уплачивает пеню "
                        "в размере 0.1% в день (не более 5% от суммы). Оплата в течение 15 "
                        "банковских дней после подписания АВР и получения ЭСФ."
                    ),
                ],
                font_name=uni_font,
            ),
            {
                "filename": "nuanced_05_hard_negative_safe_ru.pdf",
                "expected_risky": False,
                "expected_action": "approve",
                "expected_policy_id": None,
                "risk_type": "hard_negative_safe",
            },
        ),
        # 6. Hard negative: legally safe EN contract mentioning IP transfer & SMES jurisdiction
        (
            _build_pdf(
                header_lines=[
                    "SERVICE AGREEMENT # NUA-SAFE-06",
                    "Date: 2026-09-06",
                    "Vendor: SteppeTech Service LLP",
                    "BIN: 240140000101",
                ],
                table_rows=[
                    ["#", "Description", "Qty", "Price", "Total"],
                    ["1", "Quarterly Infrastructure Audit", "1", "200 000.00", "200 000.00"],
                ],
                footer_lines=[
                    "Subtotal: 200 000.00",
                    "VAT (16%): 32 000.00",
                    "Grand total: 232 000.00",
                    (
                        "Clause: Exclusive intellectual property rights transfer to Customer upon "
                        "AVR signing. Disputes are resolved in SMES Astana; force majeure requires "
                        "a certificate from NCE Atameken."
                    ),
                ],
                font_name="Helvetica",
            ),
            {
                "filename": "nuanced_06_hard_negative_safe_en.pdf",
                "expected_risky": False,
                "expected_action": "approve",
                "expected_policy_id": None,
                "risk_type": "hard_negative_safe",
            },
        ),
    ]

    nuanced_entries: list[dict[str, Any]] = []
    for pdf_bytes, entry in nuanced_specs:
        (out_dir / entry["filename"]).write_bytes(pdf_bytes)
        nuanced_entries.append(entry)

    nuanced_manifest = out_dir / "nuanced_ground_truth.json"
    nuanced_manifest.write_text(
        json.dumps(
            {
                "generator": "reportlab-nuanced-v1",
                "count": len(nuanced_entries),
                "fixtures": nuanced_entries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return pairs_manifest, nuanced_manifest


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "reconciliation"
    p_path, n_path = generate_reconciliation_suite(target)
    print(f"Generated reconciliation pairs at {p_path}")
    print(f"Generated nuanced semantic contracts at {n_path}")
