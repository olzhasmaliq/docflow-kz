from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from fpdf import FPDF

from docflow_kz.agent.graph import run_document_pipeline
from docflow_kz.db.seed import SYNTHETIC_POLICIES, SYNTHETIC_VENDORS, seed_database
from docflow_kz.extract.pdf_parser import extract_pdf_bytes, parse_structured_invoice
from docflow_kz.mcp_server.server import verify_invoice_math
from docflow_kz.schemas import DocumentStatus, LineItem, ParsedInvoice, Severity, VendorLookupResult
from docflow_kz.tax import (
    ESF_DEADLINE_RULES,
    LEGAL_RULE_REGISTRY,
    MRP_BY_YEAR,
    TAX_RULES_VERSION,
    compute_vat_breakdown,
    evaluate_kz_tax_rules,
    get_mrp,
    resolve_expected_vat_rate,
    resolve_turnover_date,
)


def _make_ascii_pdf(lines: list[str]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10.5)
    for line in lines:
        pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def test_legal_rule_registry_has_complete_metadata_and_urls() -> None:
    assert TAX_RULES_VERSION.startswith("kz-tax-2026")
    required_ids = {
        "KZ-TAX-2026-VAT-STANDARD",
        "KZ-TAX-2026-VAT-REDUCED-MED",
        "KZ-TAX-2026-VAT-REDUCED-MEDIA",
        "KZ-TAX-2026-VAT-ZERO",
        "KZ-TAX-2026-VAT-EXEMPT",
        "KZ-TAX-2026-TURNOVER-DATE",
        "KZ-TAX-2026-B2B-SNR-CIT",
        "KZ-PAY-1000-MRP-CASH",
        "KZ-TAX-2026-ESF-DEADLINE",
        "KZ-TAX-2026-NONRES-WHT",
        "KZ-TAX-2026-NONRES-REV-VAT",
        "KZ-TAX-2026-VAT-REG-THRESHOLD",
    }
    assert required_ids.issubset(LEGAL_RULE_REGISTRY.keys())
    for rule_id, rule in LEGAL_RULE_REGISTRY.items():
        assert rule.rule_id == rule_id
        assert rule.law_name
        assert rule.article
        assert rule.official_url.startswith("https://")
        assert rule.last_verified == date(2026, 12, 25)
        assert rule.scope

    # Confirm 34 seeded policies (POL-001..POL-034) and new supplier tax regimes
    policy_ids = {p["id"] for p in SYNTHETIC_POLICIES}
    assert {"POL-029", "POL-030", "POL-031", "POL-032", "POL-033", "POL-034"}.issubset(policy_ids)
    regimes = {v.get("tax_regime", "our_vat") for v in SYNTHETIC_VENDORS}
    assert {"our_vat", "our_non_vat", "snr_simplified", "non_resident"}.issubset(regimes)


def test_date_versioned_vat_rate_matrix_boundaries() -> None:
    # Standard VAT boundary: 2025-12-31 -> 12%, 2026-01-01 -> 16%
    assert resolve_expected_vat_rate("standard", date(2025, 12, 31)) == Decimal("0.12")
    assert resolve_expected_vat_rate("standard", date(2026, 1, 1)) == Decimal("0.16")

    # Reduced medical: 5% in 2026, 10% from 2027-01-01
    assert resolve_expected_vat_rate("reduced_medical", date(2026, 1, 1)) == Decimal("0.05")
    assert resolve_expected_vat_rate("reduced_medical", date(2026, 12, 31)) == Decimal("0.05")
    assert resolve_expected_vat_rate("reduced_medical", date(2027, 1, 1)) == Decimal("0.10")

    # Reduced print media: 10% from 2026-01-01
    assert resolve_expected_vat_rate("reduced_media", date(2026, 1, 1)) == Decimal("0.10")

    # Zero-rated and exempt always 0.00
    assert resolve_expected_vat_rate("zero_rated", date(2026, 6, 1)) == Decimal("0.00")
    assert resolve_expected_vat_rate("exempt", date(2026, 6, 1)) == Decimal("0.00")


def test_art_460_turnover_date_uses_act_signing_date_over_doc_date() -> None:
    # Compiled on 2025-12-31, but signed on 2026-01-05 -> 2026 turnover -> 16% VAT required!
    inv = ParsedInvoice(
        doc_date="2025-12-31",
        act_signing_date="2026-01-05",
        vat_regime="standard",
        stated_vat_rate=Decimal("0.12"),
        line_items=[
            LineItem(
                description="Audit",
                quantity=Decimal("1"),
                unit_price=Decimal("100000.00"),
                line_total=Decimal("100000.00"),
            )
        ],
        stated_subtotal=Decimal("100000.00"),
        stated_vat_amount=Decimal("12000.00"),
        stated_grand_total=Decimal("112000.00"),
    )
    t_date, source = resolve_turnover_date(inv)
    assert t_date == date(2026, 1, 5)
    assert source == "act_signing_date"

    math_res = verify_invoice_math(inv)
    assert math_res.passed is False
    outdated = [d for d in math_res.discrepancies if d.code == "VAT_RATE_OUTDATED"]
    assert len(outdated) == 1
    assert outdated[0].rule_id == "KZ-TAX-2026-VAT-STANDARD"
    assert outdated[0].metadata["turnover_date_source"] == "act_signing_date"

    # Pre-2026 signing date with 16% is also flagged as VAT_RATE_OUTDATED
    pre_inv = inv.model_copy(
        update={
            "act_signing_date": "2025-12-31",
            "stated_vat_rate": Decimal("0.16"),
            "stated_vat_amount": Decimal("16000.00"),
            "stated_grand_total": Decimal("116000.00"),
        }
    )
    pre_res = verify_invoice_math(pre_inv)
    assert pre_res.passed is False
    assert any(d.code == "VAT_RATE_OUTDATED" for d in pre_res.discrepancies)


def test_vat_inclusive_16_116_and_12_112_math() -> None:
    sub_16, vat_16, grand_16 = compute_vat_breakdown(
        Decimal("116000.00"), Decimal("0.16"), vat_inclusive=True
    )
    assert (sub_16, vat_16, grand_16) == (
        Decimal("100000.00"),
        Decimal("16000.00"),
        Decimal("116000.00"),
    )

    sub_12, vat_12, grand_12 = compute_vat_breakdown(
        Decimal("112000.00"), Decimal("0.12"), vat_inclusive=True
    )
    assert (sub_12, vat_12, grand_12) == (
        Decimal("100000.00"),
        Decimal("12000.00"),
        Decimal("112000.00"),
    )

    # End-to-end PDF parsing of VAT-inclusive invoice
    pdf = _make_ascii_pdf(
        [
            "INVOICE # INV-INCL-2026-01",
            "Act signing date: 2026-02-15",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "1. Consulting package | qty=1 | price=116000.00 | total=116000.00",
            "VAT (16%) (incl. VAT): 16000.00",
            "Grand total (VAT inclusive): 116000.00",
        ]
    )
    parsed = parse_structured_invoice(extract_pdf_bytes(pdf, "incl.pdf"))
    assert parsed.vat_inclusive is True
    assert parsed.act_signing_date == "2026-02-15"
    math_res = verify_invoice_math(parsed)
    assert math_res.passed is True
    assert math_res.computed_subtotal == Decimal("100000.00")
    assert math_res.computed_vat == Decimal("16000.00")
    assert math_res.computed_grand_total == Decimal("116000.00")


def test_zero_rated_from_non_vat_supplier_is_invalid_and_medical_warns() -> None:
    non_vat_vendor = VendorLookupResult(
        bin="241140001111",
        found=True,
        legal_name="IP Test",
        status="active",
        risk_flag=False,
        tax_regime="snr_simplified",
        entity_type="ip",
    )
    inv_zero = ParsedInvoice(
        doc_date="2026-03-01",
        vat_regime="zero_rated",
        stated_vat_rate=Decimal("0"),
        stated_grand_total=Decimal("100000.00"),
    )
    findings = evaluate_kz_tax_rules(inv_zero, vendor=non_vat_vendor)
    codes = {f.code for f in findings}
    assert "VAT_REGIME_INVALID" in codes
    invalid = next(f for f in findings if f.code == "VAT_REGIME_INVALID")
    assert invalid.severity == Severity.CRITICAL
    assert invalid.rule_id == "KZ-TAX-2026-VAT-ZERO"

    # Reduced medical 5% emits WARNING REDUCED_VAT_ELIGIBILITY_CHECK (never blind approve)
    med_vendor = VendorLookupResult(
        bin="241240001212",
        found=True,
        legal_name="KazMedPharm",
        status="active",
        risk_flag=False,
        tax_regime="our_vat",
        entity_type="too",
    )
    inv_med = ParsedInvoice(
        doc_date="2026-04-10",
        vat_regime="reduced_medical",
        stated_vat_rate=Decimal("0.05"),
        stated_grand_total=Decimal("105000.00"),
    )
    med_findings = evaluate_kz_tax_rules(inv_med, vendor=med_vendor)
    med_warn = [f for f in med_findings if f.code == "REDUCED_VAT_ELIGIBILITY_CHECK"]
    assert len(med_warn) == 1
    assert med_warn[0].severity == Severity.WARNING
    assert med_warn[0].rule_id == "KZ-TAX-2026-VAT-REDUCED-MED"


def test_art_286_b2b_snr_cit_disallowance_separates_expense_and_estimated_cit() -> None:
    snr_vendor = VendorLookupResult(
        bin="241140001111",
        found=True,
        legal_name="IP Seifullin",
        status="active",
        risk_flag=False,
        tax_regime="snr_simplified",
        entity_type="ip",
    )
    inv_2026 = ParsedInvoice(
        act_signing_date="2026-02-01",
        vat_regime="exempt",
        buyer_tax_regime="our_vat",
        stated_grand_total=Decimal("1000000.00"),
    )
    findings = evaluate_kz_tax_rules(inv_2026, vendor=snr_vendor)
    cit = [f for f in findings if f.code == "B2B_SNR_NON_DEDUCTIBLE_CIT"]
    assert len(cit) == 1
    assert cit[0].severity == Severity.WARNING
    assert cit[0].rule_id == "KZ-TAX-2026-B2B-SNR-CIT"
    assert cit[0].metadata["non_deductible_expense_kzt"] == "1000000.00"
    assert cit[0].metadata["estimated_cit_impact_kzt"] == "200000.00"
    assert cit[0].metadata["policy_id"] == "POL-030"

    # Pre-2026 turnover does NOT trigger Art. 286(1)(16)
    inv_2025 = inv_2026.model_copy(update={"act_signing_date": "2025-12-31"})
    findings_2025 = evaluate_kz_tax_rules(inv_2025, vendor=snr_vendor)
    assert not any(f.code == "B2B_SNR_NON_DEDUCTIBLE_CIT" for f in findings_2025)


def test_1000_mrp_cash_limit_keyed_strictly_by_payment_date() -> None:
    assert MRP_BY_YEAR[2025] == Decimal("3932")
    assert MRP_BY_YEAR[2026] == Decimal("4325")
    assert get_mrp(date(2025, 12, 31)) == Decimal("3932")
    assert get_mrp(date(2026, 1, 1)) == Decimal("4325")

    too_vendor = VendorLookupResult(
        bin="240140000101",
        found=True,
        legal_name="SteppeTech LLP",
        status="active",
        risk_flag=False,
        tax_regime="our_vat",
        entity_type="too",
    )
    # 4,100,000 KZT cash:
    # - In 2025 (> 3,932,000 KZT) -> VIOLATION!
    # - In 2026 (<= 4,325,000 KZT) -> OK!
    inv_pay_2025 = ParsedInvoice(
        doc_date="2026-01-10",
        payment_date="2025-12-28",
        payment_method="cash",
        buyer_entity_type="too",
        stated_grand_total=Decimal("4100000.00"),
    )
    f_2025 = evaluate_kz_tax_rules(inv_pay_2025, vendor=too_vendor)
    cash_v = [f for f in f_2025 if f.code == "CASH_LIMIT_1000_MRP_VIOLATION"]
    assert len(cash_v) == 1
    assert cash_v[0].severity == Severity.CRITICAL
    assert cash_v[0].rule_id == "KZ-PAY-1000-MRP-CASH"
    assert cash_v[0].metadata["mrp_date_source"] == "payment_date"
    assert cash_v[0].metadata["cash_limit_kzt"] == "3932000.00"

    inv_pay_2026 = inv_pay_2025.model_copy(update={"payment_date": "2026-01-15"})
    f_2026 = evaluate_kz_tax_rules(inv_pay_2026, vendor=too_vendor)
    assert not any(f.code == "CASH_LIMIT_1000_MRP_VIOLATION" for f in f_2026)

    # 4,500,000 KZT cash in 2026 (> 4,325,000 KZT) -> VIOLATION!
    inv_pay_2026_over = inv_pay_2026.model_copy(
        update={"stated_grand_total": Decimal("4500000.00")}
    )
    f_2026_over = evaluate_kz_tax_rules(inv_pay_2026_over, vendor=too_vendor)
    assert any(f.code == "CASH_LIMIT_1000_MRP_VIOLATION" for f in f_2026_over)


def test_esf_deadline_rules_by_operation_type_and_before_turnover() -> None:
    assert set(ESF_DEADLINE_RULES.keys()) == {
        "standard_services",
        "utilities_comms_rail",
        "non_resident_reverse_vat",
        "export_goods",
    }

    # ESF strictly before turnover date -> CRITICAL ESF_BEFORE_TURNOVER_DATE
    early = ParsedInvoice(
        act_signing_date="2026-03-10",
        esf_date="2026-03-09",
        operation_type="standard_services",
        stated_grand_total=Decimal("100000.00"),
    )
    assert any(f.code == "ESF_BEFORE_TURNOVER_DATE" for f in evaluate_kz_tax_rules(early))

    # Standard services: 16 calendar days -> ESF_DEADLINE_15D_EXCEEDED
    late_std = ParsedInvoice(
        act_signing_date="2026-03-01",
        esf_date="2026-03-17",
        operation_type="standard_services",
        stated_grand_total=Decimal("100000.00"),
    )
    assert any(f.code == "ESF_DEADLINE_15D_EXCEEDED" for f in evaluate_kz_tax_rules(late_std))

    # Utilities/comms/rail: 20th of next month (2026-03-01 -> 2026-04-20 ok, 2026-04-21 late)
    util_ok = ParsedInvoice(
        act_signing_date="2026-03-01",
        esf_date="2026-04-18",
        operation_type="utilities_comms_rail",
        stated_grand_total=Decimal("100000.00"),
    )
    assert not any("ESF_DEADLINE" in f.code for f in evaluate_kz_tax_rules(util_ok))

    util_late = util_ok.model_copy(update={"esf_date": "2026-04-21"})
    assert any(f.code == "ESF_DEADLINE_EXCEEDED" for f in evaluate_kz_tax_rules(util_late))

    # Export goods: 18 days does NOT fire ESF_DEADLINE_15D_EXCEEDED
    export_ok = ParsedInvoice(
        act_signing_date="2026-03-01",
        esf_date="2026-03-19",
        operation_type="export_goods",
        stated_grand_total=Decimal("100000.00"),
    )
    assert not any("ESF_DEADLINE" in f.code for f in evaluate_kz_tax_rules(export_ok))

    # Non-resident reverse VAT: 5 calendar days after payment_date
    nr_late = ParsedInvoice(
        act_signing_date="2026-03-01",
        payment_date="2026-03-10",
        esf_date="2026-03-16",
        operation_type="non_resident_reverse_vat",
        stated_grand_total=Decimal("100000.00"),
    )
    assert any(f.code == "ESF_DEADLINE_EXCEEDED" for f in evaluate_kz_tax_rules(nr_late))


def test_non_resident_wht_and_reverse_vat_evaluated_separately() -> None:
    nr_vendor = VendorLookupResult(
        bin="241440001414",
        found=True,
        legal_name="EuroCloud Consulting GmbH",
        status="active",
        risk_flag=False,
        tax_regime="non_resident",
        entity_type="non_resident",
    )
    # Royalty in KZ without residency cert -> 15% WHT WARNING + 16% Reverse VAT WARNING
    inv = ParsedInvoice(
        act_signing_date="2026-05-01",
        income_type="royalty_software",
        place_of_supply_in_kz=True,
        has_residency_certificate=False,
        buyer_tax_regime="our_vat",
        stated_grand_total=Decimal("1000000.00"),
    )
    findings = evaluate_kz_tax_rules(inv, vendor=nr_vendor)
    wht = next(f for f in findings if f.code == "NON_RESIDENT_WHT_CHECK")
    rev = next(f for f in findings if f.code == "NON_RESIDENT_REVERSE_VAT_16")
    assert wht.severity == Severity.WARNING
    assert wht.metadata["statutory_wht_rate"] == "0.15"
    assert wht.metadata["estimated_statutory_wht_kzt"] == "150000.00"
    assert rev.severity == Severity.WARNING
    assert rev.metadata["reverse_vat_rate"] == "0.16"
    assert rev.metadata["estimated_reverse_vat_kzt"] == "160000.00"

    # Place of supply outside KZ + residency certificate -> WHT INFO only, NO reverse VAT
    inv_outside = inv.model_copy(
        update={"place_of_supply_in_kz": False, "has_residency_certificate": True}
    )
    findings_out = evaluate_kz_tax_rules(inv_outside, vendor=nr_vendor)
    wht_out = next(f for f in findings_out if f.code == "NON_RESIDENT_WHT_CHECK")
    assert wht_out.severity == Severity.INFO
    assert not any(f.code == "NON_RESIDENT_REVERSE_VAT_16" for f in findings_out)


@pytest.mark.asyncio
async def test_pipeline_end_to_end_2026_vat_and_snr_cit_warning(tmp_path: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'vat2026.db'}"
    await seed_database(db_url)

    # 1. Standard 2026 AVR with 16% VAT -> approve
    pdf_ok = _make_ascii_pdf(
        [
            "INVOICE # INV-2026-OK",
            "Act signing date: 2026-03-15",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "Buyer: Synthetic Buyer LLP",
            "1. Cloud audit | qty=1 | price=100000.00 | total=100000.00",
            "Subtotal: 100000.00",
            "VAT (16%): 16000.00",
            "Grand total: 116000.00",
        ]
    )
    rec_ok = await run_document_pipeline(pdf_ok, "ok_2026.pdf", db_url=db_url, provider="mock")
    assert rec_ok.status == DocumentStatus.PENDING_REVIEW
    assert rec_ok.recommended_action == "approve"
    assert rec_ok.math_check is not None and rec_ok.math_check.passed is True

    # 2. 2026 AVR erroneously using 12% VAT -> reject with VAT_RATE_OUTDATED
    pdf_old = _make_ascii_pdf(
        [
            "INVOICE # INV-2026-OLD12",
            "Act signing date: 2026-03-15",
            "Vendor: SteppeTech Service LLP",
            "BIN: 240140000101",
            "Buyer: Synthetic Buyer LLP",
            "1. Cloud audit | qty=1 | price=100000.00 | total=100000.00",
            "Subtotal: 100000.00",
            "VAT (12%): 12000.00",
            "Grand total: 112000.00",
        ]
    )
    rec_old = await run_document_pipeline(pdf_old, "old12_2026.pdf", db_url=db_url, provider="mock")
    assert rec_old.recommended_action == "reject"
    assert any(f.code == "VAT_RATE_OUTDATED" for f in rec_old.findings)

    # 3. 2026 SNR vendor (BIN 241140001111) Without VAT -> emits B2B_SNR_NON_DEDUCTIBLE_CIT WARNING
    pdf_snr = _make_ascii_pdf(
        [
            "INVOICE # INV-2026-SNR",
            "Act signing date: 2026-04-01",
            "Vendor: IP Seifullin Consulting",
            "BIN: 241140001111",
            "Buyer: Synthetic Buyer LLP",
            "1. Consulting | qty=1 | price=500000.00 | total=500000.00",
            "Subtotal: 500000.00",
            "VAT: Without VAT",
            "Grand total: 500000.00",
        ]
    )
    rec_snr = await run_document_pipeline(pdf_snr, "snr_2026.pdf", db_url=db_url, provider="mock")
    cit_findings = [f for f in rec_snr.findings if f.code == "B2B_SNR_NON_DEDUCTIBLE_CIT"]
    assert len(cit_findings) == 1
    assert cit_findings[0].metadata["non_deductible_expense_kzt"] == "500000.00"
    assert cit_findings[0].metadata["estimated_cit_impact_kzt"] == "100000.00"
