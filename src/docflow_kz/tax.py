from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from docflow_kz.schemas import Finding, ParsedInvoice, Severity, VendorLookupResult

TAX_RULES_VERSION = "kz-tax-2026.1"
MONEY_QUANT = Decimal("0.01")
VAT_2026_EFFECTIVE_DATE = date(2026, 1, 1)
VAT_MEDICAL_2027_EFFECTIVE_DATE = date(2027, 1, 1)
DEFAULT_OUR_CIT_RATE = Decimal("0.20")
CASH_LIMIT_MRP_MULTIPLIER = Decimal("1000")
VAT_THRESHOLD_MRP_MULTIPLIER = Decimal("10000")

MRP_BY_YEAR: dict[int, Decimal] = {
    2024: Decimal("3692"),
    2025: Decimal("3932"),
    2026: Decimal("4325"),
}


@dataclass(frozen=True)
class LegalRule:
    rule_id: str
    law_name: str
    article: str
    paragraph: str
    official_url: str
    effective_from: date
    effective_to: date | None
    last_verified: date
    scope: str
    exceptions: tuple[str, ...] = ()

    @property
    def citation_label(self) -> str:
        para = f", {self.paragraph}" if self.paragraph else ""
        return f"{self.law_name}, {self.article}{para}"


LEGAL_RULE_REGISTRY: dict[str, LegalRule] = {
    "KZ-TAX-2026-VAT-STANDARD": LegalRule(
        rule_id="KZ-TAX-2026-VAT-STANDARD",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 503",
        paragraph="para. 1",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Standard VAT rate increased from 12% (2009-2025) to 16% on turnovers from 2026-01-01."
        ),
        exceptions=(
            "Pre-2026 turnovers (<= 2025-12-31) remain subject to 12% under prior Tax Code.",
            "Reduced (5%/10%), zero-rated (0%), and exempt turnovers follow specific articles.",
        ),
    ),
    "KZ-TAX-2026-VAT-REDUCED-MED": LegalRule(
        rule_id="KZ-TAX-2026-VAT-REDUCED-MED",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 503",
        paragraph="para. 2",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Reduced VAT rate of 5% (2026-01-01..2026-12-31) and 10% (from 2027-01-01) "
            "for eligible licensed pharmaceuticals, medical devices, and healthcare services."
        ),
        exceptions=(
            "Applies ONLY to Ministry of Health registered/licensed medical goods and services.",
            "Non-licensed wellness, cosmetics, and general equipment are taxed at standard 16%.",
            "Guaranteed free medical care (GOBMP/OSMS) exemptions apply separately.",
        ),
    ),
    "KZ-TAX-2026-VAT-REDUCED-MEDIA": LegalRule(
        rule_id="KZ-TAX-2026-VAT-REDUCED-MEDIA",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 503",
        paragraph="para. 3",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope="Reduced VAT rate of 10% for sales of domestic periodical print publications.",
        exceptions=(
            "Digital-only advertising, non-periodical books, and commercial printing are excluded.",
        ),
    ),
    "KZ-TAX-2026-VAT-ZERO": LegalRule(
        rule_id="KZ-TAX-2026-VAT-ZERO",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 504",
        paragraph="para. 1-2",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "0% VAT rate applies ONLY to VAT-registered payers on qualifying export of goods "
            "and international transportation with documentary confirmation."
        ),
        exceptions=(
            "Non-VAT payers (snr_simplified, our_non_vat) cannot issue 0% VAT; "
            "they must issue 'Без НДС'.",
        ),
    ),
    "KZ-TAX-2026-VAT-EXEMPT": LegalRule(
        rule_id="KZ-TAX-2026-VAT-EXEMPT",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 474",
        paragraph="para. 1",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "VAT-exempt turnover ('Без НДС' / 'ҚҚС-сыз') or supply by a non-VAT supplier."
        ),
        exceptions=(
            "Input VAT on exempt purchases is non-creditable; "
            "supplier cannot simultaneously charge VAT.",
        ),
    ),
    "KZ-TAX-2026-TURNOVER-DATE": LegalRule(
        rule_id="KZ-TAX-2026-TURNOVER-DATE",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 460",
        paragraph="para. 1-3",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Date of taxable turnover for works and services is the AVR signing/completion date "
            "(дата подписания АВР), NOT the contract date or advance payment date."
        ),
        exceptions=(
            "2025 advance payment or 2025 contract date does NOT freeze 12% VAT for a 2026 AVR.",
            "Fallback to document compilation date occurs only when signing date is absent.",
        ),
    ),
    "KZ-TAX-2026-B2B-SNR-CIT": LegalRule(
        rule_id="KZ-TAX-2026-B2B-SNR-CIT",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 286",
        paragraph="para. 1, subpara. 16",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "B2B expenses incurred by a general-regime (ОУР) buyer from a supplier operating "
            "under the simplified declaration special tax regime (СНР) are non-deductible for CIT."
        ),
        exceptions=(
            "Applies to turnovers from 2026-01-01 onwards; actual CIT cash impact depends on "
            "the buyer's taxable profit position and applicable statutory CIT rate (default 20%).",
        ),
    ),
    "KZ-PAY-1000-MRP-CASH": LegalRule(
        rule_id="KZ-PAY-1000-MRP-CASH",
        law_name="Law of the RK on Payments and Payment Systems No. 11-VI & CoAP RK",
        article="Art. 25 (Payments) / Art. 266 (CoAP)",
        paragraph="para. 9",
        official_url="https://adilet.zan.kz/rus/docs/Z1600000011",
        effective_from=date(2016, 7, 26),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Cash payments exceeding 1,000 MRP across the entire deal between legal entities "
            "(ТОО ↔ ТОО) or involving VAT-registered individual entrepreneurs are prohibited."
        ),
        exceptions=(
            "MRP is determined strictly on the payment date (2025: 3,932 KZT; 2026: 4,325 KZT).",
            "Splitting a single contract into multiple cash receipts does not bypass 1,000 MRP.",
            "Does not apply when neither party is a legal entity and neither is a VAT payer.",
        ),
    ),
    "KZ-TAX-2026-ESF-DEADLINE": LegalRule(
        rule_id="KZ-TAX-2026-ESF-DEADLINE",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 492 / Art. 493",
        paragraph="para. 1-4",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Electronic invoice (ЭСФ) issuance deadlines depend on operation type: 15 calendar "
            "days for standard services (no weekend rollover), 20th of next month for utilities/"
            "comms/rail, 5 calendar days after VAT budget payment for non-resident reverse VAT."
        ),
        exceptions=(
            "Export of goods follows the special export ESF schedule (not the 15-day rule).",
            "Issuing an ESF strictly before the turnover date is prohibited.",
        ),
    ),
    "KZ-TAX-2026-NONRES-WHT": LegalRule(
        rule_id="KZ-TAX-2026-NONRES-WHT",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 644 / Art. 646",
        paragraph="para. 1",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Withholding tax (КПН у источника выплаты) on KZ-source income paid to non-residents: "
            "20% services, 15% royalties/software, 5% international transport."
        ),
        exceptions=(
            "May be reduced/exempt under an applicable Double Taxation Treaty (DTT) ONLY with "
            "a valid apostilled tax residency certificate and beneficial ownership confirmation.",
        ),
    ),
    "KZ-TAX-2026-NONRES-REV-VAT": LegalRule(
        rule_id="KZ-TAX-2026-NONRES-REV-VAT",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 458 / Art. 492",
        paragraph="para. 1-2",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Reverse-charge VAT (НДС за нерезидента) at 16% (2026+) on gross amount including WHT "
            "when place of supply is Kazakhstan and buyer is a VAT payer; self-ESF within 5 "
            "calendar days after budget payment."
        ),
        exceptions=(
            "Does not apply if place of supply is outside Kazakhstan or buyer is not a VAT payer.",
        ),
    ),
    "KZ-TAX-2026-VAT-REG-THRESHOLD": LegalRule(
        rule_id="KZ-TAX-2026-VAT-REG-THRESHOLD",
        law_name="Tax Code of the Republic of Kazakhstan (2026)",
        article="Art. 99",
        paragraph="para. 1-4",
        official_url="https://adilet.zan.kz/rus/docs/K2500000214",
        effective_from=date(2026, 1, 1),
        effective_to=None,
        last_verified=date(2026, 12, 25),
        scope=(
            "Mandatory VAT registration threshold lowered to 10,000 MRP (43,250,000 KZT in 2026) "
            "per calendar year for general-regime non-VAT suppliers."
        ),
        exceptions=(
            "Exempt turnovers and SNR simplified turnovers outside OУР threshold rules "
            "are tracked separately.",
        ),
    ),
}


ESF_DEADLINE_RULES: dict[str, dict[str, Any]] = {
    "standard_services": {
        "mode": "calendar_days_after_turnover",
        "days": 15,
        "weekend_rollover": False,
        "rule_id": "KZ-TAX-2026-ESF-DEADLINE",
        "policy_id": "POL-032",
    },
    "utilities_comms_rail": {
        "mode": "day_of_following_month",
        "day": 20,
        "weekend_rollover": False,
        "rule_id": "KZ-TAX-2026-ESF-DEADLINE",
        "policy_id": "POL-032",
    },
    "non_resident_reverse_vat": {
        "mode": "calendar_days_after_payment",
        "days": 5,
        "weekend_rollover": False,
        "rule_id": "KZ-TAX-2026-ESF-DEADLINE",
        "policy_id": "POL-032",
    },
    "export_goods": {
        "mode": "export_special",
        "days": 20,
        "weekend_rollover": False,
        "rule_id": "KZ-TAX-2026-ESF-DEADLINE",
        "policy_id": "POL-032",
    },
}


NON_RESIDENT_WHT_RATES: dict[str, Decimal] = {
    "services_in_kz": Decimal("0.20"),
    "royalty_software": Decimal("0.15"),
    "international_transport": Decimal("0.05"),
    "other": Decimal("0.20"),
}


def round_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def parse_kz_date(raw: str | None) -> date | None:
    """Parse ISO YYYY-MM-DD or KZ DD.MM.YYYY date strings safely."""
    if not raw:
        return None
    cleaned = raw.strip()
    if "-" in cleaned:
        parts = cleaned.split("-")
        if len(parts) == 3:
            try:
                return date(int(parts[0]), int(parts[1]), int(parts[2]))
            except ValueError:
                return None
    if "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) == 3:
            try:
                return date(int(parts[2]), int(parts[1]), int(parts[0]))
            except ValueError:
                return None
    return None


def get_mrp(target_date: date | None) -> Decimal:
    """Return the official Monthly Calculation Index (МРП) for the target date's year."""
    year = target_date.year if target_date is not None else 2026
    if year in MRP_BY_YEAR:
        return MRP_BY_YEAR[year]
    if year < min(MRP_BY_YEAR):
        return MRP_BY_YEAR[min(MRP_BY_YEAR)]
    return MRP_BY_YEAR[max(MRP_BY_YEAR)]


def resolve_turnover_date(parsed: ParsedInvoice) -> tuple[date | None, str]:
    """Resolve legally significant turnover date per Art. 460 KZ Tax Code 2026."""
    signing = parse_kz_date(parsed.act_signing_date)
    if signing is not None:
        return signing, "act_signing_date"
    compiled = parse_kz_date(parsed.doc_date)
    if compiled is not None:
        return compiled, "doc_date_fallback"
    return None, "missing"


def resolve_expected_vat_rate(
    vat_regime: str,
    turnover_date: date | None,
    *,
    fallback_rate: Decimal | None = None,
) -> Decimal:
    """Return the legally applicable KZ VAT rate as Decimal for (vat_regime, turnover_date)."""
    regime = (vat_regime or "unknown").strip().lower()
    if regime in {"exempt", "zero_rated"}:
        return Decimal("0.00")

    if regime == "reduced_medical":
        if turnover_date is not None and turnover_date < VAT_2026_EFFECTIVE_DATE:
            return Decimal("0.00")
        if turnover_date is not None and turnover_date >= VAT_MEDICAL_2027_EFFECTIVE_DATE:
            return Decimal("0.10")
        return Decimal("0.05")

    if regime == "reduced_media":
        if turnover_date is not None and turnover_date < VAT_2026_EFFECTIVE_DATE:
            return Decimal("0.12")
        return Decimal("0.10")

    # Standard or unknown regime: date-versioned (0.12 pre-2026, 0.16 from 2026-01-01)
    if turnover_date is not None:
        if turnover_date >= VAT_2026_EFFECTIVE_DATE:
            return Decimal("0.16")
        return Decimal("0.12")

    return fallback_rate if fallback_rate is not None else Decimal("0.16")


def compute_vat_breakdown(
    amount: Decimal,
    vat_rate: Decimal,
    *,
    vat_inclusive: bool = False,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute (subtotal, vat, grand_total) with ROUND_HALF_UP for exclusive or inclusive VAT."""
    if vat_inclusive:
        grand_total = round_money(amount)
        if vat_rate > Decimal("0"):
            vat = round_money(grand_total * vat_rate / (Decimal("1") + vat_rate))
        else:
            vat = Decimal("0.00")
        subtotal = round_money(grand_total - vat)
        return subtotal, vat, grand_total

    subtotal = round_money(amount)
    vat = round_money(subtotal * vat_rate)
    grand_total = round_money(subtotal + vat)
    return subtotal, vat, grand_total


def check_vat_rate_for_date(parsed: ParsedInvoice) -> Finding | None:
    """Flag VAT_RATE_OUTDATED when stated VAT % conflicts with the date-versioned KZ Tax Code."""
    turnover_date, date_source = resolve_turnover_date(parsed)
    if turnover_date is None or parsed.stated_vat_rate is None:
        return None
    if parsed.vat_regime in {"exempt", "zero_rated"}:
        return None

    expected = resolve_expected_vat_rate(parsed.vat_regime, turnover_date)
    stated = parsed.stated_vat_rate
    if stated == expected:
        return None

    if parsed.vat_regime == "reduced_medical":
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-REDUCED-MED"]
    elif parsed.vat_regime == "reduced_media":
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-REDUCED-MEDIA"]
    else:
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-STANDARD"]

    date_rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-TURNOVER-DATE"]
    return Finding(
        code="VAT_RATE_OUTDATED",
        severity=Severity.CRITICAL,
        message=(
            f"Stated VAT rate {stated * 100:.0f}% is invalid for turnover date "
            f"{turnover_date.isoformat()} ({date_source}) under regime '{parsed.vat_regime}': "
            f"expected {expected * 100:.0f}% per {rule.citation_label} & "
            f"{date_rule.citation_label}."
        ),
        rule_id=rule.rule_id,
        legal_ref=f"{rule.citation_label}; {date_rule.citation_label}",
        metadata={
            "stated_vat_rate": str(stated),
            "expected_vat_rate": str(expected),
            "turnover_date": turnover_date.isoformat(),
            "turnover_date_source": date_source,
            "vat_regime": parsed.vat_regime,
            "policy_id": "POL-029",
        },
    )


def _esf_deadline_date(
    operation_type: str,
    turnover_date: date,
    payment_date: date | None,
) -> tuple[date | None, str]:
    rule_cfg = ESF_DEADLINE_RULES.get(operation_type, ESF_DEADLINE_RULES["standard_services"])
    mode = rule_cfg["mode"]
    if mode == "calendar_days_after_turnover":
        days = int(rule_cfg["days"])
        return turnover_date + timedelta(days=days), f"{days} calendar days after turnover"
    if mode == "day_of_following_month":
        year = turnover_date.year + (1 if turnover_date.month == 12 else 0)
        month = 1 if turnover_date.month == 12 else turnover_date.month + 1
        day = min(int(rule_cfg["day"]), calendar.monthrange(year, month)[1])
        return date(year, month, day), f"{day}th of following month"
    if mode == "calendar_days_after_payment":
        if payment_date is None:
            return None, "5 calendar days after VAT budget payment (payment_date missing)"
        days = int(rule_cfg["days"])
        return payment_date + timedelta(days=days), f"{days} calendar days after VAT payment"
    return None, "export_special"


def evaluate_kz_tax_rules(
    parsed: ParsedInvoice,
    *,
    vendor: VendorLookupResult | None = None,
    deal_total_kzt: Decimal | None = None,
    include_vat_rate_check: bool = False,
) -> list[Finding]:
    """Evaluate all deterministic Kazakhstan 2026 Tax & Payment rules with LegalRule provenance."""
    findings: list[Finding] = []
    turnover_date, turnover_source = resolve_turnover_date(parsed)
    vendor_tax_regime = vendor.tax_regime if vendor is not None else "our_vat"
    vendor_entity_type = vendor.entity_type if vendor is not None else "too"

    if include_vat_rate_check:
        outdated = check_vat_rate_for_date(parsed)
        if outdated is not None:
            findings.append(outdated)

    # 1. Supplier tax status vs transaction VAT regime validation
    if vendor_tax_regime in {"snr_simplified", "our_non_vat"} and (
        parsed.vat_regime == "zero_rated"
    ):
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-ZERO"]
        findings.append(
            Finding(
                code="VAT_REGIME_INVALID",
                severity=Severity.CRITICAL,
                message=(
                    f"Non-VAT supplier ('{vendor_tax_regime}') billed zero-rated VAT (0%) "
                    f"instead of 'Без НДС' (exempt). Violation of {rule.citation_label}."
                ),
                rule_id=rule.rule_id,
                legal_ref=rule.citation_label,
                metadata={
                    "vendor_tax_regime": vendor_tax_regime,
                    "vat_regime": parsed.vat_regime,
                    "policy_id": "POL-034",
                },
            )
        )

    if parsed.vat_regime == "reduced_medical":
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-REDUCED-MED"]
        findings.append(
            Finding(
                code="REDUCED_VAT_ELIGIBILITY_CHECK",
                severity=Severity.WARNING,
                message=(
                    f"Reduced medical VAT regime applied ({rule.citation_label}): verify "
                    "Ministry of Health license and eligible pharmaceutical/medical-device list "
                    "before approving."
                ),
                rule_id=rule.rule_id,
                legal_ref=rule.citation_label,
                metadata={
                    "vat_regime": parsed.vat_regime,
                    "exceptions": list(rule.exceptions),
                    "policy_id": "POL-029",
                },
            )
        )
    elif parsed.vat_regime == "reduced_media":
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-REDUCED-MEDIA"]
        findings.append(
            Finding(
                code="REDUCED_VAT_ELIGIBILITY_CHECK",
                severity=Severity.WARNING,
                message=(
                    f"Reduced print-media VAT 10% applied ({rule.citation_label}): confirm "
                    "supply is domestic periodical print media (digital ads excluded)."
                ),
                rule_id=rule.rule_id,
                legal_ref=rule.citation_label,
                metadata={
                    "vat_regime": parsed.vat_regime,
                    "exceptions": list(rule.exceptions),
                    "policy_id": "POL-029",
                },
            )
        )
    elif parsed.vat_regime == "zero_rated" and vendor_tax_regime == "our_vat":
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-ZERO"]
        findings.append(
            Finding(
                code="ZERO_RATED_CONFIRMATION_REQUIRED",
                severity=Severity.INFO,
                message=(
                    f"Zero-rated 0% VAT turnover ({rule.citation_label}): confirm export "
                    "customs declaration or international transport documentation is attached."
                ),
                rule_id=rule.rule_id,
                legal_ref=rule.citation_label,
                metadata={"vat_regime": "zero_rated", "policy_id": "POL-034"},
            )
        )

    # 2. Art. 286(1)(16) KZ Tax Code 2026 — B2B SNR CIT disallowance
    buyer_is_our = parsed.buyer_tax_regime in {"our_vat", "our_non_vat"}
    if (
        buyer_is_our
        and vendor_tax_regime == "snr_simplified"
        and (turnover_date is None or turnover_date >= VAT_2026_EFFECTIVE_DATE)
        and parsed.stated_grand_total > Decimal("0")
    ):
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-B2B-SNR-CIT"]
        disallowed = round_money(parsed.stated_grand_total)
        est_cit = round_money(disallowed * DEFAULT_OUR_CIT_RATE)
        findings.append(
            Finding(
                code="B2B_SNR_NON_DEDUCTIBLE_CIT",
                severity=Severity.WARNING,
                message=(
                    f"B2B purchase from SNR simplified-regime vendor is non-deductible for CIT "
                    f"from 2026-01-01 ({rule.citation_label}). "
                    f"Non-deductible expense: {disallowed} KZT; "
                    f"estimated CIT impact (assuming 20% profitable OУР buyer): {est_cit} KZT "
                    "(estimate depends on buyer's taxable profit and CIT rate)."
                ),
                rule_id=rule.rule_id,
                legal_ref=rule.citation_label,
                metadata={
                    "non_deductible_expense_kzt": str(disallowed),
                    "estimated_cit_impact_kzt": str(est_cit),
                    "assumed_cit_rate": str(DEFAULT_OUR_CIT_RATE),
                    "estimate_caveat": "Depends on buyer's taxable profit position and CIT rate.",
                    "turnover_date": turnover_date.isoformat() if turnover_date else None,
                    "turnover_date_source": turnover_source,
                    "policy_id": "POL-030",
                },
            )
        )

    # 3. Art. 25(9) Law on Payments — 1,000 MRP Cash Limit (keyed strictly by payment_date)
    if parsed.payment_method == "cash":
        buyer_subject = (
            parsed.buyer_entity_type == "too" or parsed.buyer_tax_regime == "our_vat"
        )
        vendor_subject = (
            vendor_entity_type == "too" or vendor_tax_regime == "our_vat"
        )
        if buyer_subject and vendor_subject:
            pay_date = parse_kz_date(parsed.payment_date)
            if pay_date is not None:
                mrp_date = pay_date
                mrp_date_source = "payment_date"
            else:
                mrp_date = turnover_date
                mrp_date_source = f"fallback:{turnover_source}"
            mrp = get_mrp(mrp_date)
            limit_kzt = round_money(mrp * CASH_LIMIT_MRP_MULTIPLIER)
            effective_total = round_money(
                deal_total_kzt if deal_total_kzt is not None else parsed.stated_grand_total
            )
            if effective_total > limit_kzt:
                rule = LEGAL_RULE_REGISTRY["KZ-PAY-1000-MRP-CASH"]
                findings.append(
                    Finding(
                        code="CASH_LIMIT_1000_MRP_VIOLATION",
                        severity=Severity.CRITICAL,
                        message=(
                            f"Cash deal total {effective_total} KZT exceeds 1,000 MRP limit "
                            f"({limit_kzt} KZT at MRP={mrp} KZT on {mrp_date_source}) "
                            f"per {rule.citation_label}."
                        ),
                        rule_id=rule.rule_id,
                        legal_ref=rule.citation_label,
                        metadata={
                            "deal_total_kzt": str(effective_total),
                            "cash_limit_kzt": str(limit_kzt),
                            "mrp_kzt": str(mrp),
                            "mrp_date": mrp_date.isoformat() if mrp_date else None,
                            "mrp_date_source": mrp_date_source,
                            "policy_id": "POL-031",
                        },
                    )
                )

    # 4. Operation-Type ESF Deadline Evaluation
    esf_dt = parse_kz_date(parsed.esf_date)
    if esf_dt is not None and turnover_date is not None:
        rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-ESF-DEADLINE"]
        if esf_dt < turnover_date:
            findings.append(
                Finding(
                    code="ESF_BEFORE_TURNOVER_DATE",
                    severity=Severity.CRITICAL,
                    message=(
                        f"ESF date {esf_dt.isoformat()} precedes turnover date "
                        f"{turnover_date.isoformat()} ({turnover_source}); invalid under "
                        f"{rule.citation_label}."
                    ),
                    rule_id=rule.rule_id,
                    legal_ref=rule.citation_label,
                    metadata={
                        "esf_date": esf_dt.isoformat(),
                        "turnover_date": turnover_date.isoformat(),
                        "turnover_date_source": turnover_source,
                        "operation_type": parsed.operation_type,
                        "policy_id": "POL-032",
                    },
                )
            )
        else:
            pay_dt = parse_kz_date(parsed.payment_date)
            deadline_dt, deadline_desc = _esf_deadline_date(
                parsed.operation_type, turnover_date, pay_dt
            )
            if deadline_dt is not None and esf_dt > deadline_dt:
                code = (
                    "ESF_DEADLINE_15D_EXCEEDED"
                    if parsed.operation_type == "standard_services"
                    else "ESF_DEADLINE_EXCEEDED"
                )
                findings.append(
                    Finding(
                        code=code,
                        severity=Severity.CRITICAL,
                        message=(
                            f"ESF issued on {esf_dt.isoformat()} exceeds deadline "
                            f"{deadline_dt.isoformat()} ({deadline_desc}) for operation "
                            f"'{parsed.operation_type}' per {rule.citation_label}."
                        ),
                        rule_id=rule.rule_id,
                        legal_ref=rule.citation_label,
                        metadata={
                            "esf_date": esf_dt.isoformat(),
                            "deadline_date": deadline_dt.isoformat(),
                            "turnover_date": turnover_date.isoformat(),
                            "operation_type": parsed.operation_type,
                            "policy_id": "POL-032",
                        },
                    )
                )

    # 5. Non-Resident Taxation — Strictly Separated WHT vs Reverse-Charge VAT
    if vendor_tax_regime == "non_resident" or vendor_entity_type == "non_resident":
        wht_rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-NONRES-WHT"]
        wht_rate = NON_RESIDENT_WHT_RATES.get(parsed.income_type, Decimal("0.20"))
        gross_base = round_money(parsed.stated_grand_total)
        est_wht = round_money(gross_base * wht_rate)
        if parsed.has_residency_certificate:
            findings.append(
                Finding(
                    code="NON_RESIDENT_WHT_CHECK",
                    severity=Severity.INFO,
                    message=(
                        f"Non-resident income ('{parsed.income_type}'): tax residency certificate "
                        f"indicated; verify apostille & DTT beneficial ownership before applying "
                        f"relief from {wht_rate * 100:.0f}% statutory WHT "
                        f"({wht_rule.citation_label})."
                    ),
                    rule_id=wht_rule.rule_id,
                    legal_ref=wht_rule.citation_label,
                    metadata={
                        "income_type": parsed.income_type,
                        "statutory_wht_rate": str(wht_rate),
                        "estimated_statutory_wht_kzt": str(est_wht),
                        "has_residency_certificate": True,
                        "policy_id": "POL-033",
                    },
                )
            )
        else:
            findings.append(
                Finding(
                    code="NON_RESIDENT_WHT_CHECK",
                    severity=Severity.WARNING,
                    message=(
                        f"Non-resident income ('{parsed.income_type}') without DTT residency "
                        f"certificate: withhold {wht_rate * 100:.0f}% WHT (~{est_wht} KZT on "
                        f"{gross_base} KZT) per {wht_rule.citation_label}."
                    ),
                    rule_id=wht_rule.rule_id,
                    legal_ref=wht_rule.citation_label,
                    metadata={
                        "income_type": parsed.income_type,
                        "statutory_wht_rate": str(wht_rate),
                        "estimated_statutory_wht_kzt": str(est_wht),
                        "has_residency_certificate": False,
                        "policy_id": "POL-033",
                    },
                )
            )

        if parsed.place_of_supply_in_kz and parsed.buyer_tax_regime == "our_vat":
            rev_rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-NONRES-REV-VAT"]
            rev_rate = resolve_expected_vat_rate("standard", turnover_date)
            rev_vat = round_money(gross_base * rev_rate)
            findings.append(
                Finding(
                    code="NON_RESIDENT_REVERSE_VAT_16",
                    severity=Severity.WARNING,
                    message=(
                        f"Non-resident supply with place of supply in KZ to VAT-registered buyer: "
                        f"assess {rev_rate * 100:.0f}% reverse-charge VAT (~{rev_vat} KZT on "
                        f"gross base including WHT) and issue self-ESF within 5 calendar days "
                        f"after VAT budget payment ({rev_rule.citation_label})."
                    ),
                    rule_id=rev_rule.rule_id,
                    legal_ref=rev_rule.citation_label,
                    metadata={
                        "reverse_vat_rate": str(rev_rate),
                        "estimated_reverse_vat_kzt": str(rev_vat),
                        "place_of_supply_in_kz": True,
                        "self_esf_deadline_days_after_payment": 5,
                        "policy_id": "POL-033",
                    },
                )
            )

    return findings
