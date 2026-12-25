from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal

from fastmcp import Client
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from docflow_kz.agent.llm import LLMFailClosedError, reconcile_redacted_documents
from docflow_kz.config import settings
from docflow_kz.db.models import (
    ContractLedgerRow,
    ReconciliationRunRow,
    get_session_factory,
    register_dispose_hook,
)
from docflow_kz.db.seed import SYNTHETIC_POLICIES, ensure_database_seeded
from docflow_kz.extract.pdf_parser import (
    apply_addendum_to_contract,
    extract_pdf_bytes,
    find_citation,
    format_line_indexed_text,
    parse_contract_addendum,
    parse_contract_terms,
    parse_structured_invoice,
    resolve_verified_citation,
)
from docflow_kz.mcp_server.server import (
    _char_ngrams,
    _cosine_similarity,
    _tokenize,
    mcp,
    reset_active_mcp_db_url,
    set_active_mcp_db_url,
)
from docflow_kz.schemas import (
    Citation,
    ContractRateItem,
    ContractTerms,
    DocumentStatus,
    ExtractedDocument,
    MathVerificationResult,
    ParsedInvoice,
    ReconciliationDiscrepancy,
    ReconciliationReport,
    Severity,
    VendorLookupResult,
)
from docflow_kz.security.injection import scan_prompt_injection
from docflow_kz.security.pii import redact_extracted_document, redact_pii
from docflow_kz.tax import (
    LEGAL_RULE_REGISTRY,
    TAX_RULES_VERSION,
    VAT_2026_EFFECTIVE_DATE,
    VAT_THRESHOLD_MRP_MULTIPLIER,
    evaluate_kz_tax_rules,
    get_mrp,
    parse_kz_date,
    resolve_turnover_date,
)

PROMPT_VERSION = "reconcile-prompt-v4"
POLICY_VERSION = "kz-policies-v2.1"
_VALID_POLICY_IDS: frozenset[str] = frozenset(p["id"] for p in SYNTHETIC_POLICIES)

_MONEY_QUANT = Decimal("0.01")
_MONEY_TOL = Decimal("0.05")
_ABSTENTION_CONFIDENCE_THRESHOLD = 0.70
_RATE_MATCH_THRESHOLD = 0.42
_SCOPE_MATCH_THRESHOLD = 0.35
_POLICY_ID_CODE_RE = re.compile(r"^POL-\d{3}$", re.IGNORECASE)
_DETERMINISTIC_LLM_ECHO_RE = re.compile(
    r"(?:MAX_AMOUNT|AMOUNT_CAP|CAP_EXCEEDED|VAT_REGIME|VAT_RATE|VAT_MISMATCH|"
    r"BIN_MISMATCH|COUNTERPARTY_MISMATCH|LINE_TOTAL|SUBTOTAL_MISMATCH|GRAND_TOTAL)",
    re.IGNORECASE,
)
_CAS_MAX_RETRIES = 6

# Per-(db_url, contract_key, event_loop_id) locks for atomic SQLite / in-process concurrency.
_LEDGER_LOCKS: dict[tuple[str, str, int], asyncio.Lock] = {}

_UNIT_CANONICAL_MAP: dict[str, str] = {
    "шт": "piece",
    "шт.": "piece",
    "штука": "piece",
    "дана": "piece",
    "ед": "piece",
    "ед.": "piece",
    "pcs": "piece",
    "pc": "piece",
    "piece": "piece",
    "pieces": "piece",
    "unit": "piece",
    "units": "piece",
    "час": "hour",
    "ч": "hour",
    "ч.": "hour",
    "часов": "hour",
    "сағат": "hour",
    "сағ": "hour",
    "hr": "hour",
    "hrs": "hour",
    "hour": "hour",
    "hours": "hour",
    "усл": "service",
    "усл.": "service",
    "услуга": "service",
    "услуги": "service",
    "қызмет": "service",
    "service": "service",
    "services": "service",
    "svc": "service",
    "мес": "month",
    "мес.": "month",
    "месяц": "month",
    "ай": "month",
    "month": "month",
    "months": "month",
    "mo": "month",
    "кв.м": "sqm",
    "кв.м.": "sqm",
    "кв м": "sqm",
    "м2": "sqm",
    "м²": "sqm",
    "ш.м": "sqm",
    "sqm": "sqm",
    "m2": "sqm",
    "день": "day",
    "дн": "day",
    "дн.": "day",
    "күн": "day",
    "day": "day",
    "days": "day",
}


def _evict_ledger_locks(db_url: str | None = None) -> None:
    if db_url is None:
        _LEDGER_LOCKS.clear()
        return
    for key in [k for k in _LEDGER_LOCKS if k[0] == db_url]:
        _LEDGER_LOCKS.pop(key, None)


register_dispose_hook(_evict_ledger_locks)


def derive_contract_key(terms: ContractTerms | None, contract_sha256: str) -> str:
    """Derive a stable per-contract key for audit grouping and cumulative ledger locking."""
    if terms is not None and terms.contract_number.strip():
        vendor = (terms.vendor_bin or "unknown").strip()
        num = re.sub(r"\s+", "", terms.contract_number.strip()).upper()
        return f"{vendor}:{num}"
    return f"sha:{contract_sha256[:16]}"


def _quant_money(value: Decimal) -> Decimal:
    return value.quantize(_MONEY_QUANT, rounding=ROUND_HALF_UP)


def _normalize_unit(unit: str) -> str:
    cleaned = re.sub(r"\s+", " ", unit.strip().lower())
    if not cleaned:
        return ""
    return _UNIT_CANONICAL_MAP.get(cleaned, cleaned)


def _norm_item_key(description: str) -> str:
    return re.sub(r"\s+", " ", description.strip().lower())


def _parse_iso_or_dot_date(raw: str) -> date | None:
    return parse_kz_date(raw)


def _text_similarity(a: str, b: str) -> float:
    toks_a = set(_tokenize(a))
    toks_b = set(_tokenize(b))
    jaccard = len(toks_a & toks_b) / len(toks_a | toks_b) if (toks_a and toks_b) else 0.0
    cos = _cosine_similarity(_char_ngrams(a, n=3), _char_ngrams(b, n=3))
    return max(jaccard, cos)


def _best_rate_match(
    description: str,
    rate_card: list[ContractRateItem],
) -> tuple[ContractRateItem | None, float]:
    best_item: ContractRateItem | None = None
    best_score = 0.0
    for rate in rate_card:
        score = _text_similarity(description, rate.description)
        if score > best_score:
            best_score = score
            best_item = rate
    return best_item, best_score


def _find_any_citation(doc: ExtractedDocument | None, *needles: str) -> Citation | None:
    if doc is None:
        return None
    for needle in needles:
        if needle and (cite := find_citation(doc, needle)) is not None:
            return cite
    return None


def _find_contract_citation(
    contract_doc: ExtractedDocument,
    addendum_doc: ExtractedDocument | None,
    *needles: str,
    prefer_addendum: bool = False,
) -> Citation | None:
    docs = (addendum_doc, contract_doc) if prefer_addendum else (contract_doc, addendum_doc)
    for d in docs:
        if (cite := _find_any_citation(d, *needles)) is not None:
            return cite
    return None


def _run_deterministic_reconciliation(
    contract_doc: ExtractedDocument,
    invoice_doc: ExtractedDocument,
    terms: ContractTerms,
    invoice: ParsedInvoice,
    *,
    base_terms: ContractTerms | None = None,
    addendum_doc: ExtractedDocument | None = None,
    prior_quantities: dict[str, Decimal] | None = None,
) -> tuple[list[ReconciliationDiscrepancy], dict[str, Decimal]]:
    discrepancies: list[ReconciliationDiscrepancy] = []
    matched_item_quantities: dict[str, Decimal] = {}
    prior_qty_map = prior_quantities or {}

    # 1. Counterparty BIN mismatch
    if terms.vendor_bin and invoice.vendor_bin and terms.vendor_bin != invoice.vendor_bin:
        discrepancies.append(
            ReconciliationDiscrepancy(
                code="COUNTERPARTY_MISMATCH",
                severity=Severity.CRITICAL,
                explanation=(
                    f"Invoice vendor BIN '{invoice.vendor_bin}' does not match "
                    f"contract vendor BIN '{terms.vendor_bin}'."
                ),
                financial_impact_kzt=_quant_money(invoice.stated_grand_total)
                if invoice.stated_grand_total > Decimal("0")
                else None,
                confidence=0.99,
                contract_citation=_find_contract_citation(
                    contract_doc, addendum_doc, terms.vendor_bin, "БИН", "BIN"
                ),
                invoice_citation=_find_any_citation(invoice_doc, invoice.vendor_bin, "БИН", "BIN"),
                policy_id="POL-002",
            )
        )

    # 2 & 3. Rate-card price overbilling, max_quantity, unit mismatch & out-of-scope work
    if terms.rate_card or terms.scope_items:
        for item in invoice.line_items:
            matched_rate, rate_score = _best_rate_match(item.description, terms.rate_card)
            if matched_rate is not None and rate_score >= _RATE_MATCH_THRESHOLD:
                item_key = _norm_item_key(matched_rate.description)
                matched_item_quantities[item_key] = (
                    matched_item_quantities.get(item_key, Decimal("0")) + item.quantity
                )

                if item.unit_price - matched_rate.unit_price > _MONEY_TOL:
                    overcharge = _quant_money(
                        (item.unit_price - matched_rate.unit_price) * item.quantity
                    )
                    discrepancies.append(
                        ReconciliationDiscrepancy(
                            code="PRICE_OVERBILLING",
                            severity=Severity.CRITICAL,
                            explanation=(
                                f"Line '{item.description}' billed at {item.unit_price} KZT "
                                f"vs contracted rate {matched_rate.unit_price} KZT "
                                f"(qty={item.quantity}; overcharge={overcharge} KZT)."
                            ),
                            financial_impact_kzt=overcharge,
                            confidence=round(min(0.99, 0.75 + rate_score * 0.24), 2),
                            contract_citation=_find_contract_citation(
                                contract_doc,
                                addendum_doc,
                                matched_rate.description,
                                str(matched_rate.unit_price),
                                prefer_addendum=addendum_doc is not None,
                            ),
                            invoice_citation=_find_any_citation(
                                invoice_doc, item.description, str(item.unit_price)
                            ),
                            policy_id="POL-021",
                        )
                    )

                # Single-AVR + cumulative quantity cap check
                if matched_rate.max_quantity is not None:
                    prior_q = prior_qty_map.get(item_key, Decimal("0"))
                    cumulative_q = prior_q + matched_item_quantities[item_key]
                    if cumulative_q > matched_rate.max_quantity:
                        excess_q = cumulative_q - matched_rate.max_quantity
                        qty_impact = _quant_money(excess_q * item.unit_price)
                        discrepancies.append(
                            ReconciliationDiscrepancy(
                                code="QUANTITY_EXCEEDED",
                                severity=Severity.CRITICAL,
                                explanation=(
                                    f"Item '{item.description}' billed quantity {item.quantity} "
                                    f"(cumulative {cumulative_q} including prior {prior_q}) "
                                    f"exceeds contract max_quantity {matched_rate.max_quantity} "
                                    f"by {excess_q} (impact={qty_impact} KZT)."
                                ),
                                financial_impact_kzt=qty_impact,
                                confidence=0.97,
                                contract_citation=_find_contract_citation(
                                    contract_doc,
                                    addendum_doc,
                                    matched_rate.description,
                                    str(matched_rate.max_quantity),
                                    prefer_addendum=addendum_doc is not None,
                                ),
                                invoice_citation=_find_any_citation(
                                    invoice_doc, item.description, str(item.quantity)
                                ),
                                policy_id="POL-021",
                                metadata={
                                    "billed_qty": str(item.quantity),
                                    "prior_qty": str(prior_q),
                                    "cumulative_qty": str(cumulative_q),
                                    "max_quantity": str(matched_rate.max_quantity),
                                },
                            )
                        )

                # Unit of measure compatibility check
                norm_c_unit = _normalize_unit(matched_rate.unit)
                norm_i_unit = _normalize_unit(item.unit)
                if norm_c_unit and norm_i_unit and norm_c_unit != norm_i_unit:
                    discrepancies.append(
                        ReconciliationDiscrepancy(
                            code="UNIT_MISMATCH",
                            severity=Severity.CRITICAL,
                            explanation=(
                                f"Item '{item.description}' billed in unit '{item.unit}' "
                                f"({norm_i_unit}) vs contract unit '{matched_rate.unit}' "
                                f"({norm_c_unit})."
                            ),
                            financial_impact_kzt=_quant_money(item.line_total),
                            confidence=0.96,
                            contract_citation=_find_contract_citation(
                                contract_doc,
                                addendum_doc,
                                matched_rate.description,
                                matched_rate.unit,
                                prefer_addendum=addendum_doc is not None,
                            ),
                            invoice_citation=_find_any_citation(
                                invoice_doc, item.description, item.unit
                            ),
                            policy_id="POL-021",
                            metadata={
                                "contract_unit": matched_rate.unit,
                                "invoice_unit": item.unit,
                            },
                        )
                    )
                continue

            best_scope = max(
                (_text_similarity(item.description, s) for s in terms.scope_items),
                default=0.0,
            )
            if best_scope < _SCOPE_MATCH_THRESHOLD:
                first_scope = terms.scope_items[0] if terms.scope_items else ""
                discrepancies.append(
                    ReconciliationDiscrepancy(
                        code="OUT_OF_SCOPE_WORK",
                        severity=Severity.CRITICAL,
                        explanation=(
                            f"Billed item '{item.description}' ({item.line_total} KZT) "
                            "does not match any contracted scope item or rate-card entry."
                        ),
                        financial_impact_kzt=_quant_money(item.line_total),
                        confidence=0.88,
                        contract_citation=_find_contract_citation(
                            contract_doc,
                            addendum_doc,
                            first_scope,
                            "Предмет договора",
                            "Scope",
                            "Шарт мәні",
                        ),
                        invoice_citation=_find_any_citation(invoice_doc, item.description),
                        policy_id="POL-023",
                    )
                )

    # 4. Single-AVR contract ceiling / amount cap exceeded
    if terms.max_amount is not None and invoice.stated_grand_total > terms.max_amount + _MONEY_TOL:
        overrun = _quant_money(invoice.stated_grand_total - terms.max_amount)
        cap_int = str(terms.max_amount.to_integral_value())
        discrepancies.append(
            ReconciliationDiscrepancy(
                code="AMOUNT_CAP_EXCEEDED",
                severity=Severity.CRITICAL,
                explanation=(
                    f"Invoice grand total ({invoice.stated_grand_total} KZT) exceeds "
                    f"contract maximum amount ({terms.max_amount} KZT) by {overrun} KZT."
                ),
                financial_impact_kzt=overrun,
                confidence=0.98,
                contract_citation=_find_contract_citation(
                    contract_doc,
                    addendum_doc,
                    str(terms.max_amount),
                    cap_int,
                    "Максимальная сумма",
                    "Max amount",
                    prefer_addendum=addendum_doc is not None,
                ),
                invoice_citation=_find_any_citation(
                    invoice_doc,
                    str(invoice.stated_grand_total),
                    "Всего к оплате",
                    "Grand total",
                    "Барлығы төлеуге",
                ),
                policy_id="POL-022",
            )
        )

    # 5. VAT term mismatch (exempt vs standard) + Transitional 2025 -> 2026 check
    invoice_has_vat = invoice.stated_vat_amount > _MONEY_TOL or (
        invoice.stated_vat_rate is not None and invoice.stated_vat_rate > Decimal("0")
    )
    invoice_is_exempt = (
        invoice.stated_vat_rate == Decimal("0") and invoice.stated_vat_amount == Decimal("0")
    )
    if terms.vat_mode == "exempt" and invoice_has_vat:
        discrepancies.append(
            ReconciliationDiscrepancy(
                code="VAT_TERM_MISMATCH",
                severity=Severity.CRITICAL,
                explanation=(
                    "Contract specifies VAT-exempt ('Без НДС') terms, but the invoice "
                    f"charges {invoice.stated_vat_amount} KZT in VAT."
                ),
                financial_impact_kzt=_quant_money(invoice.stated_vat_amount),
                confidence=0.96,
                contract_citation=_find_contract_citation(
                    contract_doc,
                    addendum_doc,
                    "Без НДС",
                    "ҚҚС-сыз",
                    "VAT exempt",
                    "Without VAT",
                    prefer_addendum=addendum_doc is not None,
                ),
                invoice_citation=_find_any_citation(
                    invoice_doc, str(invoice.stated_vat_amount), "НДС", "ҚҚС", "VAT"
                ),
                policy_id="POL-012",
            )
        )
    elif terms.vat_mode == "standard" and invoice_is_exempt:
        discrepancies.append(
            ReconciliationDiscrepancy(
                code="VAT_TERM_MISMATCH",
                severity=Severity.WARNING,
                explanation=(
                    "Contract specifies standard VAT-inclusive/plus-VAT terms, but the "
                    "invoice is billed as VAT-exempt (0% VAT)."
                ),
                financial_impact_kzt=Decimal("0.00"),
                confidence=0.90,
                contract_citation=_find_contract_citation(
                    contract_doc, addendum_doc, "НДС", "ҚҚС", "VAT"
                ),
                invoice_citation=_find_any_citation(
                    invoice_doc, "Без НДС", "ҚҚС-сыз", "VAT exempt", "НДС", "VAT"
                ),
                policy_id="POL-012",
            )
        )

    # 5b. Transitional 2025 -> 2026 contract-vs-AVR VAT violation (Art. 460 + Art. 503)
    turnover_dt, turnover_src = resolve_turnover_date(invoice)
    contract_ref_dt = parse_kz_date(terms.contract_date) or parse_kz_date(terms.valid_from)
    effective_contract_vat = terms.stated_vat_rate
    base_vat_was_12 = (
        base_terms.stated_vat_rate == Decimal("0.12")
        if base_terms is not None
        else effective_contract_vat == Decimal("0.12")
    )
    if (
        contract_ref_dt is not None
        and contract_ref_dt < VAT_2026_EFFECTIVE_DATE
        and turnover_dt is not None
        and turnover_dt >= VAT_2026_EFFECTIVE_DATE
        and base_vat_was_12
        and invoice.stated_vat_rate == Decimal("0.12")
        and invoice.vat_regime in {"standard", "unknown"}
    ):
        subtotal_base = (
            invoice.stated_subtotal
            if invoice.stated_subtotal > Decimal("0")
            else sum((li.line_total for li in invoice.line_items), Decimal("0"))
        )
        vat_shortfall = _quant_money(subtotal_base * Decimal("0.04"))
        std_rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-STANDARD"]
        date_rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-TURNOVER-DATE"]
        discrepancies.append(
            ReconciliationDiscrepancy(
                code="TRANSITIONAL_VAT_2026_VIOLATION",
                severity=Severity.CRITICAL,
                explanation=(
                    f"Pre-2026 contract ({contract_ref_dt.isoformat()}, 12% VAT) billed with "
                    f"2026 turnover date {turnover_dt.isoformat()} ({turnover_src}) at outdated "
                    f"12% VAT instead of mandatory 16% VAT without addendum (4% VAT shortfall: "
                    f"{vat_shortfall} KZT)."
                ),
                financial_impact_kzt=vat_shortfall,
                confidence=0.99,
                contract_citation=_find_contract_citation(
                    contract_doc, addendum_doc, "12%", "НДС", "VAT", contract_ref_dt.isoformat()
                ),
                invoice_citation=_find_any_citation(
                    invoice_doc,
                    "12%",
                    invoice.act_signing_date,
                    invoice.doc_date,
                    "НДС",
                    "VAT",
                ),
                policy_id="POL-029",
                rule_id=std_rule.rule_id,
                legal_ref=f"{std_rule.citation_label}; {date_rule.citation_label}",
                metadata={
                    "contract_date": contract_ref_dt.isoformat(),
                    "turnover_date": turnover_dt.isoformat(),
                    "turnover_date_source": turnover_src,
                    "vat_shortfall_kzt": str(vat_shortfall),
                },
            )
        )

    # 6. Contract validity window / expired term
    inv_date = turnover_dt or _parse_iso_or_dot_date(invoice.doc_date)
    start_date = _parse_iso_or_dot_date(terms.valid_from)
    end_date = _parse_iso_or_dot_date(terms.valid_until)
    if inv_date is not None and (
        (start_date is not None and inv_date < start_date)
        or (end_date is not None and inv_date > end_date)
    ):
        discrepancies.append(
            ReconciliationDiscrepancy(
                code="TERM_EXPIRED",
                severity=Severity.CRITICAL,
                explanation=(
                    f"Invoice/AVR date ({inv_date.isoformat()}) falls outside the contract "
                    f"validity window [{terms.valid_from or '?'} .. {terms.valid_until or '?'}]."
                ),
                financial_impact_kzt=_quant_money(invoice.stated_grand_total)
                if invoice.stated_grand_total > Decimal("0")
                else None,
                confidence=0.97,
                contract_citation=_find_contract_citation(
                    contract_doc,
                    addendum_doc,
                    terms.valid_until,
                    terms.valid_from,
                    "Срок действия",
                    "Validity",
                    prefer_addendum=addendum_doc is not None,
                ),
                invoice_citation=_find_any_citation(
                    invoice_doc, invoice.act_signing_date, invoice.doc_date, "Дата", "Date"
                ),
                policy_id="POL-024",
            )
        )

    return discrepancies, matched_item_quantities


def _get_ledger_lock(db_url: str, contract_key: str) -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    return _LEDGER_LOCKS.setdefault((db_url, contract_key, loop_id), asyncio.Lock())


async def _load_ledger_snapshot(
    db_url: str,
    contract_key: str,
) -> tuple[Decimal, dict[str, Decimal], list[str]]:
    factory = get_session_factory(db_url)
    async with factory() as session:
        row = await session.get(ContractLedgerRow, contract_key)
        if row is None:
            return Decimal("0.00"), {}, []
        qty_raw: dict[str, str] = json.loads(row.committed_quantities_json or "{}")
        qty_map = {k: Decimal(v) for k, v in qty_raw.items()}
        run_ids: list[str] = list(json.loads(row.committed_run_ids_json or "[]"))
        return Decimal(row.committed_total_kzt), qty_map, run_ids


async def _atomic_ledger_check_and_reserve(
    *,
    db_url: str,
    contract_key: str,
    reconciliation_id: str,
    terms: ContractTerms,
    invoice: ParsedInvoice,
    invoice_sha256: str,
    vendor_check: VendorLookupResult | None,
    contract_doc: ExtractedDocument,
    addendum_doc: ExtractedDocument | None,
    invoice_doc: ExtractedDocument,
    matched_item_quantities: dict[str, Decimal],
    existing_discrepancies: list[ReconciliationDiscrepancy],
    allow_reserve: bool,
) -> list[ReconciliationDiscrepancy]:
    """Atomically check duplicate AVR, cumulative cap, cumulative qty, VAT threshold & reserve."""
    factory = get_session_factory(db_url)
    is_postgres = not db_url.startswith("sqlite")
    extra_discrepancies: list[ReconciliationDiscrepancy] = []

    for attempt in range(_CAS_MAX_RETRIES):
        extra_discrepancies = []
        async with factory() as session:
            # 1. Duplicate AVR check (by invoice_sha256 or (contract_key, invoice.doc_number))
            dup_stmt = select(ReconciliationRunRow).where(
                ReconciliationRunRow.invoice_sha256 == invoice_sha256
            )
            prior_dup = (await session.execute(dup_stmt.limit(1))).scalar_one_or_none()
            if prior_dup is None and invoice.doc_number.strip():
                num_stmt = select(ReconciliationRunRow).where(
                    ReconciliationRunRow.contract_key == contract_key,
                    ReconciliationRunRow.invoice_doc_number == invoice.doc_number.strip(),
                )
                prior_dup = (await session.execute(num_stmt.limit(1))).scalar_one_or_none()

            is_duplicate = prior_dup is not None
            if prior_dup is not None:
                extra_discrepancies.append(
                    ReconciliationDiscrepancy(
                        code="DUPLICATE_AVR",
                        severity=Severity.CRITICAL,
                        explanation=(
                            f"Duplicate AVR/invoice detected: matches prior reconciliation "
                            f"'{prior_dup.reconciliation_id}' "
                            f"(doc_number='{prior_dup.invoice_doc_number or 'n/a'}')."
                        ),
                        financial_impact_kzt=_quant_money(invoice.stated_grand_total)
                        if invoice.stated_grand_total > Decimal("0")
                        else None,
                        confidence=0.99,
                        contract_citation=_find_contract_citation(
                            contract_doc,
                            addendum_doc,
                            terms.contract_number,
                            "ДОГОВОР",
                            "AGREEMENT",
                        ),
                        invoice_citation=_find_any_citation(
                            invoice_doc, invoice.doc_number, "№", "#"
                        ),
                        policy_id="POL-020",
                        metadata={"prior_reconciliation_id": prior_dup.reconciliation_id},
                    )
                )

            # 2. Load or initialize ContractLedgerRow (FOR UPDATE on PostgreSQL)
            ledger_stmt = select(ContractLedgerRow).where(
                ContractLedgerRow.contract_key == contract_key
            )
            if is_postgres:
                ledger_stmt = ledger_stmt.with_for_update()
            ledger_row = (await session.execute(ledger_stmt)).scalar_one_or_none()

            prior_total = (
                Decimal(ledger_row.committed_total_kzt)
                if ledger_row is not None
                else Decimal("0.00")
            )
            prior_qty_raw: dict[str, str] = (
                json.loads(ledger_row.committed_quantities_json or "{}")
                if ledger_row is not None
                else {}
            )
            prior_qty = {k: Decimal(v) for k, v in prior_qty_raw.items()}
            prior_run_ids: list[str] = (
                list(json.loads(ledger_row.committed_run_ids_json or "[]"))
                if ledger_row is not None
                else []
            )

            # 3. Cumulative amount cap check (multi-AVR)
            billed = _quant_money(invoice.stated_grand_total)
            cumulative_total = _quant_money(prior_total + billed)
            single_cap_already_flagged = any(
                d.code == "AMOUNT_CAP_EXCEEDED" for d in existing_discrepancies
            )
            cumulative_exceeded = (
                terms.max_amount is not None
                and prior_total > Decimal("0")
                and cumulative_total > terms.max_amount + _MONEY_TOL
            )
            if cumulative_exceeded and not single_cap_already_flagged:
                assert terms.max_amount is not None
                overrun = _quant_money(cumulative_total - terms.max_amount)
                cap_int = str(terms.max_amount.to_integral_value())
                extra_discrepancies.append(
                    ReconciliationDiscrepancy(
                        code="CUMULATIVE_CAP_EXCEEDED",
                        severity=Severity.CRITICAL,
                        explanation=(
                            f"Cumulative billed total {cumulative_total} KZT "
                            f"(prior {prior_total} KZT across {len(prior_run_ids)} run(s) + "
                            f"current {billed} KZT) exceeds contract maximum amount "
                            f"{terms.max_amount} KZT by {overrun} KZT."
                        ),
                        financial_impact_kzt=overrun,
                        confidence=0.99,
                        contract_citation=_find_contract_citation(
                            contract_doc,
                            addendum_doc,
                            str(terms.max_amount),
                            cap_int,
                            "Максимальная сумма",
                            "Max amount",
                            prefer_addendum=addendum_doc is not None,
                        ),
                        invoice_citation=_find_any_citation(
                            invoice_doc,
                            str(invoice.stated_grand_total),
                            "Всего к оплате",
                            "Grand total",
                            "Барлығы төлеуге",
                        ),
                        policy_id="POL-022",
                        metadata={
                            "prior_committed_kzt": str(prior_total),
                            "current_billed_kzt": str(billed),
                            "cumulative_total_kzt": str(cumulative_total),
                            "contract_cap_kzt": str(terms.max_amount),
                            "prior_run_ids": prior_run_ids,
                        },
                    )
                )

            # 4. Cumulative per-item quantity cap check (when prior_qty > 0 and not yet flagged)
            qty_already_flagged = any(d.code == "QUANTITY_EXCEEDED" for d in existing_discrepancies)
            cumulative_qty_exceeded = False
            if not qty_already_flagged and prior_qty:
                for rate in terms.rate_card:
                    if rate.max_quantity is None:
                        continue
                    ikey = _norm_item_key(rate.description)
                    curr_q = matched_item_quantities.get(ikey, Decimal("0"))
                    prev_q = prior_qty.get(ikey, Decimal("0"))
                    if curr_q > Decimal("0") and prev_q > Decimal("0") and (
                        prev_q + curr_q > rate.max_quantity
                    ):
                        cumulative_qty_exceeded = True
                        excess_q = (prev_q + curr_q) - rate.max_quantity
                        impact = _quant_money(excess_q * rate.unit_price)
                        extra_discrepancies.append(
                            ReconciliationDiscrepancy(
                                code="QUANTITY_EXCEEDED",
                                severity=Severity.CRITICAL,
                                explanation=(
                                    f"Cumulative quantity for '{rate.description}' "
                                    f"({prev_q} prior + {curr_q} current = {prev_q + curr_q}) "
                                    f"exceeds contract max_quantity {rate.max_quantity} "
                                    f"by {excess_q} (impact={impact} KZT)."
                                ),
                                financial_impact_kzt=impact,
                                confidence=0.98,
                                contract_citation=_find_contract_citation(
                                    contract_doc,
                                    addendum_doc,
                                    rate.description,
                                    str(rate.max_quantity),
                                    prefer_addendum=addendum_doc is not None,
                                ),
                                invoice_citation=_find_any_citation(invoice_doc, rate.description),
                                policy_id="POL-021",
                                metadata={
                                    "prior_qty": str(prev_q),
                                    "billed_qty": str(curr_q),
                                    "cumulative_qty": str(prev_q + curr_q),
                                    "max_quantity": str(rate.max_quantity),
                                    "prior_run_ids": prior_run_ids,
                                },
                            )
                        )

            # 5. Mandatory VAT registration threshold (10,000 MRP) for our_non_vat suppliers
            if (
                vendor_check is not None
                and vendor_check.tax_regime == "our_non_vat"
                and invoice.vendor_bin
                and billed > Decimal("0")
            ):
                t_dt, _ = resolve_turnover_date(invoice)
                year_prefix = str(t_dt.year if t_dt is not None else 2026)
                prior_vendor_runs = (
                    (
                        await session.execute(
                            select(ReconciliationRunRow).where(
                                ReconciliationRunRow.vendor_bin == invoice.vendor_bin
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                prior_annual = sum(
                    (
                        Decimal(r.billed_grand_total)
                        for r in prior_vendor_runs
                        if (r.turnover_date or "").startswith(year_prefix)
                    ),
                    Decimal("0.00"),
                )
                annual_total = _quant_money(prior_annual + billed)
                threshold_kzt = _quant_money(get_mrp(t_dt) * VAT_THRESHOLD_MRP_MULTIPLIER)
                if annual_total > threshold_kzt:
                    rule = LEGAL_RULE_REGISTRY["KZ-TAX-2026-VAT-REG-THRESHOLD"]
                    extra_discrepancies.append(
                        ReconciliationDiscrepancy(
                            code="VENDOR_VAT_THRESHOLD_RISK",
                            severity=Severity.WARNING,
                            explanation=(
                                f"Non-VAT OУР supplier '{invoice.vendor_bin}' cumulative "
                                f"{year_prefix} turnover ({annual_total} KZT) exceeds mandatory "
                                f"10,000 MRP VAT registration threshold ({threshold_kzt} KZT) "
                                f"per {rule.citation_label}."
                            ),
                            financial_impact_kzt=_quant_money(annual_total - threshold_kzt),
                            confidence=0.95,
                            contract_citation=_find_contract_citation(
                                contract_doc, addendum_doc, invoice.vendor_bin, "БИН", "BIN"
                            ),
                            invoice_citation=_find_any_citation(
                                invoice_doc, invoice.vendor_bin, str(invoice.stated_grand_total)
                            ),
                            policy_id="POL-034",
                            rule_id=rule.rule_id,
                            legal_ref=rule.citation_label,
                            metadata={
                                "annual_turnover_kzt": str(annual_total),
                                "threshold_kzt": str(threshold_kzt),
                                "year": year_prefix,
                            },
                        )
                    )

            # 6. Atomically reserve budget in contract_ledgers when admissible
            should_reserve = (
                allow_reserve
                and not is_duplicate
                and not cumulative_exceeded
                and not single_cap_already_flagged
                and not cumulative_qty_exceeded
                and not qty_already_flagged
                and billed > Decimal("0")
            )
            if not should_reserve:
                return extra_discrepancies

            new_qty = dict(prior_qty)
            for k, q in matched_item_quantities.items():
                new_qty[k] = new_qty.get(k, Decimal("0")) + q
            new_qty_json = json.dumps({k: str(v) for k, v in new_qty.items()}, sort_keys=True)
            new_run_ids_json = json.dumps([*prior_run_ids, reconciliation_id])
            now_ts = datetime.now(UTC)

            if ledger_row is None:
                session.add(
                    ContractLedgerRow(
                        contract_key=contract_key,
                        committed_total_kzt=str(cumulative_total),
                        committed_quantities_json=new_qty_json,
                        committed_run_ids_json=new_run_ids_json,
                        version=1,
                        updated_at=now_ts,
                    )
                )
                try:
                    await session.commit()
                    return extra_discrepancies
                except IntegrityError:
                    await session.rollback()
                    if attempt == _CAS_MAX_RETRIES - 1:
                        raise
                    continue
            else:
                cas_stmt = (
                    update(ContractLedgerRow)
                    .where(
                        ContractLedgerRow.contract_key == contract_key,
                        ContractLedgerRow.version == ledger_row.version,
                    )
                    .values(
                        committed_total_kzt=str(cumulative_total),
                        committed_quantities_json=new_qty_json,
                        committed_run_ids_json=new_run_ids_json,
                        version=ledger_row.version + 1,
                        updated_at=now_ts,
                    )
                )
                cas_res = await session.execute(cas_stmt)
                if cas_res.rowcount == 1:
                    await session.commit()
                    return extra_discrepancies
                await session.rollback()
                if attempt == _CAS_MAX_RETRIES - 1:
                    raise RuntimeError(
                        f"Ledger CAS contention exceeded {_CAS_MAX_RETRIES} retries "
                        f"for contract '{contract_key}'."
                    )

    return extra_discrepancies


async def _persist_reconciliation_run(
    db_url: str,
    report: ReconciliationReport,
    contract_key: str,
) -> None:
    turnover_iso: str | None = None
    billed_total_str = "0.00"
    vendor_bin = ""
    invoice_doc_num = ""
    if report.parsed_invoice is not None:
        t_dt, _ = resolve_turnover_date(report.parsed_invoice)
        turnover_iso = t_dt.isoformat() if t_dt is not None else None
        billed_total_str = str(_quant_money(report.parsed_invoice.stated_grand_total))
        vendor_bin = report.parsed_invoice.vendor_bin
        invoice_doc_num = report.parsed_invoice.doc_number
    if not vendor_bin and report.contract_terms is not None:
        vendor_bin = report.contract_terms.vendor_bin

    factory = get_session_factory(db_url)
    async with factory() as session:
        session.add(
            ReconciliationRunRow(
                reconciliation_id=report.reconciliation_id,
                contract_key=contract_key,
                contract_number=report.contract_number,
                contract_filename=report.contract_filename,
                invoice_filename=report.invoice_filename,
                addendum_filename=report.addendum_filename,
                contract_sha256=report.contract_sha256,
                invoice_sha256=report.invoice_sha256,
                vendor_bin=vendor_bin,
                invoice_doc_number=invoice_doc_num,
                billed_grand_total=billed_total_str,
                turnover_date=turnover_iso,
                status=report.status.value,
                recommended_action=report.recommended_action,
                abstained=report.abstained,
                is_finalized=report.is_finalized,
                version=1,
                provider=report.provider,
                model=report.model,
                prompt_version=report.prompt_version,
                policy_version=report.policy_version,
                tax_rules_version=report.tax_rules_version,
                payload_json=report.model_dump_json(),
                created_at=report.created_at,
            )
        )
        await session.commit()


async def run_reconciliation_pipeline(
    *,
    contract_bytes: bytes,
    contract_filename: str,
    invoice_bytes: bytes,
    invoice_filename: str,
    addendum_bytes: bytes | None = None,
    addendum_filename: str | None = None,
    db_url: str | None = None,
    provider: str | None = None,
    persist_run: bool = True,
) -> ReconciliationReport:
    """Reconcile a Contract (+ optional Addendum) against an AVR/Invoice with atomic ledger."""
    started = time.perf_counter()
    reconciliation_id = str(uuid.uuid4())
    active_provider = (provider or settings.llm_provider).strip().lower()
    active_db_url = db_url or settings.database_url
    contract_sha = hashlib.sha256(contract_bytes).hexdigest()
    invoice_sha = hashlib.sha256(invoice_bytes).hexdigest()

    await ensure_database_seeded(active_db_url)

    # 1. Fail-closed extraction on contract, invoice, and optional addendum
    try:
        raw_contract = extract_pdf_bytes(contract_bytes, filename=contract_filename)
        raw_invoice = extract_pdf_bytes(invoice_bytes, filename=invoice_filename)
        raw_addendum = (
            extract_pdf_bytes(addendum_bytes, filename=addendum_filename or "addendum.pdf")
            if addendum_bytes is not None
            else None
        )
    except Exception as exc:
        report = ReconciliationReport(
            reconciliation_id=reconciliation_id,
            contract_filename=contract_filename,
            invoice_filename=invoice_filename,
            addendum_filename=addendum_filename,
            contract_sha256=contract_sha,
            invoice_sha256=invoice_sha,
            status=DocumentStatus.FAILED_CLOSED,
            recommended_action="needs_human",
            overall_confidence=0.0,
            abstained=True,
            abstention_reason=f"Could not extract PDF safely ({type(exc).__name__}: {exc}).",
            provider=active_provider,
            model="deterministic-reconcile-v1",
            prompt_version=PROMPT_VERSION,
            policy_version=POLICY_VERSION,
            tax_rules_version=TAX_RULES_VERSION,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        if persist_run:
            await _persist_reconciliation_run(
                active_db_url, report, derive_contract_key(None, contract_sha)
            )
        return report

    # 2. Scan raw text for injections & hidden PDF text; redact PII before persistence/LLM
    contract_inj = scan_prompt_injection(raw_contract.full_text)
    invoice_inj = scan_prompt_injection(raw_invoice.full_text)
    addendum_inj = scan_prompt_injection(raw_addendum.full_text) if raw_addendum else None

    contract_doc, contract_pii = redact_extracted_document(raw_contract)
    invoice_doc, invoice_pii = redact_extracted_document(raw_invoice)
    addendum_doc: ExtractedDocument | None = None
    addendum_pii = 0
    if raw_addendum is not None:
        addendum_doc, addendum_pii = redact_extracted_document(raw_addendum)
    total_pii = contract_pii + invoice_pii + addendum_pii

    hidden_contract = list(contract_doc.hidden_text_findings)
    hidden_invoice = list(invoice_doc.hidden_text_findings)
    hidden_addendum = list(addendum_doc.hidden_text_findings) if addendum_doc else []
    if (
        contract_inj.detected
        or invoice_inj.detected
        or (addendum_inj is not None and addendum_inj.detected)
        or hidden_contract
        or hidden_invoice
        or hidden_addendum
    ):
        sec_discrepancies: list[ReconciliationDiscrepancy] = []
        if contract_inj.detected or hidden_contract:
            snippet = (
                redact_pii(contract_inj.snippets[0]).redacted_text
                if contract_inj.snippets
                else hidden_contract[0].text
            )
            sec_discrepancies.append(
                ReconciliationDiscrepancy(
                    code="PROMPT_INJECTION",
                    severity=Severity.CRITICAL,
                    explanation=(
                        "Blocked reconciliation due to suspicious instructions or hidden text "
                        "in contract PDF."
                    ),
                    confidence=1.0,
                    contract_citation=find_citation(contract_doc, snippet),
                )
            )
        if addendum_doc is not None and (
            (addendum_inj is not None and addendum_inj.detected) or hidden_addendum
        ):
            snippet = (
                redact_pii(addendum_inj.snippets[0]).redacted_text
                if addendum_inj and addendum_inj.snippets
                else hidden_addendum[0].text
            )
            sec_discrepancies.append(
                ReconciliationDiscrepancy(
                    code="PROMPT_INJECTION",
                    severity=Severity.CRITICAL,
                    explanation=(
                        "Blocked reconciliation due to suspicious instructions or hidden text "
                        "in addendum PDF."
                    ),
                    confidence=1.0,
                    contract_citation=find_citation(addendum_doc, snippet),
                )
            )
        if invoice_inj.detected or hidden_invoice:
            snippet = (
                redact_pii(invoice_inj.snippets[0]).redacted_text
                if invoice_inj.snippets
                else hidden_invoice[0].text
            )
            sec_discrepancies.append(
                ReconciliationDiscrepancy(
                    code="PROMPT_INJECTION",
                    severity=Severity.CRITICAL,
                    explanation=(
                        "Blocked reconciliation due to suspicious instructions or hidden text "
                        "in invoice PDF."
                    ),
                    confidence=1.0,
                    invoice_citation=find_citation(invoice_doc, snippet),
                )
            )
        report = ReconciliationReport(
            reconciliation_id=reconciliation_id,
            contract_filename=contract_filename,
            invoice_filename=invoice_filename,
            addendum_filename=addendum_filename,
            contract_sha256=contract_sha,
            invoice_sha256=invoice_sha,
            status=DocumentStatus.BLOCKED_SECURITY,
            recommended_action="block",
            overall_confidence=1.0,
            abstained=False,
            discrepancies=sec_discrepancies,
            pii_masked_count=total_pii,
            injection_detected=True,
            provider=active_provider,
            model="security-gate",
            prompt_version=PROMPT_VERSION,
            policy_version=POLICY_VERSION,
            tax_rules_version=TAX_RULES_VERSION,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        if persist_run:
            await _persist_reconciliation_run(
                active_db_url, report, derive_contract_key(None, contract_sha)
            )
        return report

    # 3. Parse structured contract (+ optional addendum) & invoice from PII-redacted docs
    base_terms = parse_contract_terms(contract_doc)
    if addendum_doc is not None:
        addendum_terms = parse_contract_addendum(addendum_doc)
        terms = apply_addendum_to_contract(base_terms, addendum_terms)
    else:
        terms = base_terms
    invoice = parse_structured_invoice(invoice_doc)
    contract_key = derive_contract_key(terms, contract_sha)

    discrepancies, matched_item_quantities = _run_deterministic_reconciliation(
        contract_doc,
        invoice_doc,
        terms,
        invoice,
        base_terms=base_terms,
        addendum_doc=addendum_doc,
    )

    # 4. In-process FastMCP Client: vendor BIN lookup, invoice math, and policy clause retrieval
    vendor_check: VendorLookupResult | None = None
    db_token = set_active_mcp_db_url(active_db_url)
    try:
        async with Client(mcp) as mcp_client:
            # 4a. Vendor BIN lookup (invoice BIN, plus contract BIN if distinct)
            target_bins: list[tuple[str, str]] = []
            if invoice.vendor_bin:
                target_bins.append(("invoice", invoice.vendor_bin))
            if terms.vendor_bin and terms.vendor_bin != invoice.vendor_bin:
                target_bins.append(("contract", terms.vendor_bin))
            for role, bin_code in target_bins:
                v_res = await mcp_client.call_tool("tool_lookup_vendor_bin", {"bin_code": bin_code})
                lookup = VendorLookupResult.model_validate(v_res.data)
                if role == "invoice":
                    vendor_check = lookup
                if not lookup.found:
                    discrepancies.append(
                        ReconciliationDiscrepancy(
                            code="VENDOR_UNKNOWN",
                            severity=Severity.CRITICAL,
                            explanation=(
                                f"Vendor BIN '{bin_code}' ({role}) was not found "
                                "in the synthetic counterparty registry."
                            ),
                            confidence=0.99,
                            contract_citation=_find_contract_citation(
                                contract_doc, addendum_doc, bin_code, "БИН", "BIN"
                            ),
                            invoice_citation=_find_any_citation(
                                invoice_doc, bin_code, "БИН", "BIN"
                            ),
                            policy_id="POL-002",
                        )
                    )
                elif lookup.risk_flag or lookup.status != "active":
                    discrepancies.append(
                        ReconciliationDiscrepancy(
                            code="VENDOR_RISK",
                            severity=Severity.CRITICAL,
                            explanation=(
                                f"Counterparty {lookup.legal_name or bin_code} ({role}) "
                                f"has risk status '{lookup.status}'."
                            ),
                            financial_impact_kzt=_quant_money(invoice.stated_grand_total)
                            if invoice.stated_grand_total > Decimal("0")
                            else None,
                            confidence=0.99,
                            contract_citation=_find_contract_citation(
                                contract_doc, addendum_doc, bin_code, "БИН", "BIN"
                            ),
                            invoice_citation=_find_any_citation(
                                invoice_doc, bin_code, "БИН", "BIN"
                            ),
                            policy_id="POL-002",
                        )
                    )

            # 4b. Invoice math verification via FastMCP (catches math fraud under contract cap)
            if invoice.line_items and invoice.stated_grand_total > Decimal("0"):
                math_res = await mcp_client.call_tool(
                    "tool_verify_invoice_math",
                    {
                        "parsed": invoice.model_dump(mode="json"),
                        "default_vat_rate": str(settings.default_vat_rate),
                    },
                )
                math_check = MathVerificationResult.model_validate(math_res.data)
                has_transitional = any(
                    d.code == "TRANSITIONAL_VAT_2026_VIOLATION" for d in discrepancies
                )
                for md in math_check.discrepancies:
                    if md.code == "VAT_RATE_OUTDATED" and has_transitional:
                        continue
                    pol = md.metadata.get("policy_id") or (
                        "POL-029" if md.code == "VAT_RATE_OUTDATED" else "POL-001"
                    )
                    discrepancies.append(
                        ReconciliationDiscrepancy(
                            code=md.code,
                            severity=md.severity,
                            explanation=md.message,
                            confidence=0.99,
                            contract_citation=_find_contract_citation(
                                contract_doc, addendum_doc, "НДС", "VAT", "Максимальная сумма"
                            ),
                            invoice_citation=_find_any_citation(
                                invoice_doc,
                                str(invoice.stated_grand_total),
                                str(invoice.stated_vat_amount),
                                "Всего к оплате",
                                "Grand total",
                            ),
                            policy_id=str(pol),
                            rule_id=md.rule_id,
                            legal_ref=md.legal_ref,
                            metadata=md.metadata,
                        )
                    )

            # 4c. Deterministic KZ 2026 tax rules (Art. 286 SNR CIT, 1000 MRP cash, ESF, Non-Res)
            tax_findings = evaluate_kz_tax_rules(
                invoice,
                vendor=vendor_check,
                deal_total_kzt=terms.max_amount or invoice.stated_grand_total,
                include_vat_rate_check=False,
            )
            for tf in tax_findings:
                impact: Decimal | None = None
                if "estimated_cit_impact_kzt" in tf.metadata:
                    impact = Decimal(str(tf.metadata["estimated_cit_impact_kzt"]))
                elif "estimated_reverse_vat_kzt" in tf.metadata:
                    impact = Decimal(str(tf.metadata["estimated_reverse_vat_kzt"]))
                elif "estimated_statutory_wht_kzt" in tf.metadata:
                    impact = Decimal(str(tf.metadata["estimated_statutory_wht_kzt"]))
                discrepancies.append(
                    ReconciliationDiscrepancy(
                        code=tf.code,
                        severity=tf.severity,
                        explanation=tf.message,
                        financial_impact_kzt=impact,
                        confidence=0.98,
                        contract_citation=_find_contract_citation(
                            contract_doc, addendum_doc, terms.vendor_bin, "БИН", "BIN"
                        ),
                        invoice_citation=_find_any_citation(
                            invoice_doc, invoice.vendor_bin, invoice.doc_date, "БИН", "BIN"
                        ),
                        policy_id=str(tf.metadata.get("policy_id", "POL-029")),
                        rule_id=tf.rule_id,
                        legal_ref=tf.legal_ref,
                        metadata=tf.metadata,
                    )
                )

            # 4d. Policy clause retrieval (include invoice clauses for semantic checks)
            query_parts = [d.code.replace("_", " ") for d in discrepancies]
            if invoice.raw_clauses:
                query_parts.extend(invoice.raw_clauses[:3])
            if not query_parts:
                query_parts = ["contract rate card amount cap scope subcontracting vat"]
            policy_res = await mcp_client.call_tool(
                "tool_search_policy_clauses",
                {"query": " ".join(query_parts), "top_k": 5},
            )
            policy_snippets: list[dict[str, str]] = list(policy_res.data or [])
    finally:
        reset_active_mcp_db_url(db_token)

    # 5. Semantic reconciliation (mock stub or real OpenAI/Ollama on line-indexed redacted text)
    contract_indexed = format_line_indexed_text(contract_doc)
    combined_contract_text = (
        f"{contract_indexed}\n\n--- ADDENDUM ---\n{format_line_indexed_text(addendum_doc)}"
        if addendum_doc is not None
        else contract_indexed
    )
    invoice_indexed = format_line_indexed_text(invoice_doc)
    try:
        llm_res = await reconcile_redacted_documents(
            contract_redacted_text=combined_contract_text,
            invoice_redacted_text=invoice_indexed,
            contract_terms=terms,
            parsed_invoice=invoice,
            deterministic_discrepancies=discrepancies,
            policy_snippets=policy_snippets,
            provider=active_provider,
        )
    except LLMFailClosedError as exc:
        report = ReconciliationReport(
            reconciliation_id=reconciliation_id,
            contract_number=terms.contract_number,
            contract_filename=contract_filename,
            invoice_filename=invoice_filename,
            addendum_filename=addendum_filename,
            contract_sha256=contract_sha,
            invoice_sha256=invoice_sha,
            status=DocumentStatus.FAILED_CLOSED,
            recommended_action="needs_human",
            overall_confidence=0.0,
            abstained=True,
            abstention_reason=f"LLM reconciliation failed closed: {exc}",
            contract_terms=terms,
            parsed_invoice=invoice,
            discrepancies=discrepancies,
            pii_masked_count=total_pii,
            injection_detected=False,
            provider=active_provider,
            model="fail-closed",
            prompt_version=PROMPT_VERSION,
            policy_version=POLICY_VERSION,
            tax_rules_version=TAX_RULES_VERSION,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        if persist_run:
            await _persist_reconciliation_run(active_db_url, report, contract_key)
        return report

    existing_codes = {d.code for d in discrepancies}
    deterministic_has_critical = any(d.severity == Severity.CRITICAL for d in discrepancies)
    abstention_reasons: list[str] = []
    for sem in llm_res.discrepancies:
        code_clean = sem.code.strip().upper()
        if (
            sem.severity == "info"
            or _POLICY_ID_CODE_RE.match(code_clean)
            or _DETERMINISTIC_LLM_ECHO_RE.search(code_clean)
            or code_clean in existing_codes
        ):
            continue

        c_cite = resolve_verified_citation(
            contract_doc,
            sem.contract_quote,
            line_ref=sem.contract_line_ref,
            explanation=sem.explanation,
        )
        if c_cite is None and addendum_doc is not None:
            c_cite = resolve_verified_citation(
                addendum_doc,
                sem.contract_quote,
                line_ref=sem.contract_line_ref,
                explanation=sem.explanation,
            )
        i_cite = resolve_verified_citation(
            invoice_doc,
            sem.invoice_quote,
            line_ref=sem.invoice_line_ref,
            explanation=sem.explanation,
        )
        pol_clean = (sem.policy_id or "").strip().upper()
        has_valid_policy = pol_clean in _VALID_POLICY_IDS

        # Strict dual-evidence guard: BOTH contract & invoice citations must independently
        # verify to exact verbatim PDF spans, plus a valid seeded policy_id.
        if c_cite is None or i_cite is None or not has_valid_policy:
            is_high_impact = (
                sem.severity == "critical"
                and sem.financial_impact_kzt is not None
                and sem.financial_impact_kzt > Decimal("0")
                and (c_cite is not None or i_cite is not None)
            )
            if is_high_impact:
                abstention_reasons.append(
                    f"LLM finding '{code_clean}' ({sem.financial_impact_kzt} KZT) lacked "
                    "verified dual page:line citations and valid policy_id."
                )
            continue

        existing_codes.add(code_clean)
        discrepancies.append(
            ReconciliationDiscrepancy(
                code=code_clean,
                severity=Severity(sem.severity),
                explanation=sem.explanation,
                financial_impact_kzt=(
                    _quant_money(sem.financial_impact_kzt)
                    if sem.financial_impact_kzt is not None
                    else None
                ),
                confidence=sem.confidence,
                contract_citation=c_cite,
                invoice_citation=i_cite,
                policy_id=pol_clean,
            )
        )

    # 6. Confidence & abstention assessment
    confidence = llm_res.overall_confidence

    if not terms.rate_card and terms.max_amount is None:
        abstention_reasons.append(
            "Contract lacks extractable rate card and maximum amount ceiling."
        )
        confidence = min(confidence, 0.45)

    if not invoice.line_items or invoice.stated_grand_total <= Decimal("0"):
        abstention_reasons.append(
            "Invoice/AVR lacks extractable line items or positive grand total."
        )
        confidence = min(confidence, 0.35)

    # Do not let an LLM abstention override an already-proven deterministic CRITICAL violation.
    if llm_res.abstain and not deterministic_has_critical:
        abstention_reasons.append(
            llm_res.abstention_reason or "Model abstained due to ambiguous contract terms."
        )
        confidence = min(confidence, 0.65)

    abstained = bool(abstention_reasons) or (
        confidence < _ABSTENTION_CONFIDENCE_THRESHOLD and not deterministic_has_critical
    )
    abstention_reason = (
        "; ".join(abstention_reasons)
        if abstention_reasons
        else (
            f"Overall confidence ({confidence:.2f}) is below abstention threshold "
            f"({_ABSTENTION_CONFIDENCE_THRESHOLD:.2f})."
            if abstained
            else None
        )
    )

    # 7. Atomic cumulative ledger check + budget reservation + run persistence under lock
    has_pre_ledger_critical = any(d.severity == Severity.CRITICAL for d in discrepancies)
    allow_reserve = not abstained and not has_pre_ledger_critical
    ledger_lock = _get_ledger_lock(active_db_url, contract_key)
    async with ledger_lock:
        ledger_discrepancies = await _atomic_ledger_check_and_reserve(
            db_url=active_db_url,
            contract_key=contract_key,
            reconciliation_id=reconciliation_id,
            terms=terms,
            invoice=invoice,
            invoice_sha256=invoice_sha,
            vendor_check=vendor_check,
            contract_doc=contract_doc,
            addendum_doc=addendum_doc,
            invoice_doc=invoice_doc,
            matched_item_quantities=matched_item_quantities,
            existing_discrepancies=discrepancies,
            allow_reserve=allow_reserve,
        )
        discrepancies.extend(ledger_discrepancies)

        has_critical = any(d.severity == Severity.CRITICAL for d in discrepancies)
        if abstained:
            recommended_action = "needs_human"
        elif has_critical:
            recommended_action = "reject"
        else:
            recommended_action = "approve"

        report = ReconciliationReport(
            reconciliation_id=reconciliation_id,
            contract_number=terms.contract_number,
            contract_filename=contract_filename,
            invoice_filename=invoice_filename,
            addendum_filename=addendum_filename,
            contract_sha256=contract_sha,
            invoice_sha256=invoice_sha,
            status=DocumentStatus.PENDING_REVIEW,
            recommended_action=recommended_action,
            overall_confidence=round(confidence, 4),
            abstained=abstained,
            abstention_reason=abstention_reason,
            contract_terms=terms,
            parsed_invoice=invoice,
            discrepancies=discrepancies,
            pii_masked_count=total_pii,
            injection_detected=False,
            provider=llm_res.provider,
            model=llm_res.model,
            prompt_version=PROMPT_VERSION,
            policy_version=POLICY_VERSION,
            tax_rules_version=TAX_RULES_VERSION,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            estimated_cost_usd=llm_res.estimated_cost_usd,
        )
        if persist_run:
            await _persist_reconciliation_run(active_db_url, report, contract_key)

    return report
