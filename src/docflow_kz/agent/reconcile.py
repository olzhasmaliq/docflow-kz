from __future__ import annotations

import hashlib
import re
import time
import uuid
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from fastmcp import Client

from docflow_kz.agent.llm import LLMFailClosedError, reconcile_redacted_documents
from docflow_kz.config import settings
from docflow_kz.db.seed import ensure_database_seeded
from docflow_kz.extract.pdf_parser import (
    extract_pdf_bytes,
    find_citation,
    parse_contract_terms,
    parse_structured_invoice,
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
    ParsedInvoice,
    ReconciliationDiscrepancy,
    ReconciliationReport,
    Severity,
)
from docflow_kz.security.injection import scan_prompt_injection
from docflow_kz.security.pii import redact_extracted_document, redact_pii
from docflow_kz.tax import TAX_RULES_VERSION

PROMPT_VERSION = "reconcile-prompt-v2"
POLICY_VERSION = "kz-policies-v2.0"

_MONEY_QUANT = Decimal("0.01")
_MONEY_TOL = Decimal("0.05")
_ABSTENTION_CONFIDENCE_THRESHOLD = 0.70
_RATE_MATCH_THRESHOLD = 0.42
_SCOPE_MATCH_THRESHOLD = 0.35
_POLICY_ID_CODE_RE = re.compile(r"^POL-\d{3}$", re.IGNORECASE)


def derive_contract_key(terms: ContractTerms | None, contract_sha256: str) -> str:
    """Derive a stable per-contract key for audit grouping and cumulative ledger locking."""
    if terms is not None and terms.contract_number.strip():
        vendor = (terms.vendor_bin or "unknown").strip()
        num = re.sub(r"\s+", "", terms.contract_number.strip()).upper()
        return f"{vendor}:{num}"
    return f"sha:{contract_sha256[:16]}"


def _quant_money(value: Decimal) -> Decimal:
    return value.quantize(_MONEY_QUANT, rounding=ROUND_HALF_UP)


def _parse_iso_or_dot_date(raw: str) -> date | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        if "-" in cleaned and len(cleaned) == 10:
            y, m, d = cleaned.split("-")
            return date(int(y), int(m), int(d))
        if "." in cleaned and len(cleaned) == 10:
            d, m, y = cleaned.split(".")
            return date(int(y), int(m), int(d))
    except ValueError:
        return None
    return None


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


def _find_any_citation(doc: ExtractedDocument, *needles: str) -> Citation | None:
    for needle in needles:
        if needle and (cite := find_citation(doc, needle)) is not None:
            return cite
    return None


def _run_deterministic_reconciliation(
    contract_doc: ExtractedDocument,
    invoice_doc: ExtractedDocument,
    terms: ContractTerms,
    invoice: ParsedInvoice,
) -> list[ReconciliationDiscrepancy]:
    discrepancies: list[ReconciliationDiscrepancy] = []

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
                contract_citation=_find_any_citation(contract_doc, terms.vendor_bin, "БИН", "BIN"),
                invoice_citation=_find_any_citation(invoice_doc, invoice.vendor_bin, "БИН", "BIN"),
                policy_id="POL-002",
            )
        )

    # 2 & 3. Rate-card price overbilling & out-of-scope work
    if terms.rate_card or terms.scope_items:
        for item in invoice.line_items:
            matched_rate, rate_score = _best_rate_match(item.description, terms.rate_card)
            if matched_rate is not None and rate_score >= _RATE_MATCH_THRESHOLD:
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
                            contract_citation=_find_any_citation(
                                contract_doc, matched_rate.description, str(matched_rate.unit_price)
                            ),
                            invoice_citation=_find_any_citation(
                                invoice_doc, item.description, str(item.unit_price)
                            ),
                            policy_id="POL-021",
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
                        contract_citation=_find_any_citation(
                            contract_doc, first_scope, "Предмет договора", "Scope", "Шарт мәні"
                        ),
                        invoice_citation=_find_any_citation(invoice_doc, item.description),
                        policy_id="POL-023",
                    )
                )

    # 4. Contract ceiling / amount cap exceeded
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
                contract_citation=_find_any_citation(
                    contract_doc, str(terms.max_amount), cap_int, "Максимальная сумма", "Max amount"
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

    # 5. VAT term mismatch (exempt vs standard)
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
                contract_citation=_find_any_citation(
                    contract_doc, "Без НДС", "ҚҚС-сыз", "VAT exempt", "Without VAT"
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
                contract_citation=_find_any_citation(contract_doc, "НДС", "ҚҚС", "VAT"),
                invoice_citation=_find_any_citation(
                    invoice_doc, "Без НДС", "ҚҚС-сыз", "VAT exempt", "НДС", "VAT"
                ),
                policy_id="POL-012",
            )
        )

    # 6. Contract validity window / expired term
    inv_date = _parse_iso_or_dot_date(invoice.doc_date)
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
                    f"Invoice date ({invoice.doc_date}) falls outside the contract validity "
                    f"window [{terms.valid_from or '?'} .. {terms.valid_until or '?'}]."
                ),
                financial_impact_kzt=_quant_money(invoice.stated_grand_total)
                if invoice.stated_grand_total > Decimal("0")
                else None,
                confidence=0.97,
                contract_citation=_find_any_citation(
                    contract_doc, terms.valid_until, terms.valid_from, "Срок действия", "Validity"
                ),
                invoice_citation=_find_any_citation(invoice_doc, invoice.doc_date, "Дата", "Date"),
                policy_id="POL-024",
            )
        )

    return discrepancies


async def run_reconciliation_pipeline(
    *,
    contract_bytes: bytes,
    contract_filename: str,
    invoice_bytes: bytes,
    invoice_filename: str,
    db_url: str | None = None,
    provider: str | None = None,
) -> ReconciliationReport:
    """Reconcile a Contract PDF against an AVR/Invoice PDF with dual citations and abstention."""
    started = time.perf_counter()
    reconciliation_id = str(uuid.uuid4())
    active_provider = (provider or settings.llm_provider).strip().lower()
    active_db_url = db_url or settings.database_url
    contract_sha = hashlib.sha256(contract_bytes).hexdigest()
    invoice_sha = hashlib.sha256(invoice_bytes).hexdigest()

    # 1. Fail-closed extraction on both PDFs (enforcing max_pdf_pages & hidden-text checks)
    try:
        raw_contract = extract_pdf_bytes(contract_bytes, filename=contract_filename)
        raw_invoice = extract_pdf_bytes(invoice_bytes, filename=invoice_filename)
    except Exception as exc:
        return ReconciliationReport(
            reconciliation_id=reconciliation_id,
            contract_filename=contract_filename,
            invoice_filename=invoice_filename,
            contract_sha256=contract_sha,
            invoice_sha256=invoice_sha,
            status=DocumentStatus.FAILED_CLOSED,
            recommended_action="needs_human",
            overall_confidence=0.0,
            abstained=True,
            abstention_reason=f"Could not extract PDF safely ({type(exc).__name__}: {exc}).",
            provider=active_provider,
            model="deterministic-reconcile-v1",
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    # 2. Scan raw text for injections & hidden PDF text; redact PII before persistence/LLM
    contract_inj = scan_prompt_injection(raw_contract.full_text)
    invoice_inj = scan_prompt_injection(raw_invoice.full_text)
    contract_doc, contract_pii = redact_extracted_document(raw_contract)
    invoice_doc, invoice_pii = redact_extracted_document(raw_invoice)
    total_pii = contract_pii + invoice_pii

    hidden_contract = list(contract_doc.hidden_text_findings)
    hidden_invoice = list(invoice_doc.hidden_text_findings)
    if (
        contract_inj.detected
        or invoice_inj.detected
        or hidden_contract
        or hidden_invoice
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
        return ReconciliationReport(
            reconciliation_id=reconciliation_id,
            contract_filename=contract_filename,
            invoice_filename=invoice_filename,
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
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    # 3. Parse structured contract terms & invoice from PII-redacted docs
    terms = parse_contract_terms(contract_doc)
    invoice = parse_structured_invoice(invoice_doc)
    discrepancies = _run_deterministic_reconciliation(contract_doc, invoice_doc, terms, invoice)

    # 4. Retrieve top compliance policy clauses via FastMCP Client
    await ensure_database_seeded(active_db_url)
    db_token = set_active_mcp_db_url(active_db_url)
    try:
        async with Client(mcp) as mcp_client:
            query_parts = [d.code.replace("_", " ") for d in discrepancies] or [
                "contract rate card amount cap scope vat"
            ]
            policy_res = await mcp_client.call_tool(
                "tool_search_policy_clauses",
                {"query": " ".join(query_parts), "top_k": 5},
            )
            policy_snippets: list[dict[str, str]] = list(policy_res.data or [])
    finally:
        reset_active_mcp_db_url(db_token)

    # 5. Semantic reconciliation (mock stub or real OpenAI/Ollama on redacted text only)
    try:
        llm_res = await reconcile_redacted_documents(
            contract_redacted_text=contract_doc.full_text,
            invoice_redacted_text=invoice_doc.full_text,
            contract_terms=terms,
            parsed_invoice=invoice,
            deterministic_discrepancies=discrepancies,
            policy_snippets=policy_snippets,
            provider=active_provider,
        )
    except LLMFailClosedError as exc:
        return ReconciliationReport(
            reconciliation_id=reconciliation_id,
            contract_filename=contract_filename,
            invoice_filename=invoice_filename,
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
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    existing_codes = {d.code for d in discrepancies}
    for sem in llm_res.discrepancies:
        code_clean = sem.code.strip().upper()
        if (
            sem.severity == "info"
            or _POLICY_ID_CODE_RE.match(code_clean)
            or code_clean in existing_codes
        ):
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
                contract_citation=(
                    find_citation(contract_doc, sem.contract_quote) if sem.contract_quote else None
                ),
                invoice_citation=(
                    find_citation(invoice_doc, sem.invoice_quote) if sem.invoice_quote else None
                ),
                policy_id=sem.policy_id,
            )
        )

    # 6. Confidence calibration & abstention logic
    abstention_reasons: list[str] = []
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

    if llm_res.abstain:
        abstention_reasons.append(
            llm_res.abstention_reason or "Model abstained due to ambiguous contract terms."
        )
        confidence = min(confidence, 0.65)

    abstained = bool(abstention_reasons) or confidence < _ABSTENTION_CONFIDENCE_THRESHOLD
    abstention_reason = "; ".join(abstention_reasons) if abstention_reasons else (
        f"Overall confidence ({confidence:.2f}) is below abstention threshold "
        f"({_ABSTENTION_CONFIDENCE_THRESHOLD:.2f})."
        if abstained
        else None
    )

    has_critical = any(d.severity == Severity.CRITICAL for d in discrepancies)
    if abstained:
        recommended_action = "needs_human"
    elif has_critical:
        recommended_action = "reject"
    else:
        recommended_action = "approve"

    return ReconciliationReport(
        reconciliation_id=reconciliation_id,
        contract_number=terms.contract_number,
        contract_filename=contract_filename,
        invoice_filename=invoice_filename,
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
