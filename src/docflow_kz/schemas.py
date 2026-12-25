from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentStatus(StrEnum):
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    BLOCKED_SECURITY = "blocked_security"
    FAILED_CLOSED = "failed_closed"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class LineItem(BaseModel):
    description: str
    quantity: Decimal = Field(default=Decimal("1"))
    unit_price: Decimal
    line_total: Decimal
    unit: str = ""


class Citation(BaseModel):
    page: int = Field(ge=1)
    line: int = Field(ge=1)
    quote: str


class Finding(BaseModel):
    code: str
    severity: Severity
    message: str
    citation: Citation | None = None
    rule_id: str | None = None
    legal_ref: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PIIMatch(BaseModel):
    entity_type: str  # "IIN", "IBAN", "CARD_PAN"
    placeholder: str
    page: int | None = None
    line: int | None = None


class PIIRedactionResult(BaseModel):
    redacted_text: str
    matches: list[PIIMatch] = Field(default_factory=list)
    masked_count: int = 0


class InjectionScanResult(BaseModel):
    detected: bool
    risk_score: float = Field(ge=0.0, le=1.0)
    matched_rules: list[str] = Field(default_factory=list)
    snippets: list[str] = Field(default_factory=list)


class ExtractedPage(BaseModel):
    page: int
    lines: list[str]
    tables: list[list[list[str]]] = Field(default_factory=list)


class HiddenTextFinding(BaseModel):
    page: int = Field(ge=1)
    reason: str  # "white_text" | "tiny_font" | "off_page"
    text: str


class ExtractedDocument(BaseModel):
    filename: str
    sha256: str
    page_count: int
    full_text: str
    pages: list[ExtractedPage]
    hidden_text_findings: list[HiddenTextFinding] = Field(default_factory=list)


class ParsedInvoice(BaseModel):
    doc_type: str = "AVR"  # AVR | INVOICE | CONTRACT
    doc_number: str = ""
    doc_date: str = ""
    act_signing_date: str = ""
    esf_date: str = ""
    payment_date: str = ""
    payment_method: Literal["wire", "cash", "unknown"] = "unknown"
    vendor_name: str = ""
    vendor_bin: str = ""
    buyer_name: str = ""
    buyer_tax_regime: Literal["our_vat", "our_non_vat", "snr_simplified", "unknown"] = "our_vat"
    buyer_entity_type: Literal["too", "ip", "unknown"] = "too"
    currency: str = "KZT"
    line_items: list[LineItem] = Field(default_factory=list)
    stated_subtotal: Decimal = Decimal("0")
    stated_vat_rate: Decimal | None = None
    stated_vat_amount: Decimal = Decimal("0")
    stated_grand_total: Decimal = Decimal("0")
    vat_regime: Literal[
        "standard",
        "reduced_medical",
        "reduced_media",
        "zero_rated",
        "exempt",
        "unknown",
    ] = "unknown"
    vat_inclusive: bool = False
    operation_type: Literal[
        "standard_services",
        "utilities_comms_rail",
        "non_resident_reverse_vat",
        "export_goods",
    ] = "standard_services"
    income_type: Literal[
        "services_in_kz",
        "royalty_software",
        "international_transport",
        "other",
    ] = "services_in_kz"
    place_of_supply_in_kz: bool = True
    has_residency_certificate: bool = False
    raw_clauses: list[str] = Field(default_factory=list)


class MathVerificationResult(BaseModel):
    passed: bool
    computed_subtotal: Decimal
    computed_vat: Decimal
    computed_grand_total: Decimal
    discrepancies: list[Finding] = Field(default_factory=list)


class VendorLookupResult(BaseModel):
    bin: str
    found: bool
    legal_name: str | None = None
    status: str = "unknown"  # active | suspended | tax_debt | unknown
    risk_flag: bool = True
    tax_regime: Literal["our_vat", "our_non_vat", "snr_simplified", "non_resident"] = "our_vat"
    entity_type: Literal["too", "ip", "non_resident"] = "too"
    source: str = "synthetic_registry"


class ToolTraceEntry(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    duration_ms: float = 0.0
    summary: str = ""


class DocumentAuditRecord(BaseModel):
    document_id: str
    filename: str
    sha256: str
    status: DocumentStatus
    provider: str
    model: str
    parsed: ParsedInvoice | None = None
    vendor_check: VendorLookupResult | None = None
    math_check: MathVerificationResult | None = None
    pii_masked_count: int = 0
    injection_detected: bool = False
    findings: list[Finding] = Field(default_factory=list)
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    recommended_action: str = "review"  # approve | reject | block
    reviewer_note: str | None = None
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DecisionRequest(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    note: str = ""


class DecisionEventRecord(BaseModel):
    id: int
    document_id: str
    reviewer: str
    decision: str
    note: str = ""
    previous_status: str
    timestamp: datetime


class ContractRateItem(BaseModel):
    description: str
    unit_price: Decimal
    max_quantity: Decimal | None = None
    unit: str = ""


class ContractTerms(BaseModel):
    contract_number: str = ""
    contract_date: str = ""
    vendor_bin: str = ""
    vendor_name: str = ""
    valid_from: str = ""
    valid_until: str = ""
    max_amount: Decimal | None = None
    vat_mode: Literal["standard", "exempt", "unknown"] = "unknown"
    vat_regime: Literal[
        "standard",
        "reduced_medical",
        "reduced_media",
        "zero_rated",
        "exempt",
        "unknown",
    ] = "unknown"
    stated_vat_rate: Decimal | None = None
    payment_terms_days: int | None = None
    rate_card: list[ContractRateItem] = Field(default_factory=list)
    scope_items: list[str] = Field(default_factory=list)
    penalty_rate_daily: Decimal | None = None


class ReconciliationDiscrepancy(BaseModel):
    code: str
    severity: Severity
    explanation: str
    financial_impact_kzt: Decimal | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    contract_citation: Citation | None = None
    invoice_citation: Citation | None = None
    policy_id: str | None = None
    rule_id: str | None = None
    legal_ref: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReconciliationReport(BaseModel):
    reconciliation_id: str
    contract_number: str = ""
    contract_filename: str
    invoice_filename: str
    addendum_filename: str | None = None
    contract_sha256: str
    invoice_sha256: str
    status: DocumentStatus
    recommended_action: Literal["approve", "reject", "needs_human", "block"]
    overall_confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool = False
    abstention_reason: str | None = None
    is_finalized: bool = False
    reviewer_note: str | None = None
    contract_terms: ContractTerms | None = None
    parsed_invoice: ParsedInvoice | None = None
    discrepancies: list[ReconciliationDiscrepancy] = Field(default_factory=list)
    pii_masked_count: int = 0
    injection_detected: bool = False
    provider: str = "mock"
    model: str = "deterministic-reconcile-v1"
    prompt_version: str = "reconcile-prompt-v2"
    policy_version: str = "kz-policies-v2.0"
    tax_rules_version: str = "kz-tax-2026.1"
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ReconciliationDecisionRequest(BaseModel):
    decision: Literal["approve", "reject", "escalate", "comment"]
    note: str = ""


class ReconciliationDecisionEventRecord(BaseModel):
    id: int
    reconciliation_id: str
    sequence_no: int
    event_type: Literal["comment", "escalated", "approved", "rejected"]
    is_final: bool
    reviewer: str
    note: str = ""
    previous_status: str
    new_status: str
    timestamp: datetime
