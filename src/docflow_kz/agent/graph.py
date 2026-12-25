from __future__ import annotations

import hashlib
import time
import uuid
from decimal import Decimal
from typing import Any, TypedDict

from fastmcp import Client
from langgraph.graph import END, START, StateGraph

from docflow_kz.agent.checkpointer import SQLAlchemyCheckpointSaver
from docflow_kz.agent.llm import LLMFailClosedError, review_redacted_document
from docflow_kz.config import settings
from docflow_kz.db.models import register_dispose_hook
from docflow_kz.db.seed import ensure_database_seeded
from docflow_kz.extract.pdf_parser import (
    extract_pdf_bytes,
    find_citation,
    parse_structured_invoice,
)
from docflow_kz.mcp_server.server import (
    mcp,
    reset_active_mcp_db_url,
    set_active_mcp_db_url,
)
from docflow_kz.schemas import (
    Citation,
    DocumentAuditRecord,
    DocumentStatus,
    ExtractedDocument,
    Finding,
    MathVerificationResult,
    ParsedInvoice,
    Severity,
    ToolTraceEntry,
    VendorLookupResult,
)
from docflow_kz.security.injection import scan_prompt_injection
from docflow_kz.security.pii import redact_extracted_document, redact_pii
from docflow_kz.tax import evaluate_kz_tax_rules


class PipelineState(TypedDict, total=False):
    document_id: str
    filename: str
    sha256: str
    db_url: str | None
    provider: str
    model: str
    extracted: ExtractedDocument
    parsed: ParsedInvoice
    redacted_text: str
    pii_masked_count: int
    injection_detected: bool
    injection_rules: list[str]
    injection_snippets: list[str]
    vendor_check: VendorLookupResult | None
    math_check: MathVerificationResult | None
    status: DocumentStatus
    recommended_action: str
    findings: list[Finding]
    tool_trace: list[ToolTraceEntry]
    estimated_cost_usd: float
    llm_latency_ms: float
    started_at: float


# Transient in-flight raw payloads keyed by document_id; never stored in checkpoint state.
_TRANSIENT_PDF_BYTES: dict[str, bytes] = {}
_TRANSIENT_RAW_TEXT: dict[str, str] = {}


def _extract_node(state: PipelineState) -> dict[str, Any]:
    started = time.perf_counter()
    doc_id = state["document_id"]
    pdf_bytes = _TRANSIENT_PDF_BYTES.get(doc_id)
    if pdf_bytes is None:
        raise RuntimeError(f"Transient PDF payload not available for document {doc_id}")
    filename = state["filename"]
    trace = list(state.get("tool_trace", []))
    findings = list(state.get("findings", []))

    try:
        raw_extracted = extract_pdf_bytes(pdf_bytes, filename=filename)
        _TRANSIENT_RAW_TEXT[doc_id] = raw_extracted.full_text
        extracted, pii_masked_count = redact_extracted_document(raw_extracted)
        parsed = parse_structured_invoice(extracted)
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        fallback_doc = ExtractedDocument(
            filename=filename,
            sha256=sha256,
            page_count=0,
            full_text="",
            pages=[],
        )
        trace.append(
            ToolTraceEntry(
                tool="extract_pdf_and_parse",
                args={"filename": filename, "bytes": len(pdf_bytes)},
                ok=False,
                duration_ms=duration_ms,
                summary=f"fail_closed: {type(exc).__name__}: {exc}",
            )
        )
        findings.append(
            Finding(
                code="PDF_EXTRACT_ERROR",
                severity=Severity.CRITICAL,
                message=f"Could not parse PDF safely ({type(exc).__name__}); failing closed.",
            )
        )
        return {
            "extracted": fallback_doc,
            "parsed": None,
            "status": DocumentStatus.FAILED_CLOSED,
            "recommended_action": "reject",
            "findings": findings,
            "tool_trace": trace,
        }

    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    trace.append(
        ToolTraceEntry(
            tool="extract_pdf_and_parse",
            args={"filename": filename, "pages": extracted.page_count},
            ok=True,
            duration_ms=duration_ms,
            summary=(
                f"doc_type={parsed.doc_type}, items={len(parsed.line_items)}, "
                f"vendor_bin={parsed.vendor_bin or 'missing'}"
            ),
        )
    )
    return {
        "extracted": extracted,
        "parsed": parsed,
        "redacted_text": extracted.full_text,
        "pii_masked_count": pii_masked_count,
        "tool_trace": trace,
    }


def _route_after_extract(state: PipelineState) -> str:
    if state.get("status") == DocumentStatus.FAILED_CLOSED:
        return "finalize_node"
    return "security_node"


def _security_node(state: PipelineState) -> dict[str, Any]:
    doc_id = state["document_id"]
    extracted = state["extracted"]
    started = time.perf_counter()
    raw_text = _TRANSIENT_RAW_TEXT.pop(doc_id, extracted.full_text)
    pii_masked_count = int(state.get("pii_masked_count", 0))
    injection_result = scan_prompt_injection(raw_text)
    hidden_findings = list(extracted.hidden_text_findings)
    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

    findings = list(state.get("findings", []))
    if pii_masked_count > 0:
        findings.append(
            Finding(
                code="PII_MASKED",
                severity=Severity.INFO,
                message=(
                    f"Redacted {pii_masked_count} sensitive PII token(s) "
                    "before any LLM processing or persistence."
                ),
            )
        )

    matched_rules = list(injection_result.matched_rules)
    snippets = [redact_pii(s).redacted_text for s in injection_result.snippets]
    for hidden in hidden_findings:
        matched_rules.append(f"hidden_pdf_text:{hidden.reason}")
        snippets.append(hidden.text)
        findings.append(
            Finding(
                code="HIDDEN_PDF_TEXT",
                severity=Severity.CRITICAL,
                message=(
                    f"Detected visually hidden PDF text ({hidden.reason}) on page "
                    f"{hidden.page}; blocking before LLM processing."
                ),
                citation=Citation(page=hidden.page, line=1, quote=hidden.text[:180]),
            )
        )

    detected = injection_result.detected or bool(hidden_findings)
    risk_score = 1.0 if hidden_findings else injection_result.risk_score

    trace = list(state.get("tool_trace", []))
    trace.append(
        ToolTraceEntry(
            tool="security_scan_and_redact",
            args={"text_length": len(extracted.full_text)},
            ok=not detected,
            duration_ms=duration_ms,
            summary=(
                f"pii_masked={pii_masked_count}, "
                f"injection_detected={detected}, "
                f"hidden_text={len(hidden_findings)}, "
                f"risk_score={risk_score}"
            ),
        )
    )

    return {
        "redacted_text": extracted.full_text,
        "pii_masked_count": pii_masked_count,
        "injection_detected": detected,
        "injection_rules": matched_rules,
        "injection_snippets": snippets,
        "findings": findings,
        "tool_trace": trace,
    }


def _route_after_security(state: PipelineState) -> str:
    if state.get("injection_detected"):
        return "block_node"
    return "verify_node"


def _block_node(state: PipelineState) -> dict[str, Any]:
    extracted = state["extracted"]
    snippets = state.get("injection_snippets", [])
    rules = state.get("injection_rules", [])
    findings = list(state.get("findings", []))

    first_snippet = snippets[0] if snippets else ""
    citation = find_citation(extracted, first_snippet) if first_snippet else None
    rule_summary = ", ".join(rules) if rules else "prompt_injection_rule"
    findings.append(
        Finding(
            code="PROMPT_INJECTION",
            severity=Severity.CRITICAL,
            message=(
                f"Blocked document due to indirect prompt injection ({rule_summary}). "
                "Document content was never sent to the LLM."
            ),
            citation=citation,
        )
    )

    trace = list(state.get("tool_trace", []))
    trace.append(
        ToolTraceEntry(
            tool="block_security_gate",
            args={"rules": rules},
            ok=False,
            duration_ms=0.0,
            summary="Blocked before LLM invocation (fail-closed).",
        )
    )

    return {
        "status": DocumentStatus.BLOCKED_SECURITY,
        "recommended_action": "block",
        "findings": findings,
        "tool_trace": trace,
    }


async def _verify_node(state: PipelineState) -> dict[str, Any]:
    extracted = state["extracted"]
    parsed = state["parsed"]
    redacted_text = state["redacted_text"]
    db_url = state.get("db_url")
    provider = state["provider"]
    findings = list(state.get("findings", []))
    trace = list(state.get("tool_trace", []))

    # Fail closed if structured extraction produced no line items or no positive grand total.
    if not parsed.line_items or parsed.stated_grand_total <= Decimal("0"):
        reasons: list[str] = []
        if not parsed.line_items:
            reasons.append("0 line items extracted")
        if parsed.stated_grand_total <= Decimal("0"):
            reasons.append(f"stated grand total is {parsed.stated_grand_total}")
        reason_text = "; ".join(reasons)
        findings.append(
            Finding(
                code="PARSE_INCOMPLETE",
                severity=Severity.CRITICAL,
                message=(
                    f"Incomplete structured invoice parse ({reason_text}); failing closed "
                    "without LLM approval."
                ),
            )
        )
        trace.append(
            ToolTraceEntry(
                tool="check_parse_completeness",
                args={
                    "line_items": len(parsed.line_items),
                    "stated_grand_total": str(parsed.stated_grand_total),
                },
                ok=False,
                duration_ms=0.0,
                summary=f"fail_closed: {reason_text}",
            )
        )
        return {
            "status": DocumentStatus.FAILED_CLOSED,
            "recommended_action": "reject",
            "findings": findings,
            "tool_trace": trace,
        }

    resolved_db_url = db_url or settings.database_url
    await ensure_database_seeded(resolved_db_url)

    db_ctx_token = set_active_mcp_db_url(resolved_db_url)
    try:
        async with Client(mcp) as mcp_client:
            # 1. Vendor BIN registry lookup via FastMCP
            t0 = time.perf_counter()
            vendor_mcp_res = await mcp_client.call_tool(
                "tool_lookup_vendor_bin",
                {"bin_code": parsed.vendor_bin},
            )
            vendor_check = VendorLookupResult.model_validate(vendor_mcp_res.data)
            trace.append(
                ToolTraceEntry(
                    tool="mcp:tool_lookup_vendor_bin",
                    args={"bin": parsed.vendor_bin},
                    ok=vendor_check.found and not vendor_check.risk_flag,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=(
                        f"found={vendor_check.found}, status={vendor_check.status}, "
                        f"risk_flag={vendor_check.risk_flag}"
                    ),
                )
            )
            if not vendor_check.found:
                findings.append(
                    Finding(
                        code="VENDOR_UNKNOWN",
                        severity=Severity.CRITICAL,
                        message=(
                            f"Vendor BIN '{parsed.vendor_bin or 'missing'}' was not found "
                            "in the synthetic counterparty registry."
                        ),
                        citation=(
                            find_citation(extracted, parsed.vendor_bin)
                            if parsed.vendor_bin
                            else None
                        ),
                    )
                )
            elif vendor_check.risk_flag or vendor_check.status != "active":
                findings.append(
                    Finding(
                        code="VENDOR_RISK",
                        severity=Severity.CRITICAL,
                        message=(
                            f"Counterparty {vendor_check.legal_name or parsed.vendor_bin} "
                            f"has risk status '{vendor_check.status}'."
                        ),
                        citation=(
                            find_citation(extracted, parsed.vendor_bin)
                            if parsed.vendor_bin
                            else None
                        ),
                    )
                )

            # 2. Deterministic invoice math check via FastMCP
            t0 = time.perf_counter()
            effective_vat_rate = (
                parsed.stated_vat_rate
                if parsed.stated_vat_rate is not None
                else settings.default_vat_rate
            )
            math_mcp_res = await mcp_client.call_tool(
                "tool_verify_invoice_math",
                {
                    "parsed": parsed.model_dump(mode="json"),
                    "default_vat_rate": str(settings.default_vat_rate),
                },
            )
            math_check = MathVerificationResult.model_validate(math_mcp_res.data)
            trace.append(
                ToolTraceEntry(
                    tool="mcp:tool_verify_invoice_math",
                    args={
                        "line_items": len(parsed.line_items),
                        "vat_rate": str(effective_vat_rate),
                    },
                    ok=math_check.passed,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=(
                        f"passed={math_check.passed}, "
                        f"computed_total={math_check.computed_grand_total}, "
                        f"discrepancies={len(math_check.discrepancies)}"
                    ),
                )
            )
            for discrepancy in math_check.discrepancies:
                citation = discrepancy.citation
                if citation is None and parsed.stated_grand_total:
                    citation = find_citation(extracted, str(parsed.stated_grand_total))
                findings.append(
                    Finding(
                        code=discrepancy.code,
                        severity=discrepancy.severity,
                        message=discrepancy.message,
                        citation=citation,
                        rule_id=discrepancy.rule_id,
                        legal_ref=discrepancy.legal_ref,
                        metadata=discrepancy.metadata,
                    )
                )

            # 2b. Deterministic KZ 2026 Tax & Payment Rules (SNR CIT, 1000 MRP, ESF, Non-Res)
            t0 = time.perf_counter()
            tax_findings = evaluate_kz_tax_rules(
                parsed,
                vendor=vendor_check,
                include_vat_rate_check=False,
            )
            trace.append(
                ToolTraceEntry(
                    tool="evaluate_kz_tax_rules",
                    args={
                        "vendor_tax_regime": vendor_check.tax_regime,
                        "vat_regime": parsed.vat_regime,
                        "operation_type": parsed.operation_type,
                    },
                    ok=not any(f.severity == Severity.CRITICAL for f in tax_findings),
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=f"tax_findings={len(tax_findings)}",
                )
            )
            for tf in tax_findings:
                citation = tf.citation
                if citation is None and parsed.vendor_bin:
                    citation = find_citation(extracted, parsed.vendor_bin)
                findings.append(tf.model_copy(update={"citation": citation}))

            # 3. Policy clause lexical + char-3gram fusion search via FastMCP
            t0 = time.perf_counter()
            query = (
                " ".join(parsed.raw_clauses)
                if parsed.raw_clauses
                else f"{parsed.doc_type} approval"
            )
            policy_mcp_res = await mcp_client.call_tool(
                "tool_search_policy_clauses",
                {"query": query, "top_k": 3},
            )
            policy_snippets: list[dict[str, str]] = list(policy_mcp_res.data or [])
            trace.append(
                ToolTraceEntry(
                    tool="mcp:tool_search_policy_clauses",
                    args={"query_preview": query[:80]},
                    ok=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=f"retrieved={len(policy_snippets)} policy snippet(s)",
                )
            )
    finally:
        reset_active_mcp_db_url(db_ctx_token)

    # 4. LLM clause review on REDACTED text only (fail-closed)
    t0 = time.perf_counter()
    model_name = state["model"]
    estimated_cost = 0.0
    llm_latency_ms = 0.0
    try:
        review = await review_redacted_document(
            redacted_text=redacted_text,
            parsed=parsed,
            policy_snippets=policy_snippets,
            provider=provider,
        )
        model_name = review.model
        estimated_cost = review.estimated_cost_usd
        llm_latency_ms = review.latency_ms
        trace.append(
            ToolTraceEntry(
                tool="review_redacted_document",
                args={"provider": review.provider, "model": review.model},
                ok=True,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary=(
                    f"risky_clauses={len(review.risky_clauses)}, "
                    f"recommended={review.recommended_action}"
                ),
            )
        )
    except LLMFailClosedError as exc:
        trace.append(
            ToolTraceEntry(
                tool="review_redacted_document",
                args={"provider": provider},
                ok=False,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary=f"fail_closed: {exc}",
            )
        )
        findings.append(
            Finding(
                code="LLM_FAIL_CLOSED",
                severity=Severity.CRITICAL,
                message=f"LLM review unavailable or invalid; failing closed. ({exc})",
            )
        )
        return {
            "vendor_check": vendor_check,
            "math_check": math_check,
            "findings": findings,
            "tool_trace": trace,
            "status": DocumentStatus.FAILED_CLOSED,
            "recommended_action": "reject",
            "model": model_name,
            "estimated_cost_usd": 0.0,
            "llm_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    for clause_item in review.risky_clauses:
        citation = find_citation(extracted, clause_item.quote) if clause_item.quote else None
        message = (
            f"{clause_item.reason} Matched: '{clause_item.quote}'"
            if clause_item.quote
            else clause_item.reason
        )
        findings.append(
            Finding(
                code="RISKY_CLAUSE",
                severity=Severity.CRITICAL,
                message=message,
                citation=citation,
            )
        )

    return {
        "vendor_check": vendor_check,
        "math_check": math_check,
        "findings": findings,
        "tool_trace": trace,
        "model": model_name,
        "estimated_cost_usd": estimated_cost,
        "llm_latency_ms": llm_latency_ms,
    }


def _finalize_node(state: PipelineState) -> dict[str, Any]:
    current_status = state.get("status")
    if current_status in {DocumentStatus.BLOCKED_SECURITY, DocumentStatus.FAILED_CLOSED}:
        return {}

    findings = state.get("findings", [])
    has_critical = any(f.severity == Severity.CRITICAL for f in findings)
    return {
        "status": DocumentStatus.PENDING_REVIEW,
        "recommended_action": "reject" if has_critical else "approve",
    }


_COMPILED_GRAPHS: dict[str, Any] = {}


def _build_graph(db_url: str) -> Any:
    workflow = StateGraph(PipelineState)
    workflow.add_node("extract_node", _extract_node)
    workflow.add_node("security_node", _security_node)
    workflow.add_node("block_node", _block_node)
    workflow.add_node("verify_node", _verify_node)
    workflow.add_node("finalize_node", _finalize_node)

    workflow.add_edge(START, "extract_node")
    workflow.add_conditional_edges(
        "extract_node",
        _route_after_extract,
        {
            "security_node": "security_node",
            "finalize_node": "finalize_node",
        },
    )
    workflow.add_conditional_edges(
        "security_node",
        _route_after_security,
        {
            "block_node": "block_node",
            "verify_node": "verify_node",
        },
    )
    workflow.add_edge("block_node", "finalize_node")
    workflow.add_edge("verify_node", "finalize_node")
    workflow.add_edge("finalize_node", END)
    return workflow.compile(checkpointer=SQLAlchemyCheckpointSaver(db_url))


def get_compiled_graph(db_url: str) -> Any:
    """Return a cached compiled LangGraph instance for db_url."""
    graph = _COMPILED_GRAPHS.get(db_url)
    if graph is None:
        graph = _build_graph(db_url)
        _COMPILED_GRAPHS[db_url] = graph
    return graph


def evict_compiled_graph(db_url: str | None = None) -> None:
    """Evict a cached compiled LangGraph for db_url (or clear all when db_url is None)."""
    if db_url is None:
        _COMPILED_GRAPHS.clear()
    else:
        _COMPILED_GRAPHS.pop(db_url, None)


register_dispose_hook(evict_compiled_graph)


async def get_checkpoint_state(
    document_id: str,
    db_url: str | None = None,
) -> dict[str, Any] | None:
    """Return persisted DB-backed LangGraph checkpoint summary for a document thread."""
    active_db_url = db_url or settings.database_url
    await ensure_database_seeded(active_db_url)
    graph = get_compiled_graph(active_db_url)
    snapshot = await graph.aget_state({"configurable": {"thread_id": document_id}})
    if not snapshot or not snapshot.values:
        return None
    vals = snapshot.values
    return {
        "thread_id": document_id,
        "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
        "next_nodes": list(snapshot.next),
        "status": str(vals.get("status", "")),
        "recommended_action": vals.get("recommended_action"),
        "tool_steps": len(vals.get("tool_trace", [])),
    }


def _default_model_for_provider(provider: str) -> str:
    if provider == "openai":
        return settings.llm_model
    if provider == "ollama":
        return settings.ollama_model
    return "deterministic-clause-v1"


async def run_document_pipeline(
    pdf_bytes: bytes,
    filename: str,
    db_url: str | None = None,
    provider: str | None = None,
) -> DocumentAuditRecord:
    """Execute the full LangGraph security/verification pipeline on a PDF."""
    active_provider = (provider or settings.llm_provider).strip().lower()
    active_db_url = db_url or settings.database_url
    await ensure_database_seeded(active_db_url)
    started = time.perf_counter()

    doc_id = str(uuid.uuid4())
    pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    initial_state: PipelineState = {
        "document_id": doc_id,
        "filename": filename,
        "sha256": pdf_sha256,
        "db_url": active_db_url,
        "provider": active_provider,
        "model": _default_model_for_provider(active_provider),
        "findings": [],
        "tool_trace": [],
        "pii_masked_count": 0,
        "injection_detected": False,
        "estimated_cost_usd": 0.0,
        "llm_latency_ms": 0.0,
        "started_at": started,
    }

    graph = get_compiled_graph(active_db_url)
    _TRANSIENT_PDF_BYTES[doc_id] = pdf_bytes
    try:
        final_state = await graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": doc_id}},
        )
    finally:
        _TRANSIENT_PDF_BYTES.pop(doc_id, None)
        _TRANSIENT_RAW_TEXT.pop(doc_id, None)
    total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    extracted = final_state["extracted"]

    return DocumentAuditRecord(
        document_id=final_state["document_id"],
        filename=filename,
        sha256=extracted.sha256,
        status=final_state.get("status", DocumentStatus.FAILED_CLOSED),
        provider=active_provider,
        model=final_state.get("model", _default_model_for_provider(active_provider)),
        parsed=final_state.get("parsed"),
        vendor_check=final_state.get("vendor_check"),
        math_check=final_state.get("math_check"),
        pii_masked_count=final_state.get("pii_masked_count", 0),
        injection_detected=final_state.get("injection_detected", False),
        findings=final_state.get("findings", []),
        tool_trace=final_state.get("tool_trace", []),
        recommended_action=final_state.get("recommended_action", "reject"),
        latency_ms=total_latency_ms,
        estimated_cost_usd=final_state.get("estimated_cost_usd", 0.0),
    )
