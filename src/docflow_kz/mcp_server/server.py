from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

from fastmcp import FastMCP
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docflow_kz.config import settings
from docflow_kz.db.models import PolicyClauseRow, VendorRow, create_async_engine_for_url
from docflow_kz.db.seed import seed_database
from docflow_kz.schemas import (
    Finding,
    MathVerificationResult,
    ParsedInvoice,
    Severity,
    VendorLookupResult,
)

MONEY_QUANT = Decimal("0.01")
MATH_TOLERANCE = Decimal("0.05")
TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _round_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def verify_invoice_math(
    parsed: ParsedInvoice,
    default_vat_rate: Decimal = Decimal("0.12"),
) -> MathVerificationResult:
    """Deterministically verify line items, subtotal, VAT, and grand total using Decimal."""
    discrepancies: list[Finding] = []
    vat_rate = parsed.stated_vat_rate if parsed.stated_vat_rate is not None else default_vat_rate

    for idx, item in enumerate(parsed.line_items, start=1):
        expected_line = _round_money(item.quantity * item.unit_price)
        stated_line = _round_money(item.line_total)
        if abs(expected_line - stated_line) > MATH_TOLERANCE:
            discrepancies.append(
                Finding(
                    code="LINE_TOTAL_MISMATCH",
                    severity=Severity.CRITICAL,
                    message=(
                        f"Line {idx} ('{item.description}'): expected {expected_line} "
                        f"({item.quantity} * {item.unit_price}), stated {stated_line}"
                    ),
                )
            )

    if parsed.line_items:
        computed_subtotal = _round_money(
            sum((item.line_total for item in parsed.line_items), Decimal("0"))
        )
    else:
        computed_subtotal = _round_money(parsed.stated_subtotal)

    stated_subtotal = _round_money(parsed.stated_subtotal)
    if abs(computed_subtotal - stated_subtotal) > MATH_TOLERANCE:
        discrepancies.append(
            Finding(
                code="SUBTOTAL_MISMATCH",
                severity=Severity.CRITICAL,
                message=(
                    f"Subtotal mismatch: computed {computed_subtotal} vs stated {stated_subtotal}"
                ),
            )
        )

    computed_vat = _round_money(computed_subtotal * vat_rate)
    stated_vat = _round_money(parsed.stated_vat_amount)
    if abs(computed_vat - stated_vat) > MATH_TOLERANCE:
        discrepancies.append(
            Finding(
                code="VAT_MISMATCH",
                severity=Severity.CRITICAL,
                message=(
                    f"VAT mismatch at rate {vat_rate}: "
                    f"computed {computed_vat} vs stated {stated_vat}"
                ),
            )
        )

    computed_grand_total = _round_money(computed_subtotal + computed_vat)
    stated_grand_total = _round_money(parsed.stated_grand_total)
    if abs(computed_grand_total - stated_grand_total) > MATH_TOLERANCE:
        discrepancies.append(
            Finding(
                code="GRAND_TOTAL_MISMATCH",
                severity=Severity.CRITICAL,
                message=(
                    f"Grand total mismatch: computed {computed_grand_total} "
                    f"vs stated {stated_grand_total}"
                ),
            )
        )

    return MathVerificationResult(
        passed=len(discrepancies) == 0,
        computed_subtotal=computed_subtotal,
        computed_vat=computed_vat,
        computed_grand_total=computed_grand_total,
        discrepancies=discrepancies,
    )


async def _ensure_seeded(db_url: str, table_model: type[VendorRow] | type[PolicyClauseRow]) -> None:
    engine = create_async_engine_for_url(db_url)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    needs_seed = False
    try:
        async with session_factory() as session:
            count = await session.scalar(select(func.count()).select_from(table_model))
            needs_seed = (count or 0) == 0
    except OperationalError:
        needs_seed = True
    finally:
        await engine.dispose()

    if needs_seed:
        await seed_database(db_url)


async def lookup_vendor_bin(bin_code: str, db_url: str | None = None) -> VendorLookupResult:
    """Look up a KZ vendor BIN in the synthetic registry DB."""
    resolved_url = db_url or settings.database_url
    cleaned = bin_code.strip()
    await _ensure_seeded(resolved_url, VendorRow)

    engine = create_async_engine_for_url(resolved_url)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with session_factory() as session:
            row = await session.get(VendorRow, cleaned)
            if row is None:
                return VendorLookupResult(
                    bin=cleaned,
                    found=False,
                    legal_name=None,
                    status="unknown",
                    risk_flag=True,
                    source="synthetic_registry",
                )
            return VendorLookupResult(
                bin=row.bin,
                found=True,
                legal_name=row.legal_name,
                status=row.status,
                risk_flag=row.risk_flag,
                source="synthetic_registry",
            )
    finally:
        await engine.dispose()


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in TOKEN_RE.findall(text) if len(tok) >= 2}


async def search_policy_clauses(
    query: str,
    top_k: int = 3,
    db_url: str | None = None,
) -> list[dict[str, str]]:
    """Retrieve top_k relevant corporate policy clauses via deterministic token overlap."""
    resolved_url = db_url or settings.database_url
    await _ensure_seeded(resolved_url, PolicyClauseRow)

    query_tokens = _tokenize(query)
    engine = create_async_engine_for_url(resolved_url)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with session_factory() as session:
            result = await session.execute(select(PolicyClauseRow))
            rows = list(result.scalars().all())
    finally:
        await engine.dispose()

    scored: list[tuple[int, PolicyClauseRow]] = []
    for row in rows:
        doc_tokens = _tokenize(f"{row.title} {row.body} {row.keywords}")
        overlap = len(query_tokens & doc_tokens)
        scored.append((overlap, row))

    scored.sort(key=lambda item: (-item[0], item[1].id))
    limit = max(0, top_k)
    return [
        {
            "id": row.id,
            "title": row.title,
            "body": row.body,
            "keywords": row.keywords,
        }
        for _, row in scored[:limit]
    ]


mcp = FastMCP("docflow-kz")


@mcp.tool()
async def tool_lookup_vendor_bin(bin_code: str) -> dict[str, object]:
    """Read-only lookup of a Kazakhstan vendor BIN in the synthetic registry."""
    result = await lookup_vendor_bin(bin_code=bin_code)
    return result.model_dump(mode="json")


@mcp.tool()
def tool_verify_invoice_math(
    parsed: ParsedInvoice,
    default_vat_rate: str = "0.12",
) -> dict[str, object]:
    """Read-only deterministic verification of invoice line items, subtotal, VAT, and total."""
    result = verify_invoice_math(parsed=parsed, default_vat_rate=Decimal(default_vat_rate))
    return result.model_dump(mode="json")


@mcp.tool()
async def tool_search_policy_clauses(query: str, top_k: int = 3) -> list[dict[str, str]]:
    """Read-only token-overlap search across KZ corporate accounting and compliance policies."""
    return await search_policy_clauses(query=query, top_k=top_k)


if __name__ == "__main__":
    mcp.run()
