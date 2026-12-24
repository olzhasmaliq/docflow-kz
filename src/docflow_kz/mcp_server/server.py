from __future__ import annotations

import math
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

from fastmcp import FastMCP
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError, ProgrammingError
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
RRF_K = 60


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
    except (OperationalError, ProgrammingError):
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


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text) if len(tok) >= 2]


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if len(cleaned) < n:
        return Counter([cleaned]) if cleaned else Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def _cosine_similarity(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


async def search_policy_clauses(
    query: str,
    top_k: int = 3,
    db_url: str | None = None,
) -> list[dict[str, str]]:
    """Hybrid retrieval (lexical token overlap + char 3-gram cosine) fused via RRF."""
    resolved_url = db_url or settings.database_url
    await _ensure_seeded(resolved_url, PolicyClauseRow)

    query_tokens = set(_tokenize(query))
    query_vec = _char_ngrams(query, n=3)

    engine = create_async_engine_for_url(resolved_url)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with session_factory() as session:
            result = await session.execute(select(PolicyClauseRow))
            rows = list(result.scalars().all())
    finally:
        await engine.dispose()

    if not rows:
        return []

    lexical_scores: list[tuple[float, str]] = []
    dense_scores: list[tuple[float, str]] = []
    row_by_id = {row.id: row for row in rows}

    for row in rows:
        corpus = f"{row.title} {row.body} {row.keywords}"
        doc_tokens = set(_tokenize(corpus))
        lex = float(len(query_tokens & doc_tokens))
        cos = _cosine_similarity(query_vec, _char_ngrams(corpus, n=3))
        lexical_scores.append((lex, row.id))
        dense_scores.append((cos, row.id))

    lexical_scores.sort(key=lambda item: (-item[0], item[1]))
    dense_scores.sort(key=lambda item: (-item[0], item[1]))

    rrf: dict[str, float] = {row.id: 0.0 for row in rows}
    for rank, (score, doc_id) in enumerate(lexical_scores, start=1):
        if score > 0:
            rrf[doc_id] += 1.0 / (RRF_K + rank)
    for rank, (score, doc_id) in enumerate(dense_scores, start=1):
        if score > 0:
            rrf[doc_id] += 1.0 / (RRF_K + rank)

    ranked_ids = sorted(rrf.keys(), key=lambda doc_id: (-rrf[doc_id], doc_id))
    limit = max(0, top_k)
    return [
        {
            "id": row_by_id[doc_id].id,
            "title": row_by_id[doc_id].title,
            "body": row_by_id[doc_id].body,
            "keywords": row_by_id[doc_id].keywords,
            "rrf_score": f"{rrf[doc_id]:.4f}",
        }
        for doc_id in ranked_ids[:limit]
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
    """Read-only hybrid RRF search across KZ corporate accounting and compliance policies."""
    return await search_policy_clauses(query=query, top_k=top_k)


if __name__ == "__main__":
    mcp.run()
