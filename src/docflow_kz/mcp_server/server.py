from __future__ import annotations

import argparse
import math
import os
import re
from collections import Counter
from contextvars import ContextVar, Token
from decimal import ROUND_HALF_UP, Decimal

from fastmcp import FastMCP
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from docflow_kz.config import settings
from docflow_kz.db.models import PolicyClauseRow, VendorRow, get_session_factory
from docflow_kz.db.seed import ensure_database_seeded
from docflow_kz.schemas import (
    Finding,
    MathVerificationResult,
    ParsedInvoice,
    Severity,
    VendorLookupResult,
)
from docflow_kz.security.auth import authenticate_headers, resolve_auth_config
from docflow_kz.tax import (
    check_vat_rate_for_date,
    compute_vat_breakdown,
    resolve_expected_vat_rate,
    resolve_turnover_date,
)

MONEY_QUANT = Decimal("0.01")
MATH_TOLERANCE = Decimal("0.05")
TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
FUSION_K = 60
MIN_BM25_SCORE = 1.8
MIN_CHAR3_COSINE = 0.08
MIN_STANDALONE_COSINE = 0.16
MIN_SUPPORT_COSINE = 0.05

STOPWORDS: frozenset[str] = frozenset(
    {
        # Russian
        "при",
        "на",
        "более",
        "менее",
        "для",
        "или",
        "по",
        "от",
        "до",
        "без",
        "из",
        "за",
        "под",
        "над",
        "что",
        "как",
        "чем",
        "все",
        "его",
        "их",
        "это",
        "но",
        "не",
        "же",
        "ли",
        "бы",
        "так",
        "уже",
        "если",
        "либо",
        "также",
        "между",
        "после",
        "перед",
        "через",
        "только",
        "может",
        "быть",
        # English
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "more",
        "than",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "not",
        "but",
        "can",
        "may",
        "will",
        "shall",
        "into",
        "onto",
        "per",
        "any",
        "all",
        "under",
        "only",
        "what",
        "when",
        "where",
        # Kazakh
        "және",
        "үшін",
        "бойынша",
        "мен",
        "бен",
        "пен",
        "туралы",
        "арқылы",
        "емес",
        "бар",
        "жоқ",
        "бұл",
        "сол",
        "бір",
        "де",
        "да",
        "те",
        "та",
        "қай",
    }
)

# Scoped DB URL override for in-process FastMCP calls (never exposed as an external tool arg).
_ACTIVE_MCP_DB_URL: ContextVar[str | None] = ContextVar("_active_mcp_db_url", default=None)


def set_active_mcp_db_url(db_url: str | None) -> Token[str | None]:
    """Bind the DB URL used by in-process FastMCP tool calls in the current async context."""
    return _ACTIVE_MCP_DB_URL.set(db_url)


def reset_active_mcp_db_url(token: Token[str | None]) -> None:
    """Restore the previous in-process FastMCP DB URL context."""
    _ACTIVE_MCP_DB_URL.reset(token)


def _round_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def verify_invoice_math(
    parsed: ParsedInvoice,
    default_vat_rate: Decimal | None = None,
) -> MathVerificationResult:
    """Deterministically verify line items, subtotal, VAT (date-versioned/inclusive), and total."""
    discrepancies: list[Finding] = []
    turnover_date, _ = resolve_turnover_date(parsed)

    if parsed.stated_vat_rate is not None:
        vat_rate = parsed.stated_vat_rate
    else:
        vat_rate = resolve_expected_vat_rate(
            parsed.vat_regime,
            turnover_date,
            fallback_rate=default_vat_rate,
        )

    if not parsed.line_items or parsed.stated_grand_total <= Decimal("0"):
        missing_parts: list[str] = []
        if not parsed.line_items:
            missing_parts.append("no line items extracted")
        if parsed.stated_grand_total <= Decimal("0"):
            missing_parts.append(
                f"stated grand total is missing or non-positive ({parsed.stated_grand_total})"
            )
        discrepancies.append(
            Finding(
                code="PARSE_INCOMPLETE",
                severity=Severity.CRITICAL,
                message=(
                    "Cannot verify invoice math safely: " + "; ".join(missing_parts) + "."
                ),
            )
        )
        return MathVerificationResult(
            passed=False,
            computed_subtotal=Decimal("0.00"),
            computed_vat=Decimal("0.00"),
            computed_grand_total=Decimal("0.00"),
            discrepancies=discrepancies,
        )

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

    lines_sum = _round_money(
        sum((item.line_total for item in parsed.line_items), Decimal("0"))
    )
    stated_subtotal = _round_money(parsed.stated_subtotal)
    stated_vat = _round_money(parsed.stated_vat_amount)
    stated_grand_total = _round_money(parsed.stated_grand_total)

    if parsed.vat_inclusive:
        computed_subtotal, computed_vat, computed_grand_total = compute_vat_breakdown(
            lines_sum,
            vat_rate,
            vat_inclusive=True,
        )
        if stated_subtotal > Decimal("0") and abs(computed_subtotal - stated_subtotal) > (
            MATH_TOLERANCE
        ):
            discrepancies.append(
                Finding(
                    code="SUBTOTAL_MISMATCH",
                    severity=Severity.CRITICAL,
                    message=(
                        f"VAT-inclusive subtotal mismatch: computed {computed_subtotal} "
                        f"vs stated {stated_subtotal}"
                    ),
                )
            )
    else:
        computed_subtotal, computed_vat, computed_grand_total = compute_vat_breakdown(
            lines_sum,
            vat_rate,
            vat_inclusive=False,
        )
        if abs(computed_subtotal - stated_subtotal) > MATH_TOLERANCE:
            discrepancies.append(
                Finding(
                    code="SUBTOTAL_MISMATCH",
                    severity=Severity.CRITICAL,
                    message=(
                        f"Subtotal mismatch: computed {computed_subtotal} vs stated "
                        f"{stated_subtotal}"
                    ),
                )
            )

    if abs(computed_vat - stated_vat) > MATH_TOLERANCE:
        discrepancies.append(
            Finding(
                code="VAT_MISMATCH",
                severity=Severity.CRITICAL,
                message=(
                    f"VAT mismatch at rate {vat_rate} "
                    f"({'inclusive' if parsed.vat_inclusive else 'exclusive'}): "
                    f"computed {computed_vat} vs stated {stated_vat}"
                ),
            )
        )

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

    outdated = check_vat_rate_for_date(parsed)
    if outdated is not None:
        discrepancies.append(outdated)

    return MathVerificationResult(
        passed=len(discrepancies) == 0,
        computed_subtotal=computed_subtotal,
        computed_vat=computed_vat,
        computed_grand_total=computed_grand_total,
        discrepancies=discrepancies,
    )


async def lookup_vendor_bin(
    bin_code: str,
    db_url: str | None = None,
    *,
    session: AsyncSession | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> VendorLookupResult:
    """Look up a KZ vendor BIN in the synthetic registry DB."""
    cleaned = bin_code.strip()

    if session is not None:
        row = await session.get(VendorRow, cleaned)
    else:
        factory = session_factory
        if factory is None:
            resolved_url = db_url or settings.database_url
            await ensure_database_seeded(resolved_url)
            factory = get_session_factory(resolved_url)
        async with factory() as db_session:
            row = await db_session.get(VendorRow, cleaned)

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
        tax_regime=row.tax_regime,
        entity_type=row.entity_type,
        source="synthetic_registry",
    )


def _tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    raw = [tok.lower() for tok in TOKEN_RE.findall(text) if len(tok) >= 2]
    if not remove_stopwords:
        return raw
    filtered = [tok for tok in raw if tok not in STOPWORDS]
    return filtered or raw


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


def rank_policy_clauses(
    query: str,
    policies: list[dict[str, str]],
    *,
    top_k: int = 3,
    min_bm25: float = MIN_BM25_SCORE,
    min_cosine: float = MIN_CHAR3_COSINE,
) -> list[dict[str, str]]:
    """Stopword-filtered IDF/BM25 + char-3gram RRF fusion with relevance confidence floor."""
    if not policies or not query.strip():
        return []

    q_tokens = _tokenize(query, remove_stopwords=True)
    q_vec = _char_ngrams(query, n=3)

    doc_tf: dict[str, Counter[str]] = {}
    doc_len: dict[str, int] = {}
    doc_ngrams: dict[str, Counter[str]] = {}
    df: Counter[str] = Counter()
    by_id: dict[str, dict[str, str]] = {}

    for p in policies:
        pid = p["id"]
        by_id[pid] = p
        corpus = f"{p['title']} {p['body']} {p.get('keywords', '')}"
        toks = _tokenize(corpus, remove_stopwords=True)
        doc_tf[pid] = Counter(toks)
        doc_len[pid] = len(toks)
        doc_ngrams[pid] = _char_ngrams(corpus, n=3)
        for tok in set(toks):
            df[tok] += 1

    num_docs = len(policies)
    avg_dl = sum(doc_len.values()) / max(num_docs, 1)
    idf = {
        tok: math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))
        for tok, freq in df.items()
    }

    k1 = 1.5
    b = 0.75
    bm25_scores: list[tuple[float, str]] = []
    ngram_scores: list[tuple[float, str]] = []
    bm25_by_id: dict[str, float] = {}
    cos_by_id: dict[str, float] = {}

    for p in policies:
        pid = p["id"]
        tf = doc_tf[pid]
        dl = doc_len[pid]
        bm25 = 0.0
        for tok in q_tokens:
            freq = tf.get(tok, 0)
            if freq <= 0:
                continue
            tok_idf = idf.get(tok, 0.0)
            denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            bm25 += tok_idf * ((freq * (k1 + 1.0)) / denom)
        cos = _cosine_similarity(q_vec, doc_ngrams[pid])
        bm25_by_id[pid] = bm25
        cos_by_id[pid] = cos
        bm25_scores.append((bm25, pid))
        ngram_scores.append((cos, pid))

    bm25_scores.sort(key=lambda item: (-item[0], item[1]))
    ngram_scores.sort(key=lambda item: (-item[0], item[1]))

    fusion: dict[str, float] = {p["id"]: 0.0 for p in policies}
    for rank, (score, pid) in enumerate(bm25_scores, start=1):
        if score >= min_bm25:
            fusion[pid] += 1.0 / (FUSION_K + rank)
    for rank, (score, pid) in enumerate(ngram_scores, start=1):
        if score >= min_cosine:
            fusion[pid] += 1.0 / (FUSION_K + rank)

    eligible_ids = [
        pid
        for pid in fusion
        if (bm25_by_id[pid] >= min_bm25 and cos_by_id[pid] >= MIN_SUPPORT_COSINE)
        or cos_by_id[pid] >= MIN_STANDALONE_COSINE
    ]
    if not eligible_ids:
        return []

    ranked_ids = sorted(eligible_ids, key=lambda pid: (-fusion[pid], -cos_by_id[pid], pid))
    limit = max(0, top_k)
    return [
        {
            "id": by_id[pid]["id"],
            "title": by_id[pid]["title"],
            "body": by_id[pid]["body"],
            "keywords": by_id[pid].get("keywords", ""),
            "fusion_score": f"{fusion[pid]:.4f}",
            "rrf_score": f"{fusion[pid]:.4f}",
            "bm25_score": f"{bm25_by_id[pid]:.4f}",
            "char3_cosine": f"{cos_by_id[pid]:.4f}",
        }
        for pid in ranked_ids[:limit]
    ]


async def search_policy_clauses(
    query: str,
    top_k: int = 3,
    db_url: str | None = None,
    *,
    session: AsyncSession | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> list[dict[str, str]]:
    """Stopword-filtered BM25 + char-3gram RRF search across policy clauses."""
    if session is not None:
        result = await session.execute(select(PolicyClauseRow))
        rows = list(result.scalars().all())
    else:
        factory = session_factory
        if factory is None:
            resolved_url = db_url or settings.database_url
            await ensure_database_seeded(resolved_url)
            factory = get_session_factory(resolved_url)
        async with factory() as db_session:
            result = await db_session.execute(select(PolicyClauseRow))
            rows = list(result.scalars().all())

    if not rows:
        return []

    policies = [
        {
            "id": row.id,
            "title": row.title,
            "body": row.body,
            "keywords": row.keywords,
        }
        for row in rows
    ]
    return rank_policy_clauses(query, policies, top_k=top_k)


mcp = FastMCP("docflow-kz")


@mcp.custom_route("/health", methods=["GET"])
async def mcp_health(_request: Request) -> JSONResponse:
    """Liveness endpoint for container healthchecks when running over HTTP/SSE."""
    return JSONResponse({"status": "ok", "service": "docflow-kz-mcp"})


@mcp.tool()
async def tool_lookup_vendor_bin(bin_code: str) -> dict[str, object]:
    """Read-only lookup of a Kazakhstan vendor BIN in the synthetic registry."""
    result = await lookup_vendor_bin(bin_code=bin_code, db_url=_ACTIVE_MCP_DB_URL.get())
    return result.model_dump(mode="json")


@mcp.tool()
def tool_verify_invoice_math(
    parsed: ParsedInvoice,
    default_vat_rate: str | None = None,
) -> dict[str, object]:
    """Read-only deterministic verification of invoice line items, subtotal, VAT, and total."""
    resolved_rate = (
        Decimal(default_vat_rate) if default_vat_rate is not None else settings.default_vat_rate
    )
    result = verify_invoice_math(parsed=parsed, default_vat_rate=resolved_rate)
    return result.model_dump(mode="json")


@mcp.tool()
async def tool_search_policy_clauses(query: str, top_k: int = 3) -> list[dict[str, str]]:
    """Read-only lexical + char-3gram fusion search across KZ corporate compliance policies."""
    return await search_policy_clauses(query=query, top_k=top_k, db_url=_ACTIVE_MCP_DB_URL.get())


class _MCPAuthMiddleware(BaseHTTPMiddleware):
    """Enforce Bearer / X-API-Key auth on networked FastMCP HTTP/SSE endpoints."""

    def __init__(
        self,
        app,
        *,
        api_auth_token: str | None = None,
        reviewer_tokens: dict[str, str] | None = None,
        dev_mode: bool | None = None,
    ) -> None:
        super().__init__(app)
        self._api_auth_token = api_auth_token
        self._reviewer_tokens = reviewer_tokens
        self._dev_mode = dev_mode

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path == "/health" and request.method == "GET":
            return await call_next(request)
        error_status, detail = authenticate_headers(
            request.headers,
            api_auth_token=self._api_auth_token,
            reviewer_tokens=self._reviewer_tokens,
            dev_mode=self._dev_mode,
        )
        if error_status is not None:
            headers = {"WWW-Authenticate": "Bearer"} if error_status == 401 else None
            return JSONResponse({"detail": detail}, status_code=error_status, headers=headers)
        return await call_next(request)


def create_mcp_http_app(
    *,
    transport: str = "streamable-http",
    api_auth_token: str | None = None,
    reviewer_tokens: dict[str, str] | None = None,
    dev_mode: bool | None = None,
):
    """Build the FastMCP HTTP/SSE Starlette app with fail-closed auth middleware."""
    return mcp.http_app(
        transport=transport,
        middleware=[
            Middleware(
                _MCPAuthMiddleware,
                api_auth_token=api_auth_token,
                reviewer_tokens=reviewer_tokens,
                dev_mode=dev_mode,
            )
        ],
    )


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the DocFlow-KZ FastMCP tool server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse", "http"),
        default=os.getenv("MCP_TRANSPORT", "stdio"),
        help="MCP transport protocol (default: stdio; use streamable-http in Docker).",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("MCP_HOST", "0.0.0.0"),
        help="Bind host for HTTP/SSE transports.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MCP_PORT", "8001")),
        help="Bind port for HTTP/SSE transports.",
    )
    args = parser.parse_args()
    if args.transport == "stdio":
        mcp.run(transport="stdio")
        return

    is_dev, token_map = resolve_auth_config()
    if not token_map and not is_dev:
        raise RuntimeError(
            "Refusing to start networked FastMCP server without authentication: set "
            "API_AUTH_TOKEN (or API_REVIEWER_TOKENS), or set DOCFLOW_DEV_MODE=1 explicitly."
        )
    http_app = create_mcp_http_app(transport=args.transport)
    uvicorn.run(http_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
