from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pdfplumber

from docflow_kz.config import settings
from docflow_kz.schemas import (
    Citation,
    ContractRateItem,
    ContractTerms,
    ExtractedDocument,
    ExtractedPage,
    HiddenTextFinding,
    LineItem,
    ParsedInvoice,
)

_DOC_NUMBER_RE = re.compile(
    r"(?i)(?:(?:№|#)\s*([A-ZА-ЯЁ0-9][A-ZА-ЯЁ0-9\-/]*)|(?:номер|number)\s*:\s*([A-ZА-ЯЁ0-9\-/]+))"
)
_ACT_SIGNING_DATE_RE = re.compile(
    r"(?i)(?:дата\s+подписания(?:\s+авр)?|қол\s+қою\s+күні|(?:act\s+)?signing\s+date)"
    r"\s*:\s*(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_ESF_DATE_RE = re.compile(
    r"(?i)(?:дата\s+(?:выписки\s+)?эсф|эшф\s+күні|esf\s+date)"
    r"\s*:\s*(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_PAYMENT_DATE_RE = re.compile(
    r"(?i)(?:дата\s+(?:оплаты|платежа)|төлем\s+күні|payment\s+date)"
    r"\s*:\s*(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_DOC_DATE_RE = re.compile(
    r"(?i)^(?:дата(?:\s+составления)?|күні|date)\s*:\s*(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_DOC_DATE_INLINE_RE = re.compile(
    r"(?i)(?:дата|күні|date)\s*:\s*(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_PAYMENT_CASH_RE = re.compile(
    r"(?i)(?:наличн\w*\s*(?:расчет|оплат|деньг)?|қолма-қол|\bcash\b)"
)
_PAYMENT_WIRE_RE = re.compile(
    r"(?i)(?:безналичн\w*|банковский\s+перевод|қолма-қол\s+емес|\bwire\b|\bbank\s+transfer\b)"
)
_VENDOR_NAME_RE = re.compile(
    r"(?i)^(?:исполнитель|поставщик|орындаушы|жеткізуші|vendor)\s*:\s*(.+)$"
)
_VENDOR_BIN_RE = re.compile(r"(?i)(?:БИН|БСН|BIN)\s*[:№#]?\s*(\d{12})\b")
_BUYER_NAME_RE = re.compile(r"(?i)^(?:заказчик|тапсырыс беруші|buyer)\s*:\s*(.+)$")
_KV_ITEM_RE = re.compile(
    r"^\s*\d+\.\s+(.+?)\s*\|\s*qty=([\d.,]+)"
    r"(?:\s*\|\s*unit=([^|\n]+?))?"
    r"\s*\|\s*price=([\d., ]+)\s*\|\s*total=([\d., ]+)\s*$",
    re.IGNORECASE,
)
_PIPE_ITEM_RE = re.compile(
    r"^\s*\d+\s*\|\s*(.+?)\s*\|\s*([\d.,]+)\s*\|\s*([\d., ]+)\s*\|\s*([\d., ]+)\s*$"
)
_SUBTOTAL_RE = re.compile(
    r"(?i)^(?:итого без ндс|ққс-сыз жиыны|subtotal)(?:\s*:\s*|\s+)(\d[\d\s\u00a0.,]*)"
)
_VAT_RE = re.compile(
    r"(?i)^(?:в\s*т\.?\s*ч\.?\s*|ққс-мен\s+бірге\s*)?(?:ндс|ққс|vat)"
    r"(?:\s*\([^)%]*\))?"
    r"(?:\s*\(\s*([\d.,]+)\s*%\s*\)|\s+([\d.,]+)\s*%)?"
    r"(?:\s*\([^)]*\))?(?:\s*:\s*|\s+)(\d[\d\s\u00a0.,]*)"
)
_VAT_INCLUSIVE_RE = re.compile(
    r"(?i)(?:в\s*т\.?\s*ч\.?\s*ндс|в\s+том\s+числе\s+ндс|ққс-мен\s+бірге|"
    r"ққс\s+қоса\s+алғанда|incl\.?\s*vat|vat\s+inclusive|including\s+vat)"
)
_GRAND_TOTAL_RE = re.compile(
    r"(?i)^(?:всего к оплате|итого к оплате|барлығы төлеуге|жалпы сомасы|grand total)"
    r"(?:\s*\([^)]*\))?(?:\s*:\s*|\s+)(\d[\d\s\u00a0.,]*)"
)
_VAT_EXEMPT_RE = re.compile(
    r"(?i)\b(?:без\s+ндс|ндс\s+не\s+облагается|ққс-сыз|ққс\s+салынбайды|"
    r"vat\s+exempt|without\s+vat)\b"
)
_VAT_ZERO_RATED_RE = re.compile(
    r"(?i)(?:ндс\s*\(?0\s*%\)?|ққс\s*\(?0\s*%\)?|vat\s*\(?0\s*%\)?|"
    r"нулев\w*\s+ставк\w*\s+ндс|zero[\s-]*rated)"
)
_VAT_MEDICAL_HINT_RE = re.compile(
    r"(?i)(?:лекарств|медицин|фармацевт|препарат|medical|pharma|healthcare|дәрі-дәрмек)"
)
_VAT_MEDIA_HINT_RE = re.compile(
    r"(?i)(?:печатн\w*\s+(?:сми|издан)|газет|журнал|periodical\s+print|print\s+media|баспа\s+бақ)"
)
_OP_UTILITIES_RE = re.compile(
    r"(?i)(?:коммунальн|электроэнерг|услуги\s+связи|телекоммуникац|ж/д\s+перевоз|железнодорож|"
    r"utilities|telecom|rail\s+transport|operation_type\s*:\s*utilities_comms_rail)"
)
_OP_EXPORT_RE = re.compile(
    r"(?i)(?:экспорт\s+товар|таможенн\w*\s+декларац|export\s+of\s+goods|"
    r"operation_type\s*:\s*export_goods)"
)
_OP_NONRES_REV_VAT_RE = re.compile(
    r"(?i)(?:ндс\s+за\s+нерезидента|reverse[\s-]*charge\s+vat|"
    r"operation_type\s*:\s*non_resident_reverse_vat)"
)
_INCOME_ROYALTY_RE = re.compile(
    r"(?i)(?:роялти|лицензи\w*\s+(?:на\s+)?по|royalt\w*|software\s+license|"
    r"income_type\s*:\s*royalty_software)"
)
_INCOME_INTL_TRANSPORT_RE = re.compile(
    r"(?i)(?:международн\w*\s+перевоз|international\s+transport|"
    r"income_type\s*:\s*international_transport)"
)
_PLACE_OUTSIDE_KZ_RE = re.compile(
    r"(?i)(?:место\s+реализации\s*:\s*за\s+пределами\s+рк|place\s+of\s+supply\s*:\s*outside\s+kz)"
)
_RESIDENCY_CERT_RE = re.compile(
    r"(?i)(?:сертификат\s+резидентства|residency\s+certificate|справка\s+о\s+резидентстве|"
    r"has_residency_certificate\s*:\s*true)"
)
_CLAUSE_RE = re.compile(r"(?i)^(?:условие|шарт|clause|примечание|ескерту|note)\s*:\s*(.+)$")

_DESC_HEADER_RE = re.compile(
    r"(?i)\b(?:наименование|атауы|description|товар\w*|услуг\w*|работ\w*|жұмыс\w*|қызмет\w*|item)\b"
)
_UNIT_HEADER_RE = re.compile(
    r"(?i)(?:ед\.?\s*изм\.?|единица|өлшем(?:\s+бірлігі)?|\bunit\b|\buom\b)"
)
_QTY_HEADER_RE = re.compile(
    r"(?i)(?:кол-во|количество|кол\.|саны|\bqty\b|\bquantity\b|\bcount\b)"
)
_PRICE_HEADER_RE = re.compile(r"(?i)(?:цена|бағасы|баға|\bunit\s*price\b|\bprice\b|\brate\b)")
_TOTAL_HEADER_RE = re.compile(
    r"(?i)(?:сумма|сомасы|сома|стоимость|\btotal\b|\bamount\b|барлығы)"
)
_VAT_ONLY_HEADER_RE = re.compile(r"(?i)(?:ндс|ққс|\bvat\b)")
_PRE_VAT_HINT_RE = re.compile(r"(?i)(?:без\s+ндс|ққс-сыз|excl|without\s+vat|net)")
_SUMMARY_ROW_RE = re.compile(
    r"(?i)^(?:итого|всего|барлығы|жиыны|ндс|ққс|subtotal|vat|grand\s+total|total)\b"
)
_NUMERIC_CELL_RE = re.compile(r"^[\d\s\u00a0.,]+$")


def _to_decimal(raw: str, default: Decimal = Decimal("0")) -> Decimal:
    cleaned = raw.strip().replace("\u00a0", "").replace(" ", "")
    if "," in cleaned and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    elif "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(",", "")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return default


def _parse_numeric_cell(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace("\u00a0", " ")
    if not cleaned or not any(ch.isdigit() for ch in cleaned):
        return None
    # Strip trailing currency labels (e.g., "150 000.00 KZT" / "тг")
    cleaned = re.sub(r"(?i)\s*(?:kzt|тг\.?|тенге|руб\.?|usd|eur)$", "", cleaned).strip()
    if not _NUMERIC_CELL_RE.match(cleaned):
        return None
    compact = cleaned.replace(" ", "")
    if "," in compact and "." not in compact:
        compact = compact.replace(",", ".")
    elif "," in compact and "." in compact:
        compact = compact.replace(",", "")
    try:
        return Decimal(compact)
    except InvalidOperation:
        return None


def _clean_table(raw_table: list[list[str | None]]) -> list[list[str]]:
    cleaned_rows: list[list[str]] = []
    for row in raw_table:
        cleaned = [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)
    return cleaned_rows


_TINY_FONT_MAX_PT = 2.5
_MIN_HIDDEN_CHARS = 4


def _is_near_white_color(color: object) -> bool:
    if color is None:
        return False
    if isinstance(color, (int, float)):
        return float(color) >= 0.95
    if isinstance(color, (tuple, list)):
        nums = [float(v) for v in color if isinstance(v, (int, float))]
        if len(nums) == 1:
            return nums[0] >= 0.95
        if len(nums) == 3:
            return all(v >= 0.95 for v in nums)
        if len(nums) == 4:
            # CMYK: near-white when all ink channels are ~0
            return all(v <= 0.05 for v in nums)
    return False


def _char_on_dark_rect(
    ch: dict[str, object],
    dark_rects: list[tuple[float, float, float, float]],
) -> bool:
    cx = (float(ch.get("x0", 0.0)) + float(ch.get("x1", 0.0))) / 2.0
    cy = (float(ch.get("top", 0.0)) + float(ch.get("bottom", 0.0))) / 2.0
    for rx0, rtop, rx1, rbottom in dark_rects:
        if rx0 <= cx <= rx1 and rtop <= cy <= rbottom:
            return True
    return False


def _detect_hidden_page_text(page: object, page_idx: int) -> list[HiddenTextFinding]:
    """Detect text extracted by pdfplumber that is visually concealed from a human reader."""
    width = float(getattr(page, "width", 0.0) or 0.0)
    height = float(getattr(page, "height", 0.0) or 0.0)
    chars: list[dict[str, object]] = list(getattr(page, "chars", []) or [])
    if not chars:
        return []

    dark_rects: list[tuple[float, float, float, float]] = []
    for rect in getattr(page, "rects", []) or []:
        fill = rect.get("non_stroking_color")
        if fill is not None and not _is_near_white_color(fill):
            dark_rects.append(
                (
                    float(rect.get("x0", 0.0)),
                    float(rect.get("top", 0.0)),
                    float(rect.get("x1", 0.0)),
                    float(rect.get("bottom", 0.0)),
                )
            )

    buckets: dict[str, list[str]] = {"white_text": [], "tiny_font": [], "off_page": []}
    for ch in chars:
        glyph = str(ch.get("text", ""))
        if not glyph:
            continue
        x0 = float(ch.get("x0", 0.0))
        x1 = float(ch.get("x1", 0.0))
        top = float(ch.get("top", 0.0))
        bottom = float(ch.get("bottom", 0.0))
        size = float(ch.get("size", 0.0) or 0.0)
        color = ch.get("non_stroking_color")

        if width > 0 and height > 0 and (x1 < 0 or x0 > width or bottom < 0 or top > height):
            buckets["off_page"].append(glyph)
            continue
        if 0 < size <= _TINY_FONT_MAX_PT:
            buckets["tiny_font"].append(glyph)
            continue
        if _is_near_white_color(color) and not _char_on_dark_rect(ch, dark_rects):
            buckets["white_text"].append(glyph)

    findings: list[HiddenTextFinding] = []
    for reason, glyphs in buckets.items():
        non_ws = sum(1 for g in glyphs if not g.isspace())
        if non_ws >= _MIN_HIDDEN_CHARS:
            text = re.sub(r"\s+", " ", "".join(glyphs)).strip()
            findings.append(HiddenTextFinding(page=page_idx, reason=reason, text=text[:120]))
    return findings


def extract_pdf_bytes(
    data: bytes,
    filename: str = "document.pdf",
    *,
    max_pages: int | None = None,
) -> ExtractedDocument:
    """Extract per-page lines, tables, hidden-text anomalies, and full text from raw PDF bytes."""
    sha256 = hashlib.sha256(data).hexdigest()
    page_limit = max_pages if max_pages is not None else settings.max_pdf_pages
    pages: list[ExtractedPage] = []
    hidden_findings: list[HiddenTextFinding] = []

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        if len(pdf.pages) > page_limit:
            raise ValueError(
                f"PDF page count ({len(pdf.pages)}) exceeds max_pdf_pages ({page_limit})."
            )
        for page_idx, page in enumerate(pdf.pages, start=1):
            raw_text = page.extract_text() or ""
            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            raw_tables = page.extract_tables() or []
            tables = [cleaned for tbl in raw_tables if (cleaned := _clean_table(tbl))]
            pages.append(ExtractedPage(page=page_idx, lines=lines, tables=tables))
            hidden_findings.extend(_detect_hidden_page_text(page, page_idx))

    full_text = "\n".join(line for page in pages for line in page.lines)
    return ExtractedDocument(
        filename=filename,
        sha256=sha256,
        page_count=len(pages),
        full_text=full_text,
        pages=pages,
        hidden_text_findings=hidden_findings,
    )


def extract_pdf_file(path: str | Path) -> ExtractedDocument:
    """Read a PDF file from disk and extract its structured text."""
    file_path = Path(path)
    return extract_pdf_bytes(file_path.read_bytes(), filename=file_path.name)


def find_citation(doc: ExtractedDocument, needle: str) -> Citation | None:
    """Return the first case-insensitive substring match citation in the document."""
    target = needle.strip().lower()
    if not target:
        return None

    for page in doc.pages:
        for line_idx, line in enumerate(page.lines, start=1):
            if target in line.lower():
                return Citation(page=page.page, line=line_idx, quote=line[:180])
    return None


_LINE_REF_RE = re.compile(r"(?i)p(\d+)\s*:\s*L(\d+)")
_SPAN_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def format_line_indexed_text(doc: ExtractedDocument) -> str:
    """Format an ExtractedDocument with explicit [p{page}:L{line}] anchors for LLM grounding."""
    rendered: list[str] = []
    for page in doc.pages:
        for line_idx, line in enumerate(page.lines, start=1):
            rendered.append(f"[p{page.page}:L{line_idx}] {line}")
    return "\n".join(rendered)


def _normalize_span(text: str) -> str:
    cleaned = text.replace("\u00a0", " ")
    cleaned = re.sub(r"[—–\-]+", " ", cleaned)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned, flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned.lower()).strip()


def _span_char3_cosine(a: str, b: str) -> float:
    na = _normalize_span(a)
    nb = _normalize_span(b)
    if len(na) < 3 or len(nb) < 3:
        return 0.0
    ca = Counter(na[i : i + 3] for i in range(len(na) - 2))
    cb = Counter(nb[i : i + 3] for i in range(len(nb) - 2))
    common = set(ca.keys()) & set(cb.keys())
    if not common:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _span_similarity(query: str, candidate: str) -> float:
    nq = _normalize_span(query)
    nc = _normalize_span(candidate)
    if not nq or not nc:
        return 0.0
    if nq in nc:
        return 1.0
    q_toks = {t for t in _SPAN_TOKEN_RE.findall(nq) if len(t) >= 2}
    c_toks = {t for t in _SPAN_TOKEN_RE.findall(nc) if len(t) >= 2}
    if q_toks and c_toks:
        overlap = len(q_toks & c_toks)
        tok_f1 = (2.0 * overlap) / (len(q_toks) + len(c_toks))
    else:
        tok_f1 = 0.0
    cos = _span_char3_cosine(nq, nc)
    return max(cos, 0.5 * (tok_f1 + cos))


def resolve_verified_citation(
    doc: ExtractedDocument,
    quote: str,
    *,
    line_ref: str = "",
    explanation: str = "",
) -> Citation | None:
    """Two-stage deterministic verifier returning ONLY exact verbatim PDF line(s).

    1. Exact case-insensitive substring match via find_citation().
    2. Normalized whitespace/punctuation match over single lines & 2-line adjacent windows.
    3. Verified line_ref (p{page}:L{line} +/- 1) requiring similarity >= 0.40.
    4. Paraphrase fallback (quotes >= 12 non-space chars) requiring similarity >= 0.55.
    """
    cleaned_quote = re.sub(r"^\s*\[p\d+:L\d+\]\s*", "", (quote or "").strip())

    # Stage 1: Exact case-insensitive substring match
    if cleaned_quote:
        exact = find_citation(doc, cleaned_quote)
        if exact is not None:
            return exact

    # Stage 2: Normalized single-line and 2-line adjacent window substring match
    norm_quote = _normalize_span(cleaned_quote)
    if len(norm_quote.replace(" ", "")) >= 6:
        for page in doc.pages:
            for idx, line in enumerate(page.lines, start=1):
                if norm_quote in _normalize_span(line):
                    return Citation(page=page.page, line=idx, quote=line[:240])
            for idx in range(len(page.lines) - 1):
                joined = f"{page.lines[idx]} {page.lines[idx + 1]}"
                if norm_quote in _normalize_span(joined):
                    return Citation(page=page.page, line=idx + 1, quote=joined[:240])

    # Stage 3: Verified line_ref anchor (p{page}:L{line} +/- 1) with similarity >= 0.40
    if line_ref:
        ref_match = _LINE_REF_RE.search(line_ref)
        if ref_match is not None:
            ref_page = int(ref_match.group(1))
            ref_line = int(ref_match.group(2))
            page_obj = next((p for p in doc.pages if p.page == ref_page), None)
            if page_obj is not None and page_obj.lines:
                probe = cleaned_quote if len(norm_quote.replace(" ", "")) >= 8 else (
                    f"{cleaned_quote} {explanation}".strip()
                )
                candidates: list[tuple[int, str]] = []
                for offset in (0, -1, 1):
                    idx = ref_line + offset
                    if 1 <= idx <= len(page_obj.lines):
                        candidates.append((idx, page_obj.lines[idx - 1]))
                        if idx < len(page_obj.lines):
                            candidates.append(
                                (idx, f"{page_obj.lines[idx - 1]} {page_obj.lines[idx]}")
                            )
                best_ref_sim = 0.0
                best_ref_cand: tuple[int, str] | None = None
                for c_idx, c_text in candidates:
                    sim = _span_similarity(probe, c_text)
                    if sim > best_ref_sim:
                        best_ref_sim = sim
                        best_ref_cand = (c_idx, c_text)
                if best_ref_cand is not None and best_ref_sim >= 0.40:
                    return Citation(
                        page=ref_page,
                        line=best_ref_cand[0],
                        quote=best_ref_cand[1][:240],
                    )

    # Stage 4: Paraphrase fallback across all lines/2-line windows (similarity >= 0.55)
    if len(norm_quote.replace(" ", "")) >= 12:
        best_sim = 0.0
        best_match: tuple[int, int, str] | None = None
        for page in doc.pages:
            for idx, line in enumerate(page.lines, start=1):
                sim = _span_similarity(cleaned_quote, line)
                if sim > best_sim:
                    best_sim = sim
                    best_match = (page.page, idx, line)
            for idx in range(len(page.lines) - 1):
                joined = f"{page.lines[idx]} {page.lines[idx + 1]}"
                sim = _span_similarity(cleaned_quote, joined)
                if sim > best_sim:
                    best_sim = sim
                    best_match = (page.page, idx + 1, joined)
        if best_match is not None and best_sim >= 0.55:
            return Citation(
                page=best_match[0],
                line=best_match[1],
                quote=best_match[2][:240],
            )

    return None


def _detect_doc_type(upper_text: str) -> str:
    if (
        "АКТ ВЫПОЛНЕННЫХ РАБОТ" in upper_text
        or "ОРЫНДАЛҒАН ЖҰМЫСТАР АКТІСІ" in upper_text
        or re.search(r"DOC_TYPE\s*:\s*AVR", upper_text)
    ):
        return "AVR"
    if (
        "СЧЕТ НА ОПЛАТУ" in upper_text
        or "СЧЁТ НА ОПЛАТУ" in upper_text
        or "ТӨЛЕМ ШОТЫ" in upper_text
        or "INVOICE" in upper_text
    ):
        return "INVOICE"
    return "CONTRACT"


def _detect_table_columns(row: list[str]) -> dict[str, int] | None:
    """Detect RU/KZ/EN invoice/AVR column indices from a table header row."""
    desc_idx: int | None = None
    qty_idx: int | None = None
    unit_idx: int | None = None
    price_idx: int | None = None
    total_candidates: list[tuple[int, int]] = []  # (priority, col_idx)

    for idx, cell in enumerate(row):
        header = cell.strip()
        if not header:
            continue
        if desc_idx is None and _DESC_HEADER_RE.search(header):
            desc_idx = idx
            continue
        if unit_idx is None and _UNIT_HEADER_RE.search(header):
            unit_idx = idx
            continue
        if qty_idx is None and _QTY_HEADER_RE.search(header):
            qty_idx = idx
            continue
        if price_idx is None and _PRICE_HEADER_RE.search(header):
            price_idx = idx
            continue
        if _TOTAL_HEADER_RE.search(header):
            if _PRE_VAT_HINT_RE.search(header):
                total_candidates.append((0, idx))
            elif not _VAT_ONLY_HEADER_RE.search(header):
                total_candidates.append((1, idx))
            else:
                total_candidates.append((2, idx))

    if desc_idx is None or price_idx is None or not total_candidates:
        return None

    total_candidates.sort(key=lambda pair: (pair[0], pair[1]))
    cols: dict[str, int] = {
        "description": desc_idx,
        "unit_price": price_idx,
        "line_total": total_candidates[0][1],
    }
    if qty_idx is not None:
        cols["quantity"] = qty_idx
    if unit_idx is not None:
        cols["unit"] = unit_idx
    return cols


def _is_column_number_row(row: list[str]) -> bool:
    non_empty = [cell.strip() for cell in row if cell.strip()]
    return bool(non_empty) and all(cell.isdigit() and int(cell) <= 20 for cell in non_empty)


def _extract_items_from_tables(doc: ExtractedDocument) -> list[LineItem]:
    """Fallback parser for real 1C / ИС ЭСФ / АВР (Форма Р-1) grid-table PDFs."""
    items: list[LineItem] = []

    for page in doc.pages:
        for table in page.tables:
            header_idx: int | None = None
            col_map: dict[str, int] | None = None

            for idx, row in enumerate(table[:3]):
                detected = _detect_table_columns(row)
                if detected is not None:
                    header_idx = idx
                    col_map = detected
                    break

            if header_idx is None or col_map is None:
                continue

            desc_col = col_map["description"]
            qty_col = col_map.get("quantity")
            unit_col = col_map.get("unit")
            price_col = col_map["unit_price"]
            total_col = col_map["line_total"]
            max_needed = max(
                c for c in (desc_col, qty_col, unit_col, price_col, total_col) if c is not None
            )

            for row in table[header_idx + 1 :]:
                if _is_column_number_row(row):
                    continue
                first_text = next((cell for cell in row if cell), "")
                if _SUMMARY_ROW_RE.match(first_text):
                    continue
                if len(row) <= max_needed:
                    continue

                description = row[desc_col].strip()
                if not description or _SUMMARY_ROW_RE.match(description) or description.isdigit():
                    continue

                unit_price = _parse_numeric_cell(row[price_col])
                line_total = _parse_numeric_cell(row[total_col])
                quantity = (
                    _parse_numeric_cell(row[qty_col]) if qty_col is not None else Decimal("1")
                )
                unit = row[unit_col].strip() if unit_col is not None else ""
                if unit_price is None or line_total is None or quantity is None:
                    continue

                items.append(
                    LineItem(
                        description=description,
                        quantity=quantity,
                        unit_price=unit_price,
                        line_total=line_total,
                        unit=unit,
                    )
                )

    return items


_CONTRACT_TERM_RE = re.compile(
    r"(?i)(?:срок\s+действия|период\s+действия|қолданылу\s+мерзімі|validity|term)"
    r"[^0-9]{0,20}(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
    r"\s*(?:-|–|—|по|до|to|дейін)\s*"
    r"(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_CONTRACT_CAP_RE = re.compile(
    r"(?i)(?:новая\s+максимальная\s+сумма(?:\s+договора)?|максимальная\s+сумма(?:\s+договора)?|"
    r"предельная\s+сумма(?:\s+договора)?|общая\s+сумма\s+договора|лимит\s+договора|"
    r"сумма\s+договора|шарттың\s+(?:жаңа\s+)?ең\s+жоғары\s+сомасы|шарт\s+сомасы|"
    r"(?:new\s+)?max(?:imum)?\s+amount|contract\s+(?:ceiling|cap|limit|value))"
    r"(?:\s*\([^)]*\))?(?:\s*:\s*|\s+)(\d[\d\s\u00a0.,]*)"
)
_ADDENDUM_VALID_UNTIL_RE = re.compile(
    r"(?i)(?:продлить\s+(?:срок\s+действия\s+)?до|новый\s+срок\s+действия\s+до|"
    r"extended?\s+until|new\s+valid\s+until|valid\s+until|дейін\s+ұзарту)"
    r"[^0-9]{0,20}(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_CONTRACT_VAT_STD_RE = re.compile(
    r"(?i)(?:с\s+ндс|ндс\s*\(?(?:12|16)\s*%\)?|включая\s+ндс|ққс\s*\(?(?:12|16)\s*%\)?|"
    r"plus\s+vat|including\s+vat|vat\s*\(?(?:12|16)\s*%\)?|стандартн\w*\s+ставк\w*\s+ндс)"
)
_CONTRACT_VAT_PCT_RE = re.compile(
    r"(?i)(?:ндс|ққс|vat)\s*\(?\s*(\d{1,2}(?:[.,]\d+)?)\s*%\s*\)?"
)
_CONTRACT_PAY_DAYS_RE = re.compile(
    r"(?i)(?:в\s+течение|within|ішінде)?\s*(\d{1,3})\s*"
    r"(?:рабочих\s+дней|банковских\s+дней|календарных\s+дней|жұмыс\s+күні|"
    r"business\s+days|banking\s+days|calendar\s+days|days)"
)
_CONTRACT_PENALTY_RE = re.compile(
    r"(?i)(\d+(?:[.,]\d+)?)\s*%\s*(?:в\s+день|за\s+каждый\s+день|per\s+day|daily|күн)"
)
_RATE_KV_RE = re.compile(
    r"^\s*\d+\.\s+(.+?)\s*\|\s*(?:rate|price|цена|тариф)\s*=\s*([\d., ]+)"
    r"(?:\s*\|\s*(?:max_qty|qty|кол-во)\s*=\s*([\d.,]+))?"
    r"(?:\s*\|\s*unit\s*=\s*([^|\n]+?))?\s*$",
    re.IGNORECASE,
)
_SCOPE_LINE_RE = re.compile(
    r"(?i)^(?:предмет\s+договора|объем\s+работ|перечень\s+услуг|шарт\s+мәні|scope(?:\s+of\s+work)?)"
    r"\s*:\s*(.+)$"
)
_RATE_HEADER_RE = re.compile(
    r"(?i)(?:цена|тариф|расценка|бағасы|баға|\bunit\s*price\b|\bprice\b|\brate\b)"
)


def _extract_rate_card_from_tables(doc: ExtractedDocument) -> list[ContractRateItem]:
    """Extract contract rate-card entries from bordered tables (desc + unit price/rate)."""
    rates: list[ContractRateItem] = []
    for page in doc.pages:
        for table in page.tables:
            header_idx: int | None = None
            desc_col: int | None = None
            price_col: int | None = None
            qty_col: int | None = None
            unit_col: int | None = None

            for idx, row in enumerate(table[:3]):
                d_col = next((i for i, c in enumerate(row) if _DESC_HEADER_RE.search(c)), None)
                p_col = next((i for i, c in enumerate(row) if _RATE_HEADER_RE.search(c)), None)
                q_col = next((i for i, c in enumerate(row) if _QTY_HEADER_RE.search(c)), None)
                u_col = next((i for i, c in enumerate(row) if _UNIT_HEADER_RE.search(c)), None)
                if d_col is not None and p_col is not None:
                    header_idx = idx
                    desc_col = d_col
                    price_col = p_col
                    qty_col = q_col
                    unit_col = u_col
                    break

            if header_idx is None or desc_col is None or price_col is None:
                continue

            max_needed = max(
                c for c in (desc_col, price_col, qty_col, unit_col) if c is not None
            )
            for row in table[header_idx + 1 :]:
                if _is_column_number_row(row) or len(row) <= max_needed:
                    continue
                first_text = next((cell for cell in row if cell), "")
                if _SUMMARY_ROW_RE.match(first_text):
                    continue
                desc = row[desc_col].strip()
                if not desc or _SUMMARY_ROW_RE.match(desc) or desc.isdigit():
                    continue
                unit_price = _parse_numeric_cell(row[price_col])
                if unit_price is None or unit_price <= Decimal("0"):
                    continue
                max_qty = _parse_numeric_cell(row[qty_col]) if qty_col is not None else None
                unit = row[unit_col].strip() if unit_col is not None else ""
                rates.append(
                    ContractRateItem(
                        description=desc,
                        unit_price=unit_price,
                        max_quantity=max_qty,
                        unit=unit,
                    )
                )
    return rates


def parse_contract_terms(doc: ExtractedDocument) -> ContractTerms:
    """Deterministically extract structured commercial terms from a KZ/RU/EN contract PDF."""
    contract_number = ""
    contract_date = ""
    vendor_bin = ""
    vendor_name = ""
    valid_from = ""
    valid_until = ""
    max_amount: Decimal | None = None
    vat_exempt = False
    vat_standard = False
    vat_zero_rated = False
    stated_vat_rate: Decimal | None = None
    payment_terms_days: int | None = None
    penalty_rate_daily: Decimal | None = None
    rate_card: list[ContractRateItem] = []
    scope_items: list[str] = []

    for page in doc.pages:
        for line in page.lines:
            if not contract_number and (m := _DOC_NUMBER_RE.search(line)):
                contract_number = (m.group(1) or m.group(2) or "").strip()

            if not contract_date and (m := _DOC_DATE_RE.match(line)):
                contract_date = m.group(1).strip()
            elif not contract_date and (m := _DOC_DATE_INLINE_RE.search(line)):
                contract_date = m.group(1).strip()

            if not vendor_name and (m := _VENDOR_NAME_RE.match(line)):
                vendor_name = m.group(1).strip()
                continue

            if not vendor_bin and (m := _VENDOR_BIN_RE.search(line)):
                vendor_bin = m.group(1).strip()

            if not valid_from and (m := _CONTRACT_TERM_RE.search(line)):
                valid_from = m.group(1).strip()
                valid_until = m.group(2).strip()

            if max_amount is None and (m := _CONTRACT_CAP_RE.search(line)):
                parsed_cap = _to_decimal(m.group(1), Decimal("0"))
                if parsed_cap > Decimal("0"):
                    max_amount = parsed_cap

            if payment_terms_days is None and (m := _CONTRACT_PAY_DAYS_RE.search(line)):
                payment_terms_days = int(m.group(1))

            if penalty_rate_daily is None and (m := _CONTRACT_PENALTY_RE.search(line)):
                penalty_rate_daily = _to_decimal(m.group(1))

            if not _SUBTOTAL_RE.match(line):
                if _VAT_EXEMPT_RE.search(line):
                    vat_exempt = True
                if _VAT_ZERO_RATED_RE.search(line):
                    vat_zero_rated = True
                if _CONTRACT_VAT_STD_RE.search(line):
                    vat_standard = True
                if stated_vat_rate is None and (vm := _CONTRACT_VAT_PCT_RE.search(line)):
                    stated_vat_rate = _to_decimal(vm.group(1)) / Decimal("100")

            if m := _SCOPE_LINE_RE.match(line):
                raw_scope = m.group(1).strip()
                for part in re.split(r"[;,]", raw_scope):
                    cleaned = part.strip().rstrip(".")
                    if cleaned:
                        scope_items.append(cleaned)
                continue

            if m := _RATE_KV_RE.match(line):
                rate_card.append(
                    ContractRateItem(
                        description=m.group(1).strip(),
                        unit_price=_to_decimal(m.group(2)),
                        max_quantity=_to_decimal(m.group(3)) if m.group(3) else None,
                        unit=(m.group(4) or "").strip(),
                    )
                )
                continue

            if m := _KV_ITEM_RE.match(line):
                rate_card.append(
                    ContractRateItem(
                        description=m.group(1).strip(),
                        unit_price=_to_decimal(m.group(4)),
                        max_quantity=_to_decimal(m.group(2)),
                        unit=(m.group(3) or "").strip(),
                    )
                )
                continue

            if m := _PIPE_ITEM_RE.match(line):
                rate_card.append(
                    ContractRateItem(
                        description=m.group(1).strip(),
                        unit_price=_to_decimal(m.group(3)),
                        max_quantity=_to_decimal(m.group(2)),
                    )
                )
                continue

    if not rate_card:
        rate_card = _extract_rate_card_from_tables(doc)

    for rate in rate_card:
        if rate.description not in scope_items:
            scope_items.append(rate.description)

    full_text = doc.full_text
    if vat_exempt and not vat_standard and not vat_zero_rated:
        vat_mode = "exempt"
        vat_regime = "exempt"
    elif vat_zero_rated:
        vat_mode = "exempt"
        vat_regime = "zero_rated"
    elif stated_vat_rate == Decimal("0.05") or (
        stated_vat_rate == Decimal("0.10") and _VAT_MEDICAL_HINT_RE.search(full_text)
    ):
        vat_mode = "standard"
        vat_regime = "reduced_medical"
    elif stated_vat_rate == Decimal("0.10") and _VAT_MEDIA_HINT_RE.search(full_text):
        vat_mode = "standard"
        vat_regime = "reduced_media"
    elif vat_standard or stated_vat_rate in {Decimal("0.12"), Decimal("0.16")}:
        vat_mode = "standard"
        vat_regime = "standard"
    else:
        vat_mode = "unknown"
        vat_regime = "unknown"

    return ContractTerms(
        contract_number=contract_number,
        contract_date=contract_date,
        vendor_bin=vendor_bin,
        vendor_name=vendor_name,
        valid_from=valid_from,
        valid_until=valid_until,
        max_amount=max_amount,
        vat_mode=vat_mode,
        vat_regime=vat_regime,
        stated_vat_rate=stated_vat_rate,
        payment_terms_days=payment_terms_days,
        rate_card=rate_card,
        scope_items=scope_items,
        penalty_rate_daily=penalty_rate_daily,
    )


def parse_contract_addendum(doc: ExtractedDocument) -> ContractTerms:
    """Parse overrides from a KZ/RU/EN contract addendum (Дополнительное соглашение)."""
    parsed = parse_contract_terms(doc)
    valid_until = parsed.valid_until
    if not valid_until:
        for page in doc.pages:
            for line in page.lines:
                if m := _ADDENDUM_VALID_UNTIL_RE.search(line):
                    valid_until = m.group(1).strip()
                    break
            if valid_until:
                break
    return parsed.model_copy(update={"valid_until": valid_until})


def apply_addendum_to_contract(base: ContractTerms, addendum: ContractTerms) -> ContractTerms:
    """Merge addendum overrides cleanly on top of base ContractTerms."""
    merged_rates: list[ContractRateItem] = list(base.rate_card)
    for override in addendum.rate_card:
        norm_ov = re.sub(r"\s+", " ", override.description.strip().lower())
        replaced = False
        for idx, existing in enumerate(merged_rates):
            norm_ex = re.sub(r"\s+", " ", existing.description.strip().lower())
            if norm_ex == norm_ov:
                merged_rates[idx] = ContractRateItem(
                    description=override.description,
                    unit_price=override.unit_price,
                    max_quantity=(
                        override.max_quantity
                        if override.max_quantity is not None
                        else existing.max_quantity
                    ),
                    unit=override.unit or existing.unit,
                )
                replaced = True
                break
        if not replaced:
            merged_rates.append(override)

    merged_scope = list(base.scope_items)
    for item in addendum.scope_items:
        if item not in merged_scope:
            merged_scope.append(item)
    for rate in merged_rates:
        if rate.description not in merged_scope:
            merged_scope.append(rate.description)

    return base.model_copy(
        update={
            "max_amount": (
                addendum.max_amount if addendum.max_amount is not None else base.max_amount
            ),
            "valid_until": addendum.valid_until or base.valid_until,
            "vat_mode": addendum.vat_mode if addendum.vat_mode != "unknown" else base.vat_mode,
            "vat_regime": (
                addendum.vat_regime if addendum.vat_regime != "unknown" else base.vat_regime
            ),
            "stated_vat_rate": (
                addendum.stated_vat_rate
                if addendum.stated_vat_rate is not None
                else base.stated_vat_rate
            ),
            "payment_terms_days": (
                addendum.payment_terms_days
                if addendum.payment_terms_days is not None
                else base.payment_terms_days
            ),
            "rate_card": merged_rates,
            "scope_items": merged_scope,
        }
    )


def parse_structured_invoice(doc: ExtractedDocument) -> ParsedInvoice:
    """Deterministically parse a structured KZ/RU AVR, Invoice, or Contract document."""
    doc_type = _detect_doc_type(doc.full_text.upper())
    doc_number = ""
    doc_date = ""
    act_signing_date = ""
    esf_date = ""
    payment_date = ""
    payment_method: str = "unknown"
    vendor_name = ""
    vendor_bin = ""
    buyer_name = ""
    buyer_tax_regime: str = "our_vat"
    buyer_entity_type: str = "too"
    line_items: list[LineItem] = []
    stated_subtotal = Decimal("0")
    stated_vat_rate: Decimal | None = None
    stated_vat_amount = Decimal("0")
    stated_grand_total = Decimal("0")
    vat_exempt_detected = False
    vat_zero_rated_detected = False
    vat_inclusive = False
    raw_clauses: list[str] = []

    for page in doc.pages:
        for line in page.lines:
            if not doc_number and (m := _DOC_NUMBER_RE.search(line)):
                doc_number = (m.group(1) or m.group(2) or "").strip()

            if not act_signing_date and (m := _ACT_SIGNING_DATE_RE.search(line)):
                act_signing_date = m.group(1).strip()
                continue

            if not esf_date and (m := _ESF_DATE_RE.search(line)):
                esf_date = m.group(1).strip()
                continue

            if not payment_date and (m := _PAYMENT_DATE_RE.search(line)):
                payment_date = m.group(1).strip()
                if _PAYMENT_CASH_RE.search(line):
                    payment_method = "cash"
                elif _PAYMENT_WIRE_RE.search(line):
                    payment_method = "wire"
                continue

            if not doc_date and (m := _DOC_DATE_RE.match(line)):
                doc_date = m.group(1).strip()
            elif not doc_date and (m := _DOC_DATE_INLINE_RE.search(line)):
                doc_date = m.group(1).strip()

            if payment_method == "unknown":
                if _PAYMENT_WIRE_RE.search(line):
                    payment_method = "wire"
                elif _PAYMENT_CASH_RE.search(line):
                    payment_method = "cash"

            if not vendor_name and (m := _VENDOR_NAME_RE.match(line)):
                vendor_name = m.group(1).strip()
                continue

            if not vendor_bin and (m := _VENDOR_BIN_RE.search(line)):
                vendor_bin = m.group(1).strip()

            if not buyer_name and (m := _BUYER_NAME_RE.match(line)):
                buyer_name = m.group(1).strip()
                low_buyer = buyer_name.lower()
                if re.search(r"(?:^|\b)(?:ип|жеке\s+кәсіпкер|ie)\b", low_buyer):
                    buyer_entity_type = "ip"
                if "снр" in low_buyer or "упрощ" in low_buyer or "snr" in low_buyer:
                    buyer_tax_regime = "snr_simplified"
                elif "без ндс" in low_buyer or "неплательщик" in low_buyer:
                    buyer_tax_regime = "our_non_vat"
                continue

            if m := _KV_ITEM_RE.match(line):
                line_items.append(
                    LineItem(
                        description=m.group(1).strip(),
                        quantity=_to_decimal(m.group(2), Decimal("1")),
                        unit=(m.group(3) or "").strip(),
                        unit_price=_to_decimal(m.group(4)),
                        line_total=_to_decimal(m.group(5)),
                    )
                )
                continue

            if m := _PIPE_ITEM_RE.match(line):
                line_items.append(
                    LineItem(
                        description=m.group(1).strip(),
                        quantity=_to_decimal(m.group(2), Decimal("1")),
                        unit_price=_to_decimal(m.group(3)),
                        line_total=_to_decimal(m.group(4)),
                    )
                )
                continue

            if m := _SUBTOTAL_RE.match(line):
                stated_subtotal = _to_decimal(m.group(1))
                continue

            if m := _VAT_RE.match(line):
                pct_str = m.group(1) if m.group(1) is not None else m.group(2)
                if pct_str is not None:
                    stated_vat_rate = _to_decimal(pct_str) / Decimal("100")
                stated_vat_amount = _to_decimal(m.group(3))
                if _VAT_INCLUSIVE_RE.search(line):
                    vat_inclusive = True
                if _VAT_ZERO_RATED_RE.search(line):
                    vat_zero_rated_detected = True
                continue

            if m := _GRAND_TOTAL_RE.match(line):
                stated_grand_total = _to_decimal(m.group(1))
                if _VAT_EXEMPT_RE.search(line):
                    vat_exempt_detected = True
                if _VAT_INCLUSIVE_RE.search(line):
                    vat_inclusive = True
                continue

            if _VAT_INCLUSIVE_RE.search(line):
                vat_inclusive = True

            if _VAT_ZERO_RATED_RE.search(line):
                vat_zero_rated_detected = True

            if _VAT_EXEMPT_RE.search(line):
                vat_exempt_detected = True

            if m := _CLAUSE_RE.match(line):
                raw_clauses.append(m.group(1).strip())

    if not line_items:
        line_items = _extract_items_from_tables(doc)

    if vat_exempt_detected and not vat_zero_rated_detected and stated_vat_rate is None and (
        stated_vat_amount == Decimal("0")
    ):
        stated_vat_rate = Decimal("0")
        stated_vat_amount = Decimal("0")
        if stated_subtotal == Decimal("0") and stated_grand_total > Decimal("0"):
            stated_subtotal = stated_grand_total

    full_text = doc.full_text
    if vat_zero_rated_detected:
        vat_regime = "zero_rated"
        if stated_vat_rate is None:
            stated_vat_rate = Decimal("0")
    elif vat_exempt_detected and (stated_vat_rate in {None, Decimal("0")}) and (
        stated_vat_amount == Decimal("0")
    ):
        vat_regime = "exempt"
    elif stated_vat_rate == Decimal("0.05") or (
        stated_vat_rate == Decimal("0.10") and _VAT_MEDICAL_HINT_RE.search(full_text)
    ):
        vat_regime = "reduced_medical"
    elif stated_vat_rate == Decimal("0.10") and _VAT_MEDIA_HINT_RE.search(full_text):
        vat_regime = "reduced_media"
    elif stated_vat_rate is not None or stated_vat_amount > Decimal("0"):
        vat_regime = "standard"
    else:
        vat_regime = "unknown"

    if _OP_NONRES_REV_VAT_RE.search(full_text):
        operation_type = "non_resident_reverse_vat"
    elif _OP_UTILITIES_RE.search(full_text):
        operation_type = "utilities_comms_rail"
    elif _OP_EXPORT_RE.search(full_text):
        operation_type = "export_goods"
    else:
        operation_type = "standard_services"

    if _INCOME_ROYALTY_RE.search(full_text):
        income_type = "royalty_software"
    elif _INCOME_INTL_TRANSPORT_RE.search(full_text):
        income_type = "international_transport"
    else:
        income_type = "services_in_kz"

    place_of_supply_in_kz = not bool(_PLACE_OUTSIDE_KZ_RE.search(full_text))
    has_residency_certificate = bool(_RESIDENCY_CERT_RE.search(full_text))

    return ParsedInvoice(
        doc_type=doc_type,
        doc_number=doc_number,
        doc_date=doc_date,
        act_signing_date=act_signing_date,
        esf_date=esf_date,
        payment_date=payment_date,
        payment_method=payment_method,
        vendor_name=vendor_name,
        vendor_bin=vendor_bin,
        buyer_name=buyer_name,
        buyer_tax_regime=buyer_tax_regime,
        buyer_entity_type=buyer_entity_type,
        line_items=line_items,
        stated_subtotal=stated_subtotal,
        stated_vat_rate=stated_vat_rate,
        stated_vat_amount=stated_vat_amount,
        stated_grand_total=stated_grand_total,
        vat_regime=vat_regime,
        vat_inclusive=vat_inclusive,
        operation_type=operation_type,
        income_type=income_type,
        place_of_supply_in_kz=place_of_supply_in_kz,
        has_residency_certificate=has_residency_certificate,
        raw_clauses=raw_clauses,
    )
