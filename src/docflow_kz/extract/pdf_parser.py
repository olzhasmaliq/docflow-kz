from __future__ import annotations

import hashlib
import io
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pdfplumber

from docflow_kz.schemas import (
    Citation,
    ExtractedDocument,
    ExtractedPage,
    LineItem,
    ParsedInvoice,
)

_DOC_NUMBER_RE = re.compile(
    r"(?i)(?:№\s*([A-ZА-ЯЁ0-9][A-ZА-ЯЁ0-9\-/]*)|(?:номер|number)\s*:\s*([A-ZА-ЯЁ0-9\-/]+))"
)
_DOC_DATE_RE = re.compile(
    r"(?i)(?:дата|күні|date)\s*:\s*(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})"
)
_VENDOR_NAME_RE = re.compile(
    r"(?i)^(?:исполнитель|поставщик|орындаушы|жеткізуші|vendor)\s*:\s*(.+)$"
)
_VENDOR_BIN_RE = re.compile(r"(?i)(?:БИН|БСН|BIN)\s*[:№#]?\s*(\d{12})\b")
_BUYER_NAME_RE = re.compile(r"(?i)^(?:заказчик|тапсырыс беруші|buyer)\s*:\s*(.+)$")
_KV_ITEM_RE = re.compile(
    r"^\s*\d+\.\s+(.+?)\s*\|\s*qty=([\d.,]+)\s*\|\s*price=([\d., ]+)\s*\|\s*total=([\d., ]+)\s*$",
    re.IGNORECASE,
)
_PIPE_ITEM_RE = re.compile(
    r"^\s*\d+\s*\|\s*(.+?)\s*\|\s*([\d.,]+)\s*\|\s*([\d., ]+)\s*\|\s*([\d., ]+)\s*$"
)
_SUBTOTAL_RE = re.compile(r"(?i)^(?:итого без ндс|ққс-сыз жиыны|subtotal)\s*:\s*([\d\s.,]+)")
_VAT_RE = re.compile(
    r"(?i)^(?:ндс|ққс|vat)(?:\s*\(\s*([\d.,]+)\s*%\s*\))?\s*:\s*([\d\s.,]+)"
)
_GRAND_TOTAL_RE = re.compile(
    r"(?i)^(?:всего к оплате|барлығы төлеуге|жалпы сомасы|grand total)\s*:\s*([\d\s.,]+)"
)
_CLAUSE_RE = re.compile(r"(?i)^(?:условие|шарт|clause|примечание|ескерту|note)\s*:\s*(.+)$")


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


def extract_pdf_bytes(data: bytes, filename: str = "document.pdf") -> ExtractedDocument:
    """Extract per-page lines and full text from raw PDF bytes."""
    sha256 = hashlib.sha256(data).hexdigest()
    pages: list[ExtractedPage] = []

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            raw_text = page.extract_text() or ""
            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            pages.append(ExtractedPage(page=page_idx, lines=lines))

    full_text = "\n".join(line for page in pages for line in page.lines)
    return ExtractedDocument(
        filename=filename,
        sha256=sha256,
        page_count=len(pages),
        full_text=full_text,
        pages=pages,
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


def parse_structured_invoice(doc: ExtractedDocument) -> ParsedInvoice:
    """Deterministically parse a structured KZ/RU AVR, Invoice, or Contract document."""
    doc_type = _detect_doc_type(doc.full_text.upper())
    doc_number = ""
    doc_date = ""
    vendor_name = ""
    vendor_bin = ""
    buyer_name = ""
    line_items: list[LineItem] = []
    stated_subtotal = Decimal("0")
    stated_vat_rate: Decimal | None = None
    stated_vat_amount = Decimal("0")
    stated_grand_total = Decimal("0")
    raw_clauses: list[str] = []

    for page in doc.pages:
        for line in page.lines:
            if not doc_number and (m := _DOC_NUMBER_RE.search(line)):
                doc_number = (m.group(1) or m.group(2) or "").strip()

            if not doc_date and (m := _DOC_DATE_RE.search(line)):
                doc_date = m.group(1).strip()

            if not vendor_name and (m := _VENDOR_NAME_RE.match(line)):
                vendor_name = m.group(1).strip()
                continue

            if not vendor_bin and (m := _VENDOR_BIN_RE.search(line)):
                vendor_bin = m.group(1).strip()

            if not buyer_name and (m := _BUYER_NAME_RE.match(line)):
                buyer_name = m.group(1).strip()
                continue

            if m := _KV_ITEM_RE.match(line):
                line_items.append(
                    LineItem(
                        description=m.group(1).strip(),
                        quantity=_to_decimal(m.group(2), Decimal("1")),
                        unit_price=_to_decimal(m.group(3)),
                        line_total=_to_decimal(m.group(4)),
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
                if m.group(1) is not None:
                    stated_vat_rate = _to_decimal(m.group(1)) / Decimal("100")
                stated_vat_amount = _to_decimal(m.group(2))
                continue

            if m := _GRAND_TOTAL_RE.match(line):
                stated_grand_total = _to_decimal(m.group(1))
                continue

            if m := _CLAUSE_RE.match(line):
                raw_clauses.append(m.group(1).strip())

    return ParsedInvoice(
        doc_type=doc_type,
        doc_number=doc_number,
        doc_date=doc_date,
        vendor_name=vendor_name,
        vendor_bin=vendor_bin,
        buyer_name=buyer_name,
        line_items=line_items,
        stated_subtotal=stated_subtotal,
        stated_vat_rate=stated_vat_rate,
        stated_vat_amount=stated_vat_amount,
        stated_grand_total=stated_grand_total,
        raw_clauses=raw_clauses,
    )
