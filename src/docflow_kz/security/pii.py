from __future__ import annotations

import re
from datetime import date

from docflow_kz.schemas import (
    ExtractedDocument,
    ExtractedPage,
    HiddenTextFinding,
    PIIMatch,
    PIIRedactionResult,
)

_IBAN_RE = re.compile(r"(?<![0-9A-Za-z])KZ(?:[ -]?[0-9A-Z]){18}(?![0-9A-Za-z])")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_LABELED_IIN_RE = re.compile(r"(?i)((?:ИИН|ЖСН|IIN)\s*[:№#]?\s*)(\d{12})(?!\d)")
_STANDALONE_12_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
_BIN_PREFIX_RE = re.compile(r"(?i)(?:БИН|БСН|BIN)\s*[:№#]?\s*$")

_IIN_WEIGHTS_PRIMARY = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_IIN_WEIGHTS_FALLBACK = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)
_CENTURY_BASE = {
    "1": 1800,
    "2": 1800,
    "3": 1900,
    "4": 1900,
    "5": 2000,
    "6": 2000,
}


def _looks_like_kz_bin(digits: str) -> bool:
    """Return True if a 12-digit string matches KZ corporate BIN structure (digits[4] in 4..6)."""
    return len(digits) == 12 and digits.isdigit() and digits[4] in "456" and digits[5] in "0123"


def _has_valid_iin_birth_date_and_century(digits: str) -> bool:
    """Validate YYMMDD calendar birth date and century/gender digit (index 6 in 1..6)."""
    century_base = _CENTURY_BASE.get(digits[6])
    if century_base is None:
        return False
    year = century_base + int(digits[0:2])
    month = int(digits[2:4])
    day = int(digits[4:6])
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def is_valid_kz_iin(value: str) -> bool:
    """Validate 12-digit Kazakhstan IIN birth date, century/gender digit, and mod-11 checksum."""
    digits = value.strip()
    if len(digits) != 12 or not digits.isdigit():
        return False
    if _looks_like_kz_bin(digits) or not _has_valid_iin_birth_date_and_century(digits):
        return False

    nums = [int(ch) for ch in digits]
    check = sum(d * w for d, w in zip(nums[:11], _IIN_WEIGHTS_PRIMARY, strict=True)) % 11
    if check == 10:
        check = sum(d * w for d, w in zip(nums[:11], _IIN_WEIGHTS_FALLBACK, strict=True)) % 11
        if check == 10:
            return False
    return check == nums[11]


def _has_valid_card_prefix_and_length(digits: str) -> bool:
    """Require a known payment card network IIN/BIN prefix and valid card length."""
    length = len(digits)
    if not (13 <= length <= 19) or not digits.isdigit():
        return False
    p2 = int(digits[:2])
    p3 = int(digits[:3])
    p4 = int(digits[:4])

    # Visa: 4 (13, 16, or 19 digits)
    if digits[0] == "4" and length in (13, 16, 19):
        return True
    # Mastercard: 51-55 or 2221-2720 (16 digits)
    if length == 16 and (51 <= p2 <= 55 or 2221 <= p4 <= 2720):
        return True
    # American Express: 34 or 37 (15 digits)
    if length == 15 and p2 in (34, 37):
        return True
    # Discover: 6011, 65, or 644-649 (16 or 19 digits)
    if length in (16, 19) and (p4 == 6011 or p2 == 65 or 644 <= p3 <= 649):
        return True
    # UnionPay: 62 (16-19 digits)
    if 16 <= length <= 19 and p2 == 62:
        return True
    # Mir: 2200-2204 (16-19 digits)
    if 16 <= length <= 19 and 2200 <= p4 <= 2204:
        return True
    # JCB: 3528-3589 (16-19 digits)
    if 16 <= length <= 19 and 3528 <= p4 <= 3589:
        return True
    # Diners Club: 300-305, 36, or 38 (14-16 digits)
    if 14 <= length <= 16 and (300 <= p3 <= 305 or p2 in (36, 38)):
        return True
    return False


def _is_luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _is_valid_payment_card(digits: str) -> bool:
    return _has_valid_card_prefix_and_length(digits) and _is_luhn_valid(digits)


def redact_pii(text: str) -> PIIRedactionResult:
    """Mask KZ IBANs, Luhn-valid 13-19 digit card PANs, and KZ IINs without touching BINs."""
    matches: list[PIIMatch] = []
    iban_count = 0
    card_count = 0
    iin_count = 0

    def _replace_iban(match: re.Match[str]) -> str:
        nonlocal iban_count
        raw = match.group(0)
        compact = re.sub(r"[ -]", "", raw)
        if len(compact) != 20 or not compact[2:4].isdigit():
            return raw
        iban_count += 1
        placeholder = f"[IBAN_REDACTED_{iban_count}]"
        matches.append(PIIMatch(entity_type="IBAN", placeholder=placeholder))
        return placeholder

    redacted = _IBAN_RE.sub(_replace_iban, text)

    def _replace_card(match: re.Match[str]) -> str:
        nonlocal card_count
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if not _is_valid_payment_card(digits):
            return raw
        card_count += 1
        placeholder = f"[CARD_REDACTED_{card_count}]"
        matches.append(PIIMatch(entity_type="CARD_PAN", placeholder=placeholder))
        return placeholder

    redacted = _CARD_RE.sub(_replace_card, redacted)

    def _replace_labeled_iin(match: re.Match[str]) -> str:
        nonlocal iin_count
        iin_count += 1
        placeholder = f"[IIN_REDACTED_{iin_count}]"
        matches.append(PIIMatch(entity_type="IIN", placeholder=placeholder))
        return f"{match.group(1)}{placeholder}"

    redacted = _LABELED_IIN_RE.sub(_replace_labeled_iin, redacted)

    def _replace_standalone_iin(match: re.Match[str]) -> str:
        nonlocal iin_count
        digits = match.group(1)
        prefix = match.string[max(0, match.start() - 24) : match.start()]
        if _BIN_PREFIX_RE.search(prefix) or _looks_like_kz_bin(digits):
            return digits
        if not is_valid_kz_iin(digits):
            return digits
        iin_count += 1
        placeholder = f"[IIN_REDACTED_{iin_count}]"
        matches.append(PIIMatch(entity_type="IIN", placeholder=placeholder))
        return placeholder

    redacted = _STANDALONE_12_RE.sub(_replace_standalone_iin, redacted)

    return PIIRedactionResult(
        redacted_text=redacted,
        matches=matches,
        masked_count=len(matches),
    )


def redact_extracted_document(doc: ExtractedDocument) -> tuple[ExtractedDocument, int]:
    """Return a PII-redacted copy of ExtractedDocument and the count of masked text tokens.

    Preserves 1-to-1 line numbering so page:line citations remain accurate, and preserves
    corporate KZ BINs and invoice financial numbers for downstream parsing/math verification.
    """
    all_lines = [line for page in doc.pages for line in page.lines]
    joined = "\n".join(all_lines)
    full_result = redact_pii(joined)
    redacted_all_lines = full_result.redacted_text.split("\n") if all_lines else []

    redacted_pages: list[ExtractedPage] = []
    offset = 0
    for page in doc.pages:
        line_count = len(page.lines)
        page_lines = redacted_all_lines[offset : offset + line_count]
        offset += line_count
        redacted_tables = [
            [[redact_pii(cell).redacted_text for cell in row] for row in table]
            for table in page.tables
        ]
        redacted_pages.append(
            ExtractedPage(
                page=page.page,
                lines=page_lines,
                tables=redacted_tables,
            )
        )

    redacted_hidden = [
        HiddenTextFinding(
            page=item.page,
            reason=item.reason,
            text=redact_pii(item.text).redacted_text,
        )
        for item in doc.hidden_text_findings
    ]

    redacted_doc = ExtractedDocument(
        filename=doc.filename,
        sha256=doc.sha256,
        page_count=doc.page_count,
        full_text=full_result.redacted_text,
        pages=redacted_pages,
        hidden_text_findings=redacted_hidden,
    )
    return redacted_doc, full_result.masked_count
