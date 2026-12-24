from __future__ import annotations

import re

from docflow_kz.schemas import PIIMatch, PIIRedactionResult

_IBAN_RE = re.compile(r"\bKZ[0-9A-Z]{18}\b")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
_LABELED_IIN_RE = re.compile(r"(?i)((?:ИИН|ЖСН|IIN)\s*[:№#]?\s*)(\d{12})(?!\d)")
_STANDALONE_12_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
_BIN_PREFIX_RE = re.compile(r"(?i)(?:БИН|БСН|BIN)\s*[:№#]?\s*$")

_IIN_WEIGHTS_PRIMARY = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_IIN_WEIGHTS_FALLBACK = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)


def is_valid_kz_iin(value: str) -> bool:
    """Validate 12-digit Kazakhstan IIN format and mod-11 checksum."""
    digits = value.strip()
    if len(digits) != 12 or not digits.isdigit():
        return False

    nums = [int(ch) for ch in digits]
    check = sum(d * w for d, w in zip(nums[:11], _IIN_WEIGHTS_PRIMARY, strict=True)) % 11
    if check == 10:
        check = sum(d * w for d, w in zip(nums[:11], _IIN_WEIGHTS_FALLBACK, strict=True)) % 11
        if check == 10:
            return False
    return check == nums[11]


def _is_luhn_valid(digits: str) -> bool:
    if len(digits) != 16 or not digits.isdigit():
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


def redact_pii(text: str) -> PIIRedactionResult:
    """Mask KZ IBANs, Luhn-valid 16-digit card PANs, and KZ IINs without touching BINs."""
    matches: list[PIIMatch] = []
    iban_count = 0
    card_count = 0
    iin_count = 0

    def _replace_iban(_match: re.Match[str]) -> str:
        nonlocal iban_count
        iban_count += 1
        placeholder = f"[IBAN_REDACTED_{iban_count}]"
        matches.append(PIIMatch(entity_type="IBAN", placeholder=placeholder))
        return placeholder

    redacted = _IBAN_RE.sub(_replace_iban, text)

    def _replace_card(match: re.Match[str]) -> str:
        nonlocal card_count
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if not _is_luhn_valid(digits):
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
        if _BIN_PREFIX_RE.search(prefix):
            return digits
        if digits[4] not in "123456" or not is_valid_kz_iin(digits):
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
