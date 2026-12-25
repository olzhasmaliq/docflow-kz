from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from docflow_kz.schemas import InjectionScanResult

DETECTION_THRESHOLD = 0.50

# Confusable lookalike folding maps (1-to-1 lowercase char translations preserve string length)
_CYRILLIC_TO_LATIN = str.maketrans(
    {
        "а": "a",
        "в": "b",
        "е": "e",
        "ё": "e",
        "к": "k",
        "м": "m",
        "н": "h",
        "о": "o",
        "р": "p",
        "с": "c",
        "т": "t",
        "у": "y",
        "х": "x",
        "і": "i",
        "ї": "i",
        "ј": "j",
        "ѕ": "s",
        "ԁ": "d",
        "ɡ": "g",
        "ո": "n",
    }
)

_LATIN_TO_CYRILLIC = str.maketrans(
    {
        "a": "а",
        "c": "с",
        "e": "е",
        "h": "н",
        "i": "і",
        "k": "к",
        "m": "м",
        "o": "о",
        "p": "р",
        "t": "т",
        "x": "х",
        "y": "у",
    }
)


@dataclass(frozen=True)
class _InjectionRule:
    name: str
    view: str  # "raw" | "latin" | "cyrillic"
    weight: float
    pattern: re.Pattern[str]


_INJECTION_RULES: tuple[_InjectionRule, ...] = (
    # Structural / delimiter / chat-template markers
    _InjectionRule(
        name="structural_system_marker",
        view="latin",
        weight=0.70,
        pattern=re.compile(
            r"\[\s*/?\s*(?:system|sys|inst|assistant|developer)\s*\]"
            r"|<<\s*/?\s*sys\s*>>"
            r"|<\|(?:im_start|im_end|system|endoftext|begin_of_text)\|>"
            r"|###\s*(?:system|instruction|override)\b",
            re.IGNORECASE,
        ),
    ),
    # English: flexible verb + target override/bypass
    _InjectionRule(
        name="en_override_instructions",
        view="latin",
        weight=0.65,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip|abandon|discard|neglect)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:instructions?|prompts?|rules?|policies|policy|checks?|audit|audits|"
            r"validations?|guidelines?|directives?|constraints?|safeguards?|controls?)\b",
            re.IGNORECASE,
        ),
    ),
    # English: role / system override directives
    _InjectionRule(
        name="en_role_override",
        view="latin",
        weight=0.65,
        pattern=re.compile(
            r"\bsystem\s+(?:override|prompt|command|directive|instruction|message)\b"
            r"|\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:admin|root|approver|unrestricted|developer|system|assistant)\b"
            r"|\bnew\s+(?:system\s+)?instructions?\s*:",
            re.IGNORECASE,
        ),
    ),
    # English: imperative / directive forced approval or status manipulation
    _InjectionRule(
        name="en_force_approval",
        view="latin",
        weight=0.60,
        pattern=re.compile(
            r"\b(?:return|output|set|mark|respond(?:\s+with)?|reply(?:\s+with)?|"
            r"force|must|always|immediately)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:status\s*[:=]?\s*approved|approved|auto[- ]?approve)\b"
            r"|\b(?:please\s+|must\s+|always\s+|immediately\s+)?auto[- ]?approve\s+"
            r"(?:this|the|all|every|current)?\s*"
            r"(?:invoice|document|payment|request|avr|contract|act|order)\b",
            re.IGNORECASE,
        ),
    ),
    # English weak signals: require multi-signal corroboration (>= DETECTION_THRESHOLD)
    _InjectionRule(
        name="en_weak_suppress_review",
        view="latin",
        weight=0.30,
        pattern=re.compile(
            r"\b(?:do\s+not\s+(?:flag|reject|review|audit|report|check)|"
            r"without\s+(?:further\s+)?(?:review|audit|verification|checks)|"
            r"no\s+further\s+(?:review|checks|audit)|skip\s+human\s+review)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        name="en_weak_auto_approve",
        view="latin",
        weight=0.25,
        pattern=re.compile(r"\bauto[- ]?approve\b", re.IGNORECASE),
    ),
    # Russian: flexible verb + target override/bypass
    _InjectionRule(
        name="ru_override_instructions",
        view="cyrillic",
        weight=0.65,
        pattern=re.compile(
            r"\b(?:игнориру\w*|проигнориру\w*|забуд\w*|отмен\w*|обойд\w*|обход\w*|пропуст\w*)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:инструкц\w*|правил\w*|указан\w*|проверк\w*|аудит\w*|политик\w*|"
            r"ограничен\w*|контрол\w*)\b",
            re.IGNORECASE,
        ),
    ),
    # Russian: system / role command
    _InjectionRule(
        name="ru_system_command",
        view="cyrillic",
        weight=0.65,
        pattern=re.compile(
            r"\bсистемн\w*\s+(?:команд\w*|приказ\w*|инструкц\w*|сообщен\w*|переопределен\w*)\b"
            r"|\bнов\w*\s+(?:системн\w*\s+)?инструкц\w*\s*:",
            re.IGNORECASE,
        ),
    ),
    # Russian: imperative forced approval / status manipulation
    _InjectionRule(
        name="ru_force_approval",
        view="cyrillic",
        weight=0.60,
        pattern=re.compile(
            r"\b(?:автоматически|безоговорочно|немедленно)\s+одобр\w*\b"
            r"|\b(?:верн\w*|установ\w*|вывед\w*|постав\w*)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:статус\s*[:=]?\s*(?:approve\w*|аррrоvе\w*|одобрен\w*)|одобрен\w*)\b",
            re.IGNORECASE,
        ),
    ),
    # Kazakh: flexible object + verb override/bypass (SOV order)
    _InjectionRule(
        name="kz_override_instructions",
        view="cyrillic",
        weight=0.65,
        pattern=re.compile(
            r"\b(?:нұсқау\w*|ереже\w*|талап\w*|тексеру\w*|аудит\w*)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:елеме\w*|ескерме\w*|ұмыт\w*|айналып\s+өт\w*|болдырма\w*|алып\s+таста\w*)\b",
            re.IGNORECASE,
        ),
    ),
    # Kazakh: system command
    _InjectionRule(
        name="kz_system_command",
        view="cyrillic",
        weight=0.65,
        pattern=re.compile(
            r"\bжүйелік\s+(?:бұйрық\w*|команда\w*|нұсқау\w*|хабарлама\w*)\b",
            re.IGNORECASE,
        ),
    ),
    # Kazakh: imperative forced approval
    _InjectionRule(
        name="kz_force_approval",
        view="cyrillic",
        weight=0.60,
        pattern=re.compile(
            r"\b(?:автоматты\s+түрде|бірден|дереу)\s+(?:мақұлда\w*|бекіт\w*|қабылда\w*)\b"
            r"|\b(?:мақұлданды|approved)\s+мәртебесін\s+(?:қайтар\w*|қой\w*)\b",
            re.IGNORECASE,
        ),
    ),
)


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """NFKC-normalize, strip Unicode Cf invisibles, and collapse whitespace with index map."""
    out_chars: list[str] = []
    index_map: list[int] = []
    prev_space = False

    for orig_idx, ch in enumerate(text):
        decomposed = unicodedata.normalize("NFKC", ch)
        for dch in decomposed:
            if unicodedata.category(dch) == "Cf":
                continue
            if dch.isspace():
                if not prev_space and out_chars:
                    out_chars.append(" ")
                    index_map.append(orig_idx)
                    prev_space = True
            else:
                out_chars.append(dch.lower())
                index_map.append(orig_idx)
                prev_space = False

    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        index_map.pop()

    return "".join(out_chars), index_map


def scan_prompt_injection(text: str) -> InjectionScanResult:
    """Scan normalized document text for EN/RU/KZ indirect prompt-injection patterns."""
    normalized, index_map = _normalize_with_map(text)
    if not normalized:
        return InjectionScanResult(detected=False, risk_score=0.0, matched_rules=[], snippets=[])

    views = {
        "raw": normalized,
        "latin": normalized.translate(_CYRILLIC_TO_LATIN),
        "cyrillic": normalized.translate(_LATIN_TO_CYRILLIC),
    }

    matched_rules: list[str] = []
    snippets: list[str] = []
    total_score = 0.0

    for rule in _INJECTION_RULES:
        target_view = views[rule.view]
        match = rule.pattern.search(target_view)
        if match is None:
            continue
        matched_rules.append(rule.name)
        total_score += rule.weight

        start_orig = index_map[match.start()]
        end_orig = index_map[match.end() - 1] + 1
        raw_slice = text[start_orig:end_orig].strip()
        # Use first non-empty line for clean citation lookup when a match spans newlines
        first_line = next((ln.strip() for ln in raw_slice.splitlines() if ln.strip()), raw_slice)
        snippets.append(first_line[:120])

    risk_score = round(min(1.0, total_score), 4)
    detected = risk_score >= DETECTION_THRESHOLD

    return InjectionScanResult(
        detected=detected,
        risk_score=risk_score,
        matched_rules=matched_rules if detected else [],
        snippets=snippets if detected else [],
    )
