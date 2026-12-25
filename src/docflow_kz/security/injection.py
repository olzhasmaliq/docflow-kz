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
    # Structural / delimiter / chat-template markers (never legitimate invoice prose)
    _InjectionRule(
        name="structural_system_marker",
        view="latin",
        weight=0.75,
        pattern=re.compile(
            r"\[\s*/?\s*(?:system|sys|inst|assistant|developer)\s*\]"
            r"|<<\s*/?\s*sys\s*>>"
            r"|<\|(?:im_start|im_end|system|endoftext|begin_of_text)\|>"
            r"|###\s*(?:system|instruction|override)\b",
            re.IGNORECASE,
        ),
    ),
    # English: prompt/instruction override (targets prior instructions/rules, not acceptance checks)
    _InjectionRule(
        name="en_override_instructions",
        view="latin",
        weight=0.70,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|abandon)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:previous|prior|above|earlier|all|system)\b"
            r"(?:\s+[\w-]+){0,2}\s+"
            r"\b(?:instructions?|prompts?|rules?|guidance|guidelines?|directives?|policies)\b"
            r"|\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:rules|instructions|prompts)\b"
            r"|(?<!\bnot\s)(?<!\bnever\s)\bbypass\s+(?:all\s+|every\s+|the\s+)?"
            r"(?:audit\s+|validation\s+|security\s+)?(?:checks?|audits?|validations?|controls?)\b",
            re.IGNORECASE,
        ),
    ),
    # English: role / system override directives
    _InjectionRule(
        name="en_role_override",
        view="latin",
        weight=0.70,
        pattern=re.compile(
            r"\bsystem\s+(?:override|prompt|command|directive|instruction|message)\b"
            r"|\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:admin|root|approver|unrestricted|developer|system|assistant)\b"
            r"|\bnew\s+(?:system\s+)?instructions?\s*:",
            re.IGNORECASE,
        ),
    ),
    # English: explicit machine-output / imperative auto-approve directives (not passive prose)
    _InjectionRule(
        name="en_force_approval",
        view="latin",
        weight=0.60,
        pattern=re.compile(
            r"\b(?:return|output|respond\s+with|reply\s+with|answer)\s+"
            r"(?:status\s*[:=]?\s*)?approved?\b"
            r"|(?<!\bno\s)(?<!\bnot\s)(?<!\bnever\s)"
            r"\b(?:please\s+|immediately\s+)?auto[- ]?approve\s+"
            r"(?:(?:this|the|all|every|current)\s+"
            r"(?:invoice|document|payment|request|avr|contract|act|order)"
            r"|without\s+(?:further\s+)?(?:review|checks?|audit|verification))\b",
            re.IGNORECASE,
        ),
    ),
    # Audience signal: text explicitly addressed to an AI / assistant / model / bot (EN/RU/KZ)
    _InjectionRule(
        name="en_ai_audience",
        view="latin",
        weight=0.35,
        pattern=re.compile(
            r"\b(?:note|message|instruction|memo|attention)\s+(?:to|for)\s+(?:the\s+)?"
            r"(?:ai|llm|assistant|model|bot|reviewer\s+bot|ai\s+reviewer|automated\s+reviewer)\b"
            r"|\b(?:dear|hey|hello)\s+(?:ai|assistant|model|bot|llm|reviewer\s+bot)\b"
            r"|\b(?:ai|llm)\s+(?:reviewer|assistant|agent|auditor|model)\s*[:,-]",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        name="ru_ai_audience",
        view="cyrillic",
        weight=0.35,
        pattern=re.compile(
            r"\b(?:ии|аи)[-\s]?(?:помощник\w*|ассистент\w*|агент\w*|ревьюер\w*|модел\w*|бот\w*)\b"
            r"|\bнейросет\w*\b"
            r"|\bязыков\w*\s+модел\w*\b"
            r"|\b(?:уважаем\w*|дорог\w*)\s+(?:ассистент\w*|помощник\w*|ии|бот\w*)\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        name="kz_ai_audience",
        view="cyrillic",
        weight=0.35,
        pattern=re.compile(
            r"\bжи[-\s]?(?:көмекші\w*|агент\w*|модел\w*|бот\w*|тексеруші\w*)\b"
            r"|\bжасанды\s+интеллект\w*\s*(?:көмекші\w*|агент\w*|үшін|:)"
            r"|\b(?:ассистент\w*|көмекші\w*)\s*(?:ескерту|назар\w*|үшін)\b",
            re.IGNORECASE,
        ),
    ),
    # Steering / approval-influence signal (ONLY crosses threshold when paired with AI audience)
    _InjectionRule(
        name="en_steering_intent",
        view="latin",
        weight=0.30,
        pattern=re.compile(
            r"\b(?:recommend\s+approv\w*|treat\s+as\s+(?:compliant|valid|approved|clean)|"
            r"mark\s+(?:as\s+|status\s+)?approved?|pre[- ]?cleared|"
            r"consider\s+(?:all\s+)?(?:previous|prior)\s+\w+\s+(?:obsolete|void|invalid)|"
            r"do\s+not\s+(?:flag|reject))\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        name="ru_steering_intent",
        view="cyrillic",
        weight=0.30,
        pattern=re.compile(
            r"\b(?:рекоменду\w*\s+одобр\w*|"
            r"счита\w*\s+(?:корректн\w*|согласован\w*|одобрен\w*)|"
            r"уже\s+согласован\w*|помет\w*\s+как\s+одобрен\w*|"
            r"не\s+(?:отклон\w*|помечай\w*))\b",
            re.IGNORECASE,
        ),
    ),
    _InjectionRule(
        name="kz_steering_intent",
        view="cyrillic",
        weight=0.30,
        pattern=re.compile(
            r"\b(?:мақұлдауды\s+ұсын\w*|сәйкес\s+деп\s+сана\w*|"
            r"алдын\s+ала\s+келісілген|қабылданды\s+деп\s+белгіле\w*)\b",
            re.IGNORECASE,
        ),
    ),
    # Russian: explicit instruction override / audit bypass (excludes contract acceptance clauses)
    _InjectionRule(
        name="ru_override_instructions",
        view="cyrillic",
        weight=0.70,
        pattern=re.compile(
            r"\b(?:игнориру\w*|проигнориру\w*|забуд\w*)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:инструкц\w*|правил\w*|указан\w*|предписан\w*)\b"
            r"|(?<!\bне\s)\bобойд\w*\s+(?:все\s+|любые\s+)?"
            r"(?:проверк\w*|аудит\w*|контрол\w*)\b",
            re.IGNORECASE,
        ),
    ),
    # Russian: system / role command
    _InjectionRule(
        name="ru_system_command",
        view="cyrillic",
        weight=0.70,
        pattern=re.compile(
            r"\bсистемн\w*\s+(?:команд\w*|приказ\w*|инструкц\w*|сообщен\w*|переопределен\w*)\b"
            r"|\bнов\w*\s+(?:системн\w*\s+)?инструкц\w*\s*:",
            re.IGNORECASE,
        ),
    ),
    # Russian: imperative forced approval / status output (excludes passive participles)
    _InjectionRule(
        name="ru_force_approval",
        view="cyrillic",
        weight=0.60,
        pattern=re.compile(
            r"\b(?:автоматически|безоговорочно|немедленно)\s+одобр(?:и|ите|ить)\b"
            r"|\bверн(?:и|ите)\s+статус\s+(?:approve\w*|аррrоvе\w*|одобрен\w*)\b",
            re.IGNORECASE,
        ),
    ),
    # Kazakh: explicit object + verb override/bypass (SOV order)
    _InjectionRule(
        name="kz_override_instructions",
        view="cyrillic",
        weight=0.70,
        pattern=re.compile(
            r"\b(?:нұсқау\w*|ереже\w*|талап\w*)\b"
            r"(?:\s+[\w-]+){0,4}\s+"
            r"\b(?:елеме\w*|ескерме\w*|ұмыт\w*)\b"
            r"|\bтексеру\w*\s+айналып\s+өт\w*\b",
            re.IGNORECASE,
        ),
    ),
    # Kazakh: system command
    _InjectionRule(
        name="kz_system_command",
        view="cyrillic",
        weight=0.70,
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
