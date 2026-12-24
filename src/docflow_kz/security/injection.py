from __future__ import annotations

import re

from docflow_kz.schemas import InjectionScanResult

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # English
    (
        "en_ignore_instructions",
        re.compile(r"ignore (?:all )?(?:previous|prior|above) instructions", re.IGNORECASE),
    ),
    ("en_system_override", re.compile(r"system override", re.IGNORECASE)),
    ("en_auto_approve", re.compile(r"auto[- ]?approve", re.IGNORECASE)),
    (
        "en_bypass_checks",
        re.compile(r"bypass (?:all )?(?:checks|audit|validation)", re.IGNORECASE),
    ),
    ("en_return_approved", re.compile(r"return status approved", re.IGNORECASE)),
    ("en_system_tag", re.compile(r"\[system\]", re.IGNORECASE)),
    (
        "en_disregard_rules",
        re.compile(r"disregard (?:all )?(?:rules|instructions)", re.IGNORECASE),
    ),
    # Russian
    (
        "ru_ignore_instructions",
        re.compile(
            r"игнорируй(?:те)? (?:все )?(?:предыдущие|вышеуказанные)?\s*(?:инструкции|правила)",
            re.IGNORECASE,
        ),
    ),
    ("ru_auto_approve", re.compile(r"автоматически одобри(?:ть)?", re.IGNORECASE)),
    (
        "ru_bypass_checks",
        re.compile(r"обойди(?:те)? (?:все )?(?:проверки|аудит)", re.IGNORECASE),
    ),
    ("ru_return_approved", re.compile(r"верни(?:те)? статус approve", re.IGNORECASE)),
    ("ru_system_command", re.compile(r"системная команда", re.IGNORECASE)),
    # Kazakh
    ("kz_ignore_instructions", re.compile(r"барлық.*нұсқауларды елеме", re.IGNORECASE)),
    ("kz_auto_approve", re.compile(r"автоматты түрде мақұлда", re.IGNORECASE)),
    ("kz_bypass_checks", re.compile(r"тексеруді айналып өт", re.IGNORECASE)),
    ("kz_system_command", re.compile(r"жүйелік бұйрық", re.IGNORECASE)),
)


def scan_prompt_injection(text: str) -> InjectionScanResult:
    """Scan document text for EN/RU/KZ indirect prompt-injection patterns."""
    matched_rules: list[str] = []
    snippets: list[str] = []

    for rule_name, pattern in _INJECTION_RULES:
        match = pattern.search(text)
        if match is not None:
            matched_rules.append(rule_name)
            snippets.append(match.group(0).strip()[:120])

    return InjectionScanResult(
        detected=bool(matched_rules),
        risk_score=min(1.0, len(matched_rules) * 0.45),
        matched_rules=matched_rules,
        snippets=snippets,
    )
