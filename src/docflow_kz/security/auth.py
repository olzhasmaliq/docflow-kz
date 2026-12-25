from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping

from docflow_kz.config import settings


def token_reviewer_label(token: str) -> str:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
    return f"token:{digest}"


def parse_reviewer_tokens(raw: str) -> dict[str, str]:
    """Parse API_REVIEWER_TOKENS ('alice:tok1,bob:tok2' or JSON {tok: reviewer}) -> {tok: name}."""
    cleaned = raw.strip()
    if not cleaned:
        return {}
    if cleaned.startswith("{"):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError(
                "API_REVIEWER_TOKENS JSON must be an object mapping token -> reviewer."
            )
        return {
            str(tok).strip(): str(name).strip()
            for tok, name in parsed.items()
            if str(tok).strip() and str(name).strip()
        }
    mapping: dict[str, str] = {}
    for entry in cleaned.split(","):
        part = entry.strip()
        if not part or ":" not in part:
            continue
        reviewer, _, token = part.partition(":")
        reviewer = reviewer.strip()
        token = token.strip()
        if reviewer and token:
            mapping[token] = reviewer
    return mapping


def resolve_auth_config(
    *,
    api_auth_token: str | None = None,
    reviewer_tokens: dict[str, str] | None = None,
    dev_mode: bool | None = None,
) -> tuple[bool, dict[str, str]]:
    """Resolve (is_dev_mode, {token: reviewer_identity}) from explicit args or settings."""
    is_dev = dev_mode if dev_mode is not None else settings.docflow_dev_mode
    token_map: dict[str, str] = {}
    if reviewer_tokens is not None:
        for tok, name in reviewer_tokens.items():
            if tok.strip() and name.strip():
                token_map[tok.strip()] = name.strip()
    else:
        token_map.update(parse_reviewer_tokens(settings.api_reviewer_tokens))

    primary = (
        api_auth_token if api_auth_token is not None else settings.api_auth_token
    ).strip()
    if primary and primary not in token_map:
        token_map[primary] = token_reviewer_label(primary)
    return is_dev, token_map


def extract_request_token(headers: Mapping[str, str]) -> tuple[bool, str]:
    """Return (credentials_present, token_value) from Authorization Bearer or X-API-Key."""
    lowered = {k.lower(): v for k, v in headers.items()}
    auth_header = lowered.get("authorization")
    if auth_header is not None:
        scheme, _, token = auth_header.strip().partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return True, token.strip()
        return True, ""
    api_key = lowered.get("x-api-key")
    if api_key is not None:
        return True, api_key.strip()
    return False, ""


def authenticate_headers(
    headers: Mapping[str, str],
    *,
    api_auth_token: str | None = None,
    reviewer_tokens: dict[str, str] | None = None,
    dev_mode: bool | None = None,
) -> tuple[int | None, str]:
    """Authenticate request headers.

    Returns (None, reviewer_id) on success, or (401|403, detail_message) on failure.
    """
    is_dev, token_map = resolve_auth_config(
        api_auth_token=api_auth_token,
        reviewer_tokens=reviewer_tokens,
        dev_mode=dev_mode,
    )
    present, provided = extract_request_token(headers)

    if not token_map:
        if is_dev:
            return None, "dev_reviewer"
        return (
            401,
            "Authentication required. Configure API_AUTH_TOKEN or explicitly "
            "enable DOCFLOW_DEV_MODE=1.",
        )

    if not present:
        return (
            401,
            "Authentication required. Provide Authorization: Bearer <token> or X-API-Key.",
        )

    if provided:
        for expected_token, reviewer_id in token_map.items():
            if hmac.compare_digest(provided, expected_token):
                return None, reviewer_id

    return 403, "Invalid API authentication token."
