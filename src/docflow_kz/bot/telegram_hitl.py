from __future__ import annotations

import asyncio
import logging
from io import BytesIO
from typing import Any

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from docflow_kz.config import settings

logger = logging.getLogger(__name__)

_DISCLAIMER = (
    "Synthetic data demo only — do not upload real personal data or confidential "
    "contracts. Not legal or accounting advice.\n\n"
    "Send a synthetic PDF (АВР, invoice, or contract) to run the DocFlow-KZ "
    "security, math, and policy audit pipeline."
)

_BLOCKED_STATUSES = {"blocked_security", "failed_closed"}


def parse_allowed_chat_ids(raw: str) -> set[int]:
    """Parse comma-separated Telegram reviewer chat IDs (supports negative group IDs)."""
    allowed: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            allowed.add(int(cleaned))
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer chat ID in TELEGRAM_REVIEWER_CHAT_ID: {cleaned!r}"
            ) from exc
    return allowed


def _is_chat_authorized(chat_id: int | None) -> bool:
    allowed = parse_allowed_chat_ids(settings.telegram_reviewer_chat_id)
    if not allowed:
        return settings.docflow_dev_mode
    return chat_id is not None and chat_id in allowed


def _format_audit_summary(record: dict[str, Any]) -> str:
    status = record.get("status", "unknown")
    doc_id = record.get("document_id", "")
    filename = record.get("filename", "document.pdf")
    recommended = record.get("recommended_action", "review")
    vendor = record.get("vendor_check") or {}
    math_check = record.get("math_check") or {}
    findings = record.get("findings") or []

    vendor_line = (
        f"{vendor.get('legal_name') or vendor.get('bin') or 'n/a'} "
        f"({vendor.get('status', 'unknown')})"
        if vendor
        else "not checked"
    )
    math_line = (
        f"{'PASS' if math_check.get('passed') else 'FAIL'} "
        f"(total={math_check.get('computed_grand_total', 'n/a')})"
        if math_check
        else "not checked"
    )

    lines = [
        f"Document: {filename}",
        f"ID: {doc_id}",
        f"Status: {status} | Recommended: {recommended}",
        f"Vendor: {vendor_line}",
        f"Math: {math_line}",
        f"PII Masked: {record.get('pii_masked_count', 0)}",
    ]

    if findings:
        lines.append("Findings:")
        for finding in findings[:6]:
            severity = str(finding.get("severity", "info")).upper()
            code = finding.get("code", "FINDING")
            msg = finding.get("message", "")
            lines.append(f"- [{severity}] {code}: {msg}")

    return "\n".join(lines)


def _build_decision_keyboard(document_id: str, status: str) -> InlineKeyboardMarkup | None:
    if status in _BLOCKED_STATUSES:
        return None
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Approve",
                    callback_data=f"approve:{document_id}",
                ),
                InlineKeyboardButton(
                    text="Reject",
                    callback_data=f"reject:{document_id}",
                ),
            ]
        ]
    )


def create_dispatcher() -> Dispatcher:
    dp = Dispatcher()

    @dp.message(CommandStart())
    async def handle_start(message: Message) -> None:
        chat_id = message.chat.id if message.chat is not None else None
        if not _is_chat_authorized(chat_id):
            await message.answer("Unauthorized reviewer chat.")
            return
        await message.answer(_DISCLAIMER)

    @dp.message(F.document)
    async def handle_document(message: Message, bot: Bot) -> None:
        chat_id = message.chat.id if message.chat is not None else None
        if not _is_chat_authorized(chat_id):
            await message.answer("Unauthorized reviewer chat.")
            return
        doc = message.document
        if doc is None:
            return
        filename = doc.file_name or "document.pdf"
        if not filename.lower().endswith(".pdf"):
            await message.answer("Please upload a PDF file.")
            return

        max_bytes = settings.max_upload_bytes
        if doc.file_size is not None and doc.file_size > max_bytes:
            await message.answer(
                f"File exceeds maximum allowed size of {max_bytes} bytes."
            )
            return

        buffer = BytesIO()
        await bot.download(doc, destination=buffer)
        pdf_bytes = buffer.getvalue()
        if len(pdf_bytes) > max_bytes:
            await message.answer(
                f"File exceeds maximum allowed size of {max_bytes} bytes."
            )
            return

        api_url = f"{settings.api_base_url.rstrip('/')}/documents/ingest"
        headers = (
            {"Authorization": f"Bearer {settings.api_auth_token}"}
            if settings.api_auth_token
            else {}
        )
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    api_url,
                    headers=headers,
                    files={"file": (filename, pdf_bytes, "application/pdf")},
                )
                response.raise_for_status()
                record = response.json()
        except httpx.HTTPError as exc:
            logger.exception("Failed to ingest document via API")
            await message.answer(f"API ingestion failed: {exc}")
            return

        text = _format_audit_summary(record)
        keyboard = _build_decision_keyboard(
            str(record.get("document_id", "")),
            str(record.get("status", "")),
        )
        await message.answer(text, reply_markup=keyboard)

    @dp.callback_query(F.data.regexp(r"^(approve|reject):"))
    async def handle_decision(callback: CallbackQuery) -> None:
        chat_id = (
            callback.message.chat.id
            if callback.message is not None and getattr(callback.message, "chat", None) is not None
            else (callback.from_user.id if callback.from_user is not None else None)
        )
        if not _is_chat_authorized(chat_id):
            await callback.answer("Unauthorized reviewer chat.", show_alert=True)
            return

        data = callback.data or ""
        decision, _, document_id = data.partition(":")
        user = callback.from_user
        tg_actor = f"tg:@{user.username}" if user.username else f"tg:{user.id}"

        api_url = f"{settings.api_base_url.rstrip('/')}/approvals/{document_id}/decide"
        headers = (
            {"Authorization": f"Bearer {settings.api_auth_token}"}
            if settings.api_auth_token
            else {}
        )
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    api_url,
                    headers=headers,
                    json={
                        "decision": decision,
                        "note": f"Submitted via Telegram HITL ({tg_actor})",
                    },
                )
                if response.status_code == 409:
                    detail = response.json().get("detail", "Blocked by fail-closed policy.")
                    await callback.answer(detail, show_alert=True)
                    return
                response.raise_for_status()
                record = response.json()
        except httpx.HTTPError as exc:
            logger.exception("Failed to submit decision via API")
            await callback.answer(f"API error: {exc}", show_alert=True)
            return

        reviewer_note = str(record.get("reviewer_note") or "").strip()
        note_suffix = f"\nDecision record: {reviewer_note}" if reviewer_note else ""
        final_text = (
            f"{_format_audit_summary(record)}\n\n"
            f"Final decision: {record.get('status')}{note_suffix}"
        )
        if callback.message is not None and isinstance(callback.message, Message):
            await callback.message.edit_text(final_text)
        await callback.answer(f"Saved decision: {decision}")

    return dp


async def run_bot() -> None:
    if not settings.telegram_bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not configured.")
    allowed_chats = parse_allowed_chat_ids(settings.telegram_reviewer_chat_id)
    if not allowed_chats and not settings.docflow_dev_mode:
        raise RuntimeError(
            "Refusing to start Telegram bot without TELEGRAM_REVIEWER_CHAT_ID allowlist "
            "(or explicit DOCFLOW_DEV_MODE=1)."
        )
    bot = Bot(token=settings.telegram_bot_token)
    dp = create_dispatcher()
    await dp.start_polling(bot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_bot())
