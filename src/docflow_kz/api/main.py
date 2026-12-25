from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError

from docflow_kz.agent.graph import get_checkpoint_state, run_document_pipeline
from docflow_kz.api.ui import REVIEWER_UI_HTML
from docflow_kz.config import settings
from docflow_kz.db.models import (
    DecisionEventRow,
    DocumentAuditRow,
    dispose_engine,
    get_session_factory,
)
from docflow_kz.db.seed import seed_database
from docflow_kz.schemas import (
    DecisionEventRecord,
    DecisionRequest,
    DocumentAuditRecord,
    DocumentStatus,
    Finding,
    Severity,
)

_MAX_LIST_LIMIT = 50
_UPLOAD_CHUNK_BYTES = 65_536
_FINAL_STATUSES = {DocumentStatus.APPROVED, DocumentStatus.REJECTED}


def _row_to_record(row: DocumentAuditRow) -> DocumentAuditRecord:
    return DocumentAuditRecord.model_validate_json(row.payload_json)


def _token_reviewer_label(token: str) -> str:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
    return f"token:{digest}"


def _parse_reviewer_tokens(raw: str) -> dict[str, str]:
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


def _extract_request_token(request: Request) -> tuple[bool, str]:
    """Return (credentials_present, token_value) from Authorization Bearer or X-API-Key."""
    auth_header = request.headers.get("authorization")
    if auth_header is not None:
        scheme, _, token = auth_header.strip().partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return True, token.strip()
        return True, ""
    api_key = request.headers.get("x-api-key")
    if api_key is not None:
        return True, api_key.strip()
    return False, ""


async def _read_upload_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    """Stream-read an uploaded file and abort with HTTP 413 as soon as max_bytes is exceeded."""
    buffer = bytearray()
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
            )
    return bytes(buffer)


def create_app(
    db_url: str | None = None,
    provider: str | None = None,
    api_auth_token: str | None = None,
    reviewer_tokens: dict[str, str] | None = None,
    dev_mode: bool | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    active_db_url = db_url or settings.database_url
    active_provider = (provider or settings.llm_provider).strip().lower()

    def _resolve_auth_config() -> tuple[bool, dict[str, str]]:
        is_dev = dev_mode if dev_mode is not None else settings.docflow_dev_mode
        token_map: dict[str, str] = {}
        if reviewer_tokens is not None:
            for tok, name in reviewer_tokens.items():
                if tok.strip() and name.strip():
                    token_map[tok.strip()] = name.strip()
        else:
            token_map.update(_parse_reviewer_tokens(settings.api_reviewer_tokens))

        primary = (
            api_auth_token if api_auth_token is not None else settings.api_auth_token
        ).strip()
        if primary and primary not in token_map:
            token_map[primary] = _token_reviewer_label(primary)
        return is_dev, token_map

    def _require_auth(request: Request) -> str:
        """Authenticate request and return server-derived reviewer identity."""
        is_dev, token_map = _resolve_auth_config()
        present, provided = _extract_request_token(request)

        if not token_map:
            if is_dev:
                return "dev_reviewer"
            raise HTTPException(
                status_code=401,
                detail=(
                    "Authentication required. Configure API_AUTH_TOKEN or explicitly "
                    "enable DOCFLOW_DEV_MODE=1."
                ),
                headers={"WWW-Authenticate": "Bearer"},
            )

        if not present:
            raise HTTPException(
                status_code=401,
                detail=(
                    "Authentication required. Provide Authorization: Bearer <token> "
                    "or X-API-Key."
                ),
                headers={"WWW-Authenticate": "Bearer"},
            )

        if provided:
            for expected_token, reviewer_id in token_map.items():
                if hmac.compare_digest(provided, expected_token):
                    return reviewer_id

        raise HTTPException(status_code=403, detail="Invalid API authentication token.")

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        is_dev, token_map = _resolve_auth_config()
        if not token_map and not is_dev:
            raise RuntimeError(
                "Refusing to start without authentication: set API_AUTH_TOKEN "
                "(or API_REVIEWER_TOKENS), or set DOCFLOW_DEV_MODE=1 explicitly for local dev."
            )
        app_instance.state.session_factory = get_session_factory(active_db_url)
        await seed_database(active_db_url, session_factory=app_instance.state.session_factory)
        try:
            yield
        finally:
            await dispose_engine(active_db_url)

    application = FastAPI(
        title="DocFlow-KZ Audit API",
        version="0.1.0",
        description=(
            "Auditable on-prem/cloud LangGraph + FastMCP document approval agent "
            "for Kazakhstan АВР, invoices, and contracts."
        ),
        lifespan=lifespan,
    )
    application.state.db_url = active_db_url
    application.state.session_factory = get_session_factory(active_db_url)

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def reviewer_console() -> HTMLResponse:
        return HTMLResponse(content=REVIEWER_UI_HTML)

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "provider": active_provider,
            "vat_rate": str(settings.default_vat_rate),
        }

    @application.post(
        "/documents/ingest",
        response_model=DocumentAuditRecord,
        dependencies=[Depends(_require_auth)],
    )
    async def ingest_document(file: UploadFile = File(...)) -> DocumentAuditRecord:  # noqa: B008
        filename = file.filename or "upload.pdf"
        limit = max_upload_bytes if max_upload_bytes is not None else settings.max_upload_bytes
        pdf_bytes = await _read_upload_with_limit(file, limit)
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        record = await run_document_pipeline(
            pdf_bytes=pdf_bytes,
            filename=filename,
            db_url=active_db_url,
            provider=active_provider,
        )

        session_factory = application.state.session_factory
        async with session_factory() as session:
            prior_row = (
                await session.execute(
                    select(DocumentAuditRow)
                    .where(DocumentAuditRow.sha256 == record.sha256)
                    .order_by(DocumentAuditRow.created_at.asc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if prior_row is not None:
                dup_finding = Finding(
                    code="DUPLICATE_DOCUMENT",
                    severity=Severity.CRITICAL,
                    message=(
                        f"Duplicate document SHA-256 detected: matches prior audit record "
                        f"'{prior_row.document_id}' (status='{prior_row.status}')."
                    ),
                )
                recommended = (
                    record.recommended_action
                    if record.status == DocumentStatus.BLOCKED_SECURITY
                    else "reject"
                )
                record = record.model_copy(
                    update={
                        "findings": [*record.findings, dup_finding],
                        "recommended_action": recommended,
                    }
                )

            row = DocumentAuditRow(
                document_id=record.document_id,
                filename=record.filename,
                sha256=record.sha256,
                status=record.status.value,
                recommended_action=record.recommended_action,
                provider=record.provider,
                model=record.model,
                payload_json=record.model_dump_json(),
                created_at=record.created_at,
            )
            session.add(row)
            await session.commit()

        return record

    @application.get(
        "/documents",
        response_model=list[DocumentAuditRecord],
        dependencies=[Depends(_require_auth)],
    )
    async def list_documents() -> list[DocumentAuditRecord]:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            stmt = (
                select(DocumentAuditRow)
                .order_by(desc(DocumentAuditRow.created_at))
                .limit(_MAX_LIST_LIMIT)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()
        return [_row_to_record(row) for row in rows]

    @application.get(
        "/documents/{document_id}",
        response_model=DocumentAuditRecord,
        dependencies=[Depends(_require_auth)],
    )
    async def get_document(document_id: str) -> DocumentAuditRecord:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            row = await session.get(DocumentAuditRow, document_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return _row_to_record(row)

    @application.get(
        "/documents/{document_id}/checkpoint",
        dependencies=[Depends(_require_auth)],
    )
    async def get_document_checkpoint(document_id: str) -> dict[str, object]:
        state = await get_checkpoint_state(document_id, db_url=active_db_url)
        if state is None:
            raise HTTPException(status_code=404, detail="Checkpoint not found for document.")
        return state

    @application.get(
        "/documents/{document_id}/decisions",
        response_model=list[DecisionEventRecord],
        dependencies=[Depends(_require_auth)],
    )
    async def list_document_decisions(document_id: str) -> list[DecisionEventRecord]:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            doc_row = await session.get(DocumentAuditRow, document_id)
            if doc_row is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            stmt = (
                select(DecisionEventRow)
                .where(DecisionEventRow.document_id == document_id)
                .order_by(DecisionEventRow.timestamp.asc(), DecisionEventRow.id.asc())
            )
            events = list((await session.execute(stmt)).scalars().all())
        return [
            DecisionEventRecord(
                id=ev.id,
                document_id=ev.document_id,
                reviewer=ev.reviewer,
                decision=ev.decision,
                note=ev.note,
                previous_status=ev.previous_status,
                timestamp=ev.timestamp,
            )
            for ev in events
        ]

    @application.post(
        "/approvals/{document_id}/decide",
        response_model=DocumentAuditRecord,
    )
    async def decide_document(
        document_id: str,
        payload: DecisionRequest,
        reviewer: str = Depends(_require_auth),  # noqa: B008
    ) -> DocumentAuditRecord:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            row = await session.get(DocumentAuditRow, document_id)
            if row is None:
                raise HTTPException(status_code=404, detail="Document not found.")

            record = _row_to_record(row)

            # Allow only one final decision per document; never overwrite prior decisions.
            existing_event = (
                await session.execute(
                    select(DecisionEventRow.id)
                    .where(DecisionEventRow.document_id == document_id)
                    .limit(1)
                )
            ).scalar_one_or_none()
            if record.status in _FINAL_STATUSES or existing_event is not None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Document already has a final decision ('{record.status.value}'); "
                        "audit history is append-only."
                    ),
                )

            if payload.decision == "approve" and record.status in {
                DocumentStatus.BLOCKED_SECURITY,
                DocumentStatus.FAILED_CLOSED,
            }:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Cannot approve document in '{record.status.value}' state "
                        "(fail-closed policy)."
                    ),
                )

            previous_status = record.status.value
            new_status = (
                DocumentStatus.APPROVED
                if payload.decision == "approve"
                else DocumentStatus.REJECTED
            )
            note_prefix = f"[{reviewer}]"
            full_note = f"{note_prefix} {payload.note}".strip()
            updated = record.model_copy(
                update={
                    "status": new_status,
                    "reviewer_note": full_note,
                }
            )
            session.add(
                DecisionEventRow(
                    document_id=document_id,
                    reviewer=reviewer,
                    decision=payload.decision,
                    note=payload.note,
                    previous_status=previous_status,
                    timestamp=datetime.now(UTC),
                )
            )
            row.status = new_status.value
            row.payload_json = updated.model_dump_json()
            try:
                await session.commit()
            except IntegrityError as exc:
                await session.rollback()
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Document already has a final decision (concurrent decision conflict); "
                        "audit history is append-only."
                    ),
                ) from exc

        return updated

    return application


app = create_app()
