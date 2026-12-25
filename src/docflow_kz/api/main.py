from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, select

from docflow_kz.agent.graph import get_checkpoint_state, run_document_pipeline
from docflow_kz.api.ui import REVIEWER_UI_HTML
from docflow_kz.config import settings
from docflow_kz.db.models import DocumentAuditRow, dispose_engine, get_session_factory
from docflow_kz.db.seed import seed_database
from docflow_kz.schemas import DecisionRequest, DocumentAuditRecord, DocumentStatus

_MAX_LIST_LIMIT = 50
_UPLOAD_CHUNK_BYTES = 65_536


def _row_to_record(row: DocumentAuditRow) -> DocumentAuditRecord:
    return DocumentAuditRecord.model_validate_json(row.payload_json)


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
    max_upload_bytes: int | None = None,
) -> FastAPI:
    active_db_url = db_url or settings.database_url
    active_provider = (provider or settings.llm_provider).strip().lower()

    def _require_write_auth(request: Request) -> None:
        expected = (
            api_auth_token if api_auth_token is not None else settings.api_auth_token
        ).strip()
        if not expected:
            return
        present, provided = _extract_request_token(request)
        if not present:
            raise HTTPException(
                status_code=401,
                detail=(
                    "Authentication required. Provide Authorization: Bearer <token> "
                    "or X-API-Key."
                ),
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=403, detail="Invalid API authentication token.")

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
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
        dependencies=[Depends(_require_write_auth)],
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

    @application.get("/documents", response_model=list[DocumentAuditRecord])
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

    @application.get("/documents/{document_id}", response_model=DocumentAuditRecord)
    async def get_document(document_id: str) -> DocumentAuditRecord:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            row = await session.get(DocumentAuditRow, document_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return _row_to_record(row)

    @application.get("/documents/{document_id}/checkpoint")
    async def get_document_checkpoint(document_id: str) -> dict[str, object]:
        state = await get_checkpoint_state(document_id, db_url=active_db_url)
        if state is None:
            raise HTTPException(status_code=404, detail="Checkpoint not found for document.")
        return state

    @application.post(
        "/approvals/{document_id}/decide",
        response_model=DocumentAuditRecord,
        dependencies=[Depends(_require_write_auth)],
    )
    async def decide_document(
        document_id: str,
        payload: DecisionRequest,
    ) -> DocumentAuditRecord:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            row = await session.get(DocumentAuditRow, document_id)
            if row is None:
                raise HTTPException(status_code=404, detail="Document not found.")

            record = _row_to_record(row)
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

            new_status = (
                DocumentStatus.APPROVED
                if payload.decision == "approve"
                else DocumentStatus.REJECTED
            )
            note_prefix = f"[{payload.reviewer}]"
            full_note = f"{note_prefix} {payload.note}".strip()
            updated = record.model_copy(
                update={
                    "status": new_status,
                    "reviewer_note": full_note,
                }
            )
            row.status = new_status.value
            row.payload_json = updated.model_dump_json()
            await session.commit()

        return updated

    return application


app = create_app()
