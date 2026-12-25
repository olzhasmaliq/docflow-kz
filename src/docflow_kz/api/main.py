from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError

from docflow_kz.agent.graph import get_checkpoint_state, run_document_pipeline
from docflow_kz.agent.reconcile import run_reconciliation_pipeline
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
    ReconciliationReport,
    Severity,
)
from docflow_kz.security.auth import authenticate_headers, resolve_auth_config

_MAX_LIST_LIMIT = 50
_UPLOAD_CHUNK_BYTES = 65_536
_FINAL_STATUSES = {DocumentStatus.APPROVED, DocumentStatus.REJECTED}


def _row_to_record(row: DocumentAuditRow) -> DocumentAuditRecord:
    return DocumentAuditRecord.model_validate_json(row.payload_json)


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

    def _require_auth(request: Request) -> str:
        """Authenticate request and return server-derived reviewer identity."""
        error_status, value = authenticate_headers(
            request.headers,
            api_auth_token=api_auth_token,
            reviewer_tokens=reviewer_tokens,
            dev_mode=dev_mode,
        )
        if error_status == 401:
            raise HTTPException(
                status_code=401,
                detail=value,
                headers={"WWW-Authenticate": "Bearer"},
            )
        if error_status is not None:
            raise HTTPException(status_code=error_status, detail=value)
        return value

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        is_dev, token_map = resolve_auth_config(
            api_auth_token=api_auth_token,
            reviewer_tokens=reviewer_tokens,
            dev_mode=dev_mode,
        )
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

    @application.post(
        "/documents/reconcile",
        response_model=ReconciliationReport,
        dependencies=[Depends(_require_auth)],
    )
    async def reconcile_documents(
        contract: UploadFile = File(...),  # noqa: B008
        invoice: UploadFile = File(...),  # noqa: B008
    ) -> ReconciliationReport:
        limit = max_upload_bytes if max_upload_bytes is not None else settings.max_upload_bytes
        contract_bytes = await _read_upload_with_limit(contract, limit)
        invoice_bytes = await _read_upload_with_limit(invoice, limit)
        if not contract_bytes or not invoice_bytes:
            raise HTTPException(
                status_code=400,
                detail="Both contract and invoice PDF files must be non-empty.",
            )

        return await run_reconciliation_pipeline(
            contract_bytes=contract_bytes,
            contract_filename=contract.filename or "contract.pdf",
            invoice_bytes=invoice_bytes,
            invoice_filename=invoice.filename or "invoice.pdf",
            db_url=active_db_url,
            provider=active_provider,
        )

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
