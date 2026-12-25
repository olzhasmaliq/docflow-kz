from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, func, select, update
from sqlalchemy.exc import IntegrityError

from docflow_kz.agent.graph import get_checkpoint_state, run_document_pipeline
from docflow_kz.agent.reconcile import derive_contract_key, run_reconciliation_pipeline
from docflow_kz.api.ui import REVIEWER_UI_HTML
from docflow_kz.config import settings
from docflow_kz.db.models import (
    DecisionEventRow,
    DocumentAuditRow,
    ReconciliationDecisionEventRow,
    ReconciliationRunRow,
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
    ReconciliationDecisionEventRecord,
    ReconciliationDecisionRequest,
    ReconciliationReport,
    Severity,
)
from docflow_kz.security.auth import authenticate_headers, resolve_auth_config
from docflow_kz.tax import resolve_turnover_date

_MAX_LIST_LIMIT = 50
_UPLOAD_CHUNK_BYTES = 65_536
_FINAL_STATUSES = {DocumentStatus.APPROVED, DocumentStatus.REJECTED}


def _row_to_record(row: DocumentAuditRow) -> DocumentAuditRecord:
    return DocumentAuditRecord.model_validate_json(row.payload_json)


def _row_to_reconciliation(row: ReconciliationRunRow) -> ReconciliationReport:
    return ReconciliationReport.model_validate_json(row.payload_json)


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

        report = await run_reconciliation_pipeline(
            contract_bytes=contract_bytes,
            contract_filename=contract.filename or "contract.pdf",
            invoice_bytes=invoice_bytes,
            invoice_filename=invoice.filename or "invoice.pdf",
            db_url=active_db_url,
            provider=active_provider,
        )

        contract_key = derive_contract_key(report.contract_terms, report.contract_sha256)
        turnover_iso: str | None = None
        billed_total_str = "0.00"
        vendor_bin = ""
        invoice_doc_num = ""
        if report.parsed_invoice is not None:
            t_dt, _ = resolve_turnover_date(report.parsed_invoice)
            turnover_iso = t_dt.isoformat() if t_dt is not None else None
            billed_total_str = str(report.parsed_invoice.stated_grand_total)
            vendor_bin = report.parsed_invoice.vendor_bin
            invoice_doc_num = report.parsed_invoice.doc_number
        if not vendor_bin and report.contract_terms is not None:
            vendor_bin = report.contract_terms.vendor_bin

        session_factory = application.state.session_factory
        async with session_factory() as session:
            row = ReconciliationRunRow(
                reconciliation_id=report.reconciliation_id,
                contract_key=contract_key,
                contract_number=report.contract_number,
                contract_filename=report.contract_filename,
                invoice_filename=report.invoice_filename,
                addendum_filename=report.addendum_filename,
                contract_sha256=report.contract_sha256,
                invoice_sha256=report.invoice_sha256,
                vendor_bin=vendor_bin,
                invoice_doc_number=invoice_doc_num,
                billed_grand_total=billed_total_str,
                turnover_date=turnover_iso,
                status=report.status.value,
                recommended_action=report.recommended_action,
                abstained=report.abstained,
                is_finalized=report.is_finalized,
                version=1,
                provider=report.provider,
                model=report.model,
                prompt_version=report.prompt_version,
                policy_version=report.policy_version,
                tax_rules_version=report.tax_rules_version,
                payload_json=report.model_dump_json(),
                created_at=report.created_at,
            )
            session.add(row)
            await session.commit()

        return report

    @application.get(
        "/reconciliations",
        response_model=list[ReconciliationReport],
        dependencies=[Depends(_require_auth)],
    )
    async def list_reconciliations(
        contract_number: str | None = None,
    ) -> list[ReconciliationReport]:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            stmt = select(ReconciliationRunRow)
            if contract_number:
                stmt = stmt.where(ReconciliationRunRow.contract_number == contract_number.strip())
            stmt = stmt.order_by(desc(ReconciliationRunRow.created_at)).limit(_MAX_LIST_LIMIT)
            rows = (await session.execute(stmt)).scalars().all()
        return [_row_to_reconciliation(row) for row in rows]

    @application.get(
        "/reconciliations/{reconciliation_id}",
        response_model=ReconciliationReport,
        dependencies=[Depends(_require_auth)],
    )
    async def get_reconciliation(reconciliation_id: str) -> ReconciliationReport:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            row = await session.get(ReconciliationRunRow, reconciliation_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Reconciliation run not found.")
        return _row_to_reconciliation(row)

    @application.get(
        "/reconciliations/{reconciliation_id}/decisions",
        response_model=list[ReconciliationDecisionEventRecord],
        dependencies=[Depends(_require_auth)],
    )
    async def list_reconciliation_decisions(
        reconciliation_id: str,
    ) -> list[ReconciliationDecisionEventRecord]:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            run_row = await session.get(ReconciliationRunRow, reconciliation_id)
            if run_row is None:
                raise HTTPException(status_code=404, detail="Reconciliation run not found.")
            stmt = (
                select(ReconciliationDecisionEventRow)
                .where(ReconciliationDecisionEventRow.reconciliation_id == reconciliation_id)
                .order_by(ReconciliationDecisionEventRow.sequence_no.asc())
            )
            events = list((await session.execute(stmt)).scalars().all())
        return [
            ReconciliationDecisionEventRecord(
                id=ev.id,
                reconciliation_id=ev.reconciliation_id,
                sequence_no=ev.sequence_no,
                event_type=ev.event_type,
                is_final=ev.is_final,
                reviewer=ev.reviewer,
                note=ev.note,
                previous_status=ev.previous_status,
                new_status=ev.new_status,
                timestamp=ev.timestamp,
            )
            for ev in events
        ]

    @application.post(
        "/reconciliations/{reconciliation_id}/decide",
        response_model=ReconciliationReport,
    )
    async def decide_reconciliation(
        reconciliation_id: str,
        payload: ReconciliationDecisionRequest,
        reviewer: str = Depends(_require_auth),  # noqa: B008
    ) -> ReconciliationReport:
        session_factory = application.state.session_factory
        async with session_factory() as session:
            row = await session.get(ReconciliationRunRow, reconciliation_id)
            if row is None:
                raise HTTPException(status_code=404, detail="Reconciliation run not found.")

            report = _row_to_reconciliation(row)
            if row.is_finalized or report.status in _FINAL_STATUSES:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Reconciliation already finalized ('{report.status.value}'); "
                        "audit history is append-only."
                    ),
                )

            if payload.decision == "approve" and report.status in {
                DocumentStatus.BLOCKED_SECURITY,
                DocumentStatus.FAILED_CLOSED,
            }:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Cannot approve reconciliation in '{report.status.value}' state "
                        "(fail-closed policy)."
                    ),
                )

            event_map = {
                "approve": ("approved", True, DocumentStatus.APPROVED),
                "reject": ("rejected", True, DocumentStatus.REJECTED),
                "escalate": ("escalated", False, DocumentStatus.PENDING_REVIEW),
                "comment": ("comment", False, report.status),
            }
            event_type, is_final, new_status = event_map[payload.decision]
            previous_status = report.status.value
            full_note = f"[{reviewer}] {payload.note}".strip()
            updated = report.model_copy(
                update={
                    "status": new_status,
                    "is_finalized": is_final,
                    "reviewer_note": full_note,
                }
            )

            max_seq = (
                await session.execute(
                    select(func.coalesce(func.max(ReconciliationDecisionEventRow.sequence_no), 0))
                    .where(ReconciliationDecisionEventRow.reconciliation_id == reconciliation_id)
                )
            ).scalar_one()
            next_seq = int(max_seq) + 1

            # Atomic optimistic CAS guards against concurrent finalization or lost updates.
            cas_stmt = (
                update(ReconciliationRunRow)
                .where(
                    ReconciliationRunRow.reconciliation_id == reconciliation_id,
                    ReconciliationRunRow.version == row.version,
                    ReconciliationRunRow.is_finalized.is_(False),
                )
                .values(
                    status=new_status.value,
                    is_finalized=is_final,
                    version=row.version + 1,
                    payload_json=updated.model_dump_json(),
                )
            )
            cas_res = await session.execute(cas_stmt)
            if cas_res.rowcount != 1:
                await session.rollback()
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Reconciliation was concurrently updated or finalized; "
                        "audit history is append-only."
                    ),
                )

            session.add(
                ReconciliationDecisionEventRow(
                    reconciliation_id=reconciliation_id,
                    sequence_no=next_seq,
                    event_type=event_type,
                    is_final=is_final,
                    reviewer=reviewer,
                    note=payload.note,
                    previous_status=previous_status,
                    new_status=new_status.value,
                    timestamp=datetime.now(UTC),
                )
            )
            try:
                await session.commit()
            except IntegrityError as exc:
                await session.rollback()
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Concurrent reconciliation decision event conflict; "
                        "audit history is append-only."
                    ),
                ) from exc

        return updated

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
