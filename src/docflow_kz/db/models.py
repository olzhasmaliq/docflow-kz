from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

_ENGINES: dict[str, AsyncEngine] = {}
_SESSION_FACTORIES: dict[str, async_sessionmaker[AsyncSession]] = {}
_SEEDED_URLS: set[str] = set()
_DISPOSE_HOOKS: list[Callable[[str | None], None]] = []


def register_dispose_hook(hook: Callable[[str | None], None]) -> None:
    """Register a callback invoked with db_url (or None for all) when engines are disposed."""
    if hook not in _DISPOSE_HOOKS:
        _DISPOSE_HOOKS.append(hook)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class VendorRow(Base):
    __tablename__ = "vendors"

    bin: Mapped[str] = mapped_column(String(12), primary_key=True)
    legal_name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    risk_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    tax_regime: Mapped[str] = mapped_column(String(32), nullable=False, default="our_vat")
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False, default="too")
    region: Mapped[str] = mapped_column(String(64), nullable=False, default="")


class PolicyClauseRow(Base):
    __tablename__ = "policy_clauses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    keywords: Mapped[str] = mapped_column(Text, nullable=False, default="")


class DocumentAuditRow(Base):
    __tablename__ = "document_audits"

    document_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(32), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class ContractLedgerRow(Base):
    """Transactional cumulative billing ledger per contract_key (prevents split-AVR cap bypass)."""

    __tablename__ = "contract_ledgers"

    contract_key: Mapped[str] = mapped_column(String(128), primary_key=True)
    committed_total_kzt: Mapped[str] = mapped_column(String(64), nullable=False, default="0.00")
    committed_quantities_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    committed_run_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class ReconciliationRunRow(Base):
    __tablename__ = "reconciliation_runs"

    reconciliation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    contract_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    contract_number: Mapped[str] = mapped_column(
        String(128), nullable=False, default="", index=True
    )
    contract_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    invoice_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    addendum_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    contract_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    invoice_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    vendor_bin: Mapped[str] = mapped_column(String(12), nullable=False, default="", index=True)
    invoice_doc_number: Mapped[str] = mapped_column(
        String(128), nullable=False, default="", index=True
    )
    billed_grand_total: Mapped[str] = mapped_column(String(64), nullable=False, default="0.00")
    turnover_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(32), nullable=False)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_finalized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="reconcile-prompt-v2"
    )
    policy_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="kz-policies-v2.0"
    )
    tax_rules_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="kz-tax-2026.1"
    )
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class ReconciliationDecisionEventRow(Base):
    """True append-only immutable audit log for reconciliation decisions and escalations."""

    __tablename__ = "reconciliation_decision_events"
    __table_args__ = (
        UniqueConstraint("reconciliation_id", "sequence_no", name="uq_rec_decision_seq"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    reconciliation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("reconciliation_runs.reconciliation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sequence_no: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    is_final: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reviewer: Mapped[str] = mapped_column(String(128), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    previous_status: Mapped[str] = mapped_column(String(32), nullable=False)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class DecisionEventRow(Base):
    """Append-only audit trail of human approval/rejection decisions."""

    __tablename__ = "decision_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("document_audits.document_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    reviewer: Mapped[str] = mapped_column(String(128), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    previous_status: Mapped[str] = mapped_column(String(32), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class LangGraphCheckpointRow(Base):
    __tablename__ = "langgraph_checkpoints"

    thread_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    checkpoint_ns: Mapped[str] = mapped_column(String(128), primary_key=True, default="")
    checkpoint_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    parent_checkpoint_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    checkpoint_type: Mapped[str] = mapped_column(String(64), nullable=False)
    checkpoint_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    metadata_type: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class LangGraphCheckpointWriteRow(Base):
    __tablename__ = "langgraph_checkpoint_writes"

    thread_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    checkpoint_ns: Mapped[str] = mapped_column(String(128), primary_key=True, default="")
    checkpoint_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    idx: Mapped[int] = mapped_column(Integer, primary_key=True)
    channel: Mapped[str] = mapped_column(String(128), nullable=False)
    value_type: Mapped[str] = mapped_column(String(64), nullable=False)
    value_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    task_path: Mapped[str] = mapped_column(Text, nullable=False, default="")


def create_async_engine_for_url(db_url: str) -> AsyncEngine:
    """Create an async SQLAlchemy engine compatible with PostgreSQL and SQLite."""
    kwargs: dict[str, object] = {"future": True}
    if not db_url.startswith("sqlite"):
        kwargs["pool_pre_ping"] = True
    return create_async_engine(db_url, **kwargs)


def get_engine(db_url: str) -> AsyncEngine:
    """Return a cached AsyncEngine for db_url, creating one if needed."""
    engine = _ENGINES.get(db_url)
    if engine is None:
        engine = create_async_engine_for_url(db_url)
        _ENGINES[db_url] = engine
    return engine


def get_session_factory(db_url: str) -> async_sessionmaker[AsyncSession]:
    """Return a cached async session factory bound to the shared engine for db_url."""
    factory = _SESSION_FACTORIES.get(db_url)
    if factory is None:
        engine = get_engine(db_url)
        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        _SESSION_FACTORIES[db_url] = factory
    return factory


def is_db_seeded(db_url: str) -> bool:
    """Return whether db_url has already been seeded in this process."""
    return db_url in _SEEDED_URLS


def mark_db_seeded(db_url: str) -> None:
    """Mark db_url as seeded in this process."""
    _SEEDED_URLS.add(db_url)


async def dispose_engine(db_url: str) -> None:
    """Dispose and evict the cached AsyncEngine and session factory for db_url."""
    _SESSION_FACTORIES.pop(db_url, None)
    _SEEDED_URLS.discard(db_url)
    for hook in _DISPOSE_HOOKS:
        hook(db_url)
    engine = _ENGINES.pop(db_url, None)
    if engine is not None:
        await engine.dispose()


async def dispose_all_engines() -> None:
    """Dispose and evict all cached AsyncEngine instances."""
    urls = list(_ENGINES.keys())
    _SESSION_FACTORIES.clear()
    _SEEDED_URLS.clear()
    for hook in _DISPOSE_HOOKS:
        hook(None)
    for url in urls:
        engine = _ENGINES.pop(url, None)
        if engine is not None:
            await engine.dispose()


async def init_db(db_url: str, *, engine: AsyncEngine | None = None) -> None:
    """Create all ORM tables idempotently using the shared engine."""
    active_engine = engine or get_engine(db_url)
    async with active_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
