from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, String, Text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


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


def create_async_engine_for_url(db_url: str) -> AsyncEngine:
    """Create an async SQLAlchemy engine compatible with PostgreSQL and SQLite."""
    kwargs: dict[str, object] = {"future": True}
    if not db_url.startswith("sqlite"):
        kwargs["pool_pre_ping"] = True
    return create_async_engine(db_url, **kwargs)


def get_session_factory(db_url: str) -> async_sessionmaker[AsyncSession]:
    """Return an async session factory bound to an engine for db_url."""
    engine = create_async_engine_for_url(db_url)
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db(db_url: str) -> None:
    """Create all ORM tables idempotently (enabling pgvector on PostgreSQL)."""
    engine = create_async_engine_for_url(db_url)
    try:
        async with engine.begin() as conn:
            if db_url.startswith("postgresql"):
                await conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.run_sync(Base.metadata.create_all)
    finally:
        await engine.dispose()
