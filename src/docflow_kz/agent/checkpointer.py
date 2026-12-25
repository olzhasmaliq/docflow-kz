from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import delete, desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docflow_kz.db.models import (
    LangGraphCheckpointRow,
    LangGraphCheckpointWriteRow,
    get_session_factory,
)

_ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("docflow_kz.schemas", "Citation"),
    ("docflow_kz.schemas", "DocumentStatus"),
    ("docflow_kz.schemas", "ExtractedDocument"),
    ("docflow_kz.schemas", "ExtractedPage"),
    ("docflow_kz.schemas", "Finding"),
    ("docflow_kz.schemas", "LineItem"),
    ("docflow_kz.schemas", "MathVerificationResult"),
    ("docflow_kz.schemas", "ParsedInvoice"),
    ("docflow_kz.schemas", "Severity"),
    ("docflow_kz.schemas", "ToolTraceEntry"),
    ("docflow_kz.schemas", "VendorLookupResult"),
)


class SQLAlchemyCheckpointSaver(BaseCheckpointSaver[str]):
    """Persistent async LangGraph checkpointer backed by SQLAlchemy (PostgreSQL & SQLite)."""

    def __init__(
        self,
        db_url: str,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        super().__init__(
            serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
        )
        self.db_url = db_url
        self._session_factory = session_factory

    def _get_factory(self) -> async_sessionmaker[AsyncSession]:
        return self._session_factory or get_session_factory(self.db_url)

    def _row_to_tuple(
        self,
        row: LangGraphCheckpointRow,
        write_rows: Sequence[LangGraphCheckpointWriteRow],
    ) -> CheckpointTuple:
        checkpoint: Checkpoint = self.serde.loads_typed(
            (row.checkpoint_type, row.checkpoint_blob)
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (row.metadata_type, row.metadata_blob)
        )
        pending_writes = [
            (
                w.task_id,
                w.channel,
                self.serde.loads_typed((w.value_type, w.value_blob)),
            )
            for w in write_rows
        ]
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.parent_checkpoint_id,
                }
            }
            if row.parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        configurable = config["configurable"]
        thread_id: str = configurable["thread_id"]
        checkpoint_ns: str = configurable.get("checkpoint_ns", "")
        parent_checkpoint_id: str | None = configurable.get("checkpoint_id")

        cp_type, cp_blob = self.serde.dumps_typed(checkpoint)
        meta_type, meta_blob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        async with self._get_factory()() as session:
            await session.merge(
                LangGraphCheckpointRow(
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_ns,
                    checkpoint_id=checkpoint["id"],
                    parent_checkpoint_id=parent_checkpoint_id,
                    checkpoint_type=cp_type,
                    checkpoint_blob=cp_blob,
                    metadata_type=meta_type,
                    metadata_blob=meta_blob,
                )
            )
            await session.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id: str = configurable["thread_id"]
        checkpoint_ns: str = configurable.get("checkpoint_ns", "")
        checkpoint_id: str = configurable["checkpoint_id"]

        async with self._get_factory()() as session:
            for seq_idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, seq_idx)
                val_type, val_blob = self.serde.dumps_typed(value)
                await session.merge(
                    LangGraphCheckpointWriteRow(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        task_id=task_id,
                        idx=mapped_idx,
                        channel=channel,
                        value_type=val_type,
                        value_blob=val_blob,
                        task_path=task_path,
                    )
                )
            await session.commit()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id: str = configurable["thread_id"]
        checkpoint_ns: str = configurable.get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        async with self._get_factory()() as session:
            if checkpoint_id:
                row = await session.get(
                    LangGraphCheckpointRow,
                    (thread_id, checkpoint_ns, checkpoint_id),
                )
            else:
                stmt = (
                    select(LangGraphCheckpointRow)
                    .where(
                        LangGraphCheckpointRow.thread_id == thread_id,
                        LangGraphCheckpointRow.checkpoint_ns == checkpoint_ns,
                    )
                    .order_by(desc(LangGraphCheckpointRow.checkpoint_id))
                    .limit(1)
                )
                row = (await session.execute(stmt)).scalar_one_or_none()

            if row is None:
                return None

            writes_stmt = (
                select(LangGraphCheckpointWriteRow)
                .where(
                    LangGraphCheckpointWriteRow.thread_id == row.thread_id,
                    LangGraphCheckpointWriteRow.checkpoint_ns == row.checkpoint_ns,
                    LangGraphCheckpointWriteRow.checkpoint_id == row.checkpoint_id,
                )
                .order_by(
                    LangGraphCheckpointWriteRow.task_id,
                    LangGraphCheckpointWriteRow.idx,
                )
            )
            write_rows = list((await session.execute(writes_stmt)).scalars().all())
            return self._row_to_tuple(row, write_rows)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        stmt = select(LangGraphCheckpointRow)
        if config is not None:
            configurable = config.get("configurable", {})
            if "thread_id" in configurable:
                stmt = stmt.where(LangGraphCheckpointRow.thread_id == configurable["thread_id"])
            if "checkpoint_ns" in configurable:
                stmt = stmt.where(
                    LangGraphCheckpointRow.checkpoint_ns == configurable["checkpoint_ns"]
                )
            if "checkpoint_id" in configurable:
                stmt = stmt.where(
                    LangGraphCheckpointRow.checkpoint_id == configurable["checkpoint_id"]
                )
        if before is not None and (before_id := get_checkpoint_id(before)):
            stmt = stmt.where(LangGraphCheckpointRow.checkpoint_id < before_id)

        stmt = stmt.order_by(desc(LangGraphCheckpointRow.checkpoint_id))
        if limit is not None:
            stmt = stmt.limit(limit)

        async with self._get_factory()() as session:
            rows = list((await session.execute(stmt)).scalars().all())
            for row in rows:
                writes_stmt = (
                    select(LangGraphCheckpointWriteRow)
                    .where(
                        LangGraphCheckpointWriteRow.thread_id == row.thread_id,
                        LangGraphCheckpointWriteRow.checkpoint_ns == row.checkpoint_ns,
                        LangGraphCheckpointWriteRow.checkpoint_id == row.checkpoint_id,
                    )
                    .order_by(
                        LangGraphCheckpointWriteRow.task_id,
                        LangGraphCheckpointWriteRow.idx,
                    )
                )
                write_rows = list((await session.execute(writes_stmt)).scalars().all())
                cp_tuple = self._row_to_tuple(row, write_rows)
                if filter and any(cp_tuple.metadata.get(k) != v for k, v in filter.items()):
                    continue
                yield cp_tuple

    async def adelete_thread(self, thread_id: str) -> None:
        async with self._get_factory()() as session:
            await session.execute(
                delete(LangGraphCheckpointWriteRow).where(
                    LangGraphCheckpointWriteRow.thread_id == thread_id
                )
            )
            await session.execute(
                delete(LangGraphCheckpointRow).where(
                    LangGraphCheckpointRow.thread_id == thread_id
                )
            )
            await session.commit()
