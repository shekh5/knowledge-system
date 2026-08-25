"""Catalog tables for the knowledge system.

Responsibility is split deliberately, which is a standard production pattern:

* **LangChain owns the vector index.** `PGVector` manages `langchain_pg_embedding`
  and stores chunk metadata in its JSONB column, so collection scoping is a filter.
* **This module owns the catalog** -- which collections exist, which files are in
  them, what state each ingestion is in, and which prompt version answered a query.

Keeping them separate means the vector index can be rebuilt from the catalog and the
original files on disk, without losing the library itself.
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import settings


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Collection(Base):
    """A permanent library. Documents in a collection never expire."""

    __tablename__ = "kb_collections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    description: Mapped[str] = mapped_column(String(500), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    documents: Mapped[list["Document"]] = relationship(
        back_populates="collection", cascade="all, delete-orphan"
    )


class Document(Base):
    """One ingested file.

    ``session_id`` is nullable. When set, the file was dropped into a single chat and
    can be retrieved either on its own or alongside the wider collection. When null,
    it is a permanent library document.
    """

    __tablename__ = "kb_documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    collection_id: Mapped[str] = mapped_column(
        ForeignKey("kb_collections.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    filename: Mapped[str] = mapped_column(String(255))
    document_type: Mapped[str] = mapped_column(String(30))
    content_sha256: Mapped[str] = mapped_column(String(64), index=True)
    file_path: Mapped[str] = mapped_column(String(1024))
    byte_size: Mapped[int] = mapped_column(Integer, default=0)
    # queued -> processing -> ready | failed
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    error: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    unit_label: Mapped[str] = mapped_column(String(30), default="section")
    unit_count: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    extracted_chars: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )
    collection: Mapped[Collection] = relationship(back_populates="documents")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        # The same file uploaded twice into one collection is a no-op, not a duplicate.
        UniqueConstraint("collection_id", "content_sha256", name="uq_kb_document_content"),
    )


class Chunk(Base):
    """Chunk text and locator, mirrored out of the vector index.

    The vector index holds the same text, but BM25 needs to scan every chunk in a
    collection and reading that from a typed table is far cheaper than round-tripping
    JSONB metadata. This table is also what lets a citation preview resolve without
    touching the embedding store.
    """

    __tablename__ = "kb_chunks"

    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("kb_documents.id", ondelete="CASCADE"), index=True
    )
    collection_id: Mapped[str] = mapped_column(String(36), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Human-readable and citation-bearing, e.g. 'page 4' or 'sheet "Q3", rows 20-70'.
    location: Mapped[str] = mapped_column(String(300))
    text: Mapped[str] = mapped_column(Text)
    document: Mapped[Document] = relationship(back_populates="chunks")


class PromptRun(Base):
    """Which exact prompt produced an answer.

    Storing the sha256 alongside the version means a prompt edited without a version
    bump is still detectable after the fact -- the version string alone would lie.
    """

    __tablename__ = "kb_prompt_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    request_id: Mapped[str] = mapped_column(String(36), index=True)
    prompt_name: Mapped[str] = mapped_column(String(80))
    prompt_version: Mapped[str] = mapped_column(String(20))
    content_sha256: Mapped[str] = mapped_column(String(64))
    git_commit: Mapped[str] = mapped_column(String(40), default="")
    llm_model: Mapped[str] = mapped_column(String(120), default="")
    question: Mapped[str] = mapped_column(Text, default="")
    answer: Mapped[str] = mapped_column(Text, default="")
    claim_count: Mapped[int] = mapped_column(Integer, default=0)
    supported_count: Mapped[int] = mapped_column(Integer, default=0)
    repair_attempts: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class Conversation(Base):
    """A persisted chat thread, scoped to one collection."""

    __tablename__ = "kb_conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    collection_id: Mapped[str] = mapped_column(
        ForeignKey("kb_collections.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200), default="New conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now, index=True
    )
    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )


class Message(Base):
    """One turn in a conversation.

    ``answer_json`` holds the assistant turn's full ``AnswerResult``. Without it a
    reloaded thread would render as plain text with its citations stripped -- which is
    the one thing this system exists to provide. Storing it means reopening a
    conversation reproduces the original answer exactly, with no model call.
    """

    __tablename__ = "kb_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("kb_conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(20))  # user | assistant
    content: Mapped[str] = mapped_column(Text, default="")
    request_id: Mapped[str] = mapped_column(String(36), default="")
    answer_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    conversation: Mapped[Conversation] = relationship(back_populates="messages")


Index("ix_kb_chunks_collection_document", Chunk.collection_id, Chunk.document_id)
Index("ix_kb_documents_collection_status", Document.collection_id, Document.status)
Index("ix_kb_messages_conversation_created", Message.conversation_id, Message.created_at)

_engine = None
_session_factory = None


def engine():
    global _engine, _session_factory
    if _engine is None:
        _engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_recycle=300,
        )
        _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


@contextmanager
def db_session():
    global _session_factory
    if _session_factory is None:
        engine()
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
