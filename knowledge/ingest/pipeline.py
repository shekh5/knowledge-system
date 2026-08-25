"""End-to-end ingestion: bytes on disk, chunks in the index, a row in the catalog.

The pipeline is written to be safely re-runnable. Chunk ids derive from the document
id, so re-ingesting replaces rather than duplicates, and a failure part-way through
leaves the document in ``failed`` with a readable reason instead of a half-built index.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from sqlalchemy import delete, select

from ..config import settings
from ..db import Chunk, Collection, Document, db_session
from ..vectorstore import add_chunks, delete_document
from .loaders import LoaderError, load, safe_filename
from .splitter import split

logger = logging.getLogger("knowledge.ingest")


def get_or_create_collection(name: str, description: str = "") -> str:
    """Return the id of a named collection, creating it if absent."""
    clean = name.strip()[:120]
    if not clean:
        raise LoaderError("collection name is required")
    with db_session() as session:
        existing = session.scalar(select(Collection).where(Collection.name == clean))
        if existing:
            return existing.id
        collection = Collection(name=clean, description=description[:500])
        session.add(collection)
        session.flush()
        return collection.id


def resolve_collection(name_or_id: str) -> Collection:
    with db_session() as session:
        collection = session.scalar(
            select(Collection).where(
                (Collection.name == name_or_id) | (Collection.id == name_or_id)
            )
        )
        if not collection:
            raise LoaderError(f"collection {name_or_id!r} not found")
        return collection


def _storage_path(collection_id: str, document_id: str, filename: str) -> Path:
    directory = settings.storage_dir / collection_id / document_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename


def ingest(
    *,
    collection: str,
    filename: str,
    data: bytes,
    session_id: str | None = None,
) -> dict:
    """Ingest one file into a collection. Returns the catalog record as a dict."""
    name = safe_filename(filename)
    if len(data) > settings.max_file_bytes:
        limit = settings.max_file_bytes // (1024 * 1024)
        raise LoaderError(f"file exceeds the {limit} MB limit")

    collection_row = resolve_collection(collection)
    collection_id = collection_row.id
    digest = hashlib.sha256(data).hexdigest()

    # Re-uploading an identical file is a no-op, not a duplicate. Without this the
    # same passage would occupy several retrieval slots and crowd out other sources.
    with db_session() as session:
        duplicate = session.scalar(
            select(Document).where(
                Document.collection_id == collection_id,
                Document.content_sha256 == digest,
            )
        )
        if duplicate:
            return _as_dict(duplicate, note="already ingested")

        document = Document(
            collection_id=collection_id,
            session_id=session_id,
            filename=name,
            document_type="unknown",
            content_sha256=digest,
            file_path="",
            byte_size=len(data),
            status="processing",
        )
        session.add(document)
        session.flush()
        document_id = document.id

    try:
        path = _storage_path(collection_id, document_id, name)
        path.write_bytes(data)

        extraction = load(name, data)
        if extraction.extracted_chars > settings.max_extracted_chars:
            raise LoaderError(
                f"extracted {extraction.extracted_chars:,} characters of text from a "
                f"{len(data) // 1024:,} KB file, over the "
                f"{settings.max_extracted_chars:,} limit. Raise KB_MAX_EXTRACTED_CHARS "
                f"if the document really is this large; a big expansion from a small "
                f"file usually means the source has far more rows or columns than it "
                f"appears to."
            )

        chunks = split(
            extraction,
            document_id=document_id,
            collection_id=collection_id,
            filename=name,
            session_id=session_id,
        )
        if not chunks:
            raise LoaderError("no chunks produced from this file")

        # Replace, never append: makes re-ingestion idempotent.
        with db_session() as session:
            stale = session.scalars(
                select(Chunk.id).where(Chunk.document_id == document_id)
            ).all()
        if stale:
            delete_document(list(stale))

        add_chunks(chunks)

        with db_session() as session:
            session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            for chunk in chunks:
                meta = chunk.metadata
                session.add(
                    Chunk(
                        id=meta["chunk_id"],
                        document_id=document_id,
                        collection_id=collection_id,
                        ordinal=meta["ordinal"],
                        page=meta.get("page"),
                        location=meta["location"],
                        text=chunk.page_content,
                    )
                )
            document = session.get(Document, document_id)
            document.document_type = extraction.document_type
            document.unit_label = extraction.unit_label
            document.unit_count = extraction.unit_count
            document.chunk_count = len(chunks)
            document.extracted_chars = extraction.extracted_chars
            document.file_path = str(path)
            document.status = "ready"
            document.error = None
            record = _as_dict(document)

        # BM25 holds an in-memory index; it must be told the corpus changed.
        from ..retrieval.bm25 import invalidate

        invalidate(collection_id)
        logger.info("ingested %s (%d chunks) into %s", name, len(chunks), collection_row.name)
        return record

    except Exception as exc:
        reason = str(exc)[:1000] or "ingestion failed"
        # Chunks reach the vector index before the document is marked ready, so a
        # failure here can leave orphans that vector search would still return.
        # Retrieval also filters on status, but leaving them would grow the index
        # forever with unreachable rows.
        try:
            with db_session() as session:
                orphans = session.scalars(
                    select(Chunk.id).where(Chunk.document_id == document_id)
                ).all()
            delete_document(list(orphans))
        except Exception:
            logger.warning("could not clean up vectors for failed ingest %s", document_id)

        with db_session() as session:
            document = session.get(Document, document_id)
            if document:
                document.status = "failed"
                document.error = reason
        logger.warning("ingestion failed for %s: %s", name, reason)
        raise


def remove(document_id: str) -> bool:
    """Delete a document from the catalog, the index, and disk."""
    with db_session() as session:
        document = session.get(Document, document_id)
        if not document:
            return False
        collection_id = document.collection_id
        file_path = document.file_path
        chunk_ids = session.scalars(
            select(Chunk.id).where(Chunk.document_id == document_id)
        ).all()

    delete_document(list(chunk_ids))
    with db_session() as session:
        document = session.get(Document, document_id)
        if document:
            session.delete(document)
    if file_path:
        Path(file_path).unlink(missing_ok=True)

    from ..retrieval.bm25 import invalidate

    invalidate(collection_id)
    return True


def _as_dict(document: Document, note: str = "") -> dict:
    record = {
        "document_id": document.id,
        "collection_id": document.collection_id,
        "session_id": document.session_id,
        "filename": document.filename,
        "document_type": document.document_type,
        "status": document.status,
        "unit_label": document.unit_label,
        "unit_count": document.unit_count,
        "chunk_count": document.chunk_count,
        "extracted_chars": document.extracted_chars,
        "error": document.error,
        "created_at": document.created_at.isoformat(),
    }
    if note:
        record["note"] = note
    return record
