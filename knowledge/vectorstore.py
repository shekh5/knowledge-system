"""The pgvector index, via LangChain's ``PGVector`` integration.

LangChain owns the embedding table (``langchain_pg_embedding``) and stores our chunk
metadata in its JSONB column, which is what makes collection scoping a metadata filter
rather than a separate index per library.

We keep pgvector rather than Chroma for one concrete reason: the catalog, the chunk
mirror used by BM25, and the vectors all live in the same Postgres, so a query never
has to reconcile two datastores that can drift out of sync.
"""

from __future__ import annotations

import threading

from langchain_core.documents import Document
from langchain_postgres import PGVector

from .config import settings
from .embeddings import get_embeddings

_store: PGVector | None = None
_lock = threading.Lock()


def get_store() -> PGVector:
    """Return the process-wide vector store, creating its tables on first use."""
    global _store
    if _store is None:
        with _lock:
            if _store is None:
                _store = PGVector(
                    embeddings=get_embeddings(),
                    collection_name=settings.vector_collection,
                    connection=settings.psycopg_url,
                    use_jsonb=True,
                    create_extension=True,
                )
    return _store


def scope_filter(collection_id: str, session_id: str | None = None) -> dict:
    """Build the metadata filter that scopes a search to one library.

    With no ``session_id``, this searches the whole permanent collection, including
    documents that were originally dropped into a chat. With one, it narrows to the
    permanent documents plus that session's own uploads -- so a file attached to one
    conversation never leaks into another.
    """
    scope: dict = {"collection_id": {"$eq": collection_id}}
    if session_id is None:
        return scope
    return {
        "$and": [
            scope,
            {"$or": [{"session_id": {"$eq": session_id}}, {"session_id": {"$eq": ""}}]},
        ]
    }


def add_chunks(chunks: list[Document]) -> None:
    if not chunks:
        return
    get_store().add_documents(chunks, ids=[chunk.metadata["chunk_id"] for chunk in chunks])


def delete_document(chunk_ids: list[str]) -> None:
    if chunk_ids:
        get_store().delete(ids=chunk_ids)


def similarity_search(
    query: str,
    *,
    collection_id: str,
    session_id: str | None = None,
    limit: int,
) -> list[tuple[Document, float]]:
    """Vector search returning ``(document, distance)``, nearest first.

    Note the score is a *distance* -- smaller is better. Fusion deliberately ignores
    the magnitude and uses only rank position, so this convention never has to be
    reconciled with BM25's opposite one.
    """
    return get_store().similarity_search_with_score(
        query,
        k=limit,
        filter=scope_filter(collection_id, session_id),
    )
