"""Rebuild the vector index from the originals on disk.

Vectors from two embedding models are not comparable -- different dimensions, and even
at matching dimensions a different model puts the same sentence somewhere else. So
changing ``KB_EMBEDDING_PROVIDER``, ``KB_EMBEDDING_MODEL`` or ``KB_EMBEDDING_DIMENSIONS``
invalidates every vector already stored, and searching a mixed index returns confident
nonsense rather than an error.

This exists because that is recoverable: the catalog knows every document and the
original files are kept on disk, so the index can be thrown away and rebuilt. Chunk ids
are deterministic, so citations recorded in past answers still resolve afterwards.

    python -m knowledge.reindex --dry-run     # what would be rebuilt
    python -m knowledge.reindex               # rebuild, keeping the catalog
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from sqlalchemy import delete, select, text

from .config import settings
from .db import Chunk, Collection, Document, db_session, engine
from .ingest.splitter import split
from .vectorstore import add_chunks

logger = logging.getLogger("knowledge.reindex")


def _drop_vector_tables() -> None:
    """Remove LangChain's embedding tables so PGVector recreates them at the new size.

    The vector column's dimension is fixed when the table is created, so a change from
    384 to 768 cannot be migrated in place -- the table has to go.
    """
    with engine().begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS langchain_pg_embedding CASCADE"))
        connection.execute(text("DROP TABLE IF EXISTS langchain_pg_collection CASCADE"))
    logger.info("dropped the vector tables; PGVector will recreate them")


def _documents() -> list[dict]:
    with db_session() as session:
        rows = session.execute(
            select(Document, Collection.name)
            .join(Collection, Document.collection_id == Collection.id)
            .order_by(Document.created_at)
        ).all()
        return [
            {
                "id": document.id,
                "collection_id": document.collection_id,
                "collection": name,
                "filename": document.filename,
                "file_path": document.file_path,
                "session_id": document.session_id,
                "status": document.status,
            }
            for document, name in rows
        ]


def reindex(dry_run: bool = False) -> int:
    from .ingest.loaders import load  # imported late: pulls the office parsers

    documents = _documents()
    if not documents:
        print("nothing to reindex -- the catalog is empty")
        return 0

    provider = settings.embedding_provider
    model = (
        settings.embedding_model
        if provider == "gemini"
        else settings.local_embedding_model
    )
    print(f"provider   : {provider} ({model}, {settings.embedding_dimensions}d)")
    print(f"documents  : {len(documents)}\n")

    missing = [d for d in documents if not d["file_path"] or not Path(d["file_path"]).is_file()]
    for document in missing:
        print(f"  MISSING  {document['filename']} -- original not on disk, cannot rebuild")

    rebuildable = [d for d in documents if d not in missing]
    if dry_run:
        print(f"\ndry run: would rebuild {len(rebuildable)}, skip {len(missing)}")
        return 0
    if not rebuildable:
        print("no originals on disk; nothing can be rebuilt")
        return 1

    _drop_vector_tables()

    rebuilt = failed = 0
    for document in rebuildable:
        try:
            data = Path(document["file_path"]).read_bytes()
            extraction = load(document["filename"], data)
            chunks = split(
                extraction,
                document_id=document["id"],
                collection_id=document["collection_id"],
                filename=document["filename"],
                session_id=document["session_id"],
            )
            add_chunks(chunks)

            # Chunk rows are rewritten too: the splitter may have changed since the
            # document was first ingested, and BM25 reads its corpus from this table.
            with db_session() as session:
                session.execute(delete(Chunk).where(Chunk.document_id == document["id"]))
                for chunk in chunks:
                    meta = chunk.metadata
                    session.add(
                        Chunk(
                            id=meta["chunk_id"],
                            document_id=document["id"],
                            collection_id=document["collection_id"],
                            ordinal=meta["ordinal"],
                            page=meta.get("page"),
                            location=meta["location"],
                            text=chunk.page_content,
                        )
                    )
                row = session.get(Document, document["id"])
                row.chunk_count = len(chunks)
                row.extracted_chars = extraction.extracted_chars
                row.status = "ready"
                row.error = None
            print(f"  ok       {document['filename']:50} {len(chunks):4d} chunks")
            rebuilt += 1
        except Exception as exc:
            print(f"  FAILED   {document['filename']:50} {str(exc)[:60]}")
            with db_session() as session:
                row = session.get(Document, document["id"])
                if row:
                    row.status = "failed"
                    row.error = str(exc)[:1000]
            failed += 1

    from .retrieval.bm25 import invalidate_all_collections

    invalidate_all_collections()
    print(f"\nrebuilt {rebuilt}, failed {failed}, skipped {len(missing)}")
    return 1 if failed else 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="list what would be rebuilt, change nothing"
    )
    args = parser.parse_args()
    return reindex(dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
