"""Chunking that preserves the locator.

The rule that matters: a chunk may never outlive the location it came from. We split
*within* each unit, never across units, so a chunk from page 4 can only ever be cited
as page 4. Splitting across unit boundaries would produce chunks spanning two pages,
and any citation for them would be wrong for half their content.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import settings
from .loaders import Extraction


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        # Prefer clean prose boundaries, then table rows, then anything.
        separators=["\n\n", "\n", ". ", " | ", " ", ""],
        length_function=len,
        keep_separator=True,
    )


def split(
    extraction: Extraction,
    *,
    document_id: str,
    collection_id: str,
    filename: str,
    session_id: str | None = None,
) -> list[Document]:
    """Turn extracted units into LangChain documents carrying full citation metadata.

    Chunk ids are deterministic (``<document_id>:c<n>``), so re-ingesting the same file
    reproduces the same ids and the vector index can be rebuilt idempotently.
    """
    splitter = _splitter()
    chunks: list[Document] = []
    ordinal = 0

    for unit in extraction.units:
        for piece in splitter.split_text(unit.text):
            body = piece.strip()
            if not body:
                continue
            ordinal += 1
            chunk_id = f"{document_id}:c{ordinal}"
            chunks.append(
                Document(
                    id=chunk_id,
                    page_content=body,
                    metadata={
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "collection_id": collection_id,
                        # Empty string, not null: JSONB filters cannot match SQL NULL,
                        # so a permanent document must carry a matchable sentinel.
                        "session_id": session_id or "",
                        "filename": filename,
                        "document_type": extraction.document_type,
                        "location": unit.location,
                        "page": unit.page,
                        "ordinal": ordinal,
                        # Precomputed so every layer renders the identical string.
                        "citation": f"[{filename}, {unit.location}]",
                    },
                )
            )
    return chunks
