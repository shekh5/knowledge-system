"""HTTP surface for the knowledge system."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from .config import settings
from .db import Chunk, Collection, Document, PromptRun, db_session
from .graph import answer_question
from .ingest.loaders import SUPPORTED_TYPES, LoaderError
from .ingest.pipeline import get_or_create_collection, ingest, remove, resolve_collection
from .llm import health as llm_health
from .prompts import list_prompts, verify_lock
from .retrieval.hybrid import retrieve
from .schemas import AnswerResult

logger = logging.getLogger("knowledge.api")
router = APIRouter(prefix="/kb", tags=["knowledge"])


class CollectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection: str
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


def _bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/health")
def health() -> dict:
    """Report whether every dependency this system needs is actually usable."""
    llm = llm_health()
    try:
        with db_session() as session:
            session.execute(select(Collection.id).limit(1))
        database = {"ok": True}
    except Exception as exc:
        database = {"ok": False, "error": str(exc)[:300]}

    prompt_problems = verify_lock()
    return {
        "ok": llm["ok"] and database["ok"] and not prompt_problems,
        "llm": llm,
        "database": database,
        "prompts": {"ok": not prompt_problems, "problems": prompt_problems},
        "reranker": settings.reranker,
        "embedding_model": settings.embedding_model,
        "supported_types": sorted(SUPPORTED_TYPES),
    }


@router.post("/collections", status_code=201)
def create_collection(payload: CollectionRequest) -> dict:
    try:
        collection_id = get_or_create_collection(payload.name, payload.description)
    except LoaderError as exc:
        raise _bad_request(exc) from exc
    return {"collection_id": collection_id, "name": payload.name.strip()}


@router.get("/collections")
def list_collections() -> list[dict]:
    with db_session() as session:
        rows = session.execute(
            select(
                Collection,
                select(Document.id)
                .where(Document.collection_id == Collection.id)
                .exists(),
            ).order_by(Collection.created_at)
        ).all()
        result = []
        for collection, _ in rows:
            counts = session.execute(
                select(Document.status).where(Document.collection_id == collection.id)
            ).scalars().all()
            result.append(
                {
                    "collection_id": collection.id,
                    "name": collection.name,
                    "description": collection.description,
                    "documents": len(counts),
                    "ready": sum(1 for status in counts if status == "ready"),
                    "failed": sum(1 for status in counts if status == "failed"),
                    "created_at": collection.created_at.isoformat(),
                }
            )
        return result


@router.post("/collections/{collection}/documents", status_code=201)
async def upload_document(
    collection: str,
    file: UploadFile = File(...),
    session_id: str | None = Form(default=None),
) -> dict:
    """Ingest a file into a collection.

    Ingestion runs inline. On this hardware a typical document takes a few seconds;
    a background queue is the right move only once files get large enough that the
    request would time out.
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="uploaded file is empty")
    try:
        return ingest(
            collection=collection,
            filename=file.filename or "",
            data=data,
            session_id=session_id or None,
        )
    except LoaderError as exc:
        raise _bad_request(exc) from exc
    except Exception as exc:
        logger.exception("ingestion failed")
        raise HTTPException(status_code=500, detail=str(exc)[:300]) from exc


@router.get("/collections/{collection}/documents")
def list_documents(collection: str) -> list[dict]:
    try:
        collection_row = resolve_collection(collection)
    except LoaderError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    with db_session() as session:
        documents = session.scalars(
            select(Document)
            .where(Document.collection_id == collection_row.id)
            .order_by(Document.created_at)
        ).all()
        return [
            {
                "document_id": document.id,
                "filename": document.filename,
                "document_type": document.document_type,
                "status": document.status,
                "chunk_count": document.chunk_count,
                "unit_label": document.unit_label,
                "unit_count": document.unit_count,
                "session_id": document.session_id,
                "error": document.error,
                "created_at": document.created_at.isoformat(),
            }
            for document in documents
        ]


@router.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    if not remove(document_id):
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": document_id}


@router.post("/ask", response_model=AnswerResult)
def ask(payload: AskRequest) -> AnswerResult:
    try:
        collection_row = resolve_collection(payload.collection)
    except LoaderError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return answer_question(
        payload.question,
        collection_id=collection_row.id,
        session_id=payload.session_id,
        top_k=payload.top_k,
    )


@router.post("/search")
def search(payload: AskRequest) -> dict:
    """Retrieval only, no generation.

    Useful for debugging: it shows fusion ranks and rerank scores side by side, so
    you can tell a retrieval problem from a generation problem instead of guessing.
    """
    try:
        collection_row = resolve_collection(payload.collection)
    except LoaderError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    result = retrieve(
        payload.question,
        collection_id=collection_row.id,
        session_id=payload.session_id,
        top_k=payload.top_k,
    )
    return {
        "question": payload.question,
        "vector_hits": result.vector_hits,
        "lexical_hits": result.lexical_hits,
        "fused_candidates": result.fused_candidates,
        "passages": [
            {
                "chunk_id": passage["chunk_id"],
                "citation": passage["citation"],
                "fusion_rank": passage.get("fusion_rank"),
                "vector_rank": passage.get("vector_rank"),
                "lexical_rank": passage.get("lexical_rank"),
                "rerank_score": passage.get("rerank_score"),
                "retrieved_by": passage.get("retrieved_by", []),
                "excerpt": passage["text"][:400],
            }
            for passage in result.passages
        ],
    }


@router.get("/chunks/{chunk_id}/preview")
def preview_chunk(chunk_id: str) -> dict:
    """Resolve a citation back to its exact source text."""
    with db_session() as session:
        row = session.execute(
            select(Chunk, Document)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id == chunk_id)
        ).first()
        if not row:
            raise HTTPException(status_code=404, detail="chunk not found")
        chunk, document = row
        return {
            "chunk_id": chunk.id,
            "document_id": document.id,
            "filename": document.filename,
            "document_type": document.document_type,
            "page": chunk.page,
            "location": chunk.location,
            "citation": f"[{document.filename}, {chunk.location}]",
            "text": chunk.text,
        }


@router.get("/documents/{document_id}/file")
def document_file(document_id: str):
    """Serve the original uploaded file, so a citation can open its real source."""
    with db_session() as session:
        document = session.get(Document, document_id)
        if not document or not document.file_path:
            raise HTTPException(status_code=404, detail="document not found")
        path = Path(document.file_path)
        filename = document.filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="original file is no longer on disk")
    return FileResponse(path, filename=filename)


@router.get("/prompts")
def prompts() -> dict:
    """Which prompt versions exist, and whether any has drifted from its lock."""
    return {"available": list_prompts(), "problems": verify_lock()}


@router.get("/runs")
def runs(limit: int = Query(default=20, ge=1, le=200)) -> list[dict]:
    """Recent answers with the exact prompt version that produced each."""
    with db_session() as session:
        rows = session.scalars(
            select(PromptRun).order_by(PromptRun.created_at.desc()).limit(limit)
        ).all()
        return [
            {
                "request_id": row.request_id,
                "question": row.question,
                "answer": row.answer,
                "prompt": f"{row.prompt_name}.{row.prompt_version}",
                "prompt_sha256": row.content_sha256[:12],
                "git_commit": row.git_commit[:12],
                "llm_model": row.llm_model,
                "claims": row.claim_count,
                "supported": row.supported_count,
                "repair_attempts": row.repair_attempts,
                "latency_ms": row.latency_ms,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
