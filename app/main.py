"""
Local-First Knowledge System
----------------------------
A FastAPI service over a permanent document library with hybrid retrieval
(BM25 + vector), cross-encoder reranking, and enforced citations.

Everything runs locally: Ollama for generation, sentence-transformers for
embeddings and reranking, Postgres with pgvector for storage. No API keys.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from knowledge.api import router as knowledge_router
from knowledge.config import settings

APP_VERSION = "2.0.0"

settings.validate()

app = FastAPI(
    title="Knowledge System",
    version=APP_VERSION,
    description="Hybrid retrieval with enforced citations, running fully local.",
)
app.include_router(knowledge_router)


@app.get("/health")
def health():
    """Liveness only. Dependency health lives at /kb/health."""
    return {"status": "ok", "version": APP_VERSION}


@app.get("/")
def root():
    return {
        "service": "Knowledge System",
        "version": APP_VERSION,
        "llm": settings.llm_model,
        "embeddings": settings.embedding_model,
        "reranker": settings.reranker,
        "docs": "/docs",
        "ui": "/kb",
        "dependency_health": "/kb/health",
    }


@app.get("/version")
def version():
    return {"version": APP_VERSION}


@app.get("/kb", response_class=HTMLResponse)
def knowledge_ui():
    """Serve the browser interface."""
    path = os.path.join(os.path.dirname(__file__), "static", "knowledge.html")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return HTMLResponse(content=handle.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="UI file not found") from None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
