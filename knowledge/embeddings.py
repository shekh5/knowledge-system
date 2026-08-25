"""Local embeddings, as a LangChain ``Embeddings`` implementation.

Two reasons this is a hand-written wrapper rather than ``HuggingFaceEmbeddings``:

1. The E5 family requires asymmetric prefixes -- ``query: `` on questions and
   ``passage: `` on documents. Getting this wrong silently degrades recall, because
   the two sides land in slightly different regions of the space, and nothing errors.
2. It keeps ingestion working when the Ollama server is down. Embeddings and
   generation are separate concerns and should not share a failure mode.

The model is loaded lazily and cached process-wide -- roughly 0.5 GB resident and a
few seconds on first use.
"""

from __future__ import annotations

import threading

from langchain_core.embeddings import Embeddings

from .config import settings

_model = None
_lock = threading.Lock()


def _encoder():
    """Load the sentence-transformers model once, thread-safely."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(settings.embedding_model)
    return _model


class LocalEmbeddings(Embeddings):
    """E5-style embeddings with correct asymmetric prefixes and L2 normalization.

    Vectors are normalized at encode time, which makes cosine similarity a plain dot
    product -- relied on by the citation scorer in ``knowledge.citations``.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = _encoder().encode(
            [f"passage: {text}" for text in texts],
            normalize_embeddings=True,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = _encoder().encode(
            [f"query: {text}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Batch form of :meth:`embed_query`, used when scoring many claims at once."""
        if not texts:
            return []
        vectors = _encoder().encode(
            [f"query: {text}" for text in texts],
            normalize_embeddings=True,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]


_embeddings: LocalEmbeddings | None = None


def get_embeddings() -> LocalEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = LocalEmbeddings()
    return _embeddings
