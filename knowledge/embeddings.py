"""Embeddings, hosted by default.

**The asymmetry matters more than the provider.** A retrieval embedding model treats
a question and a passage differently -- a question is short and interrogative, a
passage is long and declarative, and encoding both the same way puts them in slightly
different regions of the space. Recall degrades and nothing errors, so the mistake is
invisible until you measure it.

Every backend here honours that split:

* Gemini takes ``task_type``: ``RETRIEVAL_DOCUMENT`` when indexing,
  ``RETRIEVAL_QUERY`` when searching.
* The local E5 model takes text prefixes: ``passage: `` and ``query: ``.

**Switching provider or dimension invalidates the index.** Vectors from two models are
not comparable, so a switch means re-embedding every chunk --
``python -m knowledge.reindex`` does that from the originals kept on disk.
"""

from __future__ import annotations

import logging
import threading
import time

from langchain_core.embeddings import Embeddings

from .config import settings

logger = logging.getLogger("knowledge.embeddings")

_local_model = None
_lock = threading.Lock()


def _encoder():
    """Load the local sentence-transformers model once (~0.5 GB resident)."""
    global _local_model
    if _local_model is None:
        with _lock:
            if _local_model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("loading local embedding model %s", settings.local_embedding_model)
                _local_model = SentenceTransformer(settings.local_embedding_model)
    return _local_model


class LocalEmbeddings(Embeddings):
    """E5-style embeddings with the required asymmetric prefixes.

    Vectors are L2-normalized at encode time, which makes cosine similarity a plain
    dot product -- relied on by the claim scorer in ``knowledge.citations``.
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
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = _encoder().encode(
            [f"query: {text}" for text in texts],
            normalize_embeddings=True,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]


class GeminiEmbeddings(Embeddings):
    """Google Gemini embeddings, hosted and free within rate limits.

    Two clients rather than one, because ``task_type`` is fixed per client and the
    document/query distinction is exactly what this class exists to preserve.

    **Vectors are truncated to ``KB_EMBEDDING_DIMENSIONS`` and renormalised.** Two
    measured reasons, both hard:

    * The API returns 3072 dimensions and ignores ``output_dimensionality`` --
      requesting 768 still yields 3072 (langchain-google-genai 2.1.12).
    * pgvector refuses an HNSW index above 2000 dimensions: *"column cannot have more
      than 2000 dimensions for hnsw index"*. At 3072 every search silently degrades to
      a sequential scan.

    ``gemini-embedding-001`` is Matryoshka-trained, so a leading slice is a valid
    smaller embedding. Truncating to 768 also measured *better* discrimination than the
    full 3072 (spread 0.045 vs 0.036 across a revenue/deploy/invoice probe).

    Renormalising after the slice is not optional: a truncated unit vector is no longer
    unit length, and ``knowledge.citations`` computes cosine as a plain dot product, so
    every support score would be quietly wrong rather than visibly broken.
    """

    def __init__(self) -> None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        common = {
            "model": settings.embedding_model,
            "google_api_key": settings.google_api_key,
        }
        self._documents = GoogleGenerativeAIEmbeddings(
            task_type="RETRIEVAL_DOCUMENT", **common
        )
        self._queries = GoogleGenerativeAIEmbeddings(task_type="RETRIEVAL_QUERY", **common)

    @staticmethod
    def _fit(vectors: list[list[float]]) -> list[list[float]]:
        """Truncate to the configured width, then renormalise to unit length."""
        width = settings.embedding_dimensions
        out = []
        for vector in vectors:
            trimmed = vector[:width]
            norm = sum(value * value for value in trimmed) ** 0.5
            out.append([value / norm for value in trimmed] if norm > 1e-9 else trimmed)
        return out

    def _call(self, client, texts: list[str]) -> list[list[float]]:
        """Embed in batches, retrying on the free tier's per-minute rate limit.

        Measured: ingesting a 75-chunk spreadsheet in one go returns
        ``429 You exceeded your current quota`` partway through. The limit is
        per-minute, not daily -- a retry under a minute later succeeds -- so the fix is
        to slow down rather than to give up. Without this a large document ingests
        halfway and lands in `failed`.
        """
        out: list[list[float]] = []
        batch_size = max(1, settings.embedding_batch_size)
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            delay = settings.embedding_retry_seconds
            for attempt in range(settings.embedding_max_retries + 1):
                try:
                    out.extend(client.embed_documents(batch))
                    break
                except Exception as exc:
                    rate_limited = "429" in str(exc) or "quota" in str(exc).lower()
                    if not rate_limited or attempt == settings.embedding_max_retries:
                        raise
                    logger.warning(
                        "embedding rate limited; retrying in %ss (attempt %d/%d)",
                        delay,
                        attempt + 1,
                        settings.embedding_max_retries,
                    )
                    time.sleep(delay)
                    delay *= 2
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._fit(self._call(self._documents, texts))

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # embed_documents on the query-typed client: same batching path, query task.
        return self._fit(self._call(self._queries, texts))


_embeddings: Embeddings | None = None


def get_embeddings() -> Embeddings:
    global _embeddings
    if _embeddings is None:
        with _lock:
            if _embeddings is None:
                if settings.embedding_provider == "gemini":
                    logger.info("using Gemini embeddings (%s)", settings.embedding_model)
                    _embeddings = GeminiEmbeddings()
                else:
                    logger.info("using local embeddings (%s)", settings.local_embedding_model)
                    _embeddings = LocalEmbeddings()
    return _embeddings


def reset_embeddings() -> None:
    """Drop the cached backend. Used when switching provider inside one process."""
    global _embeddings
    with _lock:
        _embeddings = None


def embed_queries(texts: list[str]) -> list[list[float]]:
    """Batch query embedding, whichever backend is configured."""
    backend = get_embeddings()
    if hasattr(backend, "embed_queries"):
        return backend.embed_queries(texts)
    return [backend.embed_query(text) for text in texts]
