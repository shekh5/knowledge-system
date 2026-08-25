"""Environment-driven configuration for the knowledge system.

Every value has a default that works on a laptop with no API keys. The system is
local-first: Ollama for generation, sentence-transformers for embeddings and reranking.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# Load .env from the project root before any setting is read.
#
# Done here rather than in app/main.py because config is imported by everything --
# the API, pytest, eval/run_eval.py, and `python -m knowledge.reindex` -- and a
# .env that only worked under uvicorn would be a trap. Real environment variables
# win over the file, so `KB_LLM_MODEL=x python -m ...` still overrides.
def _load_env_file() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - optional at runtime
        return
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)


_load_env_file()


def _str(name: str, default: str) -> str:
    return os.environ.get(name, default).strip() or default


def _int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class KnowledgeSettings:
    """Runtime configuration. Read once at import; override via environment."""

    # --- Generation (Ollama Cloud) ----------------------------------------
    # Hosted by default. Point OLLAMA_BASE_URL at http://localhost:11434 and clear
    # OLLAMA_API_KEY to run a local model instead -- same client, same `format=`
    # schema mechanism, so nothing else changes.
    ollama_base_url: str = field(
        default_factory=lambda: _str("OLLAMA_BASE_URL", "https://ollama.com")
    )
    ollama_api_key: str = field(default_factory=lambda: os.environ.get("OLLAMA_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: _str("KB_LLM_MODEL", "gpt-oss:120b"))
    llm_temperature: float = field(default_factory=lambda: _float("KB_LLM_TEMPERATURE", 0.0))
    llm_timeout_seconds: int = field(default_factory=lambda: _int("KB_LLM_TIMEOUT_SECONDS", 180))
    llm_num_ctx: int = field(default_factory=lambda: _int("KB_LLM_NUM_CTX", 8192, 2048))

    # --- Embeddings (Google Gemini) ---------------------------------------
    # Changing the model or dimensions on a populated index is not a config tweak:
    # vectors land in an incompatible space, so every chunk must be re-embedded.
    # `python -m knowledge.reindex` does that from the originals on disk.
    embedding_provider: str = field(
        default_factory=lambda: _str("KB_EMBEDDING_PROVIDER", "gemini").lower()
    )
    google_api_key: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GEMINI_API_KEY", "")
    )
    embedding_model: str = field(
        default_factory=lambda: _str("KB_EMBEDDING_MODEL", "models/gemini-embedding-001")
    )
    # 768 of the supported 128-3072. Google recommends 768/1536/3072; the larger
    # sizes cost index space and query time for accuracy this corpus will not notice.
    embedding_dimensions: int = field(
        default_factory=lambda: _int("KB_EMBEDDING_DIMENSIONS", 768)
    )
    local_embedding_model: str = field(
        default_factory=lambda: _str(
            "KB_LOCAL_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
        )
    )
    embedding_batch_size: int = field(default_factory=lambda: _int("KB_EMBEDDING_BATCH", 32))
    # The Gemini free tier rate-limits per minute, not per day, so a rate-limited
    # batch is worth waiting out rather than failing the whole ingest.
    embedding_max_retries: int = field(
        default_factory=lambda: _int("KB_EMBEDDING_MAX_RETRIES", 5, 0)
    )
    embedding_retry_seconds: int = field(
        default_factory=lambda: _int("KB_EMBEDDING_RETRY_SECONDS", 20)
    )

    # --- Retrieval --------------------------------------------------------
    candidates: int = field(default_factory=lambda: _int("KB_CANDIDATES", 30))
    top_k: int = field(default_factory=lambda: _int("KB_TOP_K", 6))
    max_per_document: int = field(default_factory=lambda: _int("KB_MAX_PER_DOCUMENT", 3))
    rrf_k: int = field(default_factory=lambda: _int("KB_RRF_K", 60))
    semantic_weight: float = field(default_factory=lambda: _float("KB_SEMANTIC_WEIGHT", 0.5))
    lexical_weight: float = field(default_factory=lambda: _float("KB_LEXICAL_WEIGHT", 0.5))
    context_max_chars: int = field(default_factory=lambda: _int("KB_CONTEXT_MAX_CHARS", 14_000))

    # --- Reranking --------------------------------------------------------
    # Off by default now. Neither Ollama Cloud nor Gemini offers a reranking API, and
    # `--compare-rerankers` measured the local cross-encoder at neutral-to--5.6% on
    # this corpus, so running one is not worth a third vendor. Set `local` to
    # re-enable it (the model downloads on first use) and re-measure on your own data.
    reranker: str = field(default_factory=lambda: _str("KB_RERANKER", "off").lower())
    rerank_model: str = field(
        default_factory=lambda: _str("KB_RERANK_MODEL", "BAAI/bge-reranker-base")
    )
    cohere_rerank_model: str = field(
        default_factory=lambda: _str("KB_COHERE_RERANK_MODEL", "rerank-v3.5")
    )

    # --- Prompts ----------------------------------------------------------
    # Pin a version to compare prompts head-to-head; None uses the newest.
    answer_prompt_version: str | None = field(
        default_factory=lambda: os.environ.get("KB_ANSWER_PROMPT_VERSION") or None
    )
    repair_prompt_version: str | None = field(
        default_factory=lambda: os.environ.get("KB_REPAIR_PROMPT_VERSION") or None
    )
    condense_prompt_version: str | None = field(
        default_factory=lambda: os.environ.get("KB_CONDENSE_PROMPT_VERSION") or None
    )
    # Prior turns sent to the condense step. Older context rarely helps resolve a
    # pronoun and costs the small model context it needs for the passages.
    history_turns: int = field(default_factory=lambda: _int("KB_HISTORY_TURNS", 6, 0))

    # --- Citation enforcement --------------------------------------------
    support_threshold: float = field(
        default_factory=lambda: _float("KB_SUPPORT_THRESHOLD", 0.70)
    )
    max_repair_attempts: int = field(
        default_factory=lambda: _int("KB_MAX_REPAIR_ATTEMPTS", 2, 0)
    )

    # --- Ingestion --------------------------------------------------------
    chunk_chars: int = field(default_factory=lambda: _int("KB_CHUNK_CHARS", 1600, 200))
    chunk_overlap_chars: int = field(default_factory=lambda: _int("KB_CHUNK_OVERLAP", 200, 0))
    max_file_bytes: int = field(
        default_factory=lambda: _int("KB_MAX_FILE_BYTES", 25 * 1024 * 1024)
    )
    max_extracted_chars: int = field(
        default_factory=lambda: _int("KB_MAX_EXTRACTED_CHARS", 5_000_000)
    )
    storage_dir: Path = field(
        default_factory=lambda: Path(_str("KB_STORAGE_DIR", "./kb_storage")).expanduser()
    )

    # --- Storage ----------------------------------------------------------
    database_url: str = field(
        default_factory=lambda: _str(
            "KB_DATABASE_URL",
            os.environ.get(
                "DATABASE_URL",
                "postgresql+psycopg://superai:superai@localhost:5432/superai",
            ),
        )
    )
    vector_collection: str = field(
        default_factory=lambda: _str("KB_VECTOR_COLLECTION", "kb_chunks")
    )

    def validate(self) -> None:
        """Fail fast on configuration that cannot produce a working system."""
        if self.reranker not in {"local", "cohere", "off"}:
            raise RuntimeError(
                f"KB_RERANKER must be one of local, cohere, off (got {self.reranker!r})"
            )
        if self.top_k > self.candidates:
            raise RuntimeError(
                f"KB_TOP_K ({self.top_k}) cannot exceed KB_CANDIDATES ({self.candidates}); "
                "reranking selects the final passages from the candidate pool."
            )
        if not 0.0 <= self.support_threshold <= 1.0:
            raise RuntimeError("KB_SUPPORT_THRESHOLD must be between 0.0 and 1.0")
        if not self.database_url:
            raise RuntimeError("KB_DATABASE_URL or DATABASE_URL is required")
        if self.embedding_provider not in {"gemini", "local"}:
            raise RuntimeError(
                f"KB_EMBEDDING_PROVIDER must be gemini or local (got {self.embedding_provider!r})"
            )
        if self.embedding_provider == "gemini" and not self.google_api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is required for KB_EMBEDDING_PROVIDER=gemini. "
                "Get a free key at https://aistudio.google.com/apikey, or set "
                "KB_EMBEDDING_PROVIDER=local to embed on this machine instead."
            )
        if self.is_cloud_llm and not self.ollama_api_key:
            raise RuntimeError(
                "OLLAMA_API_KEY is required to use Ollama Cloud. Run `ollama signin` "
                "or create a key at https://ollama.com/settings/keys, or point "
                "OLLAMA_BASE_URL at http://localhost:11434 for a local model."
            )

    @property
    def is_cloud_llm(self) -> bool:
        return "ollama.com" in self.ollama_base_url

    @property
    def psycopg_url(self) -> str:
        """`langchain-postgres` wants the SQLAlchemy-style psycopg URL."""
        return self.database_url


settings = KnowledgeSettings()
