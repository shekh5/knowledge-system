"""Data contracts for answers, claims, and verified evidence."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Claim(BaseModel):
    """One atomic factual statement and the passages the model says support it."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(description="A single factual statement, self-contained.")
    evidence_chunk_ids: list[str] = Field(
        default_factory=list,
        description="chunk_id values copied exactly from the supplied passages.",
    )


class Answer(BaseModel):
    """The model's structured reply. Deliberately small -- small models fill small
    schemas far more reliably than large ones."""

    model_config = ConfigDict(extra="ignore")

    answer: str = Field(description="The prose answer shown to the reader.")
    claims: list[Claim] = Field(default_factory=list)


class CondensedQuestion(BaseModel):
    """A follow-up rewritten to stand alone.

    A one-field schema exists because free-form replies from a small model are not
    reliably the answer: asked to rewrite "and what about Q4?", qwen3:4b returned
    "We are given the conversation so far and the follow-up question." Constraining
    the shape stops it narrating.
    """

    model_config = ConfigDict(extra="ignore")

    question: str = Field(description="The self-contained question, ready to search.")


class VerifiedClaim(BaseModel):
    """A claim after server-side verification."""

    model_config = ConfigDict(extra="forbid")

    text: str
    status: str  # supported | unsupported
    support_score: float
    evidence_chunk_ids: list[str]
    citations: list[str]
    # How the evidence was attached: the model named valid ids ("model"), the server
    # matched the claim to a passage ("assigned"), or nothing cleared the bar ("none").
    evidence_source: str


class Evidence(BaseModel):
    """A retrieved passage that ended up supporting at least one claim."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    filename: str
    document_type: str = ""
    location: str
    page: int | None = None
    citation: str
    excerpt: str
    fusion_rank: int | None = None
    rerank_score: float | None = None


class AnswerResult(BaseModel):
    """The full API response for one question."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    question: str
    answer: str
    grounded: bool
    claims: list[VerifiedClaim] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    prompt_name: str = ""
    prompt_version: str = ""
    prompt_sha256: str = ""
    prompt_git_commit: str = ""
    llm_model: str = ""
    repair_attempts: int = 0
    retrieval: dict = Field(default_factory=dict)
    latency_ms: float = 0.0
