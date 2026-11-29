"""Typed models and exceptions for Phase 3A dense vector retrieval."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator

from src.ingestion.models import Domain

RetrievalFailureStage = Literal[
    "embedding",
    "index_initialization",
    "describe",
    "query",
    "response_validation",
    "deadline",
]

RetrievalStrategy = Literal["dense", "hybrid"]
ExecutedRetrievalStrategy = Literal["dense", "hybrid", "dense_fallback"]
RetrievalScoreType = Literal["cosine", "rrf", "bm25"]


class RetrievalFailureDiagnostic(BaseModel):
    """Sanitized failure diagnostic without credentials, queries, or raw messages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: RetrievalFailureStage
    exception_class: str = Field(min_length=1, max_length=128)
    http_status: int | None = Field(default=None, ge=100, le=599)
    namespace: str | None = Field(default=None, min_length=1, max_length=64)
    elapsed_ms: float = Field(ge=0.0)
    remaining_ms: float

    def format_summary(self) -> str:
        """Format a single-line sanitized diagnostic summary."""
        return (
            f"stage={self.stage} "
            f"exception_class={self.exception_class} "
            f"http_status={self.http_status} "
            f"namespace={self.namespace} "
            f"elapsed_ms={self.elapsed_ms:.2f} "
            f"remaining_ms={self.remaining_ms:.2f}"
        )


class RetrievalError(Exception):
    """Base exception for query embedding and vector retrieval failures."""


class QueryEmbeddingError(RetrievalError):
    """Raised when query validation, tokenization, or CPU embedding fails."""


class VectorQueryError(RetrievalError):
    """Raised when Pinecone query execution or response validation fails."""

    def __init__(
        self,
        message: str,
        *,
        diagnostic: RetrievalFailureDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        self.diagnostic = diagnostic

    def format_diagnostic(self) -> str | None:
        """Return sanitized diagnostic summary if captured."""
        if self.diagnostic is None:
            return None
        return self.diagnostic.format_summary()


class RerankerError(RetrievalError):
    """Raised when FlashRank initialization, input, output, or deadline fails."""


class RetrievedChunk(BaseModel):
    """Immutable, validated chunk returned by dense similarity retrieval."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    vector_id: str = Field(min_length=1, max_length=512)
    namespace: str = Field(min_length=1, max_length=64)
    score: float
    rerank_score: float | None = None
    text: str = Field(min_length=1)
    document_id: str = Field(min_length=3, max_length=64)
    domain: Domain
    title: str = Field(min_length=1, max_length=256)
    source_url: AnyHttpUrl
    source_version: str | None = Field(default=None, min_length=1, max_length=64)
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    segment_index: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    content_hash_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ingestion_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("score", mode="before")
    @classmethod
    def _validate_finite_score(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("score must be a finite float")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        return score

    @field_validator("rerank_score", mode="before")
    @classmethod
    def _validate_finite_rerank_score(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("rerank_score must be a finite float or None")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("rerank_score must be finite")
        return score


class RetrievalResult(BaseModel):
    """Structured multi-namespace retrieval output."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    query: str = Field(min_length=1)
    namespaces_queried: tuple[str, ...] = Field(min_length=1)
    per_namespace_top_k: int = Field(ge=1)
    top_k: int = Field(ge=1)
    chunks: tuple[RetrievedChunk, ...]
    per_namespace_counts: dict[str, int]
    duration_ms: float = Field(ge=0.0)
    configured_strategy: RetrievalStrategy = "dense"
    executed_strategy: ExecutedRetrievalStrategy = "dense"
    score_type: RetrievalScoreType = "cosine"
    dense_candidate_count: int | None = Field(default=None, ge=0)
    lexical_candidate_count: int | None = Field(default=None, ge=0)
    fused_candidate_count: int | None = Field(default=None, ge=0)
    dense_latency_ms: float | None = Field(default=None, ge=0.0)
    lexical_latency_ms: float | None = Field(default=None, ge=0.0)
    fusion_latency_ms: float | None = Field(default=None, ge=0.0)
    fallback_reason: str | None = Field(default=None, max_length=128)
    lexical_index_fingerprint: str | None = Field(default=None, max_length=64)
