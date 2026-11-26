"""Typed models and exceptions for Phase 3A dense vector retrieval."""

from __future__ import annotations

import math
from typing import Any

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator

from src.ingestion.models import Domain


class RetrievalError(Exception):
    """Base exception for query embedding and vector retrieval failures."""


class QueryEmbeddingError(RetrievalError):
    """Raised when query validation, tokenization, or CPU embedding fails."""


class VectorQueryError(RetrievalError):
    """Raised when Pinecone query execution or response validation fails."""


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
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("score must be a finite float")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("score must be finite")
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
