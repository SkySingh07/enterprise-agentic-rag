"""Typed models and exceptions for Phase 3B baseline context and generation."""

from __future__ import annotations

from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field

from src.gateway.models import TokenUsage
from src.guardrails.models import GuardrailDecision
from src.ingestion.models import Domain
from src.retrieval.models import RetrievedChunk

BaselineAnswerStatus = Literal["answered", "insufficient_context"]


class BaselineError(Exception):
    """Base exception for Phase 3B baseline context and generation."""


class ContextBudgetError(BaselineError):
    """Raised when a single retrieved chunk exceeds max_context_chars."""


class AnswerGenerationError(BaselineError):
    """Raised when prompt construction or LLM answer validation fails."""


class CitationReference(BaseModel):
    """Deterministic provenance mapping for a single [S<n>] citation label."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    citation_id: str = Field(pattern=r"^\[S[1-9][0-9]*\]$")
    vector_id: str = Field(min_length=1)
    namespace: str = Field(min_length=1)
    document_id: str = Field(min_length=3, max_length=64)
    domain: Domain
    title: str = Field(min_length=1, max_length=256)
    source_url: AnyHttpUrl
    source_version: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    score: float


class ConstructedContext(BaseModel):
    """Bounded context string with exact citation provenance mappings."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    context_text: str
    citations: tuple[CitationReference, ...]
    included_chunks: int = Field(ge=0)
    omitted_chunks: int = Field(ge=0)
    total_chars: int = Field(ge=0)


class BaselineAnswerResult(BaseModel):
    """Validated Phase 3B baseline answer result.

    Note: Valid ``used_citation_ids`` confirm reference integrity against the
    supplied context only and do not guarantee factual grounding.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    question: str = Field(min_length=1)
    answer_text: str = Field(min_length=1)
    status: BaselineAnswerStatus
    citations: tuple[CitationReference, ...]
    used_citation_ids: tuple[str, ...]
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    omitted_context_chunks: int = Field(ge=0)
    supplied_context_text: str = ""


class BaselineRAGResult(BaseModel):
    """End-to-end Phase 3C baseline RAG response contract."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    question: str = Field(min_length=1)
    status: BaselineAnswerStatus
    answer_text: str = Field(min_length=1)
    citations: tuple[CitationReference, ...]
    used_citation_ids: tuple[str, ...]
    namespaces_queried: tuple[str, ...] = ()
    per_namespace_counts: dict[str, int]
    retrieved_chunks: int = Field(ge=0)
    omitted_context_chunks: int = Field(ge=0)
    retrieval_latency_ms: float = Field(ge=0.0)
    rerank_latency_ms: float | None = Field(default=None, ge=0.0)
    reranker_model_name: str | None = None
    generation_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    llm_calls_used: int = Field(ge=0)
    retrieved_chunk_records: tuple[RetrievedChunk, ...] = ()
    supplied_context_text: str = ""
    guardrail_decisions: tuple[GuardrailDecision, ...] = ()
    termination_reason: str | None = None
