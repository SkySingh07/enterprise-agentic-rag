"""Validated request and response models for the Phase 8 FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.baseline.models import CitationReference
from src.gateway.models import TokenUsage
from src.guardrails.models import GuardrailDecision

ApiSystemChoice = Literal["baseline", "flashrank", "agentic"]


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(min_length=1, max_length=1000)
    system: ApiSystemChoice = "agentic"
    per_namespace_top_k: int | None = Field(default=None, ge=1, le=50)
    candidate_top_k: int | None = Field(default=None, ge=1, le=50)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    """Structured response returned by POST /ask."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    system: ApiSystemChoice
    status: str
    answer_text: str
    citations: tuple[CitationReference, ...] = ()
    used_citation_ids: tuple[str, ...] = ()
    retrieval_latency_ms: float = Field(ge=0.0)
    rerank_latency_ms: float | None = Field(default=None, ge=0.0)
    generation_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    model: str
    provider: str
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    llm_calls_used: int = Field(ge=0)
    retrieval_attempts: int = Field(default=1, ge=0)
    query_rewrites: int = Field(default=0, ge=0)
    guardrail_decisions: tuple[GuardrailDecision, ...] = ()
    termination_reason: str | None = None


class HealthResponse(BaseModel):
    """Liveness probe response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok"] = "ok"
    version: str = "0.1.0"


class ReadyResponse(BaseModel):
    """Readiness probe response reporting model warm-up status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ready: bool
    models_warmed: bool
    embedding_model: str
    reranker_model: str
    warmup_duration_ms: float | None = None
    allow_live_api: bool
