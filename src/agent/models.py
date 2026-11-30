"""Typed state, structured LLM contracts, and result models for System C."""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from src.baseline.models import CitationReference
from src.gateway.models import TokenUsage
from src.guardrails.models import GuardrailDecision
from src.retrieval.models import RetrievedChunk

QuestionIntent = Literal["in_domain", "ambiguous", "off_topic"]
AgentAnswerStatus = Literal[
    "answered",
    "insufficient_context",
    "clarify",
    "refuse_off_topic",
]


class AgentExecutionError(Exception):
    """Raised when agentic structured output or graph execution fails."""


class QuestionAnalysisOutput(BaseModel):
    """Validated structured output for question scope and ambiguity analysis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    intent: QuestionIntent
    message: str = Field(min_length=1, max_length=1000)


class ContextAssessmentOutput(BaseModel):
    """Combined relevance and sufficiency assessment against the original question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relevant_chunk_ids: tuple[str, ...] = ()
    context_relevant: bool
    evidence_sufficient: bool
    missing_information: str = Field(default="", max_length=500)
    rationale: str = Field(min_length=1, max_length=1000)


class QueryRewriteOutput(BaseModel):
    """Validated structured output for targeted retrieval query reformulation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rewritten_query: str = Field(min_length=3, max_length=500)
    focus_note: str = Field(default="", max_length=300)


class AgentGraphState(TypedDict):
    """Explicit LangGraph state shared across all System C nodes."""

    original_question: str
    active_query: str
    query_history: tuple[str, ...]
    question_classification: QuestionIntent | None
    intent_routing_strategy: str | None
    llm_classification_invoked: bool | None
    intent_routing_reason: str | None
    clarification_or_refusal_text: str | None
    retrieved_candidates: tuple[RetrievedChunk, ...]
    accumulated_candidates: dict[str, RetrievedChunk]
    reranked_chunks: tuple[RetrievedChunk, ...]
    selected_chunks: tuple[RetrievedChunk, ...]
    context_assessment: ContextAssessmentOutput | None
    retrieval_attempt_count: int
    query_rewrite_count: int
    deadline: float
    max_logical_llm_calls: int
    logical_llm_calls_used: int
    answer_status: AgentAnswerStatus | None
    answer_text: str | None
    citations: tuple[CitationReference, ...]
    used_citation_ids: tuple[str, ...]
    supplied_context_text: str
    omitted_context_chunks: int
    nodes_visited: tuple[str, ...]
    assessment_outcomes: tuple[str, ...]
    guardrail_decisions: tuple[GuardrailDecision, ...]
    termination_reason: str | None
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    stage_latencies_ms: dict[str, float]
    namespaces_queried: tuple[str, ...]
    per_namespace_counts: dict[str, int]
    model: str
    provider: str
    token_usage: TokenUsage


class AgenticRAGResult(BaseModel):
    """End-to-end Phase 6 System C agentic RAG response contract."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    question: str = Field(min_length=1)
    status: AgentAnswerStatus
    answer_text: str = Field(min_length=1)
    citations: tuple[CitationReference, ...] = ()
    used_citation_ids: tuple[str, ...] = ()
    namespaces_queried: tuple[str, ...] = ()
    per_namespace_counts: dict[str, int] = Field(default_factory=dict)
    retrieved_chunks: int = Field(ge=0)
    omitted_context_chunks: int = Field(ge=0)
    retrieval_latency_ms: float = Field(ge=0.0)
    rerank_latency_ms: float = Field(ge=0.0)
    generation_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    llm_calls_used: int = Field(ge=0)
    retrieved_chunk_records: tuple[RetrievedChunk, ...] = ()
    supplied_context_text: str = ""
    nodes_visited: tuple[str, ...] = ()
    query_rewrite_count: int = Field(default=0, ge=0)
    retrieval_attempt_count: int = Field(default=0, ge=0)
    assessment_outcomes: tuple[str, ...] = ()
    guardrail_decisions: tuple[GuardrailDecision, ...] = ()
    termination_reason: str = Field(min_length=1)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    intent_routing_strategy: str | None = None
    llm_classification_invoked: bool | None = None
    intent_routing_reason: str | None = None
