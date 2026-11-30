"""Frozen Pydantic models for Phase 4B evaluation runs and question records."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field

from src.baseline.models import CitationReference
from src.evaluation.models import DatasetSplit
from src.gateway.models import TokenUsage
from src.guardrails.models import GuardrailDecision
from src.ingestion.models import Domain

SystemId = Literal[
    "system_a_baseline",
    "system_b_flashrank",
    "system_c_agentic",
]

EvaluationOutcomeStatus = Literal[
    "answered",
    "insufficient_context",
    "clarify",
    "refuse_off_topic",
    "retrieval_error",
    "generation_error",
    "rate_limit_error",
    "timeout_error",
    "unattempted",
]


class EvaluatedChunkRecord(BaseModel):
    """Retrieved chunk provenance plus whether it was supplied to the LLM."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    vector_id: str = Field(min_length=1, max_length=512)
    namespace: str = Field(min_length=1, max_length=64)
    document_id: str = Field(min_length=3, max_length=64)
    domain: Domain
    title: str = Field(min_length=1, max_length=256)
    source_url: AnyHttpUrl
    source_version: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    segment_index: int | None = Field(default=None, ge=0)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    content_hash_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    score: float
    rerank_score: float | None = None
    text: str = Field(min_length=1)
    supplied_to_llm: bool | None = None


class SystemEvaluationOutput(BaseModel):
    """System-agnostic output returned by an EvaluatedSystem adapter."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    status: Literal[
        "answered",
        "insufficient_context",
        "clarify",
        "refuse_off_topic",
    ]
    answer_text: str = Field(min_length=1)
    retrieved_chunks: tuple[EvaluatedChunkRecord, ...] = ()
    supplied_context_text: str = ""
    supplied_citations: tuple[CitationReference, ...] = ()
    used_citation_ids: tuple[str, ...] = ()
    retrieval_latency_ms: float | None = Field(default=None, ge=0.0)
    rerank_latency_ms: float | None = Field(default=None, ge=0.0)
    generation_latency_ms: float | None = Field(default=None, ge=0.0)
    pacing_latency_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float | None = Field(default=None, ge=0.0)
    adjusted_latency_ms_excl_pacing: float | None = Field(default=None, ge=0.0)
    provider: str | None = None
    model: str | None = None
    token_usage: TokenUsage | None = None
    llm_calls_used: int | None = Field(default=None, ge=0)
    nodes_visited: tuple[str, ...] = ()
    query_rewrite_count: int | None = Field(default=None, ge=0)
    retrieval_attempt_count: int | None = Field(default=None, ge=0)
    assessment_outcomes: tuple[str, ...] = ()
    termination_reason: str | None = None
    stage_latencies_ms: dict[str, float] | None = None
    intent_routing_strategy: str | None = None
    llm_classification_invoked: bool | None = None
    intent_routing_reason: str | None = None
    guardrail_decisions: tuple[GuardrailDecision, ...] | None = None


class QuestionEvaluationRecord(BaseModel):
    """Per-question evaluation outcome preserving successes, failures, and skips."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    question_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1)
    system_id: SystemId
    split: DatasetSplit
    status: EvaluationOutcomeStatus
    answer_text: str | None = None
    retrieved_chunks: tuple[EvaluatedChunkRecord, ...] = ()
    supplied_context_text: str | None = None
    supplied_citations: tuple[CitationReference, ...] = ()
    used_citation_ids: tuple[str, ...] = ()
    retrieval_latency_ms: float | None = Field(default=None, ge=0.0)
    rerank_latency_ms: float | None = Field(default=None, ge=0.0)
    generation_latency_ms: float | None = Field(default=None, ge=0.0)
    pacing_latency_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float | None = Field(default=None, ge=0.0)
    adjusted_latency_ms_excl_pacing: float | None = Field(default=None, ge=0.0)
    provider: str | None = None
    model: str | None = None
    token_usage: TokenUsage | None = None
    token_accounting_status: str | None = None
    llm_calls_missing_usage: int | None = Field(default=None, ge=0)
    llm_calls_used: int | None = Field(default=None, ge=0)
    physical_attempts: int | None = Field(default=None, ge=0)
    retry_count: int | None = Field(default=None, ge=0)
    fallback_count: int | None = Field(default=None, ge=0)
    cache_hits: int | None = Field(default=None, ge=0)
    nodes_visited: tuple[str, ...] = ()
    nodes_completed: tuple[str, ...] = ()
    failed_stage: str | None = None
    failed_stage_latency_ms: float | None = Field(default=None, ge=0.0)
    quarantined_chunk_ids: tuple[str, ...] = ()
    selected_chunk_ids: tuple[str, ...] | None = None
    submitted_to_generation: bool | None = None
    query_rewrite_count: int | None = Field(default=None, ge=0)
    query_rewrites_started: int | None = Field(default=None, ge=0)
    retrieval_attempt_count: int | None = Field(default=None, ge=0)
    retrieval_attempts_started: int | None = Field(default=None, ge=0)
    assessment_outcomes: tuple[str, ...] = ()
    termination_reason: str | None = None
    stage_latencies_ms: dict[str, float] | None = None
    intent_routing_strategy: str | None = None
    llm_classification_invoked: bool | None = None
    intent_routing_reason: str | None = None
    guardrail_engine: str | None = None
    guardrail_stages_executed: tuple[str, ...] | None = None
    guardrail_decisions: tuple[GuardrailDecision, ...] | None = None
    quarantined_chunk_count: int | None = Field(default=None, ge=0)
    security_latency_ms: float | None = Field(default=None, ge=0.0)
    guardrail_failed_stage: str | None = None
    guardrail_failure_reason: str | None = None
    guardrail_llm_calls_used: int | None = Field(default=None, ge=0)
    configured_retrieval_strategy: str | None = None
    executed_retrieval_strategy: str | None = None
    retrieval_score_type: str | None = None
    dense_candidate_count: int | None = Field(default=None, ge=0)
    lexical_candidate_count: int | None = Field(default=None, ge=0)
    fused_candidate_count: int | None = Field(default=None, ge=0)
    dense_retrieval_latency_ms: float | None = Field(default=None, ge=0.0)
    lexical_retrieval_latency_ms: float | None = Field(default=None, ge=0.0)
    fusion_latency_ms: float | None = Field(default=None, ge=0.0)
    retrieval_fallback_reason: str | None = None
    lexical_index_fingerprint: str | None = None
    failure_category: str | None = None
    failure_diagnostic: str | None = None


class EvaluationRunConfigSnapshot(BaseModel):
    """Non-secret configuration snapshot recorded for run reproducibility."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    embedding_model_name: str
    embedding_dimension: int
    pinecone_index_name: str
    namespaces: tuple[str, ...]
    retrieval_per_namespace_top_k: int
    retrieval_top_k: int
    retrieval_strategy: str | None = None
    rrf_k: int | None = None
    bm25_k1: float | None = None
    bm25_b: float | None = None
    context_selection_strategy: str | None = None
    context_overlap_threshold: float | None = None
    context_candidate_pool_top_k: int | None = None
    reranker_model_name: str | None = None
    reranker_candidate_top_k: int | None = None
    llm_gateway_backend: str
    llm_provider: str
    llm_model: str
    llm_temperature: float
    llm_max_output_tokens: int
    max_context_chars: int
    request_timeout_seconds: int
    max_llm_calls_per_query: int
    max_physical_attempts_per_query: int | None = None
    max_retrieval_retries: int | None = None
    agentic_fast_intent_routing_enabled: bool | None = None
    portkey_max_retries: int | None = None
    portkey_retry_base_delay_seconds: float | None = None
    portkey_cache_enabled: bool | None = None
    guardrails_enabled: bool | None = None
    guardrails_use_nemo_runtime: bool | None = None
    eval_requests_per_minute: float | None = None
    allow_live_api: bool


class EvaluationRunResult(BaseModel):
    """Complete Phase 4B evaluation run record."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    schema_version: Literal["1.0"] = "1.0"
    system_id: SystemId
    split: DatasetSplit
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    corpus_name: str
    source_hashes_sha256: dict[str, str]
    config_snapshot: EvaluationRunConfigSnapshot
    started_at: datetime
    completed_at: datetime
    total_dataset_questions: int = Field(ge=1)
    attempted_count: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    unattempted_count: int = Field(ge=0)
    records: tuple[QuestionEvaluationRecord, ...]
