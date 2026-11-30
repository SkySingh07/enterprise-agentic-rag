"""Frozen Pydantic models for Phase 4C deterministic evaluation metrics."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.evaluation.models import DatasetSplit, ExpectedBehavior, QuestionCategory
from src.evaluation.results import EvaluationOutcomeStatus, SystemId


class AggregateMetricSummary(BaseModel):
    """Macro-averaged metric with explicit denominator and missing counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean: float | None = None
    applicable_count: int = Field(ge=0)
    observed_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)


class LatencyStats(BaseModel):
    """Latency distribution summary excluding unavailable observations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observed_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    mean_ms: float | None = Field(default=None, ge=0.0)
    median_ms: float | None = Field(default=None, ge=0.0)
    p50_ms: float | None = Field(default=None, ge=0.0)
    p95_ms: float | None = Field(default=None, ge=0.0)


class CountMetricStats(BaseModel):
    """Total and mean summary for integer telemetry (tokens, LLM calls)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    observed_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    total: int | None = Field(default=None, ge=0)
    mean: float | None = Field(default=None, ge=0.0)


class CategoryBehaviorSummary(BaseModel):
    """Behavior accuracy breakdown for one question category."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: QuestionCategory
    total_count: int = Field(ge=0)
    strict_matches: int = Field(ge=0)
    strict_accuracy: float = Field(ge=0.0, le=1.0)
    binary_matches: int = Field(ge=0)
    binary_accuracy: float = Field(ge=0.0, le=1.0)


class QuestionMetrics(BaseModel):
    """Deterministic per-question evaluation metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question_id: str
    category: QuestionCategory
    expected_behavior: ExpectedBehavior
    actual_status: EvaluationOutcomeStatus
    retrieval_telemetry_available: bool
    doc_precision_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    doc_recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieved_evidence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieved_evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    supplied_evidence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    supplied_evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_validity: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_document_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_evidence_overlap: float | None = Field(default=None, ge=0.0, le=1.0)
    strict_behavior_match: bool
    binary_answer_vs_abstention_match: bool


class OperationalMetricsSummary(BaseModel):
    """Execution, failure, latency, token, and LLM-call operational summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_dataset_questions: int = Field(ge=1)
    selected_questions: int = Field(ge=1)
    attempted_count: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    unattempted_count: int = Field(ge=0)
    dataset_execution_coverage: float = Field(ge=0.0, le=1.0)
    selected_execution_coverage: float = Field(ge=0.0, le=1.0)
    attempt_failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_category_breakdown: dict[str, int]
    percentile_method: str = "linear_interpolation_hyndman_fan_type7"
    retrieval_latency: LatencyStats
    generation_latency: LatencyStats
    total_latency: LatencyStats
    pacing_latency: LatencyStats | None = None
    adjusted_latency_excl_pacing: LatencyStats | None = None
    prompt_tokens: CountMetricStats
    completion_tokens: CountMetricStats
    total_tokens: CountMetricStats
    llm_calls: CountMetricStats


class EvaluationMetricsReport(BaseModel):
    """Complete Phase 4C deterministic evaluation report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    system_id: SystemId
    split: DatasetSplit
    dataset_sha256: str
    corpus_name: str
    k: int = Field(ge=1)
    strict_behavior_accuracy: float = Field(ge=0.0, le=1.0)
    binary_answer_vs_abstention_accuracy: float = Field(ge=0.0, le=1.0)
    per_category_behavior: dict[QuestionCategory, CategoryBehaviorSummary]
    doc_precision_at_k: AggregateMetricSummary
    doc_recall_at_k: AggregateMetricSummary
    retrieved_evidence_recall: AggregateMetricSummary
    retrieved_evidence_coverage: AggregateMetricSummary
    supplied_evidence_recall: AggregateMetricSummary
    supplied_evidence_coverage: AggregateMetricSummary
    citation_validity: AggregateMetricSummary
    citation_document_relevance: AggregateMetricSummary
    citation_evidence_overlap: AggregateMetricSummary
    operational: OperationalMetricsSummary
    per_question: tuple[QuestionMetrics, ...]
