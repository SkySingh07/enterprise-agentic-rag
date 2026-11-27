"""Frozen Pydantic models for Phase 4D semantic evaluation (RAGAS + Judge)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.evaluation.models import DatasetSplit
from src.evaluation.results import EvaluationOutcomeStatus, SystemId
from src.gateway.models import TokenUsage

SemanticMetricName = Literal[
    "ragas_faithfulness",
    "ragas_answer_relevancy",
    "ragas_context_precision",
    "ragas_context_recall",
    "judge_answer_correctness",
    "judge_answer_completeness",
]

SemanticMetricStatus = Literal[
    "succeeded",
    "failed",
    "skipped",
    "not_applicable",
    "budget_exhausted",
]


class SemanticMetricConfig(BaseModel):
    """Per-metric enable/disable switches for Phase 4D semantic evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ragas_faithfulness: bool = True
    ragas_answer_relevancy: bool = True
    ragas_context_precision: bool = True
    ragas_context_recall: bool = True
    judge_answer_correctness: bool = True
    judge_answer_completeness: bool = True
    answer_relevancy_strictness: int = Field(default=1, ge=1, le=5)


class JudgeOutput(BaseModel):
    """Validated structured output returned by the LLM-as-a-Judge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    correctness_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    factual_errors_present: bool
    missing_required_points: tuple[str, ...] = ()
    contradictions_present: bool
    unsupported_claims_present: bool
    rationale: str = Field(min_length=1, max_length=1000)

    @field_validator("correctness_score", "completeness_score", mode="before")
    @classmethod
    def _validate_finite_unit_score(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Judge score must be a finite number")
        val = float(value)
        if not math.isfinite(val):
            raise ValueError("Judge score must be finite")
        return val


class SemanticFailureDiagnostic(BaseModel):
    """Sanitized failure diagnostic for a semantic evaluation metric."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: SemanticMetricName
    failure_stage: str = Field(min_length=1, max_length=64)
    exception_class: str = Field(min_length=1, max_length=64)
    http_status: int | None = Field(default=None, ge=100, le=599)
    validation_category: str | None = Field(default=None, max_length=64)
    attempted_calls: int = Field(default=0, ge=0)
    successful_calls: int = Field(default=0, ge=0)
    locally_rejected_calls: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    remaining_deadline_ms: float | None = None


class SemanticMetricResult(BaseModel):
    """Result record for a single semantic metric on one question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: SemanticMetricName
    implementation: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    status: SemanticMetricStatus
    duration_ms: float = Field(ge=0.0)
    llm_calls: int = Field(default=0, ge=0)
    attempted_calls: int = Field(default=0, ge=0)
    successful_calls: int = Field(default=0, ge=0)
    locally_rejected_calls: int = Field(default=0, ge=0)
    token_usage: TokenUsage | None = None
    failure_category: str | None = None
    failure_diagnostic: SemanticFailureDiagnostic | None = None

    @field_validator("score", mode="before")
    @classmethod
    def _validate_finite_score(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("score must be a finite float or None")
        val = float(value)
        if not math.isfinite(val):
            raise ValueError("score must be finite")
        return val


class QuestionSemanticEvaluation(BaseModel):
    """Semantic evaluation results for one question, joinable by question_id."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question_id: str = Field(min_length=1, max_length=64)
    system_id: SystemId
    split: DatasetSplit
    actual_status: EvaluationOutcomeStatus
    metrics: dict[SemanticMetricName, SemanticMetricResult]


class SemanticAggregateSummary(BaseModel):
    """Aggregate summary over applicable questions for one semantic metric."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: SemanticMetricName
    mean: float | None = Field(default=None, ge=0.0, le=1.0)
    applicable_count: int = Field(ge=0)
    observed_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    evaluation_coverage: float | None = Field(default=None, ge=0.0, le=1.0)


class SemanticEvaluationReport(BaseModel):
    """Complete Phase 4D semantic evaluation report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    system_id: SystemId
    split: DatasetSplit
    dataset_sha256: str
    corpus_name: str
    started_at: datetime
    completed_at: datetime
    total_questions: int = Field(ge=1)
    total_llm_calls: int = Field(ge=0)
    total_token_usage: TokenUsage | None = None
    budget_exhausted: bool
    rate_limit_halted: bool
    aggregates: dict[SemanticMetricName, SemanticAggregateSummary]
    per_question: tuple[QuestionSemanticEvaluation, ...]
