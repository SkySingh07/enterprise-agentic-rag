"""System-agnostic evaluation runner and System A baseline adapter."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from src.agent.graph import AgenticRAGService
from src.agent.models import AgentExecutionError, AgenticRAGResult
from src.baseline.models import BaselineError, BaselineRAGResult
from src.baseline.naive_rag import BaselineRAGService
from src.baseline.reranked_rag import FlashRankRAGService
from src.evaluation.models import EvaluationDataset, EvaluationError
from src.evaluation.results import (
    EvaluatedChunkRecord,
    EvaluationOutcomeStatus,
    EvaluationRunConfigSnapshot,
    EvaluationRunResult,
    QuestionEvaluationRecord,
    SystemEvaluationOutput,
    SystemId,
)
from src.gateway.models import (
    GatewayAuthError,
    GatewayError,
    GatewayRateLimitError,
    GatewayTimeoutError,
    TokenUsage,
)
from src.guardrails.models import GuardrailDecision, GuardrailEngineError
from src.ingestion.models import VectorStoreAuthError
from src.logging import get_logger
from src.retrieval.models import (
    RerankerError,
    RetrievalError,
    RetrievedChunk,
    VectorQueryError,
)
from src.telemetry import ExecutionTelemetrySnapshot

logger = get_logger(__name__)


@runtime_checkable
class EvaluatedSystem(Protocol):
    """Protocol implemented by System A, B, and C adapters for evaluation."""

    system_id: SystemId

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Execute the system on a single raw question string."""
        ...


class PartialEvaluationTelemetry(BaseModel):
    """Typed partial telemetry extracted after a failed or completed ask() call."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    retrieved_chunks: tuple[EvaluatedChunkRecord, ...] = ()
    retrieval_latency_ms: float | None = None
    rerank_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    pacing_latency_ms: float | None = None
    total_latency_ms: float | None = None
    provider: str | None = None
    model: str | None = None
    token_usage: TokenUsage | None = None
    token_accounting_status: str | None = None
    llm_calls_missing_usage: int | None = None
    llm_calls_used: int | None = None
    physical_attempts: int | None = None
    retry_count: int | None = None
    fallback_count: int | None = None
    cache_hits: int | None = None
    nodes_visited: tuple[str, ...] = ()
    nodes_completed: tuple[str, ...] = ()
    failed_stage: str | None = None
    failed_stage_latency_ms: float | None = None
    quarantined_chunk_ids: tuple[str, ...] = ()
    selected_chunk_ids: tuple[str, ...] | None = None
    submitted_to_generation: bool | None = None
    query_rewrite_count: int | None = None
    query_rewrites_started: int | None = None
    retrieval_attempt_count: int | None = None
    retrieval_attempts_started: int | None = None
    assessment_outcomes: tuple[str, ...] = ()
    termination_reason: str | None = None
    stage_latencies_ms: dict[str, float] | None = None
    intent_routing_strategy: str | None = None
    llm_classification_invoked: bool | None = None
    intent_routing_reason: str | None = None
    guardrail_engine: str | None = None
    guardrail_stages_executed: tuple[str, ...] | None = None
    guardrail_decisions: tuple[GuardrailDecision, ...] | None = None
    quarantined_chunk_count: int | None = None
    security_latency_ms: float | None = None
    guardrail_failed_stage: str | None = None
    guardrail_failure_reason: str | None = None
    guardrail_llm_calls_used: int | None = None
    configured_retrieval_strategy: str | None = None
    executed_retrieval_strategy: str | None = None
    retrieval_score_type: str | None = None
    dense_candidate_count: int | None = None
    lexical_candidate_count: int | None = None
    fused_candidate_count: int | None = None
    dense_retrieval_latency_ms: float | None = None
    lexical_retrieval_latency_ms: float | None = None
    fusion_latency_ms: float | None = None
    retrieval_fallback_reason: str | None = None
    lexical_index_fingerprint: str | None = None
    context_selection_strategy: str | None = None
    context_overlap_threshold: float | None = None
    excluded_redundant_chunk_ids: tuple[str, ...] = ()
    context_selection_latency_ms: float | None = None
    context_redundancy_ratio: float | None = None
    context_char_count: int | None = None
    context_token_count: int | None = None


def _to_evaluated_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    supplied_ids: set[str] | None = None,
    submitted_to_generation: bool | None = None,
) -> tuple[EvaluatedChunkRecord, ...]:
    """Convert RetrievedChunk records into EvaluatedChunkRecord without guessing."""
    records: list[EvaluatedChunkRecord] = []
    for ch in chunks:
        if supplied_ids is not None:
            supplied: bool | None = ch.vector_id in supplied_ids
        elif submitted_to_generation is False:
            supplied = False
        else:
            supplied = None
        records.append(
            EvaluatedChunkRecord(
                vector_id=ch.vector_id,
                namespace=ch.namespace,
                document_id=ch.document_id,
                domain=ch.domain,
                title=ch.title,
                source_url=ch.source_url,
                source_version=ch.source_version,
                page_number=ch.page_number,
                chunk_index=ch.chunk_index,
                segment_index=ch.segment_index,
                char_start=ch.char_start,
                char_end=ch.char_end,
                content_hash_sha256=ch.content_hash_sha256,
                score=ch.score,
                rerank_score=ch.rerank_score,
                text=ch.text,
                supplied_to_llm=supplied,
            )
        )
    return tuple(records)


def _normalize_partial_telemetry(
    partial: Any,
) -> PartialEvaluationTelemetry | None:
    """Normalize a raw partial telemetry object into PartialEvaluationTelemetry."""
    if partial is None:
        return None
    if isinstance(partial, PartialEvaluationTelemetry):
        return partial
    if isinstance(partial, ExecutionTelemetrySnapshot):
        raw_chunks = (
            partial.retrieved_chunks
            if partial.retrieved_chunks
            else (
                partial.retrieval_result.chunks
                if partial.retrieval_result is not None
                else ()
            )
        )
        supplied_ids = (
            set(partial.prepared_context_chunk_ids)
            if partial.submitted_to_generation is True
            and partial.prepared_context_chunk_ids is not None
            else None
        )
        ret_ms = (
            partial.retrieval_latency_ms
            if partial.retrieval_latency_ms is not None
            else (
                partial.retrieval_result.duration_ms
                if partial.retrieval_result is not None
                else None
            )
        )
        return PartialEvaluationTelemetry(
            retrieved_chunks=_to_evaluated_chunks(
                raw_chunks,
                supplied_ids=supplied_ids,
                submitted_to_generation=partial.submitted_to_generation,
            ),
            retrieval_latency_ms=ret_ms,
            rerank_latency_ms=partial.rerank_latency_ms,
            generation_latency_ms=partial.generation_latency_ms,
            pacing_latency_ms=partial.pacing_latency_ms,
            total_latency_ms=partial.total_latency_ms,
            provider=partial.provider,
            model=partial.model,
            token_usage=partial.token_usage,
            token_accounting_status=partial.token_accounting_status,
            llm_calls_missing_usage=partial.llm_calls_missing_usage,
            llm_calls_used=partial.llm_calls_attempted,
            physical_attempts=partial.physical_attempts,
            retry_count=partial.retry_count,
            fallback_count=partial.fallback_count,
            cache_hits=partial.cache_hits,
            nodes_visited=partial.nodes_entered,
            nodes_completed=partial.nodes_completed,
            failed_stage=partial.failed_stage,
            failed_stage_latency_ms=partial.failed_stage_latency_ms,
            quarantined_chunk_ids=partial.quarantined_chunk_ids,
            selected_chunk_ids=(
                tuple(ch.vector_id for ch in partial.selected_context_chunks)
                if partial.selected_context_chunks is not None
                else None
            ),
            submitted_to_generation=partial.submitted_to_generation,
            query_rewrite_count=partial.query_rewrites_completed,
            query_rewrites_started=partial.query_rewrites_started,
            retrieval_attempt_count=partial.retrieval_attempts_completed,
            retrieval_attempts_started=partial.retrieval_attempts_started,
            assessment_outcomes=partial.assessment_outcomes,
            termination_reason=partial.termination_reason,
            stage_latencies_ms=(
                dict(partial.stage_latencies_ms) if partial.stage_latencies_ms else None
            ),
            intent_routing_strategy=partial.intent_routing_strategy,
            llm_classification_invoked=partial.llm_classification_invoked,
            intent_routing_reason=partial.intent_routing_reason,
            guardrail_engine=partial.guardrail_engine,
            guardrail_stages_executed=(
                partial.guardrail_stages_executed
                if partial.guardrail_stages_executed
                else None
            ),
            guardrail_decisions=(
                partial.guardrail_decisions if partial.guardrail_decisions else None
            ),
            quarantined_chunk_count=partial.quarantined_chunk_count,
            security_latency_ms=partial.security_latency_ms,
            guardrail_failed_stage=partial.guardrail_failed_stage,
            guardrail_failure_reason=partial.guardrail_failure_reason,
            guardrail_llm_calls_used=partial.guardrail_llm_calls_used,
            configured_retrieval_strategy=partial.configured_retrieval_strategy,
            executed_retrieval_strategy=partial.executed_retrieval_strategy,
            retrieval_score_type=partial.retrieval_score_type,
            dense_candidate_count=partial.dense_candidate_count,
            lexical_candidate_count=partial.lexical_candidate_count,
            fused_candidate_count=partial.fused_candidate_count,
            dense_retrieval_latency_ms=partial.dense_retrieval_latency_ms,
            lexical_retrieval_latency_ms=partial.lexical_retrieval_latency_ms,
            fusion_latency_ms=partial.fusion_latency_ms,
            retrieval_fallback_reason=partial.retrieval_fallback_reason,
            lexical_index_fingerprint=partial.lexical_index_fingerprint,
            context_selection_strategy=partial.context_selection_strategy,
            context_overlap_threshold=partial.context_overlap_threshold,
            excluded_redundant_chunk_ids=partial.excluded_redundant_chunk_ids,
            context_selection_latency_ms=partial.context_selection_latency_ms,
            context_redundancy_ratio=partial.context_redundancy_ratio,
            context_char_count=partial.context_char_count,
            context_token_count=partial.context_token_count,
        )
    # Fallback for custom/mock objects exposing legacy partial attributes
    ret_res = getattr(partial, "retrieval_result", None)
    raw_chunks = ret_res.chunks if ret_res is not None else ()
    ret_ms = ret_res.duration_ms if ret_res is not None else None
    return PartialEvaluationTelemetry(
        retrieved_chunks=_to_evaluated_chunks(raw_chunks),
        retrieval_latency_ms=ret_ms,
        rerank_latency_ms=getattr(partial, "rerank_latency_ms", None),
        llm_calls_used=getattr(partial, "llm_calls_attempted", None),
    )


def _extract_partial_telemetry(service: Any) -> PartialEvaluationTelemetry | None:
    """Safely extract typed partial telemetry from a service instance."""
    consume = getattr(service, "consume_last_partial_telemetry", None)
    if not callable(consume):
        return None
    return _normalize_partial_telemetry(consume())


def _map_baseline_result(result: BaselineRAGResult) -> SystemEvaluationOutput:
    supplied_ids = {c.vector_id for c in result.citations}
    chunk_records = _to_evaluated_chunks(
        result.retrieved_chunk_records,
        supplied_ids=supplied_ids,
    )
    return SystemEvaluationOutput(
        status=result.status,
        answer_text=result.answer_text,
        retrieved_chunks=chunk_records,
        supplied_context_text=result.supplied_context_text,
        supplied_citations=result.citations,
        used_citation_ids=result.used_citation_ids,
        retrieval_latency_ms=result.retrieval_latency_ms,
        rerank_latency_ms=result.rerank_latency_ms,
        generation_latency_ms=result.generation_latency_ms,
        total_latency_ms=result.total_latency_ms,
        provider=result.provider,
        model=result.model,
        token_usage=result.token_usage,
        llm_calls_used=result.llm_calls_used,
        termination_reason=result.termination_reason,
        guardrail_decisions=result.guardrail_decisions or None,
    )


class BaselineSystemAdapter:
    """System A adapter wrapping BaselineRAGService with ground-truth isolation."""

    system_id: SystemId = "system_a_baseline"

    def __init__(
        self,
        settings: Settings,
        *,
        service: BaselineRAGService | None = None,
        allow_live_api: bool = False,
    ) -> None:
        self._owns_service = service is None
        self._service = service or BaselineRAGService(
            settings,
            allow_live_api=allow_live_api,
        )

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Pass only the raw question string to BaselineRAGService."""
        result = self._service.ask(question)
        return _map_baseline_result(result)

    @property
    def uses_transport_pacing(self) -> bool:
        """Whether the wrapped service paces outbound transport attempts."""
        gw = getattr(self._service, "_gateway", None)
        return bool(getattr(gw, "has_request_pacer", False))

    def consume_last_partial_telemetry(self) -> PartialEvaluationTelemetry | None:
        """Extract typed partial telemetry after a failed ask() call."""
        return _extract_partial_telemetry(self._service)

    def close(self) -> None:
        """Close owned service gateway resources."""
        if self._owns_service:
            close_fn = getattr(self._service, "close", None)
            if callable(close_fn):
                close_fn()


class FlashRankSystemAdapter:
    """System B adapter wrapping FlashRankRAGService with ground-truth isolation."""

    system_id: SystemId = "system_b_flashrank"

    def __init__(
        self,
        settings: Settings,
        *,
        service: FlashRankRAGService | None = None,
        allow_live_api: bool = False,
        allow_reranker_download: bool = False,
    ) -> None:
        self._owns_service = service is None
        self._service = service or FlashRankRAGService(
            settings,
            allow_live_api=allow_live_api,
            allow_reranker_download=allow_reranker_download,
        )

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Pass only the raw question string to FlashRankRAGService."""
        result = self._service.ask(question)
        return _map_baseline_result(result)

    @property
    def uses_transport_pacing(self) -> bool:
        """Whether the wrapped service paces outbound transport attempts."""
        gw = getattr(self._service, "_gateway", None)
        return bool(getattr(gw, "has_request_pacer", False))

    def consume_last_partial_telemetry(self) -> PartialEvaluationTelemetry | None:
        """Extract typed partial telemetry after a failed ask() call."""
        return _extract_partial_telemetry(self._service)

    def close(self) -> None:
        """Close owned service gateway resources."""
        if self._owns_service:
            close_fn = getattr(self._service, "close", None)
            if callable(close_fn):
                close_fn()


def _map_agentic_result(result: AgenticRAGResult) -> SystemEvaluationOutput:
    supplied_ids = {c.vector_id for c in result.citations}
    chunk_records = _to_evaluated_chunks(
        result.retrieved_chunk_records,
        supplied_ids=supplied_ids,
    )
    return SystemEvaluationOutput(
        status=result.status,
        answer_text=result.answer_text,
        retrieved_chunks=chunk_records,
        supplied_context_text=result.supplied_context_text,
        supplied_citations=result.citations,
        used_citation_ids=result.used_citation_ids,
        retrieval_latency_ms=result.retrieval_latency_ms,
        rerank_latency_ms=result.rerank_latency_ms,
        generation_latency_ms=result.generation_latency_ms,
        total_latency_ms=result.total_latency_ms,
        provider=result.provider,
        model=result.model,
        token_usage=result.token_usage,
        llm_calls_used=result.llm_calls_used,
        nodes_visited=result.nodes_visited,
        query_rewrite_count=result.query_rewrite_count,
        retrieval_attempt_count=result.retrieval_attempt_count,
        assessment_outcomes=result.assessment_outcomes,
        termination_reason=result.termination_reason,
        stage_latencies_ms=dict(result.stage_latencies_ms),
        intent_routing_strategy=result.intent_routing_strategy,
        llm_classification_invoked=result.llm_classification_invoked,
        intent_routing_reason=result.intent_routing_reason,
        guardrail_decisions=result.guardrail_decisions or None,
    )


class AgenticSystemAdapter:
    """System C adapter wrapping AgenticRAGService with ground-truth isolation."""

    system_id: SystemId = "system_c_agentic"

    def __init__(
        self,
        settings: Settings,
        *,
        service: AgenticRAGService | None = None,
        allow_live_api: bool = False,
        allow_reranker_download: bool = False,
    ) -> None:
        self._owns_service = service is None
        self._service = service or AgenticRAGService(
            settings,
            allow_live_api=allow_live_api,
            allow_reranker_download=allow_reranker_download,
        )

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Pass only the raw question string to AgenticRAGService."""
        result = self._service.ask(question)
        return _map_agentic_result(result)

    @property
    def uses_transport_pacing(self) -> bool:
        """Whether the wrapped service paces outbound transport attempts."""
        gw = getattr(self._service, "_gateway", None)
        return bool(getattr(gw, "has_request_pacer", False))

    def consume_last_partial_telemetry(self) -> PartialEvaluationTelemetry | None:
        """Extract typed partial telemetry after a failed ask() call."""
        return _extract_partial_telemetry(self._service)

    def close(self) -> None:
        """Close owned service gateway resources."""
        if self._owns_service:
            close_fn = getattr(self._service, "close", None)
            if callable(close_fn):
                close_fn()


def _classify_exception(
    exc: Exception,
) -> tuple[EvaluationOutcomeStatus, str, str | None, bool]:
    """Classify an evaluation failure into status, category, safe diag, and halt."""
    exc_name = type(exc).__name__

    if isinstance(exc, GatewayRateLimitError):
        return (
            "rate_limit_error",
            "rate_limit",
            exc_name,
            True,
        )
    if isinstance(exc, GatewayAuthError):
        return (
            "generation_error",
            "gateway_auth_or_config",
            exc_name,
            True,
        )
    if isinstance(exc, VectorStoreAuthError):
        return (
            "retrieval_error",
            "vector_store_auth_or_config",
            exc_name,
            True,
        )
    if isinstance(exc, GatewayTimeoutError):
        return ("timeout_error", "timeout", exc_name, False)
    if isinstance(exc, VectorQueryError):
        diag = exc.diagnostic
        if isinstance(exc.__cause__, VectorStoreAuthError) or (
            diag is not None and diag.http_status in (401, 403)
        ):
            return (
                "retrieval_error",
                "vector_store_auth_or_config",
                exc.format_diagnostic() or exc_name,
                True,
            )
        if diag is not None and diag.stage == "deadline":
            return ("timeout_error", "timeout", exc.format_diagnostic(), False)
        return (
            "retrieval_error",
            "retrieval_failure",
            exc.format_diagnostic() or exc_name,
            False,
        )
    if isinstance(exc, RerankerError):
        return ("retrieval_error", "reranker_failure", exc_name, False)
    if isinstance(exc, RetrievalError):
        return ("retrieval_error", "retrieval_failure", exc_name, False)
    if isinstance(exc, GuardrailEngineError):
        return ("generation_error", "guardrail_engine_failure", exc_name, False)
    if isinstance(exc, AgentExecutionError):
        return ("generation_error", "agent_execution_failure", exc_name, False)
    if isinstance(exc, (BaselineError, GatewayError)):
        return ("generation_error", "generation_failure", exc_name, False)
    return ("generation_error", "unexpected_error", exc_name, False)


def _build_config_snapshot(
    settings: Settings,
    *,
    allow_live_api: bool,
    system_id: SystemId = "system_a_baseline",
) -> EvaluationRunConfigSnapshot:
    uses_reranker = system_id in ("system_b_flashrank", "system_c_agentic")
    return EvaluationRunConfigSnapshot(
        embedding_model_name=settings.embedding_model_name,
        embedding_dimension=settings.embedding_dimension,
        pinecone_index_name=settings.pinecone_index_name,
        namespaces=(
            settings.pinecone_namespace_kubernetes,
            settings.pinecone_namespace_networking,
        ),
        retrieval_per_namespace_top_k=settings.retrieval_per_namespace_top_k,
        retrieval_top_k=settings.retrieval_top_k,
        retrieval_strategy=settings.retrieval_strategy,
        rrf_k=settings.rrf_k if settings.retrieval_strategy == "hybrid" else None,
        bm25_k1=settings.bm25_k1 if settings.retrieval_strategy == "hybrid" else None,
        bm25_b=settings.bm25_b if settings.retrieval_strategy == "hybrid" else None,
        context_selection_strategy=settings.context_selection_strategy,
        context_overlap_threshold=(
            settings.context_overlap_threshold
            if settings.context_selection_strategy == "overlap_aware"
            else None
        ),
        context_candidate_pool_top_k=(
            settings.context_candidate_pool_top_k
            if settings.context_selection_strategy == "overlap_aware"
            else None
        ),
        reranker_model_name=settings.reranker_model_name if uses_reranker else None,
        reranker_candidate_top_k=(
            settings.reranker_candidate_top_k if uses_reranker else None
        ),
        llm_gateway_backend=settings.llm_gateway_backend,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        llm_temperature=settings.llm_temperature,
        llm_max_output_tokens=settings.llm_max_output_tokens,
        max_context_chars=settings.max_context_chars,
        request_timeout_seconds=settings.request_timeout_seconds,
        max_llm_calls_per_query=settings.max_llm_calls_per_query,
        max_physical_attempts_per_query=settings.max_physical_attempts_per_query,
        max_retrieval_retries=settings.max_retrieval_retries,
        agentic_fast_intent_routing_enabled=(
            settings.agentic_fast_intent_routing_enabled
        ),
        portkey_max_retries=settings.portkey_max_retries,
        portkey_retry_base_delay_seconds=settings.portkey_retry_base_delay_seconds,
        portkey_cache_enabled=settings.portkey_cache_enabled,
        guardrails_enabled=settings.guardrails_enabled,
        guardrails_use_nemo_runtime=settings.guardrails_use_nemo_runtime,
        eval_requests_per_minute=settings.eval_requests_per_minute,
        allow_live_api=allow_live_api,
    )


class EvaluationRunner:
    """Sequential, reproducible evaluation runner preserving all outcomes."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_live_api: bool = False,
    ) -> None:
        self._settings = settings
        self._allow_live_api = allow_live_api

    def run(
        self,
        dataset: EvaluationDataset,
        *,
        system: EvaluatedSystem,
        max_questions: int | None = None,
        dataset_sha256: str | None = None,
        total_dataset_questions: int | None = None,
        pacer: Any = None,
        allow_held_out_test: bool = False,
    ) -> EvaluationRunResult:
        """Execute selected evaluation questions and record all outcomes."""
        if dataset.split == "test" and not allow_held_out_test:
            raise EvaluationError(
                "Held-out 'test' dataset execution is blocked until explicit final "
                "evaluation approval"
            )

        if max_questions is not None and (
            isinstance(max_questions, bool) or max_questions < 1
        ):
            raise ValueError("max_questions must be a positive integer")

        selected = (
            dataset.questions[:max_questions]
            if max_questions is not None
            else dataset.questions
        )
        effective_sha = (
            dataset_sha256
            if dataset_sha256 is not None
            else hashlib.sha256(dataset.model_dump_json().encode("utf-8")).hexdigest()
        )

        started_at = datetime.now(UTC)
        records: list[QuestionEvaluationRecord] = []
        attempted_count = 0
        completed_count = 0
        failed_count = 0
        halted_reason: str | None = None

        for q in selected:
            if halted_reason is not None:
                records.append(
                    QuestionEvaluationRecord(
                        question_id=q.question_id,
                        question=q.question,
                        system_id=system.system_id,
                        split=dataset.split,
                        status="unattempted",
                        failure_category=halted_reason,
                    )
                )
                continue

            attempted_count += 1
            if pacer is not None and not getattr(
                system, "uses_transport_pacing", False
            ):
                pacer.wait_for_slot()
            retained_partial: PartialEvaluationTelemetry | None = None
            partial_consumed = False

            def _consume_once(
                qid: str = q.question_id,
            ) -> PartialEvaluationTelemetry | None:
                nonlocal retained_partial, partial_consumed
                if partial_consumed:
                    return retained_partial
                partial_consumed = True
                try:
                    consume = getattr(system, "consume_last_partial_telemetry", None)
                    if callable(consume):
                        retained_partial = _normalize_partial_telemetry(consume())
                except Exception:
                    logger.warning(
                        "partial_telemetry_extraction_failed",
                        question_id=qid,
                        system_id=system.system_id,
                    )
                    retained_partial = None
                return retained_partial

            try:
                out = system.evaluate_question(q.question)
                extra_partial = _consume_once()

                pacing_ms = (
                    extra_partial.pacing_latency_ms
                    if extra_partial is not None
                    else None
                )
                adj_ms = (
                    round(max(0.0, out.total_latency_ms - pacing_ms), 2)
                    if out.total_latency_ms is not None and pacing_ms is not None
                    else None
                )

                record = QuestionEvaluationRecord(
                    question_id=q.question_id,
                    question=q.question,
                    system_id=system.system_id,
                    split=dataset.split,
                    status=out.status,
                    answer_text=out.answer_text,
                    retrieved_chunks=out.retrieved_chunks,
                    supplied_context_text=out.supplied_context_text,
                    supplied_citations=out.supplied_citations,
                    used_citation_ids=out.used_citation_ids,
                    retrieval_latency_ms=out.retrieval_latency_ms,
                    rerank_latency_ms=out.rerank_latency_ms,
                    generation_latency_ms=out.generation_latency_ms,
                    pacing_latency_ms=pacing_ms,
                    total_latency_ms=out.total_latency_ms,
                    adjusted_latency_ms_excl_pacing=adj_ms,
                    provider=out.provider,
                    model=out.model,
                    token_usage=out.token_usage,
                    token_accounting_status=(
                        extra_partial.token_accounting_status
                        if extra_partial is not None
                        else None
                    ),
                    llm_calls_missing_usage=(
                        extra_partial.llm_calls_missing_usage
                        if extra_partial is not None
                        else None
                    ),
                    llm_calls_used=out.llm_calls_used,
                    physical_attempts=(
                        extra_partial.physical_attempts
                        if extra_partial is not None
                        else None
                    ),
                    retry_count=(
                        extra_partial.retry_count if extra_partial is not None else None
                    ),
                    fallback_count=(
                        extra_partial.fallback_count
                        if extra_partial is not None
                        else None
                    ),
                    cache_hits=(
                        extra_partial.cache_hits if extra_partial is not None else None
                    ),
                    nodes_visited=out.nodes_visited,
                    nodes_completed=(
                        extra_partial.nodes_completed
                        if extra_partial is not None
                        else ()
                    ),
                    quarantined_chunk_ids=(
                        extra_partial.quarantined_chunk_ids
                        if extra_partial is not None
                        else ()
                    ),
                    selected_chunk_ids=(
                        extra_partial.selected_chunk_ids
                        if extra_partial is not None
                        else None
                    ),
                    submitted_to_generation=(
                        extra_partial.submitted_to_generation
                        if extra_partial is not None
                        else None
                    ),
                    query_rewrite_count=out.query_rewrite_count,
                    query_rewrites_started=(
                        extra_partial.query_rewrites_started
                        if extra_partial is not None
                        else out.query_rewrite_count
                    ),
                    retrieval_attempt_count=out.retrieval_attempt_count,
                    retrieval_attempts_started=(
                        extra_partial.retrieval_attempts_started
                        if extra_partial is not None
                        else out.retrieval_attempt_count
                    ),
                    assessment_outcomes=out.assessment_outcomes,
                    termination_reason=out.termination_reason,
                    stage_latencies_ms=out.stage_latencies_ms,
                    intent_routing_strategy=(
                        out.intent_routing_strategy
                        if out.intent_routing_strategy is not None
                        else (
                            extra_partial.intent_routing_strategy
                            if extra_partial is not None
                            else None
                        )
                    ),
                    llm_classification_invoked=(
                        out.llm_classification_invoked
                        if out.llm_classification_invoked is not None
                        else (
                            extra_partial.llm_classification_invoked
                            if extra_partial is not None
                            else None
                        )
                    ),
                    intent_routing_reason=(
                        out.intent_routing_reason
                        if out.intent_routing_reason is not None
                        else (
                            extra_partial.intent_routing_reason
                            if extra_partial is not None
                            else None
                        )
                    ),
                    guardrail_engine=(
                        extra_partial.guardrail_engine
                        if extra_partial is not None
                        else (
                            out.guardrail_decisions[0].engine
                            if out.guardrail_decisions
                            else None
                        )
                    ),
                    guardrail_stages_executed=(
                        extra_partial.guardrail_stages_executed
                        if extra_partial is not None
                        else (
                            tuple(d.stage for d in out.guardrail_decisions)
                            if out.guardrail_decisions
                            else None
                        )
                    ),
                    guardrail_decisions=(
                        out.guardrail_decisions
                        if out.guardrail_decisions is not None
                        else (
                            extra_partial.guardrail_decisions
                            if extra_partial is not None
                            else None
                        )
                    ),
                    quarantined_chunk_count=(
                        extra_partial.quarantined_chunk_count
                        if extra_partial is not None
                        else None
                    ),
                    security_latency_ms=(
                        extra_partial.security_latency_ms
                        if extra_partial is not None
                        else None
                    ),
                    guardrail_failed_stage=(
                        extra_partial.guardrail_failed_stage
                        if extra_partial is not None
                        else None
                    ),
                    guardrail_failure_reason=(
                        extra_partial.guardrail_failure_reason
                        if extra_partial is not None
                        else None
                    ),
                    guardrail_llm_calls_used=(
                        extra_partial.guardrail_llm_calls_used
                        if extra_partial is not None
                        else (
                            sum(d.llm_calls_used for d in out.guardrail_decisions)
                            if out.guardrail_decisions
                            else None
                        )
                    ),
                    configured_retrieval_strategy=(
                        extra_partial.configured_retrieval_strategy
                        if extra_partial is not None
                        else None
                    ),
                    executed_retrieval_strategy=(
                        extra_partial.executed_retrieval_strategy
                        if extra_partial is not None
                        else None
                    ),
                    retrieval_score_type=(
                        extra_partial.retrieval_score_type
                        if extra_partial is not None
                        else None
                    ),
                    dense_candidate_count=(
                        extra_partial.dense_candidate_count
                        if extra_partial is not None
                        else None
                    ),
                    lexical_candidate_count=(
                        extra_partial.lexical_candidate_count
                        if extra_partial is not None
                        else None
                    ),
                    fused_candidate_count=(
                        extra_partial.fused_candidate_count
                        if extra_partial is not None
                        else None
                    ),
                    dense_retrieval_latency_ms=(
                        extra_partial.dense_retrieval_latency_ms
                        if extra_partial is not None
                        else None
                    ),
                    lexical_retrieval_latency_ms=(
                        extra_partial.lexical_retrieval_latency_ms
                        if extra_partial is not None
                        else None
                    ),
                    fusion_latency_ms=(
                        extra_partial.fusion_latency_ms
                        if extra_partial is not None
                        else None
                    ),
                    retrieval_fallback_reason=(
                        extra_partial.retrieval_fallback_reason
                        if extra_partial is not None
                        else None
                    ),
                    lexical_index_fingerprint=(
                        extra_partial.lexical_index_fingerprint
                        if extra_partial is not None
                        else None
                    ),
                )
                records.append(record)
                completed_count += 1
            except Exception as exc:
                failed_count += 1
                status, category, diag, should_halt = _classify_exception(exc)
                partial = _consume_once()
                try:
                    failed_record = QuestionEvaluationRecord(
                        question_id=q.question_id,
                        question=q.question,
                        system_id=system.system_id,
                        split=dataset.split,
                        status=status,
                        retrieved_chunks=(
                            partial.retrieved_chunks if partial is not None else ()
                        ),
                        retrieval_latency_ms=(
                            partial.retrieval_latency_ms
                            if partial is not None
                            else None
                        ),
                        rerank_latency_ms=(
                            partial.rerank_latency_ms if partial is not None else None
                        ),
                        generation_latency_ms=(
                            partial.generation_latency_ms
                            if partial is not None
                            else None
                        ),
                        pacing_latency_ms=(
                            partial.pacing_latency_ms if partial is not None else None
                        ),
                        total_latency_ms=(
                            partial.total_latency_ms if partial is not None else None
                        ),
                        adjusted_latency_ms_excl_pacing=(
                            round(
                                max(
                                    0.0,
                                    partial.total_latency_ms
                                    - partial.pacing_latency_ms,
                                ),
                                2,
                            )
                            if partial is not None
                            and partial.total_latency_ms is not None
                            and partial.pacing_latency_ms is not None
                            else None
                        ),
                        provider=partial.provider if partial is not None else None,
                        model=partial.model if partial is not None else None,
                        token_usage=(
                            partial.token_usage if partial is not None else None
                        ),
                        token_accounting_status=(
                            partial.token_accounting_status
                            if partial is not None
                            else None
                        ),
                        llm_calls_missing_usage=(
                            partial.llm_calls_missing_usage
                            if partial is not None
                            else None
                        ),
                        llm_calls_used=(
                            partial.llm_calls_used if partial is not None else None
                        ),
                        physical_attempts=(
                            partial.physical_attempts if partial is not None else None
                        ),
                        retry_count=(
                            partial.retry_count if partial is not None else None
                        ),
                        fallback_count=(
                            partial.fallback_count if partial is not None else None
                        ),
                        cache_hits=(
                            partial.cache_hits if partial is not None else None
                        ),
                        nodes_visited=(
                            partial.nodes_visited if partial is not None else ()
                        ),
                        nodes_completed=(
                            partial.nodes_completed if partial is not None else ()
                        ),
                        failed_stage=(
                            partial.failed_stage if partial is not None else None
                        ),
                        failed_stage_latency_ms=(
                            partial.failed_stage_latency_ms
                            if partial is not None
                            else None
                        ),
                        quarantined_chunk_ids=(
                            partial.quarantined_chunk_ids if partial is not None else ()
                        ),
                        selected_chunk_ids=(
                            partial.selected_chunk_ids if partial is not None else None
                        ),
                        submitted_to_generation=(
                            partial.submitted_to_generation
                            if partial is not None
                            else None
                        ),
                        query_rewrite_count=(
                            partial.query_rewrite_count if partial is not None else None
                        ),
                        query_rewrites_started=(
                            partial.query_rewrites_started
                            if partial is not None
                            else None
                        ),
                        retrieval_attempt_count=(
                            partial.retrieval_attempt_count
                            if partial is not None
                            else None
                        ),
                        retrieval_attempts_started=(
                            partial.retrieval_attempts_started
                            if partial is not None
                            else None
                        ),
                        assessment_outcomes=(
                            partial.assessment_outcomes if partial is not None else ()
                        ),
                        termination_reason=(
                            partial.termination_reason if partial is not None else None
                        ),
                        stage_latencies_ms=(
                            partial.stage_latencies_ms if partial is not None else None
                        ),
                        intent_routing_strategy=(
                            partial.intent_routing_strategy
                            if partial is not None
                            else None
                        ),
                        llm_classification_invoked=(
                            partial.llm_classification_invoked
                            if partial is not None
                            else None
                        ),
                        intent_routing_reason=(
                            partial.intent_routing_reason
                            if partial is not None
                            else None
                        ),
                        guardrail_engine=(
                            partial.guardrail_engine if partial is not None else None
                        ),
                        guardrail_stages_executed=(
                            partial.guardrail_stages_executed
                            if partial is not None
                            else None
                        ),
                        guardrail_decisions=(
                            partial.guardrail_decisions if partial is not None else None
                        ),
                        quarantined_chunk_count=(
                            partial.quarantined_chunk_count
                            if partial is not None
                            else None
                        ),
                        security_latency_ms=(
                            partial.security_latency_ms if partial is not None else None
                        ),
                        guardrail_failed_stage=(
                            partial.guardrail_failed_stage
                            if partial is not None
                            else None
                        ),
                        guardrail_failure_reason=(
                            partial.guardrail_failure_reason
                            if partial is not None
                            else None
                        ),
                        guardrail_llm_calls_used=(
                            partial.guardrail_llm_calls_used
                            if partial is not None
                            else None
                        ),
                        configured_retrieval_strategy=(
                            partial.configured_retrieval_strategy
                            if partial is not None
                            else None
                        ),
                        executed_retrieval_strategy=(
                            partial.executed_retrieval_strategy
                            if partial is not None
                            else None
                        ),
                        retrieval_score_type=(
                            partial.retrieval_score_type
                            if partial is not None
                            else None
                        ),
                        dense_candidate_count=(
                            partial.dense_candidate_count
                            if partial is not None
                            else None
                        ),
                        lexical_candidate_count=(
                            partial.lexical_candidate_count
                            if partial is not None
                            else None
                        ),
                        fused_candidate_count=(
                            partial.fused_candidate_count
                            if partial is not None
                            else None
                        ),
                        dense_retrieval_latency_ms=(
                            partial.dense_retrieval_latency_ms
                            if partial is not None
                            else None
                        ),
                        lexical_retrieval_latency_ms=(
                            partial.lexical_retrieval_latency_ms
                            if partial is not None
                            else None
                        ),
                        fusion_latency_ms=(
                            partial.fusion_latency_ms if partial is not None else None
                        ),
                        retrieval_fallback_reason=(
                            partial.retrieval_fallback_reason
                            if partial is not None
                            else None
                        ),
                        lexical_index_fingerprint=(
                            partial.lexical_index_fingerprint
                            if partial is not None
                            else None
                        ),
                        failure_category=category,
                        failure_diagnostic=diag,
                    )
                except Exception:
                    logger.warning(
                        "partial_telemetry_record_fallback",
                        question_id=q.question_id,
                        system_id=system.system_id,
                    )
                    failed_record = QuestionEvaluationRecord(
                        question_id=q.question_id,
                        question=q.question,
                        system_id=system.system_id,
                        split=dataset.split,
                        status=status,
                        failure_category=category,
                        failure_diagnostic=diag,
                    )
                records.append(failed_record)
                if should_halt:
                    halted_reason = f"halted_after_{category}"

        unattempted_count = len(selected) - attempted_count
        completed_at = datetime.now(UTC)

        logger.info(
            "evaluation_run_completed",
            system_id=system.system_id,
            split=dataset.split,
            selected_count=len(selected),
            attempted_count=attempted_count,
            completed_count=completed_count,
            failed_count=failed_count,
            unattempted_count=unattempted_count,
        )

        return EvaluationRunResult(
            system_id=system.system_id,
            split=dataset.split,
            dataset_sha256=effective_sha,
            corpus_name=dataset.corpus_name,
            source_hashes_sha256=dict(dataset.source_hashes_sha256),
            config_snapshot=_build_config_snapshot(
                self._settings,
                allow_live_api=self._allow_live_api,
                system_id=system.system_id,
            ),
            started_at=started_at,
            completed_at=completed_at,
            total_dataset_questions=(
                total_dataset_questions
                if total_dataset_questions is not None
                else len(dataset.questions)
            ),
            attempted_count=attempted_count,
            completed_count=completed_count,
            failed_count=failed_count,
            unattempted_count=unattempted_count,
            records=tuple(records),
        )
