"""System-agnostic evaluation runner and System A baseline adapter."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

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
)
from src.ingestion.models import VectorStoreAuthError
from src.logging import get_logger
from src.retrieval.models import RerankerError, RetrievalError, VectorQueryError

logger = get_logger(__name__)


@runtime_checkable
class EvaluatedSystem(Protocol):
    """Protocol implemented by System A, B, and C adapters for evaluation."""

    system_id: SystemId

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Execute the system on a single raw question string."""
        ...


def _map_baseline_result(result: BaselineRAGResult) -> SystemEvaluationOutput:
    supplied_ids = {c.vector_id for c in result.citations}
    chunk_records = tuple(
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
            supplied_to_llm=ch.vector_id in supplied_ids,
        )
        for ch in result.retrieved_chunk_records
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
        self._service = service or BaselineRAGService(
            settings,
            allow_live_api=allow_live_api,
        )

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Pass only the raw question string to BaselineRAGService."""
        result = self._service.ask(question)
        return _map_baseline_result(result)

    def consume_last_partial_telemetry(
        self,
    ) -> (
        tuple[
            tuple[EvaluatedChunkRecord, ...],
            float | None,
            int | None,
        ]
        | None
    ):
        """Extract partial retrieval/call telemetry after a failed ask() call."""
        consume = getattr(self._service, "consume_last_partial_telemetry", None)
        if not callable(consume):
            return None
        partial = consume()
        if partial is None:
            return None
        chunks: tuple[EvaluatedChunkRecord, ...] = ()
        retrieval_ms: float | None = None
        if partial.retrieval_result is not None:
            retrieval_ms = partial.retrieval_result.duration_ms
            chunks = tuple(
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
                    supplied_to_llm=False,
                )
                for ch in partial.retrieval_result.chunks
            )
        return chunks, retrieval_ms, partial.llm_calls_attempted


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
        self._service = service or FlashRankRAGService(
            settings,
            allow_live_api=allow_live_api,
            allow_reranker_download=allow_reranker_download,
        )

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Pass only the raw question string to FlashRankRAGService."""
        result = self._service.ask(question)
        return _map_baseline_result(result)

    def consume_last_partial_telemetry(
        self,
    ) -> (
        tuple[
            tuple[EvaluatedChunkRecord, ...],
            float | None,
            float | None,
            int | None,
        ]
        | None
    ):
        """Extract partial retrieval/rerank/call telemetry after a failed ask()."""
        consume = getattr(self._service, "consume_last_partial_telemetry", None)
        if not callable(consume):
            return None
        partial = consume()
        if partial is None:
            return None
        chunks: tuple[EvaluatedChunkRecord, ...] = ()
        retrieval_ms: float | None = None
        if partial.retrieval_result is not None:
            retrieval_ms = partial.retrieval_result.duration_ms
            chunks = tuple(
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
                    supplied_to_llm=False,
                )
                for ch in partial.retrieval_result.chunks
            )
        return (
            chunks,
            retrieval_ms,
            partial.rerank_latency_ms,
            partial.llm_calls_attempted,
        )


def _map_agentic_result(result: AgenticRAGResult) -> SystemEvaluationOutput:
    supplied_ids = {c.vector_id for c in result.citations}
    chunk_records = tuple(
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
            supplied_to_llm=ch.vector_id in supplied_ids,
        )
        for ch in result.retrieved_chunk_records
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
        self._service = service or AgenticRAGService(
            settings,
            allow_live_api=allow_live_api,
            allow_reranker_download=allow_reranker_download,
        )

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        """Pass only the raw question string to AgenticRAGService."""
        result = self._service.ask(question)
        return _map_agentic_result(result)

    def consume_last_partial_telemetry(
        self,
    ) -> (
        tuple[
            tuple[EvaluatedChunkRecord, ...],
            float | None,
            float | None,
            int | None,
        ]
        | None
    ):
        """Extract partial retrieval/rerank/call telemetry after a failed ask()."""
        consume = getattr(self._service, "consume_last_partial_telemetry", None)
        if not callable(consume):
            return None
        partial = consume()
        if partial is None:
            return None
        chunks: tuple[EvaluatedChunkRecord, ...] = ()
        retrieval_ms: float | None = None
        if partial.retrieval_result is not None:
            retrieval_ms = partial.retrieval_result.duration_ms
            chunks = tuple(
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
                    supplied_to_llm=False,
                )
                for ch in partial.retrieval_result.chunks
            )
        return (
            chunks,
            retrieval_ms,
            partial.rerank_latency_ms,
            partial.llm_calls_attempted,
        )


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
            if pacer is not None:
                pacer.wait_for_slot()
            try:
                out = system.evaluate_question(q.question)
                completed_count += 1
                records.append(
                    QuestionEvaluationRecord(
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
                        total_latency_ms=out.total_latency_ms,
                        provider=out.provider,
                        model=out.model,
                        token_usage=out.token_usage,
                        llm_calls_used=out.llm_calls_used,
                        nodes_visited=out.nodes_visited,
                        query_rewrite_count=out.query_rewrite_count,
                        retrieval_attempt_count=out.retrieval_attempt_count,
                        assessment_outcomes=out.assessment_outcomes,
                        termination_reason=out.termination_reason,
                        stage_latencies_ms=out.stage_latencies_ms,
                    )
                )
            except Exception as exc:
                failed_count += 1
                status, category, diag, should_halt = _classify_exception(exc)
                partial_chunks: tuple[EvaluatedChunkRecord, ...] = ()
                partial_ret_ms: float | None = None
                partial_rerank_ms: float | None = None
                partial_calls: int | None = None
                consume = getattr(system, "consume_last_partial_telemetry", None)
                if callable(consume):
                    partial = consume()
                    if partial is not None:
                        if len(partial) == 4:
                            (
                                partial_chunks,
                                partial_ret_ms,
                                partial_rerank_ms,
                                partial_calls,
                            ) = partial
                        else:
                            partial_chunks, partial_ret_ms, partial_calls = partial
                records.append(
                    QuestionEvaluationRecord(
                        question_id=q.question_id,
                        question=q.question,
                        system_id=system.system_id,
                        split=dataset.split,
                        status=status,
                        retrieved_chunks=partial_chunks,
                        retrieval_latency_ms=partial_ret_ms,
                        rerank_latency_ms=partial_rerank_ms,
                        llm_calls_used=partial_calls,
                        failure_category=category,
                        failure_diagnostic=diag,
                    )
                )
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
