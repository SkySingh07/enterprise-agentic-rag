"""End-to-end Phase 5 System B orchestration (retrieval + FlashRank + generation)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from config.settings import Settings
from src.baseline.context import select_context_chunks
from src.baseline.generator import BaselineGenerator
from src.baseline.models import BaselineRAGResult
from src.gateway.client import (
    DirectGeminiGatewayClient,
    PortkeyGatewayClient,
    build_gateway_client,
)
from src.gateway.models import GatewayTimeoutError
from src.guardrails.service import GuardrailsService
from src.ingestion.embedder import SentenceTransformerEmbedder
from src.ingestion.tokenizer import HuggingFaceFastTokenizer
from src.logging import get_logger
from src.observability import ObservabilityManager
from src.retrieval.models import RetrievalResult
from src.retrieval.reranker import FlashRankReranker
from src.retrieval.retriever import HybridRetriever, PineconeRetriever, build_retriever
from src.telemetry import (
    ExecutionTelemetrySnapshot,
    ExecutionTelemetryTracker,
    bind_telemetry,
)

logger = get_logger(__name__)


class FlashRankRAGService:
    """System B: dense retrieval -> FlashRank reranking -> grounded generation."""

    def __init__(
        self,
        settings: Settings,
        *,
        retriever: PineconeRetriever | HybridRetriever | None = None,
        reranker: FlashRankReranker | None = None,
        gateway_client: DirectGeminiGatewayClient | PortkeyGatewayClient | None = None,
        generator: BaselineGenerator | None = None,
        guardrails: GuardrailsService | None = None,
        observability: ObservabilityManager | None = None,
        allow_live_api: bool = False,
        allow_reranker_download: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock

        if retriever is not None:
            self._retriever = retriever
        else:
            tokenizer = HuggingFaceFastTokenizer(
                model_name=settings.embedding_model_name,
                allow_download=False,
            )
            embedder = SentenceTransformerEmbedder(
                model_name=settings.embedding_model_name,
                allow_download=False,
            )
            self._retriever = build_retriever(
                settings,
                tokenizer=tokenizer,
                embedder=embedder,
                allow_live_api=allow_live_api,
                clock=clock,
            )

        self._reranker = reranker or FlashRankReranker(
            settings,
            allow_download=allow_reranker_download,
            clock=clock,
        )
        self._owns_gateway = gateway_client is None
        self._gateway = gateway_client or build_gateway_client(
            settings,
            allow_live_api=allow_live_api,
            clock=clock,
        )
        self._generator = generator or BaselineGenerator(
            settings,
            gateway_client=self._gateway,
            allow_live_api=allow_live_api,
            clock=clock,
        )
        self._guardrails = guardrails or GuardrailsService(settings)
        self._observability = observability or ObservabilityManager(settings)
        self._last_partial_telemetry: ExecutionTelemetrySnapshot | None = None

    def close(self) -> None:
        """Close owned gateway transport resources; never close injected ones."""
        if self._owns_gateway:
            close_fn = getattr(self._gateway, "close", None)
            if callable(close_fn):
                close_fn()

    def consume_last_partial_telemetry(self) -> ExecutionTelemetrySnapshot | None:
        """Return and clear partial telemetry from the most recent ask() call."""
        telemetry = self._last_partial_telemetry
        self._last_partial_telemetry = None
        return telemetry

    def ask(
        self,
        question: str,
        *,
        namespaces: Sequence[str] | None = None,
        per_namespace_top_k: int | None = None,
        candidate_top_k: int | None = None,
        top_k: int | None = None,
        timeout_seconds: float | None = None,
    ) -> BaselineRAGResult:
        """Answer a user question with FlashRank reranking under one shared deadline."""
        self._last_partial_telemetry = None
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        normalized_question = question.strip()

        eff_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        default_cand_k = (
            max(
                self._settings.reranker_candidate_top_k,
                self._settings.context_candidate_pool_top_k,
            )
            if self._settings.context_selection_strategy == "overlap_aware"
            else self._settings.reranker_candidate_top_k
        )
        eff_cand_k = candidate_top_k if candidate_top_k is not None else default_cand_k
        if eff_top_k < 1 or eff_cand_k < 1:
            raise ValueError("top_k and candidate_top_k must be positive")
        if eff_cand_k < eff_top_k:
            raise ValueError("candidate_top_k must be >= top_k")

        eff_per_ns = (
            per_namespace_top_k
            if per_namespace_top_k is not None
            else max(self._settings.retrieval_per_namespace_top_k, eff_cand_k)
        )
        if eff_per_ns < eff_cand_k:
            raise ValueError("per_namespace_top_k must be >= candidate_top_k")

        effective_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self._settings.request_timeout_seconds)
        )
        if effective_timeout <= 0.0:
            raise ValueError("timeout_seconds must be positive")

        self._gateway.reset_budget()
        start_time = self._clock()
        deadline = start_time + effective_timeout
        tracker = ExecutionTelemetryTracker(clock=self._clock, start_time=start_time)
        retrieval_result: RetrievalResult | None = None
        rerank_ms: float | None = None

        request_id = self._observability.resolve_request_id()
        with self._observability.trace_stage(
            "system_b_flashrank",
            request_id=request_id,
            system="system_b_flashrank",
        ) as span_state:
            try:
                with bind_telemetry(tracker):
                    g_in_t0 = time.perf_counter()
                    tracker.enter_operation("input_guardrail", start_time=start_time)
                    in_decision = self._guardrails.check_input(normalized_question)
                    g_in_ms = round(max(0.0, time.perf_counter() - g_in_t0) * 1000.0, 2)
                    tracker.complete_operation("input_guardrail", g_in_ms)
                    tracker.record_guardrail_decision(in_decision, latency_ms=g_in_ms)
                    if not in_decision.allowed:
                        tracker.mark_generation_skipped()
                        tracker.set_termination_reason("guardrail_input_blocked")
                        total_ms = round(
                            max(0.0, self._clock() - start_time) * 1000.0, 2
                        )
                        return BaselineRAGResult(
                            question=normalized_question,
                            status="insufficient_context",
                            answer_text="Request blocked by input security guardrail.",
                            citations=(),
                            used_citation_ids=(),
                            namespaces_queried=(),
                            per_namespace_counts={},
                            retrieved_chunks=0,
                            omitted_context_chunks=0,
                            retrieval_latency_ms=0.0,
                            rerank_latency_ms=0.0,
                            reranker_model_name=None,
                            generation_latency_ms=0.0,
                            total_latency_ms=total_ms,
                            model=self._settings.llm_model,
                            provider=self._settings.llm_provider,
                            llm_calls_used=0,
                            retrieved_chunk_records=(),
                            supplied_context_text="",
                            guardrail_decisions=(in_decision,),
                            termination_reason="guardrail_input_blocked",
                        )

                    tracker.mark_retrieval_started()
                    retrieval_result = self._retriever.retrieve(
                        normalized_question,
                        namespaces=namespaces,
                        per_namespace_top_k=eff_per_ns,
                        top_k=eff_cand_k,
                        deadline=deadline,
                    )
                    tracker.mark_retrieval_completed(retrieval_result)

                    if self._clock() > deadline:
                        tracker.mark_rerank_started()
                        raise GatewayTimeoutError(
                            "Request deadline exceeded after retrieval before reranking"
                        )

                    rerank_top_k = (
                        eff_cand_k
                        if self._settings.context_selection_strategy == "overlap_aware"
                        else eff_top_k
                    )
                    tracker.mark_rerank_started()
                    rerank_out = self._reranker.rerank(
                        normalized_question,
                        retrieval_result.chunks,
                        top_k=rerank_top_k,
                        deadline=deadline,
                    )
                    rerank_ms = rerank_out.duration_ms
                    reranked_retrieval = retrieval_result.model_copy(
                        update={
                            "chunks": rerank_out.chunks,
                            "top_k": rerank_top_k,
                        }
                    )
                    retrieval_result = reranked_retrieval
                    tracker.mark_rerank_completed(rerank_out.chunks, rerank_ms)

                    g_ret_t0 = time.perf_counter()
                    tracker.mark_retrieval_guardrail_started(start_time=start_time)
                    safe_chunks, ret_decision = self._guardrails.check_retrieval(
                        reranked_retrieval.chunks
                    )
                    g_ret_ms = round(
                        max(0.0, time.perf_counter() - g_ret_t0) * 1000.0, 2
                    )
                    tracker.mark_retrieval_guardrail_completed(
                        safe_chunks,
                        ret_decision.quarantined_chunk_ids,
                        duration_ms=g_ret_ms,
                    )
                    tracker.record_guardrail_decision(ret_decision, latency_ms=g_ret_ms)
                    if not safe_chunks:
                        term_reason = (
                            "all_chunks_quarantined"
                            if ret_decision.quarantined_chunk_ids
                            else "empty_retrieval"
                        )
                        tracker.mark_generation_skipped()
                        tracker.set_termination_reason(term_reason)
                        total_ms = round(
                            max(0.0, self._clock() - start_time) * 1000.0, 2
                        )
                        return BaselineRAGResult(
                            question=normalized_question,
                            status="insufficient_context",
                            answer_text=(
                                "Insufficient safe context was retrieved to answer "
                                "this question."
                            ),
                            citations=(),
                            used_citation_ids=(),
                            namespaces_queried=reranked_retrieval.namespaces_queried,
                            per_namespace_counts=reranked_retrieval.per_namespace_counts,
                            retrieved_chunks=0,
                            omitted_context_chunks=0,
                            retrieval_latency_ms=reranked_retrieval.duration_ms,
                            rerank_latency_ms=rerank_ms,
                            reranker_model_name=rerank_out.reranker_model_name,
                            generation_latency_ms=0.0,
                            total_latency_ms=total_ms,
                            model=self._settings.llm_model,
                            provider=self._settings.llm_provider,
                            llm_calls_used=self._gateway.calls_used,
                            retrieved_chunk_records=(),
                            supplied_context_text="",
                            guardrail_decisions=(in_decision, ret_decision),
                            termination_reason=term_reason,
                        )

                    selection = select_context_chunks(
                        safe_chunks,
                        strategy=self._settings.context_selection_strategy,
                        max_chunks=eff_top_k,
                        max_context_chars=self._settings.max_context_chars,
                        overlap_threshold=self._settings.context_overlap_threshold,
                    )
                    tracker.record_context_selection(
                        strategy=selection.strategy,
                        overlap_threshold=selection.overlap_threshold,
                        excluded_redundant_ids=selection.excluded_redundant_chunk_ids,
                        latency_ms=selection.selection_latency_ms,
                        redundancy_ratio=selection.redundancy_ratio,
                    )
                    safe_retrieval = reranked_retrieval.model_copy(
                        update={
                            "chunks": selection.selected_chunks,
                            "top_k": eff_top_k,
                        }
                    )
                    if self._clock() > deadline:
                        tracker.mark_generation_started()
                        raise GatewayTimeoutError(
                            "Request deadline exceeded after reranking "
                            "before generation"
                        )

                    tracker.mark_generation_started()
                    answer_result = self._generator.generate(
                        safe_retrieval,
                        deadline=deadline,
                    )
                    tracker.complete_operation("generation", answer_result.latency_ms)

                    g_out_t0 = time.perf_counter()
                    tracker.enter_operation("output_guardrail")
                    out_decision = self._guardrails.check_output(
                        answer_result.answer_text
                    )
                    g_out_ms = round(
                        max(0.0, time.perf_counter() - g_out_t0) * 1000.0, 2
                    )
                    tracker.complete_operation("output_guardrail", g_out_ms)
                    tracker.record_guardrail_decision(out_decision, latency_ms=g_out_ms)
                    decisions = (in_decision, ret_decision, out_decision)

                    tracker.enter_operation("result_validation")
                    total_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
                    if not out_decision.allowed:
                        tracker.set_termination_reason("guardrail_output_blocked")
                        rag_result = BaselineRAGResult(
                            question=normalized_question,
                            status="insufficient_context",
                            answer_text=(
                                "Response blocked by output security guardrail."
                            ),
                            citations=(),
                            used_citation_ids=(),
                            namespaces_queried=safe_retrieval.namespaces_queried,
                            per_namespace_counts=safe_retrieval.per_namespace_counts,
                            retrieved_chunks=len(safe_retrieval.chunks),
                            omitted_context_chunks=answer_result.omitted_context_chunks,
                            retrieval_latency_ms=safe_retrieval.duration_ms,
                            rerank_latency_ms=rerank_ms,
                            reranker_model_name=rerank_out.reranker_model_name,
                            generation_latency_ms=answer_result.latency_ms,
                            total_latency_ms=total_ms,
                            model=answer_result.model,
                            provider=answer_result.provider,
                            token_usage=answer_result.token_usage,
                            llm_calls_used=self._gateway.calls_used,
                            retrieved_chunk_records=safe_retrieval.chunks,
                            supplied_context_text="",
                            guardrail_decisions=decisions,
                            termination_reason="guardrail_output_blocked",
                        )
                    else:
                        term_reason = (
                            "answered"
                            if answer_result.status == "answered"
                            else "generator_insufficient_context"
                        )
                        tracker.set_termination_reason(term_reason)
                        rag_result = BaselineRAGResult(
                            question=normalized_question,
                            status=answer_result.status,
                            answer_text=answer_result.answer_text,
                            citations=answer_result.citations,
                            used_citation_ids=answer_result.used_citation_ids,
                            namespaces_queried=safe_retrieval.namespaces_queried,
                            per_namespace_counts=safe_retrieval.per_namespace_counts,
                            retrieved_chunks=len(safe_retrieval.chunks),
                            omitted_context_chunks=answer_result.omitted_context_chunks,
                            retrieval_latency_ms=safe_retrieval.duration_ms,
                            rerank_latency_ms=rerank_ms,
                            reranker_model_name=rerank_out.reranker_model_name,
                            generation_latency_ms=answer_result.latency_ms,
                            total_latency_ms=total_ms,
                            model=answer_result.model,
                            provider=answer_result.provider,
                            token_usage=answer_result.token_usage,
                            llm_calls_used=self._gateway.calls_used,
                            retrieved_chunk_records=safe_retrieval.chunks,
                            supplied_context_text=answer_result.supplied_context_text,
                            guardrail_decisions=decisions,
                            termination_reason=term_reason,
                        )
                    tracker.complete_operation("result_validation")
                span_state["status"] = rag_result.status
                span_state["llm_calls_used"] = self._gateway.calls_used
            except Exception:
                try:
                    tracker.mark_failed()
                except Exception as tel_exc:
                    logger.warning(
                        "telemetry_mark_failed_error",
                        error_class=type(tel_exc).__name__,
                    )
                raise
            finally:
                try:
                    tracker.sync_gateway_counters(self._gateway)
                    snap = tracker.snapshot()
                    self._last_partial_telemetry = snap
                    self._observability.emit_telemetry_children(
                        snap, request_id=request_id
                    )
                except Exception as tel_exc:
                    logger.warning(
                        "telemetry_finalization_failed",
                        error_class=type(tel_exc).__name__,
                    )

        logger.info(
            "flashrank_rag_completed",
            status=answer_result.status,
            reranker_model=rerank_out.reranker_model_name,
            candidate_count=rerank_out.candidate_count,
            retrieved_chunks=len(reranked_retrieval.chunks),
            omitted_context_chunks=answer_result.omitted_context_chunks,
            used_citation_count=len(answer_result.used_citation_ids),
            llm_calls_used=self._gateway.calls_used,
            rerank_latency_ms=rerank_ms,
            total_latency_ms=total_ms,
        )
        return rag_result
