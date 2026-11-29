"""End-to-end Phase 3C Baseline RAG orchestration service."""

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
from src.retrieval.retriever import HybridRetriever, PineconeRetriever, build_retriever
from src.telemetry import (
    ExecutionTelemetrySnapshot,
    ExecutionTelemetryTracker,
    bind_telemetry,
)

logger = get_logger(__name__)

# Backward-compatible alias for callers referencing BaselinePartialTelemetry.
BaselinePartialTelemetry = ExecutionTelemetrySnapshot


class BaselineRAGService:
    """Orchestrates query retrieval, bounded context, and Portkey/Gemini generation."""

    def __init__(
        self,
        settings: Settings,
        *,
        retriever: PineconeRetriever | HybridRetriever | None = None,
        gateway_client: DirectGeminiGatewayClient | PortkeyGatewayClient | None = None,
        generator: BaselineGenerator | None = None,
        guardrails: GuardrailsService | None = None,
        observability: ObservabilityManager | None = None,
        allow_live_api: bool = False,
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
        top_k: int | None = None,
        timeout_seconds: float | None = None,
    ) -> BaselineRAGResult:
        """Answer a user question under one shared monotonic deadline."""
        self._last_partial_telemetry = None
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        normalized_question = question.strip()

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

        request_id = self._observability.resolve_request_id()
        with self._observability.trace_stage(
            "system_a_baseline",
            request_id=request_id,
            system="system_a_baseline",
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

                    eff_top_k = (
                        top_k if top_k is not None else self._settings.retrieval_top_k
                    )
                    if self._settings.context_selection_strategy == "overlap_aware":
                        eff_per_ns = (
                            per_namespace_top_k
                            if per_namespace_top_k is not None
                            else max(
                                self._settings.retrieval_per_namespace_top_k,
                                self._settings.context_candidate_pool_top_k,
                            )
                        )
                        retrieve_top_k: int | None = min(
                            eff_per_ns,
                            max(
                                eff_top_k,
                                self._settings.context_candidate_pool_top_k,
                            ),
                        )
                    else:
                        eff_per_ns = per_namespace_top_k
                        retrieve_top_k = top_k

                    tracker.mark_retrieval_started(start_time=start_time)
                    retrieval_result = self._retriever.retrieve(
                        normalized_question,
                        namespaces=namespaces,
                        per_namespace_top_k=eff_per_ns,
                        top_k=retrieve_top_k,
                        deadline=deadline,
                    )
                    tracker.mark_retrieval_completed(retrieval_result)

                    g_ret_t0 = time.perf_counter()
                    tracker.mark_retrieval_guardrail_started(start_time=start_time)
                    safe_chunks, ret_decision = self._guardrails.check_retrieval(
                        retrieval_result.chunks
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
                            namespaces_queried=retrieval_result.namespaces_queried,
                            per_namespace_counts=retrieval_result.per_namespace_counts,
                            retrieved_chunks=0,
                            omitted_context_chunks=0,
                            retrieval_latency_ms=retrieval_result.duration_ms,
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
                    safe_retrieval = retrieval_result.model_copy(
                        update={"chunks": selection.selected_chunks}
                    )
                    now = self._clock()
                    if now > deadline:
                        tracker.mark_generation_started(start_time=now)
                        raise GatewayTimeoutError(
                            "Request deadline exceeded after retrieval "
                            "before generation"
                        )

                    tracker.mark_generation_started(start_time=now)
                    answer_result = self._generator.generate(
                        safe_retrieval,
                        deadline=deadline,
                    )
                    tracker.complete_operation("generation", answer_result.latency_ms)

                    g_out_t0 = time.perf_counter()
                    tracker.enter_operation("output_guardrail", start_time=now)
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
            "baseline_rag_completed",
            status=answer_result.status,
            retrieved_chunks=len(retrieval_result.chunks),
            omitted_context_chunks=answer_result.omitted_context_chunks,
            used_citation_count=len(answer_result.used_citation_ids),
            llm_calls_used=self._gateway.calls_used,
            total_latency_ms=total_ms,
        )
        return rag_result
