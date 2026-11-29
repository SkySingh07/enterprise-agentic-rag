"""End-to-end Phase 3C Baseline RAG orchestration service."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from config.settings import Settings
from src.baseline.generator import BaselineGenerator
from src.baseline.models import BaselineRAGResult
from src.gateway.client import (
    DirectGeminiGatewayClient,
    PortkeyGatewayClient,
    build_gateway_client,
)
from src.gateway.models import GatewayTimeoutError
from src.ingestion.embedder import SentenceTransformerEmbedder
from src.ingestion.tokenizer import HuggingFaceFastTokenizer
from src.logging import get_logger
from src.retrieval.models import RetrievalResult
from src.retrieval.retriever import PineconeRetriever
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
        retriever: PineconeRetriever | None = None,
        gateway_client: DirectGeminiGatewayClient | PortkeyGatewayClient | None = None,
        generator: BaselineGenerator | None = None,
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
            self._retriever = PineconeRetriever(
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

        try:
            with bind_telemetry(tracker):
                tracker.mark_retrieval_started(start_time=start_time)
                retrieval_result = self._retriever.retrieve(
                    normalized_question,
                    namespaces=namespaces,
                    per_namespace_top_k=per_namespace_top_k,
                    top_k=top_k,
                    deadline=deadline,
                )
                tracker.mark_retrieval_completed(retrieval_result)

                now = self._clock()
                if now > deadline:
                    tracker.mark_generation_started(start_time=now)
                    raise GatewayTimeoutError(
                        "Request deadline exceeded after retrieval before generation"
                    )

                tracker.mark_generation_started(start_time=now)
                answer_result = self._generator.generate(
                    retrieval_result,
                    deadline=deadline,
                )
                tracker.complete_operation("generation", answer_result.latency_ms)

                tracker.enter_operation("result_validation")
                total_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
                rag_result = BaselineRAGResult(
                    question=normalized_question,
                    status=answer_result.status,
                    answer_text=answer_result.answer_text,
                    citations=answer_result.citations,
                    used_citation_ids=answer_result.used_citation_ids,
                    namespaces_queried=retrieval_result.namespaces_queried,
                    per_namespace_counts=retrieval_result.per_namespace_counts,
                    retrieved_chunks=len(retrieval_result.chunks),
                    omitted_context_chunks=answer_result.omitted_context_chunks,
                    retrieval_latency_ms=retrieval_result.duration_ms,
                    generation_latency_ms=answer_result.latency_ms,
                    total_latency_ms=total_ms,
                    model=answer_result.model,
                    provider=answer_result.provider,
                    token_usage=answer_result.token_usage,
                    llm_calls_used=self._gateway.calls_used,
                    retrieved_chunk_records=retrieval_result.chunks,
                    supplied_context_text=answer_result.supplied_context_text,
                )
                tracker.complete_operation("result_validation")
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
                self._last_partial_telemetry = tracker.snapshot()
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
