"""End-to-end Phase 5 System B orchestration (retrieval + FlashRank + generation)."""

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
from src.retrieval.reranker import FlashRankReranker
from src.retrieval.retriever import PineconeRetriever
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
        retriever: PineconeRetriever | None = None,
        reranker: FlashRankReranker | None = None,
        gateway_client: DirectGeminiGatewayClient | PortkeyGatewayClient | None = None,
        generator: BaselineGenerator | None = None,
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
            self._retriever = PineconeRetriever(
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
        eff_cand_k = (
            candidate_top_k
            if candidate_top_k is not None
            else self._settings.reranker_candidate_top_k
        )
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

        try:
            with bind_telemetry(tracker):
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

                tracker.mark_rerank_started()
                rerank_out = self._reranker.rerank(
                    normalized_question,
                    retrieval_result.chunks,
                    top_k=eff_top_k,
                    deadline=deadline,
                )
                rerank_ms = rerank_out.duration_ms
                reranked_retrieval = retrieval_result.model_copy(
                    update={
                        "chunks": rerank_out.chunks,
                        "top_k": eff_top_k,
                    }
                )
                retrieval_result = reranked_retrieval
                tracker.mark_rerank_completed(rerank_out.chunks, rerank_ms)

                if self._clock() > deadline:
                    tracker.mark_generation_started()
                    raise GatewayTimeoutError(
                        "Request deadline exceeded after reranking before generation"
                    )

                tracker.mark_generation_started()
                answer_result = self._generator.generate(
                    reranked_retrieval,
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
                    namespaces_queried=reranked_retrieval.namespaces_queried,
                    per_namespace_counts=reranked_retrieval.per_namespace_counts,
                    retrieved_chunks=len(reranked_retrieval.chunks),
                    omitted_context_chunks=answer_result.omitted_context_chunks,
                    retrieval_latency_ms=reranked_retrieval.duration_ms,
                    rerank_latency_ms=rerank_ms,
                    reranker_model_name=rerank_out.reranker_model_name,
                    generation_latency_ms=answer_result.latency_ms,
                    total_latency_ms=total_ms,
                    model=answer_result.model,
                    provider=answer_result.provider,
                    token_usage=answer_result.token_usage,
                    llm_calls_used=self._gateway.calls_used,
                    retrieved_chunk_records=reranked_retrieval.chunks,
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
