"""Phase 6 LangGraph Agentic RAG orchestration service (System C)."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph

from config.settings import Settings
from src.agent.intent_router import evaluate_fast_intent_route
from src.agent.models import (
    AgentExecutionError,
    AgentGraphState,
    AgenticRAGResult,
    ContextAssessmentOutput,
    QueryRewriteOutput,
    QuestionAnalysisOutput,
)
from src.agent.prompts import (
    build_chunk_alias_map,
    build_context_assessment_messages,
    build_query_rewrite_messages,
    build_question_analysis_messages,
    parse_structured_output,
)
from src.baseline.context import select_context_chunks
from src.baseline.generator import BaselineGenerator
from src.gateway.client import (
    DirectGeminiGatewayClient,
    PortkeyGatewayClient,
    build_gateway_client,
)
from src.gateway.models import GatewayResponse, GatewayTimeoutError, TokenUsage
from src.guardrails.service import GuardrailsService
from src.ingestion.embedder import SentenceTransformerEmbedder
from src.ingestion.tokenizer import HuggingFaceFastTokenizer
from src.logging import get_logger
from src.observability import ObservabilityManager
from src.retrieval.models import RetrievalResult, RetrievedChunk
from src.retrieval.reranker import FlashRankReranker
from src.retrieval.retriever import HybridRetriever, PineconeRetriever, build_retriever
from src.telemetry import (
    ExecutionTelemetrySnapshot,
    ExecutionTelemetryTracker,
    bind_telemetry,
    get_active_telemetry,
)

logger = get_logger(__name__)

_DEFAULT_INSUFFICIENT_TEXT = (
    "Insufficient context was retrieved to answer this question."
)
_LANGGRAPH_RECURSION_LIMIT = 20
_ASSESSMENT_ATTEMPT_TIMEOUT_SECONDS = 10.0
_ASSESSMENT_GENERATION_RESERVE_SECONDS = 8.0
_MIN_REWRITE_CYCLE_OVERHEAD_SECONDS = 2.0
_ASSESSMENT_MAX_OUTPUT_TOKENS = 256


@dataclass(frozen=True)
class _RequestRetrievalParams:
    namespaces: Sequence[str] | None
    per_namespace_top_k: int | None
    candidate_top_k: int
    top_k: int
    request_timeout_seconds: float | None = None


_REQUEST_PARAMS: ContextVar[_RequestRetrievalParams | None] = ContextVar(
    "agentic_request_params",
    default=None,
)


def _add_tokens(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    def _sum_opt(x: int | None, y: int | None) -> int | None:
        if x is None and y is None:
            return None
        return (x or 0) + (y or 0)

    return TokenUsage(
        prompt_tokens=_sum_opt(a.prompt_tokens, b.prompt_tokens),
        completion_tokens=_sum_opt(a.completion_tokens, b.completion_tokens),
        total_tokens=_sum_opt(a.total_tokens, b.total_tokens),
    )


def _merge_candidates(
    existing: dict[str, RetrievedChunk],
    incoming: Sequence[RetrievedChunk],
) -> dict[str, RetrievedChunk]:
    """Merge and deduplicate retrieved candidates by vector_id."""
    merged = dict(existing)
    for ch in incoming:
        prev = merged.get(ch.vector_id)
        if prev is None or ch.score > prev.score:
            merged[ch.vector_id] = ch
    return merged


class AgenticRAGService:
    """System C: LangGraph stateful retrieval, grading, rewrite, and generation."""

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
        self._observability = observability or ObservabilityManager(
            settings, clock=clock
        )
        self._last_partial_telemetry: ExecutionTelemetrySnapshot | None = None
        self._graph = self._compile_graph()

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

    def _call_gateway(
        self,
        messages: Sequence[dict[str, str]],
        *,
        deadline: float,
        max_tokens: int | None = None,
        attempt_timeout_seconds: float | None = None,
        max_retries_override: int | None = None,
    ) -> GatewayResponse:
        if self._clock() > deadline:
            raise GatewayTimeoutError("Request deadline exceeded before agent LLM call")
        telemetry = get_active_telemetry()
        extra_kwargs: dict[str, Any] = {}
        if (
            max_tokens is not None
            or attempt_timeout_seconds is not None
            or max_retries_override is not None
        ):
            sig = inspect.signature(self._gateway.create_chat_completion)
            if max_tokens is not None and "max_tokens" in sig.parameters:
                extra_kwargs["max_tokens"] = max_tokens
            if (
                attempt_timeout_seconds is not None
                and "attempt_timeout_seconds" in sig.parameters
            ):
                extra_kwargs["attempt_timeout_seconds"] = attempt_timeout_seconds
            if (
                max_retries_override is not None
                and "max_retries_override" in sig.parameters
            ):
                extra_kwargs["max_retries_override"] = max_retries_override
        try:
            resp = self._gateway.create_chat_completion(
                messages=messages,
                deadline=deadline,
                **extra_kwargs,
            )
        except Exception as exc:
            if telemetry is not None:
                telemetry.record_gateway_call_failed(exc)
            raise
        if telemetry is not None:
            telemetry.record_gateway_response(
                token_usage=resp.token_usage,
                model=resp.model,
                provider=resp.provider,
                cache_hit=bool(getattr(resp, "cache_hit", False)),
                retry_count=getattr(resp, "retry_count", 0),
                fallback_used=getattr(resp, "fallback_used", False),
                backoff_latency_ms=getattr(resp, "backoff_latency_ms", 0.0),
                pacing_latency_ms=getattr(resp, "pacing_latency_ms", 0.0),
            )
        return resp

    def _get_request_params(self) -> _RequestRetrievalParams:
        params = _REQUEST_PARAMS.get()
        if params is not None:
            return params
        return _RequestRetrievalParams(
            namespaces=None,
            per_namespace_top_k=None,
            candidate_top_k=self._settings.reranker_candidate_top_k,
            top_k=self._settings.retrieval_top_k,
        )

    def _has_sufficient_budget_for(
        self,
        state: AgentGraphState,
        *,
        min_logical: int,
        min_physical: int,
    ) -> bool:
        remaining_calls = state["max_logical_llm_calls"] - self._gateway.calls_used
        if remaining_calls < min_logical:
            return False
        remaining_phys = getattr(self._gateway, "remaining_physical_attempts", None)
        if isinstance(remaining_phys, int) and not isinstance(remaining_phys, bool):
            return remaining_phys >= min_physical
        return True

    def _generation_reserve_seconds(self) -> float:
        total_budget = self._get_request_params().request_timeout_seconds or float(
            self._settings.request_timeout_seconds
        )
        return min(_ASSESSMENT_GENERATION_RESERVE_SECONDS, total_budget * 0.3)

    def _min_remaining_for_rewrite(self) -> float:
        total_budget = self._get_request_params().request_timeout_seconds or float(
            self._settings.request_timeout_seconds
        )
        rewrite_overhead = min(_MIN_REWRITE_CYCLE_OVERHEAD_SECONDS, total_budget * 0.1)
        return self._generation_reserve_seconds() + rewrite_overhead

    def _node_analyze_question(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = self._clock()
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.enter_node("analyze_question")
        visited = state["nodes_visited"] + ("analyze_question",)
        if self._clock() > state["deadline"]:
            raise GatewayTimeoutError("Request deadline exceeded in analyze_question")

        g_in_t0 = self._clock()
        if telemetry is not None:
            telemetry.enter_operation("input_guardrail", start_time=g_in_t0)
        in_decision = self._guardrails.check_input(state["original_question"])
        g_in_ms = round(max(0.0, self._clock() - g_in_t0) * 1000.0, 2)
        if telemetry is not None:
            telemetry.complete_operation("input_guardrail", g_in_ms)
            telemetry.record_guardrail_decision(in_decision, latency_ms=g_in_ms)
        decisions = state["guardrail_decisions"] + (in_decision,)
        if not in_decision.allowed:
            dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
            if telemetry is not None:
                telemetry.record_intent_routing(
                    strategy="guardrail_blocked",
                    llm_invoked=False,
                    reason="guardrail_input_blocked",
                )
                telemetry.mark_generation_skipped()
                telemetry.set_termination_reason("guardrail_input_blocked")
                telemetry.complete_node("analyze_question", dur)
            return {
                "nodes_visited": visited,
                "guardrail_decisions": decisions,
                "question_classification": "off_topic",
                "intent_routing_strategy": "guardrail_blocked",
                "llm_classification_invoked": False,
                "intent_routing_reason": "guardrail_input_blocked",
                "answer_status": "refuse_off_topic",
                "clarification_or_refusal_text": (
                    "Request blocked by input security guardrail."
                ),
                "termination_reason": "guardrail_input_blocked",
            }

        if self._settings.agentic_fast_intent_routing_enabled:
            route_decision = evaluate_fast_intent_route(state["original_question"])
            if route_decision.route == "fast_path_in_domain":
                dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
                lat = dict(state["stage_latencies_ms"])
                lat["analyze_question"] = round(
                    lat.get("analyze_question", 0.0) + dur, 2
                )
                if telemetry is not None:
                    telemetry.record_intent_routing(
                        strategy="deterministic_fast_path",
                        llm_invoked=False,
                        reason=route_decision.reason,
                    )
                if not self._has_sufficient_budget_for(
                    state, min_logical=2, min_physical=2
                ):
                    if telemetry is not None:
                        telemetry.mark_generation_skipped()
                        telemetry.set_termination_reason(
                            "budget_exhausted_before_retrieval"
                        )
                        telemetry.complete_node("analyze_question", dur)
                    return {
                        "nodes_visited": visited,
                        "guardrail_decisions": decisions,
                        "question_classification": "in_domain",
                        "intent_routing_strategy": "deterministic_fast_path",
                        "llm_classification_invoked": False,
                        "intent_routing_reason": route_decision.reason,
                        "answer_status": "insufficient_context",
                        "termination_reason": "budget_exhausted_before_retrieval",
                        "stage_latencies_ms": lat,
                    }
                if telemetry is not None:
                    telemetry.complete_node("analyze_question", dur)
                return {
                    "nodes_visited": visited,
                    "guardrail_decisions": decisions,
                    "question_classification": "in_domain",
                    "intent_routing_strategy": "deterministic_fast_path",
                    "llm_classification_invoked": False,
                    "intent_routing_reason": route_decision.reason,
                    "stage_latencies_ms": lat,
                }
            routing_strategy = "llm_fallback"
            routing_reason = route_decision.reason
        else:
            routing_strategy = "llm_classification"
            routing_reason = "fast_routing_disabled"

        if not self._has_sufficient_budget_for(state, min_logical=1, min_physical=1):
            dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
            if telemetry is not None:
                telemetry.record_intent_routing(
                    strategy=routing_strategy,
                    llm_invoked=False,
                    reason="budget_exhausted_before_analysis",
                )
                telemetry.mark_generation_skipped()
                telemetry.set_termination_reason("budget_exhausted_before_analysis")
                telemetry.complete_node("analyze_question", dur)
            return {
                "nodes_visited": visited,
                "guardrail_decisions": decisions,
                "intent_routing_strategy": routing_strategy,
                "llm_classification_invoked": False,
                "intent_routing_reason": "budget_exhausted_before_analysis",
                "answer_status": "insufficient_context",
                "termination_reason": "budget_exhausted_before_analysis",
            }

        if telemetry is not None:
            telemetry.record_intent_routing(
                strategy=routing_strategy,
                llm_invoked=True,
                reason=routing_reason,
            )
        resp = self._call_gateway(
            build_question_analysis_messages(state["original_question"]),
            deadline=state["deadline"],
        )
        parsed = parse_structured_output(resp.content, QuestionAnalysisOutput)
        dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
        lat = dict(state["stage_latencies_ms"])
        lat["analyze_question"] = round(lat.get("analyze_question", 0.0) + dur, 2)
        updates: dict[str, Any] = {
            "nodes_visited": visited,
            "guardrail_decisions": decisions,
            "question_classification": parsed.intent,
            "intent_routing_strategy": routing_strategy,
            "llm_classification_invoked": True,
            "intent_routing_reason": routing_reason,
            "logical_llm_calls_used": self._gateway.calls_used,
            "token_usage": _add_tokens(state["token_usage"], resp.token_usage),
            "model": resp.model,
            "provider": resp.provider,
            "stage_latencies_ms": lat,
        }
        if parsed.intent == "ambiguous":
            updates["answer_status"] = "clarify"
            updates["clarification_or_refusal_text"] = parsed.message
            updates["termination_reason"] = "ambiguous_question"
            if telemetry is not None:
                telemetry.set_termination_reason("ambiguous_question")
        elif parsed.intent == "off_topic":
            updates["answer_status"] = "refuse_off_topic"
            updates["clarification_or_refusal_text"] = parsed.message
            updates["termination_reason"] = "off_topic_question"
            if telemetry is not None:
                telemetry.set_termination_reason("off_topic_question")
        elif not self._has_sufficient_budget_for(state, min_logical=2, min_physical=2):
            updates["answer_status"] = "insufficient_context"
            updates["termination_reason"] = "budget_exhausted_before_retrieval"
            if telemetry is not None:
                telemetry.mark_generation_skipped()
                telemetry.set_termination_reason("budget_exhausted_before_retrieval")
        if telemetry is not None:
            telemetry.complete_node("analyze_question", dur)
        return updates

    def _node_retrieve_and_rerank(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = self._clock()
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.enter_node("retrieve_and_rerank")
        visited = state["nodes_visited"] + ("retrieve_and_rerank",)
        if self._clock() > state["deadline"]:
            raise GatewayTimeoutError(
                "Request deadline exceeded in retrieve_and_rerank"
            )

        params = self._get_request_params()
        attempt = state["retrieval_attempt_count"] + 1
        if telemetry is not None:
            telemetry.mark_retrieval_started()
        retrieval_res = self._retriever.retrieve(
            state["active_query"],
            namespaces=params.namespaces,
            per_namespace_top_k=params.per_namespace_top_k,
            top_k=params.candidate_top_k,
            deadline=state["deadline"],
        )
        if telemetry is not None:
            telemetry.mark_retrieval_completed(retrieval_res)

        merged = _merge_candidates(
            state["accumulated_candidates"], retrieval_res.chunks
        )
        # Keep bounded deduplicated pool ordered by cosine score before reranking.
        bounded_pool = sorted(
            merged.values(),
            key=lambda ch: (-ch.score, ch.vector_id),
        )[: max(params.candidate_top_k * 2, params.top_k)]

        rerank_top_k = (
            max(params.top_k, params.candidate_top_k)
            if self._settings.context_selection_strategy == "overlap_aware"
            else params.top_k
        )
        if telemetry is not None:
            telemetry.mark_rerank_started()
        rerank_out = self._reranker.rerank(
            state["original_question"],
            bounded_pool,
            top_k=rerank_top_k,
            deadline=state["deadline"],
        )
        g_ret_t0 = self._clock()
        if telemetry is not None:
            telemetry.mark_rerank_completed(rerank_out.chunks, rerank_out.duration_ms)
            telemetry.mark_retrieval_guardrail_started()

        safe_chunks, ret_decision = self._guardrails.check_retrieval(rerank_out.chunks)
        g_ret_ms = round(max(0.0, self._clock() - g_ret_t0) * 1000.0, 2)

        selection = select_context_chunks(
            safe_chunks,
            strategy=self._settings.context_selection_strategy,
            max_chunks=params.top_k,
            max_context_chars=self._settings.max_context_chars,
            overlap_threshold=self._settings.context_overlap_threshold,
        )

        total_ret_ms = round(
            state["retrieval_latency_ms"] + retrieval_res.duration_ms, 2
        )
        total_rerank_ms = round(state["rerank_latency_ms"] + rerank_out.duration_ms, 2)
        if telemetry is not None:
            telemetry.mark_retrieval_guardrail_completed(
                safe_chunks,
                ret_decision.quarantined_chunk_ids,
            )
            telemetry.record_guardrail_decision(ret_decision, latency_ms=g_ret_ms)
            telemetry.record_context_selection(
                strategy=selection.strategy,
                overlap_threshold=selection.overlap_threshold,
                excluded_redundant_ids=selection.excluded_redundant_chunk_ids,
                latency_ms=selection.selection_latency_ms,
                redundancy_ratio=selection.redundancy_ratio,
            )

        dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
        lat = dict(state["stage_latencies_ms"])
        lat["retrieve_and_rerank"] = round(lat.get("retrieve_and_rerank", 0.0) + dur, 2)
        if telemetry is not None:
            telemetry.complete_node("retrieve_and_rerank", dur)
        return {
            "nodes_visited": visited,
            "guardrail_decisions": state["guardrail_decisions"] + (ret_decision,),
            "retrieval_attempt_count": attempt,
            "retrieved_candidates": retrieval_res.chunks,
            "accumulated_candidates": merged,
            "reranked_chunks": selection.selected_chunks,
            "selected_chunks": (),
            "context_assessment": None,
            "retrieval_latency_ms": total_ret_ms,
            "rerank_latency_ms": total_rerank_ms,
            "namespaces_queried": retrieval_res.namespaces_queried,
            "per_namespace_counts": retrieval_res.per_namespace_counts,
            "stage_latencies_ms": lat,
        }

    def _node_assess_context(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = self._clock()
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.enter_node("assess_context")
        visited = state["nodes_visited"] + ("assess_context",)
        chunks = state["reranked_chunks"]
        if not chunks:
            outcomes = state["assessment_outcomes"] + ("empty_retrieval",)
            if telemetry is not None:
                telemetry.record_selected_context(())
                telemetry.record_assessment_outcome("empty_retrieval")
                telemetry.complete_node(
                    "assess_context",
                    round(max(0.0, self._clock() - t0) * 1000.0, 2),
                )
            return {
                "nodes_visited": visited,
                "selected_chunks": (),
                "context_assessment": ContextAssessmentOutput(
                    relevant_chunk_ids=(),
                    context_relevant=False,
                    evidence_sufficient=False,
                    missing_information="No candidate chunks were retrieved.",
                    rationale="Empty retrieval result.",
                ),
                "assessment_outcomes": outcomes,
            }

        now = self._clock()
        remaining_total = state["deadline"] - now
        if remaining_total <= 0.0:
            raise GatewayTimeoutError(
                "Request deadline exceeded in assess_context",
                failure_stage="deadline",
            )
        gen_reserve = self._generation_reserve_seconds()
        assessment_budget = remaining_total - gen_reserve
        if assessment_budget <= 0.0:
            raise GatewayTimeoutError(
                "Insufficient remaining deadline for context assessment "
                "while reserving generation budget",
                failure_stage="deadline",
            )
        if self._gateway.calls_used >= state["max_logical_llm_calls"]:
            if telemetry is not None:
                telemetry.set_termination_reason("budget_exhausted_before_assessment")
                telemetry.complete_node(
                    "assess_context",
                    round(max(0.0, self._clock() - t0) * 1000.0, 2),
                )
            return {
                "nodes_visited": visited,
                "selected_chunks": (),
                "answer_status": "insufficient_context",
                "termination_reason": "budget_exhausted_before_assessment",
            }

        assessment_deadline = now + assessment_budget
        attempt_timeout = min(_ASSESSMENT_ATTEMPT_TIMEOUT_SECONDS, assessment_budget)
        assessment_max_tokens = min(
            _ASSESSMENT_MAX_OUTPUT_TOKENS, self._settings.llm_max_output_tokens
        )
        resp = self._call_gateway(
            build_context_assessment_messages(state["original_question"], chunks),
            deadline=assessment_deadline,
            max_tokens=assessment_max_tokens,
            attempt_timeout_seconds=attempt_timeout,
            max_retries_override=1,
        )
        assessment = parse_structured_output(resp.content, ContextAssessmentOutput)

        # Validate grader-selected aliases/IDs strictly against current approved chunks.
        alias_map = build_chunk_alias_map(chunks)
        valid_ids = {ch.vector_id for ch in chunks}
        resolved_ids: list[str] = []
        unknown_ids: list[str] = []
        for raw_id in assessment.relevant_chunk_ids:
            if raw_id in alias_map:
                resolved_ids.append(alias_map[raw_id])
            elif raw_id in valid_ids:
                resolved_ids.append(raw_id)
            else:
                unknown_ids.append(raw_id)
        dedup_ids = tuple(dict.fromkeys(resolved_ids))

        if unknown_ids:
            outcome_label = "invalid_chunk_selection"
            selected_chunks: tuple[RetrievedChunk, ...] = ()
            normalized_assessment = ContextAssessmentOutput(
                relevant_chunk_ids=(),
                context_relevant=False,
                evidence_sufficient=False,
                missing_information=(
                    "Context grader referenced unknown or unavailable chunk IDs."
                ),
                rationale=assessment.rationale,
            )
        elif not assessment.context_relevant and assessment.evidence_sufficient:
            outcome_label = "invalid_contradictory_assessment"
            selected_chunks = ()
            normalized_assessment = ContextAssessmentOutput(
                relevant_chunk_ids=(),
                context_relevant=False,
                evidence_sufficient=False,
                missing_information=(
                    assessment.missing_information
                    or "Context grader returned contradictory relevance and "
                    "sufficiency flags."
                ),
                rationale=assessment.rationale,
            )
        elif (
            assessment.context_relevant
            and assessment.evidence_sufficient
            and not dedup_ids
        ):
            outcome_label = "invalid_empty_selection"
            selected_chunks = ()
            normalized_assessment = ContextAssessmentOutput(
                relevant_chunk_ids=(),
                context_relevant=True,
                evidence_sufficient=False,
                missing_information=(
                    assessment.missing_information
                    or "No relevant chunk IDs were selected by the context grader."
                ),
                rationale=assessment.rationale,
            )
        else:
            selected_set = set(dedup_ids)
            selected_chunks = (
                tuple(ch for ch in chunks if ch.vector_id in selected_set)
                if assessment.context_relevant
                else ()
            )
            normalized_assessment = ContextAssessmentOutput(
                relevant_chunk_ids=dedup_ids if assessment.context_relevant else (),
                context_relevant=assessment.context_relevant,
                evidence_sufficient=assessment.evidence_sufficient,
                missing_information=assessment.missing_information,
                rationale=assessment.rationale,
            )
            if assessment.context_relevant and assessment.evidence_sufficient:
                outcome_label = "relevant_sufficient"
            elif assessment.context_relevant:
                outcome_label = "relevant_insufficient"
            else:
                outcome_label = "irrelevant_insufficient"

        dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
        lat = dict(state["stage_latencies_ms"])
        lat["assess_context"] = round(lat.get("assess_context", 0.0) + dur, 2)
        if telemetry is not None:
            telemetry.record_selected_context(selected_chunks)
            telemetry.record_assessment_outcome(outcome_label)
            telemetry.complete_node("assess_context", dur)
        return {
            "nodes_visited": visited,
            "context_assessment": normalized_assessment,
            "selected_chunks": selected_chunks,
            "logical_llm_calls_used": self._gateway.calls_used,
            "token_usage": _add_tokens(state["token_usage"], resp.token_usage),
            "model": resp.model,
            "provider": resp.provider,
            "assessment_outcomes": state["assessment_outcomes"] + (outcome_label,),
            "stage_latencies_ms": lat,
        }

    def _node_rewrite_query(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = self._clock()
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.enter_node("rewrite_query")
        visited = state["nodes_visited"] + ("rewrite_query",)
        if self._clock() > state["deadline"]:
            raise GatewayTimeoutError("Request deadline exceeded in rewrite_query")

        missing = (
            state["context_assessment"].missing_information
            if state["context_assessment"] is not None
            else ""
        )
        if telemetry is not None:
            telemetry.mark_rewrite_started()
        resp = self._call_gateway(
            build_query_rewrite_messages(
                state["original_question"],
                state["query_history"],
                missing,
            ),
            deadline=state["deadline"],
        )
        rewritten = parse_structured_output(resp.content, QueryRewriteOutput)
        dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
        lat = dict(state["stage_latencies_ms"])
        lat["rewrite_query"] = round(lat.get("rewrite_query", 0.0) + dur, 2)
        if telemetry is not None:
            telemetry.mark_rewrite_completed()
            telemetry.complete_node("rewrite_query", dur)
        return {
            "nodes_visited": visited,
            "active_query": rewritten.rewritten_query,
            "query_history": state["query_history"] + (rewritten.rewritten_query,),
            "query_rewrite_count": state["query_rewrite_count"] + 1,
            "logical_llm_calls_used": self._gateway.calls_used,
            "token_usage": _add_tokens(state["token_usage"], resp.token_usage),
            "model": resp.model,
            "provider": resp.provider,
            "stage_latencies_ms": lat,
        }

    def _node_generate_answer(self, state: AgentGraphState) -> dict[str, Any]:
        t0 = self._clock()
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.enter_node("generate_answer")
        visited = state["nodes_visited"] + ("generate_answer",)
        if self._clock() > state["deadline"]:
            raise GatewayTimeoutError("Request deadline exceeded in generate_answer")
        if self._gateway.calls_used >= state["max_logical_llm_calls"]:
            if telemetry is not None:
                telemetry.mark_generation_skipped()
                telemetry.set_termination_reason("budget_exhausted_before_generation")
                telemetry.complete_node(
                    "generate_answer",
                    round(max(0.0, self._clock() - t0) * 1000.0, 2),
                )
            return {
                "nodes_visited": visited,
                "answer_status": "insufficient_context",
                "answer_text": _DEFAULT_INSUFFICIENT_TEXT,
                "termination_reason": "budget_exhausted_before_generation",
            }

        assessment = state["context_assessment"]
        reranked_ids = {ch.vector_id for ch in state["reranked_chunks"]}
        selected_chunks = state["selected_chunks"]
        selected_chunk_ids = tuple(ch.vector_id for ch in selected_chunks)
        selected_ids = (
            tuple(dict.fromkeys(assessment.relevant_chunk_ids))
            if assessment is not None
            else ()
        )
        if (
            not selected_chunks
            or assessment is None
            or not (assessment.context_relevant and assessment.evidence_sufficient)
            or not selected_ids
            or len(selected_chunk_ids) != len(selected_ids)
            or len(set(selected_chunk_ids)) != len(selected_chunk_ids)
            or set(selected_chunk_ids) != set(selected_ids)
            or not set(selected_chunk_ids).issubset(reranked_ids)
        ):
            if telemetry is not None:
                telemetry.mark_generation_skipped()
                telemetry.set_termination_reason("invalid_generation_precondition")
                telemetry.complete_node(
                    "generate_answer",
                    round(max(0.0, self._clock() - t0) * 1000.0, 2),
                )
            return {
                "nodes_visited": visited,
                "answer_status": "insufficient_context",
                "answer_text": _DEFAULT_INSUFFICIENT_TEXT,
                "termination_reason": "invalid_generation_precondition",
            }

        params = self._get_request_params()
        gen_retrieval = RetrievalResult(
            query=state["original_question"],
            namespaces_queried=state["namespaces_queried"]
            or (self._settings.pinecone_namespace_kubernetes,),
            per_namespace_top_k=params.per_namespace_top_k
            or self._settings.retrieval_per_namespace_top_k,
            top_k=params.top_k,
            chunks=selected_chunks,
            per_namespace_counts=state["per_namespace_counts"],
            duration_ms=state["retrieval_latency_ms"],
        )
        if telemetry is not None:
            telemetry.mark_generation_started()
        answer_res = self._generator.generate(
            gen_retrieval,
            deadline=state["deadline"],
        )
        g_out_t0 = self._clock()
        if telemetry is not None:
            telemetry.complete_operation("generation", answer_res.latency_ms)
            telemetry.enter_operation("output_guardrail", start_time=g_out_t0)
        out_decision = self._guardrails.check_output(answer_res.answer_text)
        g_out_ms = round(max(0.0, self._clock() - g_out_t0) * 1000.0, 2)
        if telemetry is not None:
            telemetry.complete_operation("output_guardrail", g_out_ms)
            telemetry.record_guardrail_decision(out_decision, latency_ms=g_out_ms)
        decisions = state["guardrail_decisions"] + (out_decision,)
        dur = round(max(0.0, self._clock() - t0) * 1000.0, 2)
        lat = dict(state["stage_latencies_ms"])
        lat["generate_answer"] = round(lat.get("generate_answer", 0.0) + dur, 2)
        if not out_decision.allowed:
            if telemetry is not None:
                telemetry.set_termination_reason("guardrail_output_blocked")
                telemetry.complete_node("generate_answer", dur)
            return {
                "nodes_visited": visited,
                "guardrail_decisions": decisions,
                "answer_status": "insufficient_context",
                "answer_text": "Response blocked by output security guardrail.",
                "citations": (),
                "used_citation_ids": (),
                "supplied_context_text": "",
                "omitted_context_chunks": answer_res.omitted_context_chunks,
                "generation_latency_ms": answer_res.latency_ms,
                "logical_llm_calls_used": self._gateway.calls_used,
                "token_usage": _add_tokens(
                    state["token_usage"], answer_res.token_usage
                ),
                "model": answer_res.model,
                "provider": answer_res.provider,
                "termination_reason": "guardrail_output_blocked",
                "stage_latencies_ms": lat,
            }
        term_reason = (
            "answered"
            if answer_res.status == "answered"
            else "generator_insufficient_context"
        )
        if telemetry is not None:
            telemetry.set_termination_reason(term_reason)
            telemetry.complete_node("generate_answer", dur)
        return {
            "nodes_visited": visited,
            "guardrail_decisions": decisions,
            "answer_status": answer_res.status,
            "answer_text": answer_res.answer_text,
            "citations": answer_res.citations,
            "used_citation_ids": answer_res.used_citation_ids,
            "supplied_context_text": answer_res.supplied_context_text,
            "omitted_context_chunks": answer_res.omitted_context_chunks,
            "generation_latency_ms": answer_res.latency_ms,
            "logical_llm_calls_used": self._gateway.calls_used,
            "token_usage": _add_tokens(state["token_usage"], answer_res.token_usage),
            "model": answer_res.model,
            "provider": answer_res.provider,
            "termination_reason": term_reason,
            "stage_latencies_ms": lat,
        }

    def _node_terminate_safe(self, state: AgentGraphState) -> dict[str, Any]:
        telemetry = get_active_telemetry()
        if telemetry is not None:
            telemetry.enter_node("terminate_safe")
        visited = state["nodes_visited"] + ("terminate_safe",)
        status = state["answer_status"] or "insufficient_context"
        text = state["clarification_or_refusal_text"] or _DEFAULT_INSUFFICIENT_TEXT
        reason = state["termination_reason"]
        if not reason:
            outcomes = state["assessment_outcomes"]
            last_outcome = outcomes[-1] if outcomes else None
            if last_outcome in (
                "invalid_chunk_selection",
                "invalid_empty_selection",
                "invalid_contradictory_assessment",
            ):
                reason = "invalid_context_assessment"
            elif last_outcome == "empty_retrieval" and any(
                d.stage == "retrieval" and not d.allowed
                for d in state["guardrail_decisions"]
            ):
                reason = "all_chunks_quarantined"
            elif (
                state["retrieval_attempt_count"]
                >= 1 + self._settings.max_retrieval_retries
            ):
                reason = "retry_exhausted_insufficient_context"
            else:
                reason = "insufficient_context"
        if telemetry is not None:
            telemetry.mark_generation_skipped()
            telemetry.set_termination_reason(reason)
            telemetry.complete_node("terminate_safe", 0.0)
        return {
            "nodes_visited": visited,
            "answer_status": status,
            "answer_text": text,
            "citations": (),
            "used_citation_ids": (),
            "supplied_context_text": "",
            "termination_reason": reason,
        }

    def _route_after_analysis(self, state: AgentGraphState) -> str:
        if state["question_classification"] == "in_domain" and (
            state["answer_status"] is None
        ):
            return "retrieve_and_rerank"
        return "terminate_safe"

    def _route_after_assessment(self, state: AgentGraphState) -> str:
        if state["answer_status"] is not None:
            return "terminate_safe"

        assessment = state["context_assessment"]
        if assessment is None:
            return "terminate_safe"

        if (
            assessment.context_relevant
            and assessment.evidence_sufficient
            and bool(state["reranked_chunks"])
        ):
            if (
                self._has_sufficient_budget_for(state, min_logical=1, min_physical=1)
                and self._clock() <= state["deadline"]
            ):
                return "generate_answer"
            return "terminate_safe"

        max_total_attempts = 1 + self._settings.max_retrieval_retries
        # Reserve >= 2 calls after rewrite (assess + generate) -> need >= 3 now,
        # plus generation reserve and rewrite/retrieval overhead before re-entry.
        remaining_seconds = state["deadline"] - self._clock()
        if (
            state["retrieval_attempt_count"] < max_total_attempts
            and self._has_sufficient_budget_for(state, min_logical=3, min_physical=3)
            and remaining_seconds > self._min_remaining_for_rewrite()
        ):
            return "rewrite_query"
        return "terminate_safe"

    def _compile_graph(self) -> Any:
        builder: StateGraph[AgentGraphState] = StateGraph(AgentGraphState)
        builder.add_node("analyze_question", self._node_analyze_question)
        builder.add_node("retrieve_and_rerank", self._node_retrieve_and_rerank)
        builder.add_node("assess_context", self._node_assess_context)
        builder.add_node("rewrite_query", self._node_rewrite_query)
        builder.add_node("generate_answer", self._node_generate_answer)
        builder.add_node("terminate_safe", self._node_terminate_safe)

        builder.add_edge(START, "analyze_question")
        builder.add_conditional_edges(
            "analyze_question",
            self._route_after_analysis,
            {
                "retrieve_and_rerank": "retrieve_and_rerank",
                "terminate_safe": "terminate_safe",
            },
        )
        builder.add_edge("retrieve_and_rerank", "assess_context")
        builder.add_conditional_edges(
            "assess_context",
            self._route_after_assessment,
            {
                "generate_answer": "generate_answer",
                "rewrite_query": "rewrite_query",
                "terminate_safe": "terminate_safe",
            },
        )
        builder.add_edge("rewrite_query", "retrieve_and_rerank")
        builder.add_edge("generate_answer", END)
        builder.add_edge("terminate_safe", END)
        return builder.compile()

    def ask(
        self,
        question: str,
        *,
        namespaces: Sequence[str] | None = None,
        per_namespace_top_k: int | None = None,
        candidate_top_k: int | None = None,
        top_k: int | None = None,
        timeout_seconds: float | None = None,
    ) -> AgenticRAGResult:
        """Execute System C LangGraph agentic RAG under shared deadline and budget."""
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

        # Share ONE gateway budget and ONE deadline across the entire graph.
        self._gateway.reset_budget()
        start_time = self._clock()
        deadline = start_time + effective_timeout
        tracker = ExecutionTelemetryTracker(
            clock=self._clock,
            start_time=start_time,
            track_agent_operations=True,
        )
        params = _RequestRetrievalParams(
            namespaces=namespaces,
            per_namespace_top_k=eff_per_ns,
            candidate_top_k=eff_cand_k,
            top_k=eff_top_k,
            request_timeout_seconds=effective_timeout,
        )
        initial_state: AgentGraphState = {
            "original_question": normalized_question,
            "active_query": normalized_question,
            "query_history": (normalized_question,),
            "question_classification": None,
            "intent_routing_strategy": None,
            "llm_classification_invoked": None,
            "intent_routing_reason": None,
            "clarification_or_refusal_text": None,
            "retrieved_candidates": (),
            "accumulated_candidates": {},
            "reranked_chunks": (),
            "selected_chunks": (),
            "context_assessment": None,
            "retrieval_attempt_count": 0,
            "query_rewrite_count": 0,
            "deadline": deadline,
            "max_logical_llm_calls": self._settings.max_llm_calls_per_query,
            "logical_llm_calls_used": 0,
            "answer_status": None,
            "answer_text": None,
            "citations": (),
            "used_citation_ids": (),
            "supplied_context_text": "",
            "omitted_context_chunks": 0,
            "nodes_visited": (),
            "assessment_outcomes": (),
            "guardrail_decisions": (),
            "termination_reason": None,
            "retrieval_latency_ms": 0.0,
            "rerank_latency_ms": 0.0,
            "generation_latency_ms": 0.0,
            "stage_latencies_ms": {},
            "namespaces_queried": (),
            "per_namespace_counts": {},
            "model": self._settings.llm_model,
            "provider": self._settings.llm_provider,
            "token_usage": TokenUsage(),
        }

        request_id = self._observability.resolve_request_id()
        param_token = _REQUEST_PARAMS.set(params)
        with self._observability.trace_stage(
            "agentic_rag",
            request_id=request_id,
            system="system_c_agentic",
        ) as span_state:
            try:
                with bind_telemetry(tracker):
                    final_state: AgentGraphState = self._graph.invoke(
                        initial_state,
                        config={"recursion_limit": _LANGGRAPH_RECURSION_LIMIT},
                    )
                    span_state["status"] = final_state.get("answer_status") or "unknown"
                    span_state["llm_calls_used"] = self._gateway.calls_used

                    tracker.enter_operation("result_validation")
                    status = final_state["answer_status"]
                    answer_text = final_state["answer_text"]
                    term_reason = final_state["termination_reason"]
                    if status is None or not answer_text or not term_reason:
                        raise AgentExecutionError(
                            "Agent graph terminated without valid output"
                        )

                    total_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
                    result = AgenticRAGResult(
                        question=normalized_question,
                        status=status,
                        answer_text=answer_text,
                        citations=final_state["citations"],
                        used_citation_ids=final_state["used_citation_ids"],
                        namespaces_queried=final_state["namespaces_queried"],
                        per_namespace_counts=final_state["per_namespace_counts"],
                        retrieved_chunks=len(final_state["reranked_chunks"]),
                        omitted_context_chunks=final_state["omitted_context_chunks"],
                        retrieval_latency_ms=final_state["retrieval_latency_ms"],
                        rerank_latency_ms=final_state["rerank_latency_ms"],
                        generation_latency_ms=final_state["generation_latency_ms"],
                        total_latency_ms=total_ms,
                        model=final_state["model"],
                        provider=final_state["provider"],
                        token_usage=final_state["token_usage"],
                        llm_calls_used=self._gateway.calls_used,
                        retrieved_chunk_records=final_state["reranked_chunks"],
                        supplied_context_text=final_state["supplied_context_text"],
                        nodes_visited=final_state["nodes_visited"],
                        query_rewrite_count=final_state["query_rewrite_count"],
                        retrieval_attempt_count=final_state["retrieval_attempt_count"],
                        assessment_outcomes=final_state["assessment_outcomes"],
                        guardrail_decisions=final_state["guardrail_decisions"],
                        termination_reason=term_reason,
                        stage_latencies_ms=final_state["stage_latencies_ms"],
                        intent_routing_strategy=final_state["intent_routing_strategy"],
                        llm_classification_invoked=final_state[
                            "llm_classification_invoked"
                        ],
                        intent_routing_reason=final_state["intent_routing_reason"],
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
                _REQUEST_PARAMS.reset(param_token)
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
            "agentic_rag_completed",
            status=status,
            termination_reason=term_reason,
            intent_routing_strategy=final_state["intent_routing_strategy"],
            llm_classification_invoked=final_state["llm_classification_invoked"],
            retrieval_attempts=final_state["retrieval_attempt_count"],
            query_rewrites=final_state["query_rewrite_count"],
            llm_calls_used=self._gateway.calls_used,
            total_latency_ms=total_ms,
        )
        return result
