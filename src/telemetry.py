"""Shared request-scoped execution telemetry contract across Systems A, B, and C.

Notes on immutability & concurrency:
    - ``ExecutionTelemetryTracker`` is strictly request-local and NOT thread-safe.
    - ``ExecutionTelemetrySnapshot`` is a frozen Pydantic model (shallowly
      immutable: dict fields such as ``stage_latencies_ms`` are copied at
      snapshot creation, though Python ``dict`` objects remain mutable if a
      caller mutates them directly).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.gateway.models import GatewayAuthError, GatewayBudgetError, TokenUsage
from src.guardrails.models import GuardrailDecision
from src.retrieval.models import RetrievalResult, RetrievedChunk

TokenAccountingStatus = Literal["none", "complete", "partial", "unknown"]


def sum_optional_token_usage(
    existing: TokenUsage | None,
    incoming: TokenUsage | None,
) -> TokenUsage | None:
    """Sum two optional TokenUsage objects without fabricating zero for unknown."""
    if existing is None and incoming is None:
        return None
    if existing is None:
        return incoming
    if incoming is None:
        return existing

    def _add_opt(a: int | None, b: int | None) -> int | None:
        if a is None and b is None:
            return None
        return (a or 0) + (b or 0)

    return TokenUsage(
        prompt_tokens=_add_opt(existing.prompt_tokens, incoming.prompt_tokens),
        completion_tokens=_add_opt(
            existing.completion_tokens, incoming.completion_tokens
        ),
        total_tokens=_add_opt(existing.total_tokens, incoming.total_tokens),
    )


def _has_any_token_field(usage: TokenUsage | None) -> bool:
    if usage is None:
        return False
    return (
        usage.prompt_tokens is not None
        or usage.completion_tokens is not None
        or usage.total_tokens is not None
    )


def _has_complete_token_fields(usage: TokenUsage | None) -> bool:
    if usage is None:
        return False
    return (
        usage.prompt_tokens is not None
        and usage.completion_tokens is not None
        and usage.total_tokens is not None
    )


class ExecutionTelemetrySnapshot(BaseModel):
    """Shallowly immutable snapshot of request-scoped execution telemetry."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    retrieval_result: RetrievalResult | None = None
    retrieved_chunks: tuple[RetrievedChunk, ...] = ()
    raw_retrieved_chunks: tuple[RetrievedChunk, ...] = ()
    reranked_chunks: tuple[RetrievedChunk, ...] = ()
    guardrail_approved_chunks: tuple[RetrievedChunk, ...] = ()
    quarantined_chunk_ids: tuple[str, ...] = ()
    selected_context_chunks: tuple[RetrievedChunk, ...] | None = None

    context_prepared: bool | None = None
    prepared_context_chunk_ids: tuple[str, ...] | None = None
    generation_invoked: bool | None = None
    submitted_to_generation: bool | None = None
    generation_cache_hit: bool | None = None

    retrieval_attempts_started: int | None = Field(default=None, ge=0)
    retrieval_attempts_completed: int | None = Field(default=None, ge=0)
    query_rewrites_started: int | None = Field(default=None, ge=0)
    query_rewrites_completed: int | None = Field(default=None, ge=0)

    nodes_entered: tuple[str, ...] = ()
    nodes_completed: tuple[str, ...] = ()
    failed_node: str | None = None
    failed_operation: str | None = None
    failed_stage: str | None = None
    failed_stage_latency_ms: float | None = Field(default=None, ge=0.0)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    node_latencies_ms: dict[str, float] = Field(default_factory=dict)
    operation_latencies_ms: dict[str, float] = Field(default_factory=dict)

    retrieval_latency_ms: float | None = Field(default=None, ge=0.0)
    rerank_latency_ms: float | None = Field(default=None, ge=0.0)
    generation_latency_ms: float | None = Field(default=None, ge=0.0)
    backoff_latency_ms: float | None = Field(default=None, ge=0.0)
    pacing_latency_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float | None = Field(default=None, ge=0.0)

    assessment_outcomes: tuple[str, ...] = ()
    token_usage: TokenUsage | None = None
    token_accounting_status: TokenAccountingStatus = "none"
    llm_calls_with_usage: int = Field(default=0, ge=0)
    llm_calls_missing_usage: int = Field(default=0, ge=0)
    llm_calls_unreported_possible: int = Field(default=0, ge=0)
    llm_calls_attempted: int | None = Field(default=None, ge=0)
    physical_attempts: int | None = Field(default=None, ge=0)
    retry_count: int | None = Field(default=None, ge=0)
    fallback_count: int | None = Field(default=None, ge=0)
    cache_hits: int | None = Field(default=None, ge=0)
    model: str | None = None
    provider: str | None = None
    termination_reason: str | None = None
    intent_routing_strategy: str | None = None
    llm_classification_invoked: bool | None = None
    intent_routing_reason: str | None = None
    guardrail_engine: str | None = None
    guardrail_stages_executed: tuple[str, ...] = ()
    guardrail_decisions: tuple[GuardrailDecision, ...] = ()
    quarantined_chunk_count: int | None = None
    security_latency_ms: float | None = None
    guardrail_failed_stage: str | None = None
    guardrail_failure_reason: str | None = None
    guardrail_llm_calls_used: int | None = None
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
    context_selection_strategy: str | None = None
    context_overlap_threshold: float | None = Field(default=None, ge=0.1, le=1.0)
    excluded_redundant_chunk_ids: tuple[str, ...] = ()
    context_selection_latency_ms: float | None = Field(default=None, ge=0.0)
    context_redundancy_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    context_char_count: int | None = Field(default=None, ge=0)
    context_token_count: int | None = Field(default=None, ge=0)


_ACTIVE_TELEMETRY: ContextVar[ExecutionTelemetryTracker | None] = ContextVar(
    "active_execution_telemetry",
    default=None,
)


def get_active_telemetry() -> ExecutionTelemetryTracker | None:
    """Return the active request-local telemetry tracker, if any."""
    return _ACTIVE_TELEMETRY.get()


@contextmanager
def bind_telemetry(
    tracker: ExecutionTelemetryTracker,
) -> Iterator[ExecutionTelemetryTracker]:
    """Bind a request-local telemetry tracker to the current execution context."""
    token = _ACTIVE_TELEMETRY.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_TELEMETRY.reset(token)


class ExecutionTelemetryTracker:
    """Request-local mutable execution tracker producing immutable snapshots."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        start_time: float | None = None,
        track_agent_operations: bool = False,
    ) -> None:
        self._clock = clock
        self._start_time = start_time if start_time is not None else clock()
        self._track_agent_operations = track_agent_operations

        self._retrieval_result: RetrievalResult | None = None
        self._raw_retrieved_map: dict[str, RetrievedChunk] = {}
        self._reranked_chunks: tuple[RetrievedChunk, ...] = ()
        self._guardrail_approved_chunks: tuple[RetrievedChunk, ...] = ()
        self._retrieval_guardrail_ran: bool = False
        self._quarantined_chunk_ids: set[str] = set()
        self._selected_context_chunks: tuple[RetrievedChunk, ...] | None = None

        self._context_prepared: bool | None = None
        self._prepared_context_chunk_ids: tuple[str, ...] | None = None
        self._generation_invoked: bool | None = None
        self._submitted_to_generation: bool | None = None
        self._generation_cache_hit: bool | None = None

        self._retrieval_attempts_started: int = 0
        self._retrieval_attempts_completed: int = 0
        self._query_rewrites_started: int | None = 0 if track_agent_operations else None
        self._query_rewrites_completed: int | None = (
            0 if track_agent_operations else None
        )

        self._nodes_entered: list[str] = []
        self._nodes_completed: list[str] = []
        self._active_node: str | None = None
        self._active_node_start: float | None = None
        self._active_operation: str | None = None
        self._active_operation_start: float | None = None

        self._failed_node: str | None = None
        self._failed_operation: str | None = None
        self._failed_stage: str | None = None
        self._failed_stage_latency_ms: float | None = None

        self._node_latencies_ms: dict[str, float] = {}
        self._operation_latencies_ms: dict[str, float] = {}

        self._retrieval_latency_ms: float | None = None
        self._rerank_latency_ms: float | None = None
        self._generation_latency_ms: float | None = None
        self._backoff_latency_ms: float | None = None
        self._pacing_latency_ms: float | None = None
        self._assessment_outcomes: list[str] = []

        self._token_usage: TokenUsage | None = None
        self._token_field_missing: bool = False
        self._llm_calls_with_usage: int = 0
        self._llm_calls_missing_usage: int = 0
        self._llm_calls_unreported_possible: int = 0
        self._llm_calls_attempted: int | None = None
        self._physical_attempts: int | None = None
        self._retry_count: int | None = None
        self._fallback_count: int | None = None
        self._cache_hits: int | None = None
        self._model: str | None = None
        self._provider: str | None = None
        self._termination_reason: str | None = None
        self._intent_routing_strategy: str | None = None
        self._llm_classification_invoked: bool | None = None
        self._intent_routing_reason: str | None = None
        self._guardrail_engine: str | None = None
        self._guardrail_stages_executed: list[str] = []
        self._guardrail_decisions: list[GuardrailDecision] = []
        self._security_latency_ms: float | None = None
        self._guardrail_failed_stage: str | None = None
        self._guardrail_failure_reason: str | None = None
        self._guardrail_llm_calls_used: int | None = None
        self._configured_retrieval_strategy: str | None = None
        self._executed_retrieval_strategy: str | None = None
        self._retrieval_score_type: str | None = None
        self._dense_candidate_count: int | None = None
        self._lexical_candidate_count: int | None = None
        self._fused_candidate_count: int | None = None
        self._dense_retrieval_latency_ms: float | None = None
        self._lexical_retrieval_latency_ms: float | None = None
        self._fusion_latency_ms: float | None = None
        self._retrieval_fallback_reason: str | None = None
        self._lexical_index_fingerprint: str | None = None
        self._context_selection_strategy: str | None = None
        self._context_overlap_threshold: float | None = None
        self._excluded_redundant_chunk_ids: list[str] = []
        self._context_selection_latency_ms: float | None = None
        self._context_redundancy_ratio: float | None = None
        self._context_char_count: int | None = None
        self._context_token_count: int | None = None

    def enter_node(self, node_name: str) -> None:
        self._active_node = node_name
        self._active_node_start = self._clock()
        self._nodes_entered.append(node_name)

    def complete_node(
        self,
        node_name: str,
        duration_ms: float | None = None,
    ) -> None:
        if (
            duration_ms is None
            and self._active_node == node_name
            and self._active_node_start is not None
        ):
            duration_ms = max(0.0, self._clock() - self._active_node_start) * 1000.0
        if duration_ms is not None:
            prev = self._node_latencies_ms.get(node_name, 0.0)
            self._node_latencies_ms[node_name] = round(prev + max(0.0, duration_ms), 2)
        self._nodes_completed.append(node_name)
        if self._active_node == node_name:
            self._active_node = None
            self._active_node_start = None

    def enter_operation(self, op_name: str, *, start_time: float | None = None) -> None:
        self._active_operation = op_name
        self._active_operation_start = (
            start_time if start_time is not None else self._clock()
        )

    def complete_operation(
        self,
        op_name: str,
        duration_ms: float | None = None,
    ) -> None:
        if (
            duration_ms is None
            and self._active_operation == op_name
            and self._active_operation_start is not None
        ):
            duration_ms = (
                max(0.0, self._clock() - self._active_operation_start) * 1000.0
            )
        if duration_ms is not None:
            prev = self._operation_latencies_ms.get(op_name, 0.0)
            self._operation_latencies_ms[op_name] = round(
                prev + max(0.0, duration_ms), 2
            )
        if self._active_operation == op_name:
            self._active_operation = None
            self._active_operation_start = None

    def mark_retrieval_started(self, *, start_time: float | None = None) -> None:
        self.enter_operation("retrieval", start_time=start_time)
        self._retrieval_attempts_started += 1

    def mark_retrieval_completed(self, result: RetrievalResult) -> None:
        self._retrieval_attempts_completed += 1
        self._retrieval_result = result
        for ch in result.chunks:
            prev = self._raw_retrieved_map.get(ch.vector_id)
            if prev is None or ch.score > prev.score:
                self._raw_retrieved_map[ch.vector_id] = ch
        prev_ms = self._retrieval_latency_ms or 0.0
        self._retrieval_latency_ms = round(prev_ms + max(0.0, result.duration_ms), 2)
        self._configured_retrieval_strategy = result.configured_strategy
        if self._executed_retrieval_strategy != "dense_fallback":
            self._executed_retrieval_strategy = result.executed_strategy
        if (
            self._retrieval_score_type is not None
            and self._retrieval_score_type != result.score_type
        ):
            self._retrieval_score_type = "mixed"
        else:
            self._retrieval_score_type = result.score_type
        self._dense_candidate_count = result.dense_candidate_count
        self._lexical_candidate_count = result.lexical_candidate_count
        self._fused_candidate_count = result.fused_candidate_count
        self._dense_retrieval_latency_ms = result.dense_latency_ms
        self._lexical_retrieval_latency_ms = result.lexical_latency_ms
        self._fusion_latency_ms = result.fusion_latency_ms
        if result.fallback_reason is not None:
            self._retrieval_fallback_reason = result.fallback_reason
        if result.lexical_index_fingerprint is not None:
            self._lexical_index_fingerprint = result.lexical_index_fingerprint
        self.complete_operation("retrieval", result.duration_ms)

    def mark_rerank_started(self) -> None:
        self.enter_operation("rerank")

    def mark_rerank_completed(
        self,
        reranked_chunks: Sequence[RetrievedChunk],
        duration_ms: float,
    ) -> None:
        self._reranked_chunks = tuple(reranked_chunks)
        prev_ms = self._rerank_latency_ms or 0.0
        self._rerank_latency_ms = round(prev_ms + max(0.0, duration_ms), 2)
        self.complete_operation("rerank", duration_ms)

    def mark_retrieval_guardrail_started(
        self, *, start_time: float | None = None
    ) -> None:
        self.enter_operation("retrieval_guardrail", start_time=start_time)

    def mark_retrieval_guardrail_completed(
        self,
        approved_chunks: Sequence[RetrievedChunk],
        quarantined_ids: Sequence[str],
        *,
        duration_ms: float | None = None,
    ) -> None:
        self._retrieval_guardrail_ran = True
        self._guardrail_approved_chunks = tuple(approved_chunks)
        self._quarantined_chunk_ids.update(quarantined_ids)
        if quarantined_ids:
            q_set = set(quarantined_ids)
            self._raw_retrieved_map = {
                k: v for k, v in self._raw_retrieved_map.items() if k not in q_set
            }
        self.complete_operation("retrieval_guardrail", duration_ms=duration_ms)

    def record_selected_context(self, chunks: Sequence[RetrievedChunk]) -> None:
        self._selected_context_chunks = tuple(chunks)

    def record_context_selection(
        self,
        *,
        strategy: str,
        overlap_threshold: float | None,
        excluded_redundant_ids: Sequence[str],
        latency_ms: float,
        redundancy_ratio: float,
    ) -> None:
        self._context_selection_strategy = strategy
        self._context_overlap_threshold = overlap_threshold
        for vid in excluded_redundant_ids:
            if vid not in self._excluded_redundant_chunk_ids:
                self._excluded_redundant_chunk_ids.append(vid)
        prev_ms = self._context_selection_latency_ms or 0.0
        self._context_selection_latency_ms = round(prev_ms + max(0.0, latency_ms), 2)
        self._context_redundancy_ratio = redundancy_ratio

    def record_context_size(
        self,
        *,
        char_count: int,
        token_count: int | None = None,
    ) -> None:
        self._context_char_count = char_count
        self._context_token_count = token_count

    def mark_rewrite_started(self) -> None:
        self.enter_operation("query_rewrite")
        if self._query_rewrites_started is None:
            self._query_rewrites_started = 0
        self._query_rewrites_started += 1

    def mark_rewrite_completed(self) -> None:
        if self._query_rewrites_completed is None:
            self._query_rewrites_completed = 0
        self._query_rewrites_completed += 1
        self.complete_operation("query_rewrite")

    def record_assessment_outcome(self, outcome: str) -> None:
        self._assessment_outcomes.append(outcome)

    def record_prepared_context(self, chunk_ids: Sequence[str]) -> None:
        self._context_prepared = True
        self._prepared_context_chunk_ids = tuple(chunk_ids)

    def mark_generation_started(self, *, start_time: float | None = None) -> None:
        self.enter_operation("generation", start_time=start_time)

    def mark_generation_invoked(self) -> None:
        self._generation_invoked = True

    def mark_generation_skipped(self) -> None:
        if self._submitted_to_generation is None:
            self._submitted_to_generation = False
        if self._generation_invoked is None:
            self._generation_invoked = False

    def mark_generation_response(
        self,
        *,
        cache_hit: bool,
        latency_ms: float,
    ) -> None:
        self._generation_cache_hit = cache_hit
        if cache_hit:
            # Cache hit served locally without upstream LLM submission.
            self._submitted_to_generation = False
        else:
            self._submitted_to_generation = True
        prev = self._generation_latency_ms or 0.0
        self._generation_latency_ms = round(prev + max(0.0, latency_ms), 2)

    def mark_generation_failed(self, exc: Exception) -> None:
        """Classify generation submission state based on failure evidence."""
        http_status = getattr(exc, "http_status", None)
        failure_stage = getattr(exc, "failure_stage", None)
        if isinstance(http_status, int):
            self._submitted_to_generation = True
            self._llm_calls_unreported_possible += 1
            return

        if isinstance(exc, GatewayBudgetError):
            self._submitted_to_generation = False
            return

        if isinstance(exc, GatewayAuthError) and failure_stage is None:
            # Local config, policy, or allow_live_api rejection before transport.
            self._submitted_to_generation = False
            return

        if (
            isinstance(exc, GatewayAuthError)
            and failure_stage == "gateway_auth"
            and not self._generation_invoked
        ):
            self._submitted_to_generation = False
            return

        if not self._generation_invoked:
            self._submitted_to_generation = False
            return

        # Invoked gateway, failed via timeout/transport without HTTP status:
        # submission cannot be confirmed or ruled out -> unknown (None).
        self._submitted_to_generation = None
        self._llm_calls_unreported_possible += 1

    def record_gateway_response(
        self,
        *,
        token_usage: TokenUsage | None = None,
        model: str | None = None,
        provider: str | None = None,
        cache_hit: bool = False,
        retry_count: int = 0,
        fallback_used: bool = False,
        backoff_latency_ms: float = 0.0,
        pacing_latency_ms: float = 0.0,
    ) -> None:
        if backoff_latency_ms > 0.0:
            prev_b = self._backoff_latency_ms or 0.0
            self._backoff_latency_ms = round(prev_b + backoff_latency_ms, 2)
        if pacing_latency_ms > 0.0:
            prev_p = self._pacing_latency_ms or 0.0
            self._pacing_latency_ms = round(prev_p + pacing_latency_ms, 2)
        if not cache_hit:
            failed_before_success = retry_count + (1 if fallback_used else 0)
            if failed_before_success > 0:
                self._llm_calls_unreported_possible += failed_before_success
            if _has_complete_token_fields(token_usage):
                self._llm_calls_with_usage += 1
                self._token_usage = sum_optional_token_usage(
                    self._token_usage, token_usage
                )
            elif _has_any_token_field(token_usage):
                self._llm_calls_missing_usage += 1
                self._token_field_missing = True
                self._token_usage = sum_optional_token_usage(
                    self._token_usage, token_usage
                )
            else:
                self._llm_calls_missing_usage += 1
                self._token_field_missing = True
        if model:
            self._model = model
        if provider:
            self._provider = provider

    def record_gateway_call_failed(self, exc: Exception) -> None:
        """Track failed gateway calls that may have consumed unreported tokens."""
        if isinstance(exc, GatewayBudgetError):
            return
        if (
            isinstance(exc, GatewayAuthError)
            and getattr(exc, "http_status", None) is None
        ):
            return
        self._llm_calls_unreported_possible += 1

    def sync_gateway_counters(self, gateway: Any) -> None:
        calls = getattr(gateway, "calls_used", None)
        if isinstance(calls, int) and not isinstance(calls, bool) and calls >= 0:
            self._llm_calls_attempted = calls
        phys = getattr(gateway, "physical_attempts", None)
        if isinstance(phys, int) and not isinstance(phys, bool) and phys >= 0:
            self._physical_attempts = phys
        retries = getattr(gateway, "retry_count", None)
        if isinstance(retries, int) and not isinstance(retries, bool) and retries >= 0:
            self._retry_count = retries
        fallbacks = getattr(gateway, "fallback_count", None)
        if (
            isinstance(fallbacks, int)
            and not isinstance(fallbacks, bool)
            and fallbacks >= 0
        ):
            self._fallback_count = fallbacks
        hits = getattr(gateway, "cache_hits", None)
        if isinstance(hits, int) and not isinstance(hits, bool) and hits >= 0:
            self._cache_hits = hits

    def mark_failed(self, stage: str | None = None) -> None:
        now = self._clock()
        self._failed_node = self._active_node
        self._failed_operation = self._active_operation
        self._failed_stage = stage or self._active_operation or self._active_node

        op_lat: float | None = None
        if self._active_operation and self._active_operation_start is not None:
            op_lat = round(max(0.0, now - self._active_operation_start) * 1000.0, 2)
            prev_op = self._operation_latencies_ms.get(self._active_operation, 0.0)
            self._operation_latencies_ms[self._active_operation] = round(
                prev_op + op_lat, 2
            )

        node_lat: float | None = None
        if self._active_node and self._active_node_start is not None:
            node_lat = round(max(0.0, now - self._active_node_start) * 1000.0, 2)
            prev_node = self._node_latencies_ms.get(self._active_node, 0.0)
            self._node_latencies_ms[self._active_node] = round(prev_node + node_lat, 2)

        self._failed_stage_latency_ms = op_lat if op_lat is not None else node_lat

        if (
            self._submitted_to_generation is None
            and not self._generation_invoked
            and self._retrieval_attempts_started > 0
            and self._active_operation != "generation"
            and self._active_node != "generate_answer"
        ):
            self._submitted_to_generation = False

        self._active_operation = None
        self._active_operation_start = None
        self._active_node = None
        self._active_node_start = None

    def set_termination_reason(self, reason: str | None) -> None:
        self._termination_reason = reason

    def record_intent_routing(
        self,
        *,
        strategy: str,
        llm_invoked: bool,
        reason: str,
    ) -> None:
        self._intent_routing_strategy = strategy
        self._llm_classification_invoked = llm_invoked
        self._intent_routing_reason = reason

    def record_guardrail_decision(
        self,
        decision: GuardrailDecision,
        *,
        latency_ms: float | None = None,
    ) -> None:
        self._guardrail_engine = decision.engine
        self._guardrail_stages_executed.append(decision.stage)
        self._guardrail_decisions.append(decision)
        prev_calls = self._guardrail_llm_calls_used or 0
        self._guardrail_llm_calls_used = prev_calls + decision.llm_calls_used
        if latency_ms is not None:
            prev_ms = self._security_latency_ms or 0.0
            self._security_latency_ms = round(prev_ms + max(0.0, latency_ms), 2)

    def record_guardrail_failure(
        self,
        *,
        stage: str,
        engine: str,
        error_class: str,
    ) -> None:
        self._guardrail_engine = engine
        self._guardrail_failed_stage = stage
        self._guardrail_failure_reason = error_class

    def _compute_token_accounting_status(self) -> TokenAccountingStatus:
        observed_calls = self._llm_calls_with_usage + self._llm_calls_missing_usage
        attempted = (
            self._llm_calls_attempted
            if self._llm_calls_attempted is not None
            else (observed_calls + self._llm_calls_unreported_possible)
        )
        if attempted == 0 and observed_calls == 0:
            return "none"
        has_any_tokens = _has_any_token_field(self._token_usage)
        if not has_any_tokens:
            return "unknown"
        if (
            not self._token_field_missing
            and self._llm_calls_missing_usage == 0
            and self._llm_calls_unreported_possible == 0
            and _has_complete_token_fields(self._token_usage)
        ):
            return "complete"
        return "partial"

    def snapshot(self) -> ExecutionTelemetrySnapshot:
        """Create a shallowly immutable snapshot with observed elapsed latency."""
        total_ms = round(max(0.0, self._clock() - self._start_time) * 1000.0, 2)
        raw_chunks = tuple(
            sorted(
                self._raw_retrieved_map.values(),
                key=lambda ch: (-ch.score, ch.vector_id),
            )
        )
        if self._retrieval_guardrail_ran:
            effective_retrieved = self._guardrail_approved_chunks
        elif self._reranked_chunks:
            effective_retrieved = self._reranked_chunks
        else:
            effective_retrieved = raw_chunks

        combined_stage_latencies = dict(self._node_latencies_ms)
        for op_name, op_ms in self._operation_latencies_ms.items():
            if op_name not in combined_stage_latencies:
                combined_stage_latencies[op_name] = op_ms

        return ExecutionTelemetrySnapshot(
            retrieval_result=self._retrieval_result,
            retrieved_chunks=effective_retrieved,
            raw_retrieved_chunks=raw_chunks,
            reranked_chunks=self._reranked_chunks,
            guardrail_approved_chunks=self._guardrail_approved_chunks,
            quarantined_chunk_ids=tuple(sorted(self._quarantined_chunk_ids)),
            selected_context_chunks=self._selected_context_chunks,
            context_prepared=self._context_prepared,
            prepared_context_chunk_ids=self._prepared_context_chunk_ids,
            generation_invoked=self._generation_invoked,
            submitted_to_generation=self._submitted_to_generation,
            generation_cache_hit=self._generation_cache_hit,
            retrieval_attempts_started=self._retrieval_attempts_started,
            retrieval_attempts_completed=self._retrieval_attempts_completed,
            query_rewrites_started=self._query_rewrites_started,
            query_rewrites_completed=self._query_rewrites_completed,
            nodes_entered=tuple(self._nodes_entered),
            nodes_completed=tuple(self._nodes_completed),
            failed_node=self._failed_node,
            failed_operation=self._failed_operation,
            failed_stage=self._failed_stage,
            failed_stage_latency_ms=self._failed_stage_latency_ms,
            stage_latencies_ms=combined_stage_latencies,
            node_latencies_ms=dict(self._node_latencies_ms),
            operation_latencies_ms=dict(self._operation_latencies_ms),
            retrieval_latency_ms=self._retrieval_latency_ms,
            rerank_latency_ms=self._rerank_latency_ms,
            generation_latency_ms=self._generation_latency_ms,
            backoff_latency_ms=self._backoff_latency_ms,
            pacing_latency_ms=self._pacing_latency_ms,
            total_latency_ms=total_ms,
            assessment_outcomes=tuple(self._assessment_outcomes),
            token_usage=self._token_usage,
            token_accounting_status=self._compute_token_accounting_status(),
            llm_calls_with_usage=self._llm_calls_with_usage,
            llm_calls_missing_usage=self._llm_calls_missing_usage,
            llm_calls_unreported_possible=self._llm_calls_unreported_possible,
            llm_calls_attempted=self._llm_calls_attempted,
            physical_attempts=self._physical_attempts,
            retry_count=self._retry_count,
            fallback_count=self._fallback_count,
            cache_hits=self._cache_hits,
            model=self._model,
            provider=self._provider,
            termination_reason=self._termination_reason,
            intent_routing_strategy=self._intent_routing_strategy,
            llm_classification_invoked=self._llm_classification_invoked,
            intent_routing_reason=self._intent_routing_reason,
            guardrail_engine=self._guardrail_engine,
            guardrail_stages_executed=tuple(self._guardrail_stages_executed),
            guardrail_decisions=tuple(self._guardrail_decisions),
            quarantined_chunk_count=(
                len(self._quarantined_chunk_ids)
                if self._retrieval_guardrail_ran
                else None
            ),
            security_latency_ms=self._security_latency_ms,
            guardrail_failed_stage=self._guardrail_failed_stage,
            guardrail_failure_reason=self._guardrail_failure_reason,
            guardrail_llm_calls_used=self._guardrail_llm_calls_used,
            configured_retrieval_strategy=self._configured_retrieval_strategy,
            executed_retrieval_strategy=self._executed_retrieval_strategy,
            retrieval_score_type=self._retrieval_score_type,
            dense_candidate_count=self._dense_candidate_count,
            lexical_candidate_count=self._lexical_candidate_count,
            fused_candidate_count=self._fused_candidate_count,
            dense_retrieval_latency_ms=self._dense_retrieval_latency_ms,
            lexical_retrieval_latency_ms=self._lexical_retrieval_latency_ms,
            fusion_latency_ms=self._fusion_latency_ms,
            retrieval_fallback_reason=self._retrieval_fallback_reason,
            lexical_index_fingerprint=self._lexical_index_fingerprint,
            context_selection_strategy=self._context_selection_strategy,
            context_overlap_threshold=self._context_overlap_threshold,
            excluded_redundant_chunk_ids=tuple(self._excluded_redundant_chunk_ids),
            context_selection_latency_ms=self._context_selection_latency_ms,
            context_redundancy_ratio=self._context_redundancy_ratio,
            context_char_count=self._context_char_count,
            context_token_count=self._context_token_count,
        )
