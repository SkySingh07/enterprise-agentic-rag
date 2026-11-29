"""Configurable, privacy-safe Logfire and LangSmith observability."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from config.settings import Settings
from src.logging import get_current_request_id, get_logger, redact_value

if TYPE_CHECKING:
    from src.telemetry import ExecutionTelemetrySnapshot

logger = get_logger(__name__)

_ACTIVE_LANGSMITH_RUN: ContextVar[Any | None] = ContextVar(
    "active_langsmith_run_tree",
    default=None,
)

# Explicit allowlist of safe trace metadata attributes when raw capture is disabled.
_ALLOWED_TRACE_ATTRIBUTES = frozenset(
    {
        "request_id",
        "system",
        "stage",
        "status",
        "error_class",
        "duration_ms",
        "reported_duration_ms",
        "summary_mode",
        "model",
        "provider",
        "llm_calls_used",
        "llm_calls_attempted",
        "physical_attempts",
        "retry_count",
        "fallback_count",
        "cache_hits",
        "token_accounting_status",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "retrieval_attempts",
        "retrieval_attempts_started",
        "retrieval_attempts_completed",
        "query_rewrites",
        "query_rewrites_started",
        "query_rewrites_completed",
        "chunk_count",
        "quarantined_count",
        "selected_chunk_count",
        "omitted_chunks",
        "guardrail_engine",
        "guardrail_stages",
        "allowed",
        "reason",
        "termination_reason",
        "intent_routing_strategy",
        "llm_classification_invoked",
        "intent_routing_reason",
        "run_type",
        "node",
        "operation",
        "failed_stage",
        "submitted_to_generation",
        "context_prepared",
        "outcomes",
        "triggered_rules",
    }
)

_CREDENTIAL_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "authorization",
        "auth",
        "credentials",
        "credential",
        "secret",
        "password",
        "passwd",
        "private_key",
        "logfire_token",
    }
)


class ObservabilityManager:
    """Optional Logfire and LangSmith tracing with strict privacy and isolation."""

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.monotonic,
        logfire_instance: Any = None,
        langsmith_client: Any = None,
        langsmith_sink: list[dict[str, Any]] | None = None,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._logfire_mod: Any = logfire_instance
        self._logfire_configured = logfire_instance is not None
        self._langsmith_client = langsmith_client
        self._langsmith_sink = langsmith_sink
        self._langsmith_active = (
            langsmith_client is not None or langsmith_sink is not None
        )
        self._configured = False

    @property
    def logfire_active(self) -> bool:
        return self._logfire_configured

    @property
    def langsmith_active(self) -> bool:
        return self._langsmith_active

    @staticmethod
    def resolve_request_id() -> str:
        """Reuse active structlog request_id if bound, else generate a short ID."""
        return get_current_request_id() or uuid.uuid4().hex[:12]

    def configure(self) -> None:
        """Idempotently configure optional Logfire/LangSmith only when enabled."""
        if self._configured:
            return
        self._configured = True

        if self._settings.logfire_enabled and not self._logfire_configured:
            tok = self._settings.logfire_token
            tok_val = tok.get_secret_value().strip() if tok is not None else ""
            if tok_val:
                try:
                    import logfire

                    self._logfire_mod = logfire.configure(
                        local=True,
                        token=tok_val,
                        send_to_logfire="if-token-present",
                        service_name="enterprise-agentic-rag",
                        environment=self._settings.app_env,
                        console=False,
                        inspect_arguments=False,
                    )
                    self._logfire_configured = True
                except Exception as exc:
                    logger.warning(
                        "logfire_configuration_skipped",
                        reason=type(exc).__name__,
                    )
            else:
                logger.info(
                    "logfire_skipped_missing_token",
                    logfire_enabled=True,
                )

        if self._settings.langsmith_enabled:
            ls_key = self._settings.langchain_api_key
            ls_val = ls_key.get_secret_value().strip() if ls_key is not None else ""
            if (
                ls_val
                or self._langsmith_client is not None
                or self._langsmith_sink is not None
            ):
                if ls_val:
                    os.environ["LANGCHAIN_TRACING_V2"] = "true"
                    os.environ["LANGCHAIN_PROJECT"] = self._settings.langsmith_project
                    os.environ["LANGCHAIN_API_KEY"] = ls_val
                    if not self._settings.observability_capture_raw_text:
                        os.environ["LANGCHAIN_HIDE_INPUTS"] = "true"
                        os.environ["LANGCHAIN_HIDE_OUTPUTS"] = "true"
                self._langsmith_active = True
            else:
                logger.info(
                    "langsmith_skipped_missing_key",
                    langsmith_enabled=True,
                )
        else:
            os.environ["LANGCHAIN_TRACING_V2"] = "false"

    def sanitize_attributes(self, attrs: dict[str, Any]) -> dict[str, Any]:
        """Enforce allowlist by default; redact secrets even with raw capture on."""
        if self._settings.observability_capture_raw_text:
            filtered = {
                k: v for k, v in attrs.items() if k.lower() not in _CREDENTIAL_KEYS
            }
            return dict(redact_value(filtered))
        allowlisted: dict[str, Any] = {}
        for k, v in attrs.items():
            if k not in _ALLOWED_TRACE_ATTRIBUTES or k.lower() in _CREDENTIAL_KEYS:
                continue
            if isinstance(v, str) and (len(v) > 120 or "\n" in v or "\r" in v):
                allowlisted[k] = "[TRUNCATED_TEXT]"
            else:
                allowlisted[k] = v
        return dict(redact_value(allowlisted))

    def _start_langsmith_run(
        self,
        *,
        stage_name: str,
        request_id: str | None,
        run_type: str,
        safe_attrs: dict[str, Any],
    ) -> tuple[Any | None, Any | None]:
        if not self._langsmith_active:
            return None, None
        try:
            from langsmith.run_trees import RunTree

            parent = _ACTIVE_LANGSMITH_RUN.get()
            inputs: dict[str, Any] = dict(safe_attrs)
            if request_id is not None:
                inputs["request_id"] = request_id
            tracing_live = (
                self._langsmith_client is not None
                or os.environ.get("LANGCHAIN_TRACING_V2") == "true"
            )
            if parent is not None:
                run = parent.create_child(
                    name=f"rag.{stage_name}",
                    run_type=run_type,
                    inputs=inputs,
                )
            else:
                run = RunTree(
                    name=f"rag.{stage_name}",
                    run_type=run_type,
                    project_name=self._settings.langsmith_project,
                    inputs=inputs,
                    client=self._langsmith_client,
                    tracing_enabled=tracing_live,
                )
            if self._langsmith_client is not None or (
                os.environ.get("LANGCHAIN_TRACING_V2") == "true"
            ):
                run.post()
            token = _ACTIVE_LANGSMITH_RUN.set(run)
            return run, token
        except Exception as exc:
            logger.warning(
                "langsmith_run_start_failed",
                stage=stage_name,
                error_class=type(exc).__name__,
            )
            return None, None

    def _finish_langsmith_run(
        self,
        run: Any | None,
        token: Any | None,
        *,
        stage_name: str,
        duration_ms: float,
        safe_outputs: dict[str, Any],
        error_class: str | None,
    ) -> None:
        if token is not None:
            _ACTIVE_LANGSMITH_RUN.reset(token)
        if run is None:
            return
        try:
            outputs = dict(safe_outputs)
            outputs["duration_ms"] = duration_ms
            run.end(
                outputs=outputs,
                error=error_class,
            )
            if self._langsmith_client is not None or (
                os.environ.get("LANGCHAIN_TRACING_V2") == "true"
            ):
                run.patch()
            if self._langsmith_sink is not None:
                self._langsmith_sink.append(
                    {
                        "id": str(run.id),
                        "parent_run_id": (
                            str(run.parent_run_id) if run.parent_run_id else None
                        ),
                        "name": run.name,
                        "run_type": run.run_type,
                        "inputs": dict(run.inputs or {}),
                        "outputs": dict(run.outputs or {}),
                        "error": run.error,
                    }
                )
        except Exception as exc:
            logger.warning(
                "langsmith_run_finish_failed",
                stage=stage_name,
                error_class=type(exc).__name__,
            )

    @contextmanager
    def trace_stage(
        self,
        stage_name: str,
        *,
        request_id: str | None = None,
        run_type: str = "chain",
        **attrs: Any,
    ) -> Iterator[dict[str, Any]]:
        """Record stage timing, parent-child spans, and sanitized metadata."""
        t0 = self._clock()
        safe_attrs = self.sanitize_attributes(dict(attrs))
        span_state: dict[str, Any] = {"status": "ok"}

        ls_run, ls_token = self._start_langsmith_run(
            stage_name=stage_name,
            request_id=request_id,
            run_type=run_type,
            safe_attrs=safe_attrs,
        )

        lf_cm: Any = None
        lf_entered = False
        if self._logfire_configured and self._logfire_mod is not None:
            try:
                lf_cm = self._logfire_mod.span(
                    f"rag.{stage_name}",
                    request_id=request_id,
                    **safe_attrs,
                )
                lf_cm.__enter__()
                lf_entered = True
            except Exception as exc:
                logger.warning(
                    "logfire_span_start_failed",
                    stage=stage_name,
                    error_class=type(exc).__name__,
                )
                lf_cm = None

        has_error = False
        try:
            yield span_state
        except BaseException as exc:
            has_error = True
            span_state["status"] = "error"
            span_state["error_class"] = type(exc).__name__
            raise
        finally:
            measured_ms = round(max(0.0, self._clock() - t0) * 1000.0, 2)
            explicit_dur = safe_attrs.pop("duration_ms", None)
            dur_ms = explicit_dur if explicit_dur is not None else measured_ms
            safe_out = self.sanitize_attributes(span_state)
            safe_out.pop("duration_ms", None)
            if lf_entered and lf_cm is not None:
                try:
                    if has_error and hasattr(lf_cm, "set_attribute"):
                        lf_cm.set_attribute("status", "error")
                        lf_cm.set_attribute(
                            "error_class", safe_out.get("error_class", "Error")
                        )
                    lf_cm.__exit__(None, None, None)
                except Exception as exc:
                    logger.warning(
                        "logfire_span_finish_failed",
                        stage=stage_name,
                        error_class=type(exc).__name__,
                    )
            self._finish_langsmith_run(
                ls_run,
                ls_token,
                stage_name=stage_name,
                duration_ms=dur_ms,
                safe_outputs=safe_out,
                error_class=safe_out.get("error_class"),
            )
            logger.info(
                "observability_stage",
                stage=stage_name,
                request_id=request_id,
                duration_ms=dur_ms,
                **safe_out,
                **safe_attrs,
            )

    def emit_telemetry_children(
        self,
        snapshot: ExecutionTelemetrySnapshot | None,
        *,
        request_id: str | None = None,
    ) -> None:
        """Emit failure-isolated retrospective aggregate summary spans/runs."""
        if snapshot is None:
            return
        try:
            for dec in snapshot.guardrail_decisions:
                stage_key = f"{dec.stage}_guardrail_summary"
                attrs: dict[str, Any] = {
                    "summary_mode": "retrospective_aggregate",
                    "guardrail_engine": dec.engine,
                    "allowed": dec.allowed,
                    "reason": dec.reason,
                    "triggered_rules": list(dec.triggered_rules),
                    "llm_calls_used": dec.llm_calls_used,
                }
                if dec.stage == "retrieval":
                    attrs["quarantined_count"] = len(dec.quarantined_chunk_ids)
                op_ms = snapshot.operation_latencies_ms.get(f"{dec.stage}_guardrail")
                if op_ms is not None:
                    attrs["reported_duration_ms"] = op_ms
                with self.trace_stage(
                    stage_key, request_id=request_id, run_type="tool", **attrs
                ) as st:
                    st["status"] = "ok" if dec.allowed else "blocked"

            if snapshot.intent_routing_strategy is not None:
                with self.trace_stage(
                    "intent_routing_summary",
                    request_id=request_id,
                    run_type="chain",
                    summary_mode="retrospective_aggregate",
                    intent_routing_strategy=snapshot.intent_routing_strategy,
                    llm_classification_invoked=snapshot.llm_classification_invoked,
                    intent_routing_reason=snapshot.intent_routing_reason,
                ):
                    pass

            if (snapshot.retrieval_attempts_started or 0) > 0:
                with self.trace_stage(
                    "retrieval_summary",
                    request_id=request_id,
                    run_type="retriever",
                    summary_mode="retrospective_aggregate",
                    retrieval_attempts_started=snapshot.retrieval_attempts_started,
                    retrieval_attempts_completed=snapshot.retrieval_attempts_completed,
                    chunk_count=len(snapshot.raw_retrieved_chunks),
                    reported_duration_ms=snapshot.retrieval_latency_ms,
                ) as st:
                    if snapshot.failed_operation == "retrieval":
                        st["status"] = "error"

            if snapshot.rerank_latency_ms is not None or snapshot.reranked_chunks:
                with self.trace_stage(
                    "rerank_summary",
                    request_id=request_id,
                    run_type="retriever",
                    summary_mode="retrospective_aggregate",
                    chunk_count=len(snapshot.reranked_chunks),
                    reported_duration_ms=snapshot.rerank_latency_ms,
                ):
                    pass

            if snapshot.assessment_outcomes:
                with self.trace_stage(
                    "context_assessment_summary",
                    request_id=request_id,
                    run_type="chain",
                    summary_mode="retrospective_aggregate",
                    outcomes=list(snapshot.assessment_outcomes),
                    selected_chunk_count=(
                        len(snapshot.selected_context_chunks)
                        if snapshot.selected_context_chunks is not None
                        else None
                    ),
                ):
                    pass

            if (snapshot.query_rewrites_started or 0) > 0:
                with self.trace_stage(
                    "query_rewrite_summary",
                    request_id=request_id,
                    run_type="chain",
                    summary_mode="retrospective_aggregate",
                    query_rewrites_started=snapshot.query_rewrites_started,
                    query_rewrites_completed=snapshot.query_rewrites_completed,
                ):
                    pass

            if (
                snapshot.generation_invoked is not None
                or snapshot.submitted_to_generation is not None
            ):
                with self.trace_stage(
                    "generation_summary",
                    request_id=request_id,
                    run_type="llm",
                    summary_mode="retrospective_aggregate",
                    submitted_to_generation=snapshot.submitted_to_generation,
                    context_prepared=snapshot.context_prepared,
                    model=snapshot.model,
                    provider=snapshot.provider,
                    reported_duration_ms=snapshot.generation_latency_ms,
                ) as st:
                    if snapshot.failed_operation == "generation":
                        st["status"] = "error"

            if (snapshot.llm_calls_attempted or 0) > 0 or (
                snapshot.physical_attempts or 0
            ) > 0:
                usage = snapshot.token_usage
                with self.trace_stage(
                    "gateway_summary",
                    request_id=request_id,
                    run_type="llm",
                    summary_mode="retrospective_aggregate",
                    llm_calls_attempted=snapshot.llm_calls_attempted,
                    physical_attempts=snapshot.physical_attempts,
                    retry_count=snapshot.retry_count,
                    fallback_count=snapshot.fallback_count,
                    cache_hits=snapshot.cache_hits,
                    token_accounting_status=snapshot.token_accounting_status,
                    prompt_tokens=usage.prompt_tokens if usage else None,
                    completion_tokens=usage.completion_tokens if usage else None,
                    total_tokens=usage.total_tokens if usage else None,
                ):
                    pass
        except Exception as exc:
            logger.warning(
                "observability_children_emit_failed",
                error_class=type(exc).__name__,
            )
