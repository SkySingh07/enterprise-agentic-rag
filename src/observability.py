"""Configurable, privacy-safe Logfire and LangSmith observability (Phase 7)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from config.settings import Settings
from src.logging import get_logger, redact_value

logger = get_logger(__name__)


class ObservabilityManager:
    """Manages optional Logfire and LangSmith telemetry without raw payload leaks."""

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._logfire_mod: Any = None
        self._logfire_configured = False
        self._langsmith_active = False

    @property
    def logfire_active(self) -> bool:
        return self._logfire_configured

    @property
    def langsmith_active(self) -> bool:
        return self._langsmith_active

    def configure(self) -> None:
        """Configure optional external telemetry only when explicitly enabled."""
        if self._settings.logfire_enabled:
            tok = self._settings.logfire_token
            tok_val = tok.get_secret_value().strip() if tok is not None else ""
            if tok_val:
                try:
                    import logfire

                    logfire.configure(
                        token=tok_val,
                        send_to_logfire="if-token-present",
                        service_name="enterprise-agentic-rag",
                        environment=self._settings.app_env,
                        console=False,
                        inspect_arguments=False,
                    )
                    self._logfire_mod = logfire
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
            if ls_val:
                os.environ["LANGCHAIN_TRACING_V2"] = "true"
                os.environ["LANGCHAIN_PROJECT"] = self._settings.langsmith_project
                os.environ["LANGCHAIN_API_KEY"] = ls_val
                if not self._settings.observability_capture_raw_text:
                    os.environ["LANGCHAIN_HIDE_INPUTS"] = "true"
                    os.environ["LANGCHAIN_HIDE_OUTPUTS"] = "true"
                self._langsmith_active = True
            else:
                os.environ["LANGCHAIN_TRACING_V2"] = "false"
                logger.info(
                    "langsmith_skipped_missing_key",
                    langsmith_enabled=True,
                )
        else:
            os.environ["LANGCHAIN_TRACING_V2"] = "false"

    def sanitize_attributes(self, attrs: dict[str, Any]) -> dict[str, Any]:
        """Redact secrets and raw RAG/LLM text unless explicitly opted in."""
        if self._settings.observability_capture_raw_text:
            filtered = {
                k: v
                for k, v in attrs.items()
                if k not in {"api_key", "token", "authorization", "credentials"}
            }
            return dict(redact_value(filtered))
        return dict(redact_value(attrs))

    @contextmanager
    def trace_stage(
        self,
        stage_name: str,
        *,
        request_id: str | None = None,
        **attrs: Any,
    ) -> Iterator[dict[str, Any]]:
        """Record stage timing, status, and sanitized metadata."""
        t0 = self._clock()
        safe_attrs = self.sanitize_attributes(dict(attrs))
        span_state: dict[str, Any] = {"status": "ok"}

        if self._logfire_configured and self._logfire_mod is not None:
            cm = self._logfire_mod.span(
                f"rag.{stage_name}",
                request_id=request_id,
                **safe_attrs,
            )
        else:
            cm = None

        try:
            if cm is not None:
                with cm:
                    yield span_state
            else:
                yield span_state
        except Exception as exc:
            span_state["status"] = "error"
            span_state["error_class"] = type(exc).__name__
            raise
        finally:
            dur_ms = round(max(0.0, self._clock() - t0) * 1000.0, 2)
            logger.info(
                "observability_stage",
                stage=stage_name,
                request_id=request_id,
                duration_ms=dur_ms,
                **self.sanitize_attributes(span_state),
                **safe_attrs,
            )
