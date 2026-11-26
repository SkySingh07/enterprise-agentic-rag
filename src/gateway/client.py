"""Minimal Portkey LLM gateway client for Phase 3B baseline generation."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from config.settings import Settings
from src.gateway.models import (
    GatewayAuthError,
    GatewayBudgetError,
    GatewayError,
    GatewayResponse,
    GatewayTimeoutError,
    TokenUsage,
)
from src.logging import get_logger

logger = get_logger(__name__)


def _extract_token_usage(usage_obj: Any) -> TokenUsage:
    if usage_obj is None:
        return TokenUsage()
    prompt_t = getattr(usage_obj, "prompt_tokens", None)
    comp_t = getattr(usage_obj, "completion_tokens", None)
    total_t = getattr(usage_obj, "total_tokens", None)
    return TokenUsage(
        prompt_tokens=prompt_t
        if isinstance(prompt_t, int) and not isinstance(prompt_t, bool)
        else None,
        completion_tokens=comp_t
        if isinstance(comp_t, int) and not isinstance(comp_t, bool)
        else None,
        total_tokens=total_t
        if isinstance(total_t, int) and not isinstance(total_t, bool)
        else None,
    )


class PortkeyGatewayClient:
    """Centralized Portkey client with deadline and call-budget control."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_live_api: bool = False,
        max_calls: int | None = None,
        client: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._allow_live_api = allow_live_api
        self._max_calls = (
            max_calls if max_calls is not None else settings.max_llm_calls_per_query
        )
        if isinstance(self._max_calls, bool) or self._max_calls < 1:
            raise ValueError("max_calls must be a positive integer")
        self._calls_used = 0
        self._client = client
        self._clock = clock

    @property
    def calls_used(self) -> int:
        """Number of logical LLM calls consumed (including failed attempts)."""
        return self._calls_used

    @property
    def remaining_calls(self) -> int:
        """Remaining logical LLM calls in the current budget."""
        return max(0, self._max_calls - self._calls_used)

    def _build_portkey_client(self, *, remaining_seconds: float) -> Any:
        if self._client is not None:
            return self._client
        if not self._allow_live_api:
            raise GatewayAuthError(
                "Live LLM gateway calls require explicit allow_live_api=True"
            )

        pk_secret = self._settings.portkey_api_key
        portkey_key = pk_secret.get_secret_value().strip() if pk_secret else ""
        if not portkey_key:
            raise GatewayAuthError(
                "PORTKEY_API_KEY is required for live Portkey gateway calls"
            )

        vk_secret = self._settings.portkey_virtual_key
        virtual_key = vk_secret.get_secret_value().strip() if vk_secret else ""
        oai_secret = self._settings.openai_api_key
        openai_key = oai_secret.get_secret_value().strip() if oai_secret else ""

        if not virtual_key and not openai_key:
            raise GatewayAuthError(
                "PORTKEY_VIRTUAL_KEY or OPENAI_API_KEY is required for live calls"
            )

        request_timeout_ms = max(1, int(remaining_seconds * 1000))
        try:
            from portkey_ai import Portkey

            kwargs: dict[str, Any] = {
                "api_key": portkey_key,
                "request_timeout": request_timeout_ms,
            }
            if virtual_key:
                kwargs["virtual_key"] = virtual_key
            else:
                kwargs["provider"] = self._settings.llm_provider
                kwargs["Authorization"] = f"Bearer {openai_key}"

            client = Portkey(**kwargs)
            if hasattr(client, "openai_client") and hasattr(
                client.openai_client, "with_options"
            ):
                client.openai_client = client.openai_client.with_options(
                    max_retries=0,
                    timeout=remaining_seconds,
                )
            return client
        except GatewayError:
            raise
        except Exception:
            raise GatewayError("Failed to initialize Portkey gateway client") from None

    def create_chat_completion(
        self,
        *,
        messages: Sequence[dict[str, str]],
        deadline: float | None = None,
    ) -> GatewayResponse:
        """Execute a single budget- and deadline-bounded chat completion."""
        if not messages:
            raise GatewayError("messages must not be empty")

        if self._calls_used >= self._max_calls:
            raise GatewayBudgetError(
                f"Logical LLM call budget exhausted "
                f"({self._calls_used}/{self._max_calls})"
            )

        effective_deadline = (
            deadline
            if deadline is not None
            else self._clock() + float(self._settings.request_timeout_seconds)
        )
        remaining = effective_deadline - self._clock()
        if remaining <= 0.0:
            raise GatewayTimeoutError(
                "Request deadline exceeded before LLM gateway submission"
            )

        client = self._build_portkey_client(remaining_seconds=remaining)

        # Consume logical call budget before submission, including failed calls.
        self._calls_used += 1
        call_start = self._clock()
        try:
            raw_resp = client.chat.completions.create(
                model=self._settings.llm_model,
                messages=list(messages),
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_output_tokens,
                timeout=remaining,
            )
        except Exception as exc:
            exc_name = type(exc).__name__
            status = getattr(exc, "status_code", getattr(exc, "status", None))
            if status in (401, 403) or exc_name in {
                "AuthenticationError",
                "PermissionDeniedError",
            }:
                raise GatewayAuthError(
                    "LLM gateway rejected authentication credentials"
                ) from None
            if isinstance(exc, TimeoutError) or "Timeout" in exc_name:
                raise GatewayTimeoutError("LLM gateway request timed out") from None
            raise GatewayError(f"LLM gateway request failed ({exc_name})") from None

        end_time = self._clock()
        if end_time > effective_deadline:
            raise GatewayTimeoutError(
                "LLM gateway response arrived after shared request deadline"
            )

        choices = getattr(raw_resp, "choices", None)
        if not choices or not isinstance(choices, Sequence):
            raise GatewayError("LLM gateway returned empty or malformed choices")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise GatewayError("LLM gateway returned empty completion content")

        model_name = getattr(raw_resp, "model", None)
        resolved_model = (
            model_name.strip()
            if isinstance(model_name, str) and model_name.strip()
            else self._settings.llm_model
        )
        token_usage = _extract_token_usage(getattr(raw_resp, "usage", None))
        latency_ms = round(max(0.0, end_time - call_start) * 1000.0, 2)

        logger.info(
            "gateway_completion_succeeded",
            provider=self._settings.llm_provider,
            model=resolved_model,
            latency_ms=latency_ms,
            calls_used=self._calls_used,
            prompt_tokens=token_usage.prompt_tokens,
            completion_tokens=token_usage.completion_tokens,
            total_tokens=token_usage.total_tokens,
        )

        return GatewayResponse(
            content=content.strip(),
            model=resolved_model,
            provider=self._settings.llm_provider,
            latency_ms=latency_ms,
            token_usage=token_usage,
        )
