"""Minimal Portkey LLM gateway client for Phase 3B/3C baseline generation."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

from config.settings import Settings
from src.gateway.models import (
    GatewayAuthError,
    GatewayBudgetError,
    GatewayError,
    GatewayRateLimitError,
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
        prompt_tokens=(
            prompt_t
            if isinstance(prompt_t, int) and not isinstance(prompt_t, bool)
            else None
        ),
        completion_tokens=(
            comp_t if isinstance(comp_t, int) and not isinstance(comp_t, bool) else None
        ),
        total_tokens=(
            total_t
            if isinstance(total_t, int) and not isinstance(total_t, bool)
            else None
        ),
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
        sleep_fn: Callable[[float], None] = time.sleep,
        prompt_version: str = "v1",
        corpus_version: str = "v1",
    ) -> None:
        self._settings = settings
        self._allow_live_api = allow_live_api
        self._max_calls = (
            max_calls if max_calls is not None else settings.max_llm_calls_per_query
        )
        if isinstance(self._max_calls, bool) or self._max_calls < 1:
            raise ValueError("max_calls must be a positive integer")
        self._calls_used = 0
        self._physical_attempts = 0
        self._retry_count = 0
        self._cache_hits = 0
        self._exact_cache: dict[str, GatewayResponse] = {}
        self._client = client
        self._clock = clock
        self._sleep = sleep_fn
        self._prompt_version = prompt_version
        self._corpus_version = corpus_version

    @property
    def calls_used(self) -> int:
        """Number of logical LLM calls consumed (including failed attempts)."""
        return self._calls_used

    @property
    def physical_attempts(self) -> int:
        """Total physical API attempts including retries and fallback."""
        return self._physical_attempts

    @property
    def retry_count(self) -> int:
        """Number of transient retries executed."""
        return self._retry_count

    @property
    def cache_hits(self) -> int:
        """Number of exact-match cache hits."""
        return self._cache_hits

    @property
    def remaining_calls(self) -> int:
        """Remaining logical LLM calls in the current budget."""
        return max(0, self._max_calls - self._calls_used)

    def reset_budget(self) -> None:
        """Reset per-question logical call budget without dropping client state."""
        self._calls_used = 0
        self._physical_attempts = 0
        self._retry_count = 0

    def _validate_provider_policy(self) -> str:
        provider = self._settings.llm_provider.strip().lower()
        if self._settings.dev_max_daily_usd == 0.0 and provider != "google":
            raise GatewayAuthError(
                f"Provider {provider!r} is blocked when dev_max_daily_usd=0.0; "
                "use free-tier 'google' or configure a positive budget"
            )
        return provider

    def _build_portkey_client(self, *, remaining_seconds: float) -> Any:
        provider = self._validate_provider_policy()
        if self._client is not None:
            return self._client
        if not self._allow_live_api:
            raise GatewayAuthError(
                "Live LLM gateway calls require explicit allow_live_api=True"
            )

        pk_secret = self._settings.portkey_api_key
        portkey_key = pk_secret.get_secret_value().strip() if pk_secret else ""
        vk_secret = self._settings.portkey_virtual_key
        virtual_key = vk_secret.get_secret_value().strip() if vk_secret else ""
        gemini_secret = self._settings.gemini_api_key
        gemini_key = gemini_secret.get_secret_value().strip() if gemini_secret else ""
        oai_secret = self._settings.openai_api_key
        openai_key = oai_secret.get_secret_value().strip() if oai_secret else ""

        request_timeout_ms = max(1, int(remaining_seconds * 1000))
        kwargs: dict[str, Any] = {
            "request_timeout": request_timeout_ms,
        }
        if portkey_key:
            kwargs["api_key"] = portkey_key
        else:
            # Self-hosted open-source Portkey gateway does not require Cloud key.
            kwargs["base_url"] = self._settings.portkey_base_url
            kwargs["api_key"] = "self-hosted"

        if virtual_key:
            if self._settings.dev_max_daily_usd == 0.0:
                raise GatewayAuthError(
                    "PORTKEY_VIRTUAL_KEY is disallowed when dev_max_daily_usd=0.0 "
                    "to prevent unintended paid routing; use GEMINI_API_KEY"
                )
            kwargs["virtual_key"] = virtual_key
            kwargs["provider"] = provider
        elif provider == "google":
            if not gemini_key:
                raise GatewayAuthError(
                    "GEMINI_API_KEY is required for Google Gemini Portkey routing"
                )
            kwargs["provider"] = "google"
            kwargs["Authorization"] = f"Bearer {gemini_key}"
        else:
            if not openai_key:
                raise GatewayAuthError(
                    f"OPENAI_API_KEY is required for provider {provider!r}"
                )
            kwargs["provider"] = provider
            kwargs["Authorization"] = f"Bearer {openai_key}"

        try:
            from portkey_ai import Portkey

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

    def _cache_key(self, model: str, messages: Sequence[dict[str, str]]) -> str:
        payload = {
            "provider": self._settings.llm_provider,
            "model": model,
            "prompt_version": self._prompt_version,
            "corpus_version": self._corpus_version,
            "messages": [dict(m) for m in messages],
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _extract_retry_after(exc: Exception) -> float | None:
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None)
        if headers is None:
            return None
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is None:
            return None
        try:
            val = float(raw)
            return val if val >= 0.0 else None
        except (TypeError, ValueError):
            return None

    def _invoke_once(
        self,
        *,
        client: Any,
        model: str,
        messages: Sequence[dict[str, str]],
        effective_deadline: float,
    ) -> GatewayResponse:
        remaining = effective_deadline - self._clock()
        if remaining <= 0.0:
            raise GatewayTimeoutError(
                "Request deadline exceeded before LLM gateway submission"
            )
        self._physical_attempts += 1
        call_start = self._clock()
        try:
            raw_resp = client.chat.completions.create(
                model=model,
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
                    "LLM gateway rejected authentication credentials",
                    http_status=status if isinstance(status, int) else None,
                    failure_stage="gateway_auth",
                ) from None
            if status == 429 or exc_name == "RateLimitError":
                err = GatewayRateLimitError(
                    "LLM gateway rate limit exceeded (HTTP 429)",
                    http_status=429,
                    failure_stage="rate_limit",
                )
                err._retry_after = self._extract_retry_after(exc)  # type: ignore[attr-defined]
                raise err from None
            if isinstance(exc, TimeoutError) or "Timeout" in exc_name:
                raise GatewayTimeoutError(
                    "LLM gateway request timed out",
                    failure_stage="deadline",
                ) from None
            valid_status = status if isinstance(status, int) else None
            raise GatewayError(
                f"LLM gateway request failed ({exc_name})",
                http_status=valid_status,
                failure_stage="gateway_http" if valid_status else "gateway_transport",
            ) from None

        end_time = self._clock()
        if end_time > effective_deadline:
            raise GatewayTimeoutError(
                "LLM gateway response arrived after shared request deadline",
                failure_stage="deadline",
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
            else model
        )
        token_usage = _extract_token_usage(getattr(raw_resp, "usage", None))
        latency_ms = round(max(0.0, end_time - call_start) * 1000.0, 2)
        return GatewayResponse(
            content=content.strip(),
            model=resolved_model,
            provider=self._settings.llm_provider,
            latency_ms=latency_ms,
            token_usage=token_usage,
            physical_attempts=self._physical_attempts,
            retry_count=self._retry_count,
        )

    def create_chat_completion(
        self,
        *,
        messages: Sequence[dict[str, str]],
        deadline: float | None = None,
        use_cache: bool | None = None,
    ) -> GatewayResponse:
        """Execute a budget- and deadline-bounded chat completion with retries."""
        if not messages:
            raise GatewayError("messages must not be empty")

        cache_allowed = (
            use_cache if use_cache is not None else self._settings.portkey_cache_enabled
        )
        if cache_allowed:
            ckey = self._cache_key(self._settings.llm_model, messages)
            cached = self._exact_cache.get(ckey)
            if cached is not None:
                self._cache_hits += 1
                return cached.model_copy(update={"cache_hit": True, "latency_ms": 0.0})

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

        # Consume logical call budget once per logical invocation.
        self._calls_used += 1
        max_retries = self._settings.portkey_max_retries
        last_exc: Exception | None = None
        resp: GatewayResponse | None = None

        for attempt in range(max_retries + 1):
            try:
                resp = self._invoke_once(
                    client=client,
                    model=self._settings.llm_model,
                    messages=messages,
                    effective_deadline=effective_deadline,
                )
                break
            except GatewayAuthError:
                raise
            except GatewayError as exc:
                last_exc = exc
                is_transient = isinstance(
                    exc, (GatewayRateLimitError, GatewayTimeoutError)
                ) or (exc.http_status in (429, 502, 503, 504))
                if not is_transient or attempt >= max_retries:
                    break
                retry_after = getattr(exc, "_retry_after", None)
                backoff = self._settings.portkey_retry_base_delay_seconds * (2**attempt)
                delay = max(retry_after or 0.0, backoff)
                rem_after = effective_deadline - self._clock()
                if delay <= 0.0:
                    delay = 0.0
                if rem_after <= delay or rem_after <= 0.0:
                    raise GatewayTimeoutError(
                        "Retry delay would exceed shared request deadline",
                        failure_stage="deadline",
                    ) from None
                self._retry_count += 1
                if delay > 0.0:
                    self._sleep(delay)

        if resp is None and self._settings.portkey_fallback_model:
            fallback_model = self._settings.portkey_fallback_model.strip()
            if (
                fallback_model
                and fallback_model != self._settings.llm_model
                and (effective_deadline - self._clock()) > 0.0
            ):
                self._validate_provider_policy()
                resp = self._invoke_once(
                    client=client,
                    model=fallback_model,
                    messages=messages,
                    effective_deadline=effective_deadline,
                )

        if resp is None:
            assert last_exc is not None
            raise last_exc

        if cache_allowed:
            self._exact_cache[ckey] = resp

        logger.info(
            "gateway_completion_succeeded",
            provider=self._settings.llm_provider,
            model=resp.model,
            latency_ms=resp.latency_ms,
            calls_used=self._calls_used,
            physical_attempts=resp.physical_attempts,
            retry_count=resp.retry_count,
            cache_hit=False,
            prompt_tokens=resp.token_usage.prompt_tokens,
            completion_tokens=resp.token_usage.completion_tokens,
            total_tokens=resp.token_usage.total_tokens,
        )
        return resp


_GEMINI_OPENAI_COMPAT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)


class DirectGeminiGatewayClient:
    """Direct Google Gemini OpenAI-compatible client (no Portkey key required)."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_live_api: bool = False,
        max_calls: int | None = None,
        http_client: Any | None = None,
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
        self._http_client = http_client
        self._clock = clock

    @property
    def calls_used(self) -> int:
        """Number of logical LLM calls consumed (including failed attempts)."""
        return self._calls_used

    @property
    def remaining_calls(self) -> int:
        """Remaining logical LLM calls in the current budget."""
        return max(0, self._max_calls - self._calls_used)

    def reset_budget(self) -> None:
        """Reset per-question logical call budget without dropping client state."""
        self._calls_used = 0

    def _validate_policy_and_key(self) -> str:
        provider = self._settings.llm_provider.strip().lower()
        if provider != "google":
            raise GatewayAuthError(
                "direct_gemini backend requires llm_provider='google'"
            )
        if self._http_client is not None:
            return "injected"
        if not self._allow_live_api:
            raise GatewayAuthError(
                "Live LLM gateway calls require explicit allow_live_api=True"
            )
        secret = self._settings.gemini_api_key
        gemini_key = secret.get_secret_value().strip() if secret else ""
        if not gemini_key:
            raise GatewayAuthError(
                "GEMINI_API_KEY is required for direct_gemini backend"
            )
        return gemini_key

    def create_chat_completion(
        self,
        *,
        messages: Sequence[dict[str, str]],
        deadline: float | None = None,
    ) -> GatewayResponse:
        """Execute a single budget- and deadline-bounded Gemini chat completion."""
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
                "Request deadline exceeded before Gemini gateway submission"
            )

        api_key = self._validate_policy_and_key()

        # Consume logical call budget before submission, including failed calls.
        self._calls_used += 1
        call_start = self._clock()
        payload = {
            "model": self._settings.llm_model,
            "messages": list(messages),
            "temperature": self._settings.llm_temperature,
            "max_tokens": self._settings.llm_max_output_tokens,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            if self._http_client is not None:
                resp = self._http_client.post(
                    _GEMINI_OPENAI_COMPAT_URL,
                    json=payload,
                    headers=headers,
                    timeout=remaining,
                )
            else:
                import httpx

                with httpx.Client(timeout=remaining) as client:
                    resp = client.post(
                        _GEMINI_OPENAI_COMPAT_URL,
                        json=payload,
                        headers=headers,
                        timeout=remaining,
                    )
        except Exception as exc:
            exc_name = type(exc).__name__
            if isinstance(exc, TimeoutError) or "Timeout" in exc_name:
                raise GatewayTimeoutError(
                    "Direct Gemini request timed out",
                    failure_stage="deadline",
                ) from None
            raise GatewayError(
                f"Direct Gemini request failed ({exc_name})",
                failure_stage="gateway_transport",
            ) from None

        end_time = self._clock()
        if end_time > effective_deadline:
            raise GatewayTimeoutError(
                "Direct Gemini response arrived after shared request deadline",
                failure_stage="deadline",
            )

        status_code = getattr(resp, "status_code", None)
        if status_code in (401, 403):
            raise GatewayAuthError(
                "Direct Gemini rejected GEMINI_API_KEY",
                http_status=status_code,
                failure_stage="gateway_auth",
            )
        if status_code == 429:
            raise GatewayRateLimitError(
                "Direct Gemini rate limit exceeded (HTTP 429)",
                http_status=429,
                failure_stage="rate_limit",
            )
        if not isinstance(status_code, int) or status_code < 200 or status_code >= 300:
            valid_status = status_code if isinstance(status_code, int) else None
            raise GatewayError(
                f"Direct Gemini returned HTTP {status_code}",
                http_status=valid_status,
                failure_stage="gateway_http",
            )

        try:
            body = resp.json()
        except Exception:
            raise GatewayError(
                "Direct Gemini returned non-JSON response",
                http_status=status_code,
                failure_stage="response_parse",
            ) from None

        if not isinstance(body, dict):
            raise GatewayError(
                "Direct Gemini returned malformed JSON object",
                http_status=status_code,
                failure_stage="response_parse",
            )

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise GatewayError(
                "Direct Gemini returned empty or malformed choices",
                http_status=status_code,
                failure_stage="response_parse",
            )
        first_msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = first_msg.get("content") if isinstance(first_msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise GatewayError(
                "Direct Gemini returned empty completion content",
                http_status=status_code,
                failure_stage="response_parse",
            )

        model_name = body.get("model")
        resolved_model = (
            model_name.strip()
            if isinstance(model_name, str) and model_name.strip()
            else self._settings.llm_model
        )
        usage_raw = body.get("usage")
        token_usage = TokenUsage()
        if isinstance(usage_raw, dict):
            pt = usage_raw.get("prompt_tokens")
            ct = usage_raw.get("completion_tokens")
            tt = usage_raw.get("total_tokens")
            token_usage = TokenUsage(
                prompt_tokens=pt
                if isinstance(pt, int) and not isinstance(pt, bool)
                else None,
                completion_tokens=ct
                if isinstance(ct, int) and not isinstance(ct, bool)
                else None,
                total_tokens=tt
                if isinstance(tt, int) and not isinstance(tt, bool)
                else None,
            )

        latency_ms = round(max(0.0, end_time - call_start) * 1000.0, 2)
        logger.info(
            "gateway_completion_succeeded",
            backend="direct_gemini",
            provider="google",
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
            provider="google",
            latency_ms=latency_ms,
            token_usage=token_usage,
        )


def build_gateway_client(
    settings: Settings,
    *,
    allow_live_api: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> DirectGeminiGatewayClient | PortkeyGatewayClient:
    """Construct the explicitly configured gateway backend (no auto-fallback)."""
    if settings.llm_gateway_backend == "direct_gemini":
        return DirectGeminiGatewayClient(
            settings,
            allow_live_api=allow_live_api,
            clock=clock,
        )
    if settings.llm_gateway_backend == "portkey":
        return PortkeyGatewayClient(
            settings,
            allow_live_api=allow_live_api,
            clock=clock,
        )
    raise GatewayError(
        f"Unsupported llm_gateway_backend: {settings.llm_gateway_backend!r}"
    )
