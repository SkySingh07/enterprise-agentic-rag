"""Centralized LLM gateway clients with connection pooling and bounded retries.

Timeout & Cancellation Semantics:
    - Request deadlines (``request_timeout_seconds=30``) are enforced cooperatively
      via monotonic clock checks before each attempt, before/after backoff sleep,
      and upon response arrival (late-response rejection).
    - Socket/read timeouts passed to ``httpx`` or the Portkey SDK bound individual
      transport calls, but synchronous HTTP calls on a worker thread cannot be
      hard-aborted mid-flight if the underlying socket blocks in C/OS code.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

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
from src.gateway.pacing import RequestPacer
from src.logging import get_logger

logger = get_logger(__name__)

_RETRYABLE_HTTP_STATUSES = frozenset({502, 503, 504})
_MAX_BACKOFF_SECONDS = 30.0
_QUOTA_KEYWORDS = (
    "quota",
    "insufficient_quota",
    "billing",
    "credit",
    "resource_exhausted",
)
_TRANSIENT_RATE_LIMIT_KEYWORDS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "requests per minute",
    "tokens per minute",
    "transient",
)


def _extract_token_usage(usage_obj: Any) -> TokenUsage:
    if usage_obj is None:
        return TokenUsage()
    if isinstance(usage_obj, dict):
        prompt_t = usage_obj.get("prompt_tokens")
        comp_t = usage_obj.get("completion_tokens")
        total_t = usage_obj.get("total_tokens")
    else:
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


def _parse_retry_after(
    raw: Any,
    *,
    now_wall_clock: Callable[[], float] = time.time,
) -> float | None:
    """Parse Retry-After header (delta-seconds or HTTP-date); reject invalid values."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) and val >= 0.0 else None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if math.isfinite(val) and val >= 0.0 else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    delta = dt.timestamp() - now_wall_clock()
    if not math.isfinite(delta):
        return None
    return max(0.0, delta)


def _is_quota_exhausted_text(*parts: str) -> bool:
    combined = " ".join(p for p in parts if p).lower()
    return any(kw in combined for kw in _QUOTA_KEYWORDS)


def _is_explicit_transient_429(
    *,
    retry_after: float | None,
    headers: Any = None,
    parts: Sequence[str] = (),
) -> bool:
    """Retry 429 only when Retry-After and transient rate-limit evidence exist."""
    if retry_after is None:
        return False
    if _is_quota_exhausted_text(*parts):
        return False
    combined = " ".join(p for p in parts if p).lower()
    return any(kw in combined for kw in _TRANSIENT_RATE_LIMIT_KEYWORDS)


def _is_connect_exception(exc: Exception) -> bool:
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError)):
        return True
    exc_name = type(exc).__name__
    return exc_name in {"ConnectError", "ConnectTimeout", "APIConnectionError"}


def _compute_backoff_delay(
    *,
    base_delay: float,
    attempt: int,
    retry_after: float | None,
    rng: Callable[[], float],
) -> float:
    raw_exp = min(_MAX_BACKOFF_SECONDS, max(0.0, base_delay) * (2**attempt))
    rand_val = rng()
    if not isinstance(rand_val, (int, float)) or not math.isfinite(float(rand_val)):
        rand_val = 0.5
    clamped = max(0.0, min(1.0, float(rand_val)))
    jittered = raw_exp * (0.5 + 0.5 * clamped)
    if retry_after is not None:
        return max(retry_after, jittered)
    return jittered


class _BaseGatewayClient:
    """Shared budget, deadline, cache, and bounded-retry orchestration."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_live_api: bool = False,
        max_calls: int | None = None,
        max_physical_attempts: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
        wall_clock: Callable[[], float] = time.time,
        prompt_version: str = "v1",
        corpus_version: str = "v1",
        request_pacer: RequestPacer | None = None,
    ) -> None:
        self._settings = settings
        self._allow_live_api = allow_live_api
        self._max_calls = (
            max_calls if max_calls is not None else settings.max_llm_calls_per_query
        )
        if isinstance(self._max_calls, bool) or self._max_calls < 1:
            raise ValueError("max_calls must be a positive integer")
        self._max_physical_attempts = (
            max_physical_attempts
            if max_physical_attempts is not None
            else settings.max_physical_attempts_per_query
        )
        if (
            isinstance(self._max_physical_attempts, bool)
            or self._max_physical_attempts < 1
        ):
            raise ValueError("max_physical_attempts must be a positive integer")

        self._calls_used = 0
        self._physical_attempts = 0
        self._retry_count = 0
        self._fallback_count = 0
        self._pacing_latency_ms = 0.0
        self._cache_hits = 0
        self._exact_cache: dict[str, GatewayResponse] = {}
        self._clock = clock
        self._sleep = sleep_fn
        self._rng = rng
        self._wall_clock = wall_clock
        self._prompt_version = prompt_version
        self._corpus_version = corpus_version
        self._request_pacer = request_pacer
        self._pacing_latency_ms = 0.0

    @property
    def has_request_pacer(self) -> bool:
        """Whether physical transport attempts are paced by an attached pacer."""
        return self._request_pacer is not None

    @property
    def pacing_latency_ms(self) -> float:
        """Accumulated pacing wait milliseconds in the current budget window."""
        return round(self._pacing_latency_ms, 2)

    @property
    def calls_used(self) -> int:
        """Number of logical LLM calls consumed (including failed attempts)."""
        return self._calls_used

    @property
    def physical_attempts(self) -> int:
        """Total physical API attempts executed (initial + retries + fallback)."""
        return self._physical_attempts

    @property
    def retry_count(self) -> int:
        """Number of transient retries actually executed."""
        return self._retry_count

    @property
    def fallback_count(self) -> int:
        """Number of fallback model attempts executed."""
        return self._fallback_count

    @property
    def cache_hits(self) -> int:
        """Number of exact-match cache hits."""
        return self._cache_hits

    @property
    def remaining_calls(self) -> int:
        """Remaining logical LLM calls in the current budget."""
        return max(0, self._max_calls - self._calls_used)

    @property
    def remaining_physical_attempts(self) -> int:
        """Remaining physical API attempts in the current budget."""
        return max(0, self._max_physical_attempts - self._physical_attempts)

    def reset_budget(self) -> None:
        """Reset per-request budgets without dropping pooled transport or cache."""
        self._calls_used = 0
        self._physical_attempts = 0
        self._retry_count = 0
        self._fallback_count = 0
        self._pacing_latency_ms = 0.0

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

    def _validate_provider_policy(self) -> str:
        raise NotImplementedError

    def _prepare_transport(self, *, remaining_seconds: float) -> Any:
        raise NotImplementedError

    def _invoke_once(
        self,
        *,
        transport: Any,
        model: str,
        messages: Sequence[dict[str, str]],
        effective_deadline: float,
        max_tokens: int | None = None,
    ) -> GatewayResponse:
        raise NotImplementedError

    def create_chat_completion(
        self,
        *,
        messages: Sequence[dict[str, str]],
        deadline: float | None = None,
        use_cache: bool | None = None,
        max_tokens: int | None = None,
        attempt_timeout_seconds: float | None = None,
        max_retries_override: int | None = None,
    ) -> GatewayResponse:
        """Execute a budget-, deadline-, and retry-bounded chat completion."""
        if not messages:
            raise GatewayError("messages must not be empty")

        effective_deadline = (
            deadline
            if deadline is not None
            else self._clock() + float(self._settings.request_timeout_seconds)
        )
        remaining = effective_deadline - self._clock()
        if remaining <= 0.0:
            raise GatewayTimeoutError(
                "Request deadline exceeded before LLM gateway submission",
                failure_stage="deadline",
            )

        self._validate_provider_policy()

        cache_allowed = (
            use_cache if use_cache is not None else self._settings.portkey_cache_enabled
        )
        if cache_allowed:
            ckey = self._cache_key(self._settings.llm_model, messages)
            cached = self._exact_cache.get(ckey)
            if cached is not None:
                self._cache_hits += 1
                # Cache hit consumes 0 logical calls, 0 attempts, and 0 fresh tokens.
                return cached.model_copy(
                    update={
                        "cache_hit": True,
                        "latency_ms": 0.0,
                        "physical_attempts": 0,
                        "retry_count": 0,
                        "fallback_used": False,
                        "backoff_latency_ms": 0.0,
                        "pacing_latency_ms": 0.0,
                        "token_usage": TokenUsage(),
                    }
                )

        if self._calls_used >= self._max_calls:
            raise GatewayBudgetError(
                f"Logical LLM call budget exhausted "
                f"({self._calls_used}/{self._max_calls})"
            )
        if self._physical_attempts >= self._max_physical_attempts:
            raise GatewayBudgetError(
                f"Physical LLM attempt budget exhausted "
                f"({self._physical_attempts}/{self._max_physical_attempts})"
            )

        transport = self._prepare_transport(remaining_seconds=remaining)

        # Consume 1 logical call budget for this logical completion invocation.
        self._calls_used += 1
        max_retries = (
            max_retries_override
            if max_retries_override is not None
            else self._settings.portkey_max_retries
        )
        last_exc: GatewayError | None = None
        resp: GatewayResponse | None = None
        call_physical_attempts = 0
        call_retries = 0
        call_backoff_ms = 0.0
        call_pacing_ms = 0.0
        used_fallback = False

        for attempt in range(max_retries + 1):
            if self._physical_attempts >= self._max_physical_attempts:
                break
            if self._request_pacer is not None:
                wait_ms = self._request_pacer.wait_for_slot(deadline=effective_deadline)
                call_pacing_ms += wait_ms
                self._pacing_latency_ms += wait_ms
            attempt_deadline = (
                min(effective_deadline, self._clock() + attempt_timeout_seconds)
                if attempt_timeout_seconds is not None
                else effective_deadline
            )
            try:
                call_physical_attempts += 1
                resp = self._invoke_once(
                    transport=transport,
                    model=self._settings.llm_model,
                    messages=messages,
                    effective_deadline=attempt_deadline,
                    max_tokens=max_tokens,
                )
                break
            except GatewayAuthError:
                raise
            except GatewayError as exc:
                last_exc = exc
                if not exc.retryable or attempt >= max_retries:
                    break
                if self._physical_attempts >= self._max_physical_attempts:
                    break

                retry_after = getattr(exc, "_retry_after", None)
                delay = _compute_backoff_delay(
                    base_delay=self._settings.portkey_retry_base_delay_seconds,
                    attempt=attempt,
                    retry_after=retry_after,
                    rng=self._rng,
                )
                rem_after = effective_deadline - self._clock()
                if rem_after <= delay or rem_after <= 0.0:
                    raise GatewayTimeoutError(
                        "Retry delay would exceed shared request deadline",
                        failure_stage="deadline",
                    ) from None

                self._retry_count += 1
                call_retries += 1
                if delay > 0.0:
                    self._sleep(delay)
                    call_backoff_ms += round(delay * 1000.0, 2)
                    if effective_deadline - self._clock() <= 0.0:
                        raise GatewayTimeoutError(
                            "Request deadline exceeded during retry backoff",
                            failure_stage="deadline",
                        ) from None

        if (
            resp is None
            and last_exc is not None
            and last_exc.retryable
            and self._settings.portkey_fallback_model
        ):
            fallback_model = self._settings.portkey_fallback_model.strip()
            if (
                fallback_model
                and fallback_model != self._settings.llm_model
                and self._physical_attempts < self._max_physical_attempts
                and (effective_deadline - self._clock()) > 0.0
            ):
                self._validate_provider_policy()
                if self._request_pacer is not None:
                    wait_ms = self._request_pacer.wait_for_slot(
                        deadline=effective_deadline
                    )
                    call_pacing_ms += wait_ms
                    self._pacing_latency_ms += wait_ms
                self._fallback_count += 1
                used_fallback = True
                call_physical_attempts += 1
                attempt_deadline = (
                    min(effective_deadline, self._clock() + attempt_timeout_seconds)
                    if attempt_timeout_seconds is not None
                    else effective_deadline
                )
                resp = self._invoke_once(
                    transport=transport,
                    model=fallback_model,
                    messages=messages,
                    effective_deadline=attempt_deadline,
                    max_tokens=max_tokens,
                )

        if resp is None:
            assert last_exc is not None
            raise last_exc

        resp = resp.model_copy(
            update={
                "physical_attempts": call_physical_attempts,
                "retry_count": call_retries,
                "fallback_used": used_fallback,
                "backoff_latency_ms": round(call_backoff_ms, 2),
                "pacing_latency_ms": round(call_pacing_ms, 2),
            }
        )

        if cache_allowed:
            self._exact_cache[ckey] = resp

        logger.info(
            "gateway_completion_succeeded",
            provider=self._settings.llm_provider,
            model=resp.model,
            latency_ms=resp.latency_ms,
            backoff_latency_ms=resp.backoff_latency_ms,
            calls_used=self._calls_used,
            physical_attempts=self._physical_attempts,
            retry_count=self._retry_count,
            fallback_used=used_fallback,
            cache_hit=False,
            prompt_tokens=resp.token_usage.prompt_tokens,
            completion_tokens=resp.token_usage.completion_tokens,
            total_tokens=resp.token_usage.total_tokens,
        )
        return resp


class PortkeyGatewayClient(_BaseGatewayClient):
    """Centralized Portkey client with client reuse, deadlines, and budgets."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_live_api: bool = False,
        max_calls: int | None = None,
        max_physical_attempts: int | None = None,
        client: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
        wall_clock: Callable[[], float] = time.time,
        prompt_version: str = "v1",
        corpus_version: str = "v1",
        request_pacer: RequestPacer | None = None,
    ) -> None:
        super().__init__(
            settings,
            allow_live_api=allow_live_api,
            max_calls=max_calls,
            max_physical_attempts=max_physical_attempts,
            clock=clock,
            sleep_fn=sleep_fn,
            rng=rng,
            wall_clock=wall_clock,
            prompt_version=prompt_version,
            corpus_version=corpus_version,
            request_pacer=request_pacer,
        )
        self._injected_client = client
        self._owned_client: Any | None = None

    def close(self) -> None:
        """Close owned Portkey SDK client if created lazily; never close injected."""
        if self._owned_client is not None:
            chat_obj = getattr(self._owned_client, "chat", None)
            comp_obj = getattr(chat_obj, "completions", None)
            candidates = [
                getattr(self._owned_client, "openai_client", None),
                getattr(comp_obj, "openai_client", None),
                getattr(comp_obj, "_client", None),
                self._owned_client,
            ]
            seen_ids: set[int] = set()
            for obj in candidates:
                if obj is None or id(obj) in seen_ids:
                    continue
                seen_ids.add(id(obj))
                close_fn = getattr(obj, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
            self._owned_client = None

    def __enter__(self) -> PortkeyGatewayClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _validate_provider_policy(self) -> str:
        provider = self._settings.llm_provider.strip().lower()
        if self._settings.dev_max_daily_usd == 0.0 and provider != "google":
            raise GatewayAuthError(
                f"Provider {provider!r} is blocked when dev_max_daily_usd=0.0; "
                "use free-tier 'google' or configure a positive budget"
            )
        if self._injected_client is None and not self._allow_live_api:
            raise GatewayAuthError(
                "Live LLM gateway calls require explicit allow_live_api=True"
            )
        vk_secret = self._settings.portkey_virtual_key
        virtual_key = vk_secret.get_secret_value().strip() if vk_secret else ""
        if (
            self._injected_client is None
            and virtual_key
            and self._settings.dev_max_daily_usd == 0.0
        ):
            raise GatewayAuthError(
                "PORTKEY_VIRTUAL_KEY is disallowed when dev_max_daily_usd=0.0 "
                "to prevent unintended paid routing; use GEMINI_API_KEY"
            )
        return provider

    def _prepare_transport(self, *, remaining_seconds: float) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        if self._owned_client is not None:
            return self._owned_client

        provider = self._validate_provider_policy()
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
            kwargs["base_url"] = self._settings.portkey_base_url
            kwargs["api_key"] = "self-hosted"

        if virtual_key:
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
            chat_obj = getattr(client, "chat", None)
            comp_obj = getattr(chat_obj, "completions", None)
            if hasattr(client, "openai_client") and hasattr(
                client.openai_client, "with_options"
            ):
                client.openai_client = client.openai_client.with_options(
                    max_retries=0,
                    timeout=remaining_seconds,
                )
            if (
                comp_obj is not None
                and hasattr(comp_obj, "openai_client")
                and hasattr(comp_obj.openai_client, "with_options")
            ):
                comp_obj.openai_client = comp_obj.openai_client.with_options(
                    max_retries=0,
                    timeout=remaining_seconds,
                )
            for sub in (
                getattr(chat_obj, "_client", None),
                getattr(comp_obj, "_client", None),
            ):
                if sub is not None and hasattr(sub, "max_retries"):
                    sub.max_retries = 0
            self._owned_client = client
            return client
        except GatewayError:
            raise
        except Exception:
            raise GatewayError("Failed to initialize Portkey gateway client") from None

    @staticmethod
    def _extract_retry_after(
        exc: Exception,
        *,
        now_wall_clock: Callable[[], float] = time.time,
    ) -> float | None:
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None)
        if headers is None:
            return None
        raw = headers.get("Retry-After") or headers.get("retry-after")
        return _parse_retry_after(raw, now_wall_clock=now_wall_clock)

    def _invoke_once(
        self,
        *,
        transport: Any,
        model: str,
        messages: Sequence[dict[str, str]],
        effective_deadline: float,
        max_tokens: int | None = None,
    ) -> GatewayResponse:
        remaining = effective_deadline - self._clock()
        if remaining <= 0.0:
            raise GatewayTimeoutError(
                "Request deadline exceeded before LLM gateway submission",
                failure_stage="deadline",
            )
        self._physical_attempts += 1
        call_start = self._clock()
        eff_max_tokens = (
            max_tokens
            if max_tokens is not None
            else self._settings.llm_max_output_tokens
        )
        try:
            raw_resp = transport.chat.completions.create(
                model=model,
                messages=list(messages),
                temperature=self._settings.llm_temperature,
                max_tokens=eff_max_tokens,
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
                    retryable=False,
                ) from None
            if status == 429 or exc_name == "RateLimitError":
                retry_after = self._extract_retry_after(
                    exc, now_wall_clock=self._wall_clock
                )
                resp_obj = getattr(exc, "response", None)
                resp_headers = getattr(resp_obj, "headers", None)
                is_transient = _is_explicit_transient_429(
                    retry_after=retry_after,
                    headers=resp_headers,
                    parts=(str(exc),),
                )
                err = GatewayRateLimitError(
                    "LLM gateway rate limit exceeded (HTTP 429)",
                    http_status=429,
                    failure_stage="rate_limit",
                    retryable=is_transient,
                )
                err._retry_after = retry_after  # type: ignore[attr-defined]
                raise err from None
            if _is_connect_exception(exc):
                raise GatewayError(
                    f"LLM gateway connection failed ({exc_name})",
                    failure_stage="gateway_connect",
                    retryable=True,
                ) from None
            if isinstance(exc, TimeoutError) or "Timeout" in exc_name:
                # Ambiguous read/request timeout: provider may have processed it.
                raise GatewayTimeoutError(
                    "LLM gateway request timed out",
                    failure_stage="deadline",
                    retryable=False,
                ) from None
            valid_status = status if isinstance(status, int) else None
            is_retryable = valid_status in _RETRYABLE_HTTP_STATUSES
            err = GatewayError(
                f"LLM gateway request failed ({exc_name})",
                http_status=valid_status,
                failure_stage="gateway_http" if valid_status else "gateway_transport",
                retryable=is_retryable,
            )
            if is_retryable:
                err._retry_after = self._extract_retry_after(  # type: ignore[attr-defined]
                    exc, now_wall_clock=self._wall_clock
                )
            raise err from None

        end_time = self._clock()
        if end_time > effective_deadline:
            raise GatewayTimeoutError(
                "LLM gateway response arrived after shared request deadline",
                failure_stage="deadline",
                retryable=False,
            )

        choices = getattr(raw_resp, "choices", None)
        if not choices or not isinstance(choices, Sequence):
            raise GatewayError(
                "LLM gateway returned empty or malformed choices",
                failure_stage="response_parse",
                retryable=False,
            )
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise GatewayError(
                "LLM gateway returned empty completion content",
                failure_stage="response_parse",
                retryable=False,
            )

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
        )


_GEMINI_OPENAI_COMPAT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)


class DirectGeminiGatewayClient(_BaseGatewayClient):
    """Direct Google Gemini client with lazy HTTP pooling and bounded retries."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_live_api: bool = False,
        max_calls: int | None = None,
        max_physical_attempts: int | None = None,
        http_client: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
        wall_clock: Callable[[], float] = time.time,
        prompt_version: str = "v1",
        corpus_version: str = "v1",
        request_pacer: RequestPacer | None = None,
    ) -> None:
        super().__init__(
            settings,
            allow_live_api=allow_live_api,
            max_calls=max_calls,
            max_physical_attempts=max_physical_attempts,
            clock=clock,
            sleep_fn=sleep_fn,
            rng=rng,
            wall_clock=wall_clock,
            prompt_version=prompt_version,
            corpus_version=corpus_version,
            request_pacer=request_pacer,
        )
        self._injected_http_client = http_client
        self._owned_http_client: httpx.Client | None = None
        self._resolved_api_key: str | None = None

    def close(self) -> None:
        """Close owned httpx.Client if created lazily; never close injected."""
        if self._owned_http_client is not None:
            with contextlib.suppress(Exception):
                self._owned_http_client.close()
            self._owned_http_client = None

    def __enter__(self) -> DirectGeminiGatewayClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _validate_provider_policy(self) -> str:
        provider = self._settings.llm_provider.strip().lower()
        if provider != "google":
            raise GatewayAuthError(
                "direct_gemini backend requires llm_provider='google'"
            )
        is_real_httpx_pool = isinstance(self._injected_http_client, httpx.Client)
        if (
            self._injected_http_client is not None
            and not is_real_httpx_pool
            and not self._allow_live_api
        ):
            self._resolved_api_key = "injected"
            return provider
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
        self._resolved_api_key = gemini_key
        return provider

    def _prepare_transport(self, *, remaining_seconds: float) -> Any:
        if self._injected_http_client is not None:
            return self._injected_http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.Client(
                limits=httpx.Limits(
                    max_connections=20,
                    max_keepalive_connections=10,
                ),
                timeout=remaining_seconds,
            )
        return self._owned_http_client

    def _invoke_once(
        self,
        *,
        transport: Any,
        model: str,
        messages: Sequence[dict[str, str]],
        effective_deadline: float,
        max_tokens: int | None = None,
    ) -> GatewayResponse:
        remaining = effective_deadline - self._clock()
        if remaining <= 0.0:
            raise GatewayTimeoutError(
                "Request deadline exceeded before Gemini gateway submission",
                failure_stage="deadline",
            )
        self._physical_attempts += 1
        call_start = self._clock()
        api_key = self._resolved_api_key or "injected"
        eff_max_tokens = (
            max_tokens
            if max_tokens is not None
            else self._settings.llm_max_output_tokens
        )
        payload = {
            "model": model,
            "messages": list(messages),
            "temperature": self._settings.llm_temperature,
            "max_tokens": eff_max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            resp = transport.post(
                _GEMINI_OPENAI_COMPAT_URL,
                json=payload,
                headers=headers,
                timeout=remaining,
            )
        except Exception as exc:
            exc_name = type(exc).__name__
            if _is_connect_exception(exc):
                raise GatewayError(
                    f"Direct Gemini connection failed ({exc_name})",
                    failure_stage="gateway_connect",
                    retryable=True,
                ) from None
            if isinstance(exc, TimeoutError) or "Timeout" in exc_name:
                raise GatewayTimeoutError(
                    "Direct Gemini request timed out",
                    failure_stage="deadline",
                    retryable=False,
                ) from None
            raise GatewayError(
                f"Direct Gemini request failed ({exc_name})",
                failure_stage="gateway_transport",
                retryable=False,
            ) from None

        end_time = self._clock()
        if end_time > effective_deadline:
            raise GatewayTimeoutError(
                "Direct Gemini response arrived after shared request deadline",
                failure_stage="deadline",
                retryable=False,
            )

        status_code = getattr(resp, "status_code", None)
        if status_code in (401, 403):
            raise GatewayAuthError(
                "Direct Gemini rejected GEMINI_API_KEY",
                http_status=status_code,
                failure_stage="gateway_auth",
                retryable=False,
            )
        if status_code == 429:
            resp_headers = getattr(resp, "headers", None)
            raw_ra = (
                (resp_headers.get("Retry-After") or resp_headers.get("retry-after"))
                if resp_headers is not None
                else None
            )
            retry_after = _parse_retry_after(raw_ra, now_wall_clock=self._wall_clock)
            resp_text = getattr(resp, "text", "")
            is_transient = _is_explicit_transient_429(
                retry_after=retry_after,
                headers=resp_headers,
                parts=(resp_text if isinstance(resp_text, str) else "",),
            )
            err = GatewayRateLimitError(
                "Direct Gemini rate limit exceeded (HTTP 429)",
                http_status=429,
                failure_stage="rate_limit",
                retryable=is_transient,
            )
            err._retry_after = retry_after  # type: ignore[attr-defined]
            raise err
        if not isinstance(status_code, int) or status_code < 200 or status_code >= 300:
            valid_status = status_code if isinstance(status_code, int) else None
            is_retryable = valid_status in _RETRYABLE_HTTP_STATUSES
            err = GatewayError(
                f"Direct Gemini returned HTTP {status_code}",
                http_status=valid_status,
                failure_stage="gateway_http",
                retryable=is_retryable,
            )
            if is_retryable:
                resp_headers = getattr(resp, "headers", None)
                raw_ra = (
                    (resp_headers.get("Retry-After") or resp_headers.get("retry-after"))
                    if resp_headers is not None
                    else None
                )
                err._retry_after = _parse_retry_after(  # type: ignore[attr-defined]
                    raw_ra, now_wall_clock=self._wall_clock
                )
            raise err

        try:
            body = resp.json()
        except Exception:
            raise GatewayError(
                "Direct Gemini returned non-JSON response",
                http_status=status_code,
                failure_stage="response_parse",
                retryable=False,
            ) from None

        if not isinstance(body, dict):
            raise GatewayError(
                "Direct Gemini returned malformed JSON object",
                http_status=status_code,
                failure_stage="response_parse",
                retryable=False,
            )

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise GatewayError(
                "Direct Gemini returned empty or malformed choices",
                http_status=status_code,
                failure_stage="response_parse",
                retryable=False,
            )
        first_msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = first_msg.get("content") if isinstance(first_msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise GatewayError(
                "Direct Gemini returned empty completion content",
                http_status=status_code,
                failure_stage="response_parse",
                retryable=False,
            )

        model_name = body.get("model")
        resolved_model = (
            model_name.strip()
            if isinstance(model_name, str) and model_name.strip()
            else model
        )
        token_usage = _extract_token_usage(body.get("usage"))
        latency_ms = round(max(0.0, end_time - call_start) * 1000.0, 2)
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
    http_client: Any | None = None,
    clock: Callable[[], float] = time.monotonic,
    request_pacer: RequestPacer | None = None,
) -> DirectGeminiGatewayClient | PortkeyGatewayClient:
    """Construct the explicitly configured gateway backend (no auto-fallback)."""
    if settings.llm_gateway_backend == "direct_gemini":
        return DirectGeminiGatewayClient(
            settings,
            allow_live_api=allow_live_api,
            http_client=http_client,
            clock=clock,
            request_pacer=request_pacer,
        )
    if settings.llm_gateway_backend == "portkey":
        return PortkeyGatewayClient(
            settings,
            allow_live_api=allow_live_api,
            clock=clock,
            request_pacer=request_pacer,
        )
    raise GatewayError(
        f"Unsupported llm_gateway_backend: {settings.llm_gateway_backend!r}"
    )
