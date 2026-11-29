"""Offline transport tests exercising the real portkey_ai SDK via MockTransport."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest
from portkey_ai import Portkey

from config.settings import Settings
from src.gateway.client import PortkeyGatewayClient
from src.gateway.models import (
    GatewayAuthError,
    GatewayError,
    GatewayRateLimitError,
    GatewayTimeoutError,
)


def _make_portkey_with_transport(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    settings: Settings | None = None,
    max_calls: int | None = None,
    max_physical_attempts: int | None = None,
) -> tuple[PortkeyGatewayClient, httpx.Client]:
    cfg = settings or Settings(
        _env_file=None,
        llm_gateway_backend="portkey",
        portkey_base_url="http://localhost:8787/v1",
        portkey_max_retries=2,
        portkey_cache_enabled=False,
        gemini_api_key="synthetic-gemini-key",
    )
    hc = httpx.Client(transport=httpx.MockTransport(handler))
    sdk = Portkey(
        base_url=cfg.portkey_base_url,
        api_key="self-hosted",
        provider="google",
        Authorization="Bearer synthetic-gemini-key",
        request_timeout=5000,
        http_client=hc,
    )
    sdk.openai_client = sdk.openai_client.with_options(max_retries=0, timeout=5.0)
    sdk.chat.completions.openai_client = (
        sdk.chat.completions.openai_client.with_options(max_retries=0, timeout=5.0)
    )
    gw = PortkeyGatewayClient(
        cfg,
        allow_live_api=True,
        client=sdk,
        max_calls=max_calls,
        max_physical_attempts=max_physical_attempts,
        sleep_fn=lambda _: None,
    )
    return gw, hc


def test_real_portkey_sdk_transport_headers_url_parsing_and_reuse() -> None:
    """Real Portkey SDK sends expected URL/headers and parses response cleanly."""
    seen: list[tuple[str, dict[str, str]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), dict(req.headers)))
        return httpx.Response(
            200,
            json={
                "id": "cmpl-test-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gemini-3.1-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello [S1]."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 5,
                    "total_tokens": 17,
                },
            },
        )

    gw, hc = _make_portkey_with_transport(_handler)
    try:
        r1 = gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
        r2 = gw.create_chat_completion(messages=[{"role": "user", "content": "hi 2"}])
    finally:
        gw.close()
        # Injected client/http_client must remain caller-owned.
        assert not hc.is_closed
        hc.close()

    assert len(seen) == 2
    url, headers = seen[0]
    assert url == "http://localhost:8787/v1/chat/completions"
    assert headers["x-portkey-provider"] == "google"
    assert headers["x-portkey-api-key"] == "self-hosted"
    assert headers["x-portkey-request-timeout"] == "5000"
    assert headers["authorization"] == "Bearer synthetic-gemini-key"
    assert headers["x-stainless-retry-count"] == "0"
    assert r1.content == "Hello [S1]."
    assert r1.token_usage.total_tokens == 17
    assert r2.content == "Hello [S1]."
    assert gw.calls_used == 2
    assert gw.physical_attempts == 2


def test_real_portkey_sdk_malformed_response_raises_non_retryable_error() -> None:
    """Empty choices or missing content raises GatewayError without retrying."""
    attempts = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            json={
                "id": "cmpl-bad",
                "object": "chat.completion",
                "created": 1,
                "model": "gemini-3.1-flash-lite",
                "choices": [],
            },
        )

    gw, hc = _make_portkey_with_transport(_handler)
    try:
        with pytest.raises(GatewayError, match="empty or malformed choices"):
            gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    finally:
        hc.close()
    assert attempts == 1


@pytest.mark.parametrize("status_code", [401, 403])
def test_real_portkey_sdk_auth_errors_never_retry(status_code: int) -> None:
    """HTTP 401/403 from Portkey SDK map to GatewayAuthError with 0 retries."""
    attempts = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status_code,
            json={"error": {"message": "Invalid credentials"}},
        )

    gw, hc = _make_portkey_with_transport(_handler)
    try:
        with pytest.raises(GatewayAuthError):
            gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    finally:
        hc.close()
    assert attempts == 1


def test_real_portkey_sdk_429_and_5xx_retry_policies() -> None:
    """Generic 429 does not retry; transient 503 retries once and succeeds."""
    # 1. Generic 429 with X-RateLimit-Remaining + Retry-After -> terminal (1 attempt)
    attempts_429 = 0

    def _handler_429(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts_429
        attempts_429 += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "1.0", "X-RateLimit-Remaining": "0"},
            json={"error": {"message": "429"}},
        )

    gw_429, hc_429 = _make_portkey_with_transport(_handler_429)
    try:
        with pytest.raises(GatewayRateLimitError):
            gw_429.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    finally:
        hc_429.close()
    assert attempts_429 == 1

    # 2. HTTP 503 -> retries once and succeeds on attempt 2
    attempts_503 = 0

    def _handler_503(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        if attempts_503 == 1:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return httpx.Response(
            200,
            json={
                "id": "cmpl-ok",
                "object": "chat.completion",
                "created": 1,
                "model": "gemini-3.1-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Recovered."},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    gw_503, hc_503 = _make_portkey_with_transport(_handler_503)
    try:
        res = gw_503.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}]
        )
    finally:
        hc_503.close()
    assert attempts_503 == 2
    assert res.content == "Recovered."
    assert res.retry_count == 1
    assert gw_503.physical_attempts == 2


def test_real_portkey_sdk_connect_error_retries_but_read_timeout_does_not() -> None:
    """ConnectError retries; ambiguous ReadTimeout fails fast without retry."""
    conn_attempts = 0

    def _handler_conn(req: httpx.Request) -> httpx.Response:
        nonlocal conn_attempts
        conn_attempts += 1
        if conn_attempts == 1:
            raise httpx.ConnectError("connection refused", request=req)
        return httpx.Response(
            200,
            json={
                "id": "cmpl-conn",
                "object": "chat.completion",
                "created": 1,
                "model": "gemini-3.1-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Connected."},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    gw_conn, hc_conn = _make_portkey_with_transport(_handler_conn)
    try:
        res = gw_conn.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}]
        )
    finally:
        hc_conn.close()
    assert conn_attempts == 2
    assert res.content == "Connected."

    read_attempts = 0

    def _handler_timeout(req: httpx.Request) -> httpx.Response:
        nonlocal read_attempts
        read_attempts += 1
        raise httpx.ReadTimeout("timed out", request=req)

    gw_to, hc_to = _make_portkey_with_transport(_handler_timeout)
    try:
        with pytest.raises(GatewayTimeoutError):
            gw_to.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    finally:
        hc_to.close()
    assert read_attempts == 1


def test_owned_portkey_client_sets_zero_sdk_retries_and_closes_cleanly() -> None:
    """Lazy-initialized owned Portkey client sets max_retries=0 and closes cleanly."""
    settings = Settings(
        _env_file=None,
        llm_gateway_backend="portkey",
        portkey_base_url="http://localhost:8787/v1",
        gemini_api_key="synthetic-gemini-key",
    )
    gw = PortkeyGatewayClient(settings, allow_live_api=True)
    transport: Any = gw._prepare_transport(remaining_seconds=5.0)
    try:
        assert transport.openai_client.max_retries == 0
        assert transport.chat.completions.openai_client.max_retries == 0
        assert not transport.openai_client._client.is_closed
        assert not transport.chat.completions.openai_client._client.is_closed
    finally:
        gw.close()
    assert gw._owned_client is None
    assert transport.openai_client._client.is_closed
    assert transport.chat.completions.openai_client._client.is_closed
