"""Offline regression tests for V2 gateway resilience and HTTP pooling."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from config.settings import Settings
from src.agent.graph import AgenticRAGService
from src.baseline.naive_rag import BaselineRAGService
from src.baseline.reranked_rag import FlashRankRAGService
from src.gateway.client import (
    DirectGeminiGatewayClient,
    PortkeyGatewayClient,
    _parse_retry_after,
)
from src.gateway.models import (
    GatewayAuthError,
    GatewayBudgetError,
    GatewayError,
    GatewayRateLimitError,
    GatewayTimeoutError,
)
from src.retrieval.models import RetrievalResult, RetrievedChunk
from src.retrieval.reranker import RerankOutput


def _http_resp(
    status_code: int,
    *,
    body: dict[str, Any] | None = None,
    text: str = "",
    headers: dict[str, str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        text=text,
        json=lambda: body if body is not None else {},
    )


def _ok_body(
    content: str = '{"status": "answered", "answer": "Pods run containers [S1]."}',
    model: str = "gemini-3.1-flash-lite",
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "choices": [{"message": {"content": content}}],
        "usage": usage
        or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _sample_chunk(idx: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=f"v{idx}",
        namespace="ns-kubernetes",
        document_id="k8s-pods",
        domain="kubernetes",
        title="Pods",
        source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
        chunk_index=idx - 1,
        segment_index=0,
        char_start=0,
        char_end=39,
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="b" * 64,
        score=0.9,
        rerank_score=0.9,
        text="Pods are the smallest deployable units.",
    )


class _ManualClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_direct_gemini_lazy_pooling_reuse_and_owned_vs_injected_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DirectGeminiGatewayClient lazily creates, reuses, and closes owned client."""
    created_clients: list[Any] = []

    class _FakeOwnedClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.closed = False
            self.posts = 0
            created_clients.append(self)

        def post(self, *args: Any, **kwargs: Any) -> Any:
            self.posts += 1
            return _http_resp(200, body=_ok_body())

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(httpx, "Client", _FakeOwnedClient)
    settings = Settings(
        _env_file=None,
        llm_gateway_backend="direct_gemini",
        gemini_api_key="gm_test_key_123",
    )

    # Dry run / disabled live API never constructs httpx.Client.
    dry_gw = DirectGeminiGatewayClient(settings, allow_live_api=False)
    with pytest.raises(GatewayAuthError):
        dry_gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert created_clients == []

    # Owned client is lazily created once and reused across calls, then closed.
    with DirectGeminiGatewayClient(settings, allow_live_api=True) as gw:
        gw.create_chat_completion(messages=[{"role": "user", "content": "q1"}])
        gw.create_chat_completion(messages=[{"role": "user", "content": "q2"}])
        assert len(created_clients) == 1
        assert created_clients[0].posts == 2
        assert created_clients[0].closed is False
    assert created_clients[0].closed is True

    # Injected client is NEVER closed by DirectGeminiGatewayClient.close().
    injected = _FakeOwnedClient()
    inj_gw = DirectGeminiGatewayClient(
        settings,
        allow_live_api=True,
        http_client=injected,
    )
    inj_gw.create_chat_completion(messages=[{"role": "user", "content": "q1"}])
    inj_gw.close()
    assert injected.closed is False


def test_direct_gemini_503_retry_then_success_and_partial_token_telemetry() -> None:
    """503 followed by 200 retries once, records backoff, and marks tokens partial."""
    clock = _ManualClock(100.0)
    sleeps: list[float] = []

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        clock.advance(sec)

    settings = Settings(
        _env_file=None,
        llm_gateway_backend="direct_gemini",
        portkey_max_retries=2,
        portkey_retry_base_delay_seconds=0.5,
    )

    class _Http503Then200:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                return _http_resp(503, text="unavailable")
            return _http_resp(200, body=_ok_body())

    gw = DirectGeminiGatewayClient(
        settings,
        http_client=_Http503Then200(),
        clock=clock,
        sleep_fn=_sleep,
        rng=lambda: 0.0,  # 0.5 * (0.5 + 0.0) = 0.25s deterministic jitter
    )

    class _OkRetriever:
        def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query="What is a Pod?",
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=5,
                top_k=5,
                per_namespace_counts={"ns-kubernetes": 1},
                chunks=(_sample_chunk(1),),
                duration_ms=5.0,
            )

    svc = BaselineRAGService(
        settings,
        retriever=_OkRetriever(),  # type: ignore[arg-type]
        gateway_client=gw,
        clock=clock,
    )
    res = svc.ask("What is a Pod?")
    assert res.status == "answered"
    assert sleeps == [pytest.approx(0.25)]
    assert gw.calls_used == 1
    assert gw.physical_attempts == 2
    assert gw.retry_count == 1

    snap = svc.consume_last_partial_telemetry()
    assert snap is not None
    assert snap.retry_count == 1
    assert snap.physical_attempts == 2
    assert snap.backoff_latency_ms == pytest.approx(250.0)
    assert snap.llm_calls_unreported_possible == 1
    assert snap.token_accounting_status == "partial"


def test_retry_exhaustion_preserves_503_and_retry_after_parsing() -> None:
    """Retry exhaustion raises 503; Retry-After handles delta, date, and invalid."""
    now_utc = datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC)
    future_http_date = format_datetime(now_utc + timedelta(seconds=3), usegmt=True)
    assert _parse_retry_after("1.5") == pytest.approx(1.5)
    assert _parse_retry_after(
        future_http_date, now_wall_clock=now_utc.timestamp
    ) == pytest.approx(3.0)
    for bad in ("-1", "NaN", "inf", "not-a-date", "", None, True):
        assert _parse_retry_after(bad, now_wall_clock=now_utc.timestamp) is None

    clock = _ManualClock(100.0)
    sleeps: list[float] = []

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        clock.advance(sec)

    settings = Settings(
        _env_file=None,
        portkey_max_retries=2,
        portkey_retry_base_delay_seconds=0.5,
    )

    class _Always503:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return _http_resp(503, headers={"Retry-After": "0.75"})

    gw = DirectGeminiGatewayClient(
        settings,
        http_client=_Always503(),
        clock=clock,
        sleep_fn=_sleep,
        rng=lambda: 0.0,
    )
    with pytest.raises(GatewayError) as exc_info:
        gw.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            deadline=130.0,
        )
    assert exc_info.value.http_status == 503
    assert gw.calls_used == 1
    assert gw.physical_attempts == 3
    assert gw.retry_count == 2
    assert sleeps == [pytest.approx(0.75), pytest.approx(0.75)]


def test_deadline_before_retry_during_backoff_and_late_response() -> None:
    """Deadlines stop retries before sleep, during sleep, and on late response."""
    # 1. Insufficient deadline before retry sleep -> no sleep, 1 physical attempt.
    clock1 = _ManualClock(100.0)
    sleeps1: list[float] = []
    settings = Settings(
        _env_file=None,
        portkey_max_retries=2,
        portkey_retry_base_delay_seconds=2.0,
    )

    class _Fail503:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            return _http_resp(503)

    gw1 = DirectGeminiGatewayClient(
        settings,
        http_client=_Fail503(),
        clock=clock1,
        sleep_fn=lambda s: sleeps1.append(s),
        rng=lambda: 1.0,
    )
    with pytest.raises(GatewayTimeoutError, match="exceed shared request deadline"):
        gw1.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            deadline=101.0,
        )
    assert sleeps1 == []
    assert gw1.physical_attempts == 1
    assert gw1.retry_count == 0

    # 2. Deadline expires during backoff sleep -> 1 physical attempt only.
    clock2 = _ManualClock(100.0)

    def _slow_sleep(sec: float) -> None:
        clock2.advance(sec + 5.0)

    gw2 = DirectGeminiGatewayClient(
        settings,
        http_client=_Fail503(),
        clock=clock2,
        sleep_fn=_slow_sleep,
        rng=lambda: 0.0,
    )
    with pytest.raises(GatewayTimeoutError, match="during retry backoff"):
        gw2.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            deadline=103.0,
        )
    assert gw2.physical_attempts == 1

    # 3. Late response after shared deadline -> GatewayTimeoutError.
    clock3 = _ManualClock(100.0)

    class _Slow200:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            clock3.advance(10.0)
            return _http_resp(200, body=_ok_body())

    gw3 = DirectGeminiGatewayClient(
        settings,
        http_client=_Slow200(),
        clock=clock3,
    )
    with pytest.raises(GatewayTimeoutError, match="after shared request deadline"):
        gw3.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            deadline=105.0,
        )


def test_auth_429_without_retry_after_and_ambiguous_read_timeout_no_retry() -> None:
    """Auth, 429 without Retry-After / quota, and ReadTimeout do NOT retry."""
    settings = Settings(_env_file=None, portkey_max_retries=2)

    for outcome in (
        _http_resp(401),
        _http_resp(429, text="rate limit"),
        _http_resp(429, text="insufficient_quota", headers={"Retry-After": "1.0"}),
        httpx.ReadTimeout("read timed out"),
    ):
        calls = 0

        class _SingleAttemptClient:
            def post(self, *args: Any, _out: Any = outcome, **kwargs: Any) -> Any:
                nonlocal calls
                calls += 1
                if isinstance(_out, Exception):
                    raise _out
                return _out

        gw = DirectGeminiGatewayClient(
            settings,
            http_client=_SingleAttemptClient(),
            sleep_fn=lambda _: None,
        )
        with pytest.raises(
            (GatewayAuthError, GatewayRateLimitError, GatewayTimeoutError)
        ):
            gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
        assert calls == 1
        assert gw.physical_attempts == 1
        assert gw.retry_count == 0


def test_connect_error_retries_and_physical_budget_cap() -> None:
    """ConnectError retries; physical budget stops retry preserving original error."""
    settings = Settings(
        _env_file=None,
        portkey_max_retries=2,
        portkey_retry_base_delay_seconds=0.1,
    )

    class _ConnectThenOk:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise httpx.ConnectError("tcp connect refused")
            return _http_resp(200, body=_ok_body())

    gw = DirectGeminiGatewayClient(
        settings,
        http_client=_ConnectThenOk(),
        sleep_fn=lambda _: None,
    )
    resp = gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert resp.physical_attempts == 2
    assert resp.retry_count == 1

    # Physical attempt budget exhausted after 1 attempt preserves original error,
    # then blocks subsequent logical calls with GatewayBudgetError.
    class _AlwaysConnectFail:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            raise httpx.ConnectError("still down")

    capped = DirectGeminiGatewayClient(
        settings,
        max_calls=5,
        max_physical_attempts=1,
        http_client=_AlwaysConnectFail(),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(GatewayError, match="connection failed"):
        capped.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert capped.physical_attempts == 1
    assert capped.retry_count == 0
    with pytest.raises(GatewayBudgetError, match="Physical LLM attempt budget"):
        capped.create_chat_completion(messages=[{"role": "user", "content": "hi2"}])


def test_portkey_fallback_eligibility_cache_accounting_and_sdk_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Portkey skips fallback on non-retryable errors and accounts cache hits."""
    settings = Settings(
        _env_file=None,
        llm_gateway_backend="portkey",
        portkey_max_retries=1,
        portkey_retry_base_delay_seconds=0.0,
        portkey_cache_enabled=True,
        portkey_fallback_model="gemini-2.5-flash-lite",
    )

    # ReadTimeout is NOT eligible for fallback.
    class _TimeoutSDK:
        def __init__(self) -> None:
            self.models: list[str] = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs: Any) -> Any:
            self.models.append(kwargs["model"])
            raise TimeoutError("ambiguous read timeout")

    sdk1 = _TimeoutSDK()
    gw1 = PortkeyGatewayClient(settings, client=sdk1, sleep_fn=lambda _: None)
    with pytest.raises(GatewayTimeoutError):
        gw1.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert sdk1.models == ["gemini-3.1-flash-lite"]
    assert gw1.fallback_count == 0

    # Cache hit checks deadline BEFORE serving, and returns 0 tokens/attempts.
    clock = _ManualClock(100.0)
    ok_sdk = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    model="gemini-3.1-flash-lite",
                    choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
                    usage=SimpleNamespace(
                        prompt_tokens=10, completion_tokens=5, total_tokens=15
                    ),
                )
            )
        )
    )
    gw2 = PortkeyGatewayClient(settings, client=ok_sdk, clock=clock)
    first = gw2.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        deadline=110.0,
    )
    assert first.physical_attempts == 1
    assert first.token_usage.total_tokens == 15

    hit = gw2.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        deadline=110.0,
    )
    assert hit.cache_hit is True
    assert hit.physical_attempts == 0
    assert hit.token_usage.total_tokens is None
    assert gw2.calls_used == 1
    assert gw2.physical_attempts == 1
    assert gw2.cache_hits == 1

    # Expired deadline rejects even if cached!
    clock.advance(20.0)
    with pytest.raises(GatewayTimeoutError, match="before LLM gateway submission"):
        gw2.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            deadline=110.0,
        )


def test_systems_a_b_c_compatibility_and_budget_reset_preserves_pool() -> None:
    """Systems A, B, and C reuse pooled HTTP client across reset_budget()."""
    settings = Settings(_env_file=None, portkey_max_retries=0)
    c1 = _sample_chunk(1)

    class _OkRetriever:
        def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query="What is a Pod?",
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=5,
                top_k=5,
                per_namespace_counts={"ns-kubernetes": 1},
                chunks=(c1,),
                duration_ms=5.0,
            )

    class _OkReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RetrievedChunk],
            *,
            top_k: int,
            deadline: float | None = None,
        ) -> RerankOutput:
            return RerankOutput(
                chunks=tuple(candidates[:top_k]),
                reranker_model_name="fake",
                candidate_count=len(candidates),
                duration_ms=3.0,
            )

    class _MultiHttp:
        def __init__(self, responses: Sequence[dict[str, Any]]) -> None:
            self._responses = list(responses)
            self._idx = 0

        def post(self, *args: Any, **kwargs: Any) -> Any:
            body = self._responses[self._idx]
            self._idx += 1
            return _http_resp(200, body=body)

    http = _MultiHttp(
        [
            _ok_body(),
            _ok_body(),
            _ok_body(json.dumps({"intent": "in_domain", "message": "ok"})),
            _ok_body(
                json.dumps(
                    {
                        "relevant_chunk_ids": ["v1"],
                        "context_relevant": True,
                        "evidence_sufficient": True,
                        "missing_information": "",
                        "rationale": "Complete",
                    }
                )
            ),
            _ok_body(),
        ]
    )
    gw = DirectGeminiGatewayClient(settings, http_client=http)

    svc_a = BaselineRAGService(
        settings,
        retriever=_OkRetriever(),  # type: ignore[arg-type]
        gateway_client=gw,
    )
    assert svc_a.ask("What is a Pod?").status == "answered"
    assert gw.calls_used == 1

    svc_b = FlashRankRAGService(
        settings,
        retriever=_OkRetriever(),  # type: ignore[arg-type]
        reranker=_OkReranker(),  # type: ignore[arg-type]
        gateway_client=gw,
    )
    assert svc_b.ask("What is a Pod?").status == "answered"
    assert gw.calls_used == 1  # reset_budget() reset per-request counters

    svc_c = AgenticRAGService(
        settings,
        retriever=_OkRetriever(),  # type: ignore[arg-type]
        reranker=_OkReranker(),  # type: ignore[arg-type]
        gateway_client=gw,
    )
    res_c = svc_c.ask("What is a Pod?")
    assert res_c.status == "answered"
    assert gw.calls_used == 3
    svc_c.close()
    gw.close()


def test_unknown_cause_429_with_retry_after_not_retried_and_no_fallback() -> None:
    """Unknown-cause 429 (even with Retry-After) never retries or triggers fallback."""
    settings = Settings(
        _env_file=None,
        llm_gateway_backend="portkey",
        portkey_max_retries=2,
        portkey_retry_base_delay_seconds=0.0,
        portkey_fallback_model="gemini-2.5-flash-lite",
    )

    class _Unknown429Error(Exception):
        def __init__(self) -> None:
            super().__init__("429")
            self.status_code = 429
            self.response = SimpleNamespace(headers={"Retry-After": "1.0"})

    models_called: list[str] = []
    sdk = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: (
                    models_called.append(kw["model"]),
                    (_ for _ in ()).throw(_Unknown429Error()),
                )
            )
        )
    )
    gw = PortkeyGatewayClient(settings, client=sdk, sleep_fn=lambda _: None)
    with pytest.raises(GatewayRateLimitError):
        gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert models_called == ["gemini-3.1-flash-lite"]
    assert gw.physical_attempts == 1
    assert gw.retry_count == 0
    assert gw.fallback_count == 0


def test_three_logical_calls_with_1_0_1_retries_no_double_count() -> None:
    """Three logical calls with 1, 0, and 1 retries count exactly 2 unreported."""
    settings = Settings(
        _env_file=None,
        portkey_max_retries=2,
        portkey_retry_base_delay_seconds=0.0,
    )
    c1 = _sample_chunk(1)

    class _OkRetriever:
        def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query="What is a Pod?",
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=5,
                top_k=5,
                per_namespace_counts={"ns-kubernetes": 1},
                chunks=(c1,),
                duration_ms=5.0,
            )

    class _OkReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RetrievedChunk],
            *,
            top_k: int,
            deadline: float | None = None,
        ) -> RerankOutput:
            return RerankOutput(
                chunks=tuple(candidates[:top_k]),
                reranker_model_name="fake",
                candidate_count=len(candidates),
                duration_ms=2.0,
            )

    outcomes = [
        _http_resp(503),
        _http_resp(
            200, body=_ok_body(json.dumps({"intent": "in_domain", "message": "ok"}))
        ),
        _http_resp(
            200,
            body=_ok_body(
                json.dumps(
                    {
                        "relevant_chunk_ids": ["v1"],
                        "context_relevant": True,
                        "evidence_sufficient": True,
                        "missing_information": "",
                        "rationale": "Complete",
                    }
                )
            ),
        ),
        _http_resp(503),
        _http_resp(200, body=_ok_body()),
    ]
    idx = 0

    class _ScriptedHttp:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal idx
            resp = outcomes[idx]
            idx += 1
            return resp

    gw = DirectGeminiGatewayClient(
        settings,
        http_client=_ScriptedHttp(),
        sleep_fn=lambda _: None,
    )
    svc = AgenticRAGService(
        settings,
        retriever=_OkRetriever(),  # type: ignore[arg-type]
        reranker=_OkReranker(),  # type: ignore[arg-type]
        gateway_client=gw,
    )
    res = svc.ask("What is a Pod?")
    assert res.status == "answered"
    assert gw.calls_used == 3
    assert gw.physical_attempts == 5
    assert gw.retry_count == 2

    snap = svc.consume_last_partial_telemetry()
    assert snap is not None
    assert snap.llm_calls_attempted == 3
    assert snap.physical_attempts == 5
    assert snap.retry_count == 2
    assert snap.llm_calls_unreported_possible == 2
    assert snap.token_accounting_status == "partial"


def test_real_httpx_pool_injection_enforces_auth_header_and_ownership() -> None:
    """Real httpx.Client pool injection requires auth, sends key, and stays open."""
    captured_auth: list[str | None] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json=_ok_body())

    shared_pool = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        no_live = Settings(
            _env_file=None,
            llm_gateway_backend="direct_gemini",
            gemini_api_key="gm_real_secret_abc",
        )
        # Real httpx.Client pool with allow_live_api=False must fail auth!
        with pytest.raises(GatewayAuthError, match="allow_live_api=True"):
            DirectGeminiGatewayClient(
                no_live,
                allow_live_api=False,
                http_client=shared_pool,
            ).create_chat_completion(messages=[{"role": "user", "content": "hi"}])

        # Real httpx.Client pool with missing GEMINI_API_KEY must fail auth!
        no_key = Settings(_env_file=None, llm_gateway_backend="direct_gemini")
        with pytest.raises(GatewayAuthError, match="GEMINI_API_KEY is required"):
            DirectGeminiGatewayClient(
                no_key,
                allow_live_api=True,
                http_client=shared_pool,
            ).create_chat_completion(messages=[{"role": "user", "content": "hi"}])

        # Real httpx.Client pool with allow_live_api=True sends real Authorization
        # header and request-scoped close() does NOT close shared_pool.
        gw = DirectGeminiGatewayClient(
            no_live,
            allow_live_api=True,
            http_client=shared_pool,
        )
        resp = gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
        assert resp.content
        assert captured_auth == ["Bearer gm_real_secret_abc"]
        gw.close()
        assert shared_pool.is_closed is False
    finally:
        shared_pool.close()
    assert shared_pool.is_closed is True
