"""V2 Milestone 2 tests for API authentication, rate limiting, and concurrency."""

from __future__ import annotations

import io
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from config.settings import Settings
from src.api import create_app
from src.api.security import SlidingWindowRateLimiter
from src.baseline.models import BaselineRAGResult
from src.frontend.app import query_rag_api
from src.gateway.models import GatewayTimeoutError, TokenUsage
from src.logging import configure_logging
from src.retrieval.models import RerankerError, RetrievedChunk
from src.retrieval.reranker import FlashRankReranker


def _ok_result(system: str, query: str) -> BaselineRAGResult:
    return BaselineRAGResult(
        question=query,
        status="answered",
        answer_text=f"{system} ok [S1].",
        citations=(),
        used_citation_ids=(),
        namespaces_queried=("ns-kubernetes",),
        per_namespace_counts={"ns-kubernetes": 1},
        retrieved_chunks=1,
        omitted_context_chunks=0,
        retrieval_latency_ms=5.0,
        rerank_latency_ms=2.0 if system == "flashrank" else None,
        reranker_model_name="ms-marco-MiniLM-L-12-v2"
        if system == "flashrank"
        else None,
        generation_latency_ms=10.0,
        total_latency_ms=17.0,
        model="gemini-3.1-flash-lite",
        provider="google",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        llm_calls_used=1,
    )


def test_api_auth_production_and_live_requirements_and_leakage_prevention() -> None:
    """Missing/invalid keys return sanitized 401; production/live require auth."""
    with pytest.raises(ValueError, match="api_auth_enabled=True"):
        create_app(
            Settings(_env_file=None, app_env="production", api_auth_enabled=False),
            warm_up_on_startup=False,
        )

    with pytest.raises(ValueError, match="api_auth_key must be non-empty"):
        Settings(_env_file=None, api_auth_enabled=True, api_auth_key="")

    with pytest.raises(ValueError, match="allow_live_api=True"):
        create_app(
            Settings(_env_file=None, api_auth_enabled=False),
            allow_live_api=True,
            warm_up_on_startup=False,
        )

    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)
    secret_key = "app_secret_canary_value_987654"
    settings = Settings(
        _env_file=None,
        api_auth_enabled=True,
        api_auth_key=secret_key,
    )
    executed = 0

    class _Svc:
        def ask(self, query: str, **kwargs: Any) -> BaselineRAGResult:
            nonlocal executed
            executed += 1
            return _ok_result("baseline", query)

    app = create_app(
        settings,
        allow_live_api=False,
        warm_up_on_startup=False,
        service_factory=lambda _sys, _s: _Svc(),
    )
    with TestClient(app) as client:
        # /health remains accessible without auth and free of secrets.
        h = client.get("/health")
        assert h.status_code == 200
        assert secret_key not in h.text

        # Missing & wrong credentials -> 401 with zero service executions.
        r_missing = client.post("/ask", json={"query": "What is a Pod?"})
        assert r_missing.status_code == 401
        assert r_missing.headers["www-authenticate"] == "Bearer"
        assert secret_key not in r_missing.text

        r_wrong = client.post(
            "/ask",
            json={"query": "What is a Pod?"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert r_wrong.status_code == 401
        assert secret_key not in r_wrong.text
        assert executed == 0

        # Valid X-API-Key and Bearer both succeed.
        r_x = client.post(
            "/ask",
            json={"query": "What is a Pod?"},
            headers={"X-API-Key": secret_key},
        )
        assert r_x.status_code == 200
        r_b = client.post(
            "/ask",
            json={"query": "What is a Pod?"},
            headers={"Authorization": f"Bearer {secret_key}"},
        )
        assert r_b.status_code == 200
        assert executed == 2
        assert secret_key not in log_stream.getvalue()


def test_streamlit_query_rag_api_forwards_server_side_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamlit helper sends RAG_API_KEY via X-API-Key header without URL leaks."""
    captured: list[dict[str, Any]] = []

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            _ = kwargs

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, **kwargs: Any) -> Any:
            captured.append({"url": url, **kwargs})
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"status": "answered", "answer_text": "OK"},
            )

    monkeypatch.setattr("src.frontend.app.httpx.Client", _FakeClient)
    monkeypatch.setenv("RAG_API_KEY", "streamlit-server-key-123")
    out = query_rag_api(
        api_url="http://127.0.0.1:8000/",
        query="What is TCP?",
        system="agentic",
    )
    assert out["status"] == "answered"
    assert captured[0]["url"] == "http://127.0.0.1:8000/ask"
    assert captured[0]["headers"] == {"X-API-Key": "streamlit-server-key-123"}


def test_rate_limiter_boundaries_recovery_and_bounded_memory() -> None:
    """SlidingWindowRateLimiter enforces limits, Retry-After, recovery, and cap."""
    now = [100.0]
    limiter = SlidingWindowRateLimiter(
        global_rpm=3,
        client_rpm=2,
        window_seconds=60.0,
        max_clients=2,
        clock=lambda: now[0],
    )

    assert limiter.check_and_record("c1").allowed is True
    assert limiter.check_and_record("c1").allowed is True
    # Client limit hit on 3rd call.
    r_c1 = limiter.check_and_record("c1")
    assert r_c1.allowed is False
    assert r_c1.scope == "client"
    assert r_c1.retry_after_seconds == 60

    # Different client hits global limit (3rd global allowed, 4th global blocked).
    assert limiter.check_and_record("c2").allowed is True
    r_c2 = limiter.check_and_record("c2")
    assert r_c2.allowed is False
    assert r_c2.scope == "global"

    # Bounded max_clients=2 evicts oldest client without unbounded growth.
    now[0] = 161.0
    assert limiter.check_and_record("c3").allowed is True
    assert limiter.check_and_record("c4").allowed is True
    assert len(limiter._client_hits) <= 2


def test_api_rate_limit_ignores_forwarded_for_and_recovers_via_fake_clock() -> None:
    """API returns 429 + Retry-After on excess calls and ignores X-Forwarded-For."""
    now = [100.0]
    executed = 0

    class _Svc:
        def ask(self, query: str, **kwargs: Any) -> BaselineRAGResult:
            nonlocal executed
            executed += 1
            return _ok_result("baseline", query)

    settings = Settings(
        _env_file=None,
        api_rate_limit_global_rpm=2,
        api_rate_limit_client_rpm=2,
    )
    app = create_app(
        settings,
        allow_live_api=False,
        warm_up_on_startup=False,
        service_factory=lambda _sys, _s: _Svc(),
        rate_limit_clock=lambda: now[0],
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/ask",
                json={"query": "Q1"},
                headers={"X-Forwarded-For": "1.2.3.4"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/ask",
                json={"query": "Q2"},
                headers={"X-Forwarded-For": "5.6.7.8"},
            ).status_code
            == 200
        )
        # Spoofed X-Forwarded-For cannot bypass local rate limit.
        r_429 = client.post(
            "/ask",
            json={"query": "Q3"},
            headers={"X-Forwarded-For": "9.10.11.12"},
        )
        assert r_429.status_code == 429
        assert int(r_429.headers["retry-after"]) >= 1
        assert executed == 2

        # Advance fake clock past 60s window -> recovers.
        now[0] = 161.0
        assert client.post("/ask", json={"query": "Q4"}).status_code == 200
        assert executed == 3


def test_concurrent_admission_overload_release_and_isolation() -> None:
    """Overload returns 503 immediately; exceptions release slots; A/B/C isolated."""
    entered = threading.Event()
    release = threading.Event()
    seen_ids: list[str] = []

    class _BlockingSvc:
        def __init__(self, sys_name: str) -> None:
            self._sys = sys_name

        def ask(self, query: str, **kwargs: Any) -> BaselineRAGResult:
            _ = kwargs
            if query == "BLOCK":
                entered.set()
                assert release.wait(timeout=5.0)
            if query == "BOOM":
                raise GatewayTimeoutError("simulated timeout")
            return _ok_result(self._sys, query)

    settings = Settings(
        _env_file=None,
        api_max_concurrent_executions=1,
        api_rate_limit_global_rpm=60,
        api_rate_limit_client_rpm=60,
    )
    app = create_app(
        settings,
        allow_live_api=False,
        warm_up_on_startup=False,
        service_factory=lambda sys_name, _s: _BlockingSvc(sys_name),
    )

    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(client.post, "/ask", json={"query": "BLOCK"})
            assert entered.wait(timeout=5.0)
            # Second concurrent request is rejected promptly with HTTP 503.
            r_503 = client.post("/ask", json={"query": "OVERLOAD"})
            assert r_503.status_code == 503
            release.set()
            assert fut.result(timeout=5.0).status_code == 200

        # Exception releases concurrency slot so subsequent request succeeds.
        assert client.post("/ask", json={"query": "BOOM"}).status_code == 504
        for sys_name in ("baseline", "flashrank", "agentic"):
            r = client.post(
                "/ask",
                json={"query": f"Query for {sys_name}", "system": sys_name},
            )
            assert r.status_code == 200
            seen_ids.append(r.json()["request_id"])
        assert len(set(seen_ids)) == 3


def test_request_size_and_workload_limits_enforced_before_execution() -> None:
    """Oversized bodies (413) and invalid retrieval bounds (422) never run RAG."""
    executed = 0

    class _Svc:
        def ask(self, query: str, **kwargs: Any) -> BaselineRAGResult:
            nonlocal executed
            executed += 1
            return _ok_result("baseline", query)

    settings = Settings(_env_file=None, api_max_request_bytes=1024)
    app = create_app(
        settings,
        allow_live_api=False,
        warm_up_on_startup=False,
        service_factory=lambda _sys, _s: _Svc(),
    )
    with TestClient(app) as client:
        oversized = {"query": "x" * 950, "extra_pad": "y" * 300}
        r_413 = client.post("/ask", json=oversized)
        assert r_413.status_code == 413

        assert client.post("/ask", json={"query": "   "}).status_code == 422
        assert (
            client.post(
                "/ask",
                json={"query": "What is TCP?", "candidate_top_k": 2, "top_k": 5},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/ask",
                json={
                    "query": "What is TCP?",
                    "per_namespace_top_k": 2,
                    "candidate_top_k": 5,
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/ask",
                json={"query": "What is TCP?", "system": "unknown_sys"},
            ).status_code
            == 422
        )
        assert executed == 0


def test_shared_reranker_lock_serializes_and_respects_deadline() -> None:
    """FlashRankReranker lock prevents concurrent backend races and honors deadline."""
    active = 0
    max_active = 0
    entered = threading.Event()
    release = threading.Event()

    class _ControlledBackend:
        def rerank(
            self, query: str, passages: list[dict[str, Any]]
        ) -> list[dict[str, Any]]:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            if query == "HOLD":
                entered.set()
                release.wait(timeout=5.0)
            active -= 1
            return [{"id": p["id"], "score": 0.9} for p in passages]

    chunk = RetrievedChunk(
        vector_id="c1",
        namespace="ns-kubernetes",
        score=0.9,
        text="Pod scheduling.",
        document_id="k8s-pods",
        domain="kubernetes",
        title="Pods",
        source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
        chunk_index=0,
        segment_index=0,
        char_start=0,
        char_end=15,
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="b" * 64,
    )
    reranker = FlashRankReranker(
        Settings(_env_file=None),
        ranker_backend=_ControlledBackend(),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut = pool.submit(reranker.rerank, "HOLD", [chunk])
        assert entered.wait(timeout=5.0)
        # Tight deadline waiting for lock raises RerankError instead of hanging.
        with pytest.raises(RerankerError, match="deadline exceeded"):
            reranker.rerank("FAST", [chunk], deadline=0.0)
        release.set()
        out = fut.result(timeout=5.0)
        assert len(out.chunks) == 1
    assert max_active == 1
