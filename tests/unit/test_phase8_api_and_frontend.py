"""Offline integration tests for Phase 8 API, frontend, and held-out opt-in."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from config.settings import Settings
from scripts.evaluate import run_evaluate_cli
from src.agent.models import AgenticRAGResult
from src.api import create_app
from src.baseline.models import BaselineRAGResult
from src.evaluation import EvaluationError
from src.evaluation.reporting import load_comparison_rows
from src.frontend.app import build_grouped_chart_records, query_rag_api
from src.gateway.models import (
    GatewayAuthError,
    GatewayRateLimitError,
    GatewayTimeoutError,
    TokenUsage,
)
from src.guardrails.models import GuardrailDecision


def test_fastapi_health_ready_ask_all_systems_and_error_handling() -> None:
    """Verify /health, /ready, /ask for Systems A/B/C, default C, and errors."""
    settings = Settings(
        _env_file=None,
        api_rate_limit_global_rpm=60,
        api_rate_limit_client_rpm=60,
        api_max_concurrent_executions=4,
    )
    calls: list[tuple[str, str]] = []

    class _FakeService:
        def __init__(self, sys_name: str) -> None:
            self._sys = sys_name

        def ask(self, query: str, **kwargs: Any) -> Any:
            _ = kwargs
            calls.append((self._sys, query))
            if query == "TIMEOUT":
                raise GatewayTimeoutError("timed out")
            if query == "RATELIMIT":
                raise GatewayRateLimitError("429")
            if query == "AUTH":
                raise GatewayAuthError("disabled")
            if self._sys == "agentic":
                return AgenticRAGResult(
                    question=query,
                    status="answered",
                    answer_text="Agentic answer [S1].",
                    retrieved_chunks=1,
                    omitted_context_chunks=0,
                    retrieval_latency_ms=10.0,
                    rerank_latency_ms=5.0,
                    generation_latency_ms=20.0,
                    total_latency_ms=35.0,
                    model="gemini-3.1-flash-lite",
                    provider="google",
                    token_usage=TokenUsage(
                        prompt_tokens=10, completion_tokens=5, total_tokens=15
                    ),
                    llm_calls_used=3,
                    retrieval_attempt_count=2,
                    query_rewrite_count=1,
                    guardrail_decisions=(
                        GuardrailDecision(
                            stage="input",
                            allowed=True,
                            engine="deterministic_actions",
                        ),
                    ),
                    termination_reason="answered",
                )
            return BaselineRAGResult(
                question=query,
                status="answered",
                answer_text=f"{self._sys} answer.",
                citations=(),
                used_citation_ids=(),
                namespaces_queried=("ns-kubernetes",),
                per_namespace_counts={"ns-kubernetes": 1},
                retrieved_chunks=1,
                omitted_context_chunks=0,
                retrieval_latency_ms=10.0,
                rerank_latency_ms=4.0 if self._sys == "flashrank" else None,
                reranker_model_name=(
                    "ms-marco-MiniLM-L-12-v2" if self._sys == "flashrank" else None
                ),
                generation_latency_ms=20.0,
                total_latency_ms=34.0,
                model="gemini-3.1-flash-lite",
                provider="google",
                token_usage=TokenUsage(
                    prompt_tokens=10, completion_tokens=5, total_tokens=15
                ),
                llm_calls_used=1,
            )

    app = create_app(
        settings,
        allow_live_api=False,
        warm_up_on_startup=False,
        service_factory=lambda sys_name, _s: _FakeService(sys_name),
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        r_ready = client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True

        # Default system is System C ('agentic').
        r_def = client.post("/ask", json={"query": "What is a Pod?"})
        assert r_def.status_code == 200
        body = r_def.json()
        assert body["system"] == "agentic"
        assert body["retrieval_attempts"] == 2
        assert body["query_rewrites"] == 1
        assert body["guardrail_decisions"][0]["allowed"] is True

        # Systems A & B also work.
        r_a = client.post(
            "/ask",
            json={"query": "What is a Kubernetes Service?", "system": "baseline"},
        )
        assert r_a.status_code == 200
        assert r_a.json()["system"] == "baseline"

        r_b = client.post(
            "/ask",
            json={"query": "What is a Kubernetes Service?", "system": "flashrank"},
        )
        assert r_b.status_code == 200
        assert r_b.json()["rerank_latency_ms"] == 4.0

        # Error mappings never leak credentials or stack traces.
        assert client.post("/ask", json={"query": "TIMEOUT"}).status_code == 504
        assert client.post("/ask", json={"query": "RATELIMIT"}).status_code == 429
        assert client.post("/ask", json={"query": "AUTH"}).status_code == 503
        assert client.post("/ask", json={"query": ""}).status_code == 422

        # Concurrent requests get isolated request-scoped service instances.
        def _worker(i: int) -> int:
            return client.post("/ask", json={"query": f"Q{i}"}).status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(_worker, range(8)))
        assert statuses == [200] * 8


def test_streamlit_api_helper_comparison_loader_and_held_out_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Streamlit API helper, artifact comparison loader, and held-out flag."""

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            _ = kwargs

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any]) -> Any:
            assert url == "http://localhost:8000/ask"
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"status": "answered", "answer_text": "OK", "q": json},
            )

    monkeypatch.setattr("src.frontend.app.httpx.Client", _FakeClient)
    out = query_rag_api(
        api_url="http://localhost:8000/",
        query="What is a Pod?",
        system="agentic",
    )
    assert out["status"] == "answered"

    # Comparison loader reads actual artifacts without fabricating semantic data.
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    (run_dir / "run_metadata.json").write_text(
        json.dumps(
            {"run_id": "run_1", "system_id": "system_a_baseline", "split": "dev"}
        ),
        encoding="utf-8",
    )
    (run_dir / "deterministic_metrics.json").write_text(
        json.dumps(
            {
                "strict_behavior_accuracy": 0.6,
                "binary_answer_vs_abstention_accuracy": 0.7,
                "doc_precision_at_k": {"mean": 0.75},
                "doc_recall_at_k": {"mean": 0.94},
                "retrieved_evidence_recall": {"mean": 0.88},
                "supplied_evidence_recall": {"mean": 0.87},
                "citation_validity": {"mean": 1.0},
                "citation_evidence_overlap": {"mean": 0.7},
                "operational": {
                    "completed_count": 13,
                    "selected_questions": 15,
                    "total_latency": {"mean_ms": 2400.0, "p95_ms": 3400.0},
                    "llm_calls": {"total": 15},
                },
            }
        ),
        encoding="utf-8",
    )
    rows = load_comparison_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["ragas_faithfulness"] is None
    assert rows[0]["strict_accuracy"] == pytest.approx(0.6)

    chart_records = build_grouped_chart_records(rows)
    assert len(chart_records) == 3
    assert all(0.0 <= rec["Score"] <= 1.0 for rec in chart_records)
    assert {rec["Metric"] for rec in chart_records} == {
        "Strict Accuracy",
        "Retrieved Evidence Recall",
        "Doc Recall@5",
    }

    # Held-out test split remains blocked by default, and dry-run works when opted in.
    settings = Settings(_env_file=None)
    with pytest.raises(EvaluationError, match="allow-held-out-test"):
        run_evaluate_cli(split="test", settings=settings, output_dir=tmp_path)

    rc = run_evaluate_cli(
        system="agentic",
        split="test",
        start_index=10,
        max_questions=5,
        allow_held_out_test=True,
        settings=settings,
        output_dir=tmp_path,
    )
    assert rc == 0


def test_fastapi_non_factory_offline_rejection_without_external_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-factory offline rejection avoids external client construction."""
    import src.api.app as api_app_mod
    import src.gateway.client as gw_client_mod
    import src.retrieval.retriever as retriever_mod

    httpx_attempts: list[str] = []
    pinecone_attempts: list[str] = []

    class _ForbiddenHttpxClient:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            httpx_attempts.append("httpx.Client")
            raise AssertionError("httpx.Client should not be constructed offline")

    class _ForbiddenPineconeRetriever:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pinecone_attempts.append("PineconeRetriever")
            raise AssertionError(
                "PineconeRetriever should not be constructed offline"
            )

    monkeypatch.setattr(gw_client_mod.httpx, "Client", _ForbiddenHttpxClient)
    monkeypatch.setattr(retriever_mod, "PineconeRetriever", _ForbiddenPineconeRetriever)

    class _StubRetriever:
        def retrieve(self, _query: str, **_kwargs: Any) -> Any:
            from src.retrieval.models import RetrievalResult, RetrievedChunk

            h64 = "a" * 64
            chunk = RetrievedChunk(
                vector_id="v1",
                namespace="ns-kubernetes",
                score=0.9,
                text="A Pod is the smallest deployable unit in Kubernetes.",
                document_id="k8s-pod",
                domain="kubernetes",
                title="Pods",
                source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
                chunk_index=0,
                segment_index=0,
                char_start=0,
                char_end=52,
                content_hash_sha256=h64,
                ingestion_fingerprint=h64,
            )
            return RetrievalResult(
                query="What is a Pod?",
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=5,
                top_k=5,
                chunks=(chunk,),
                per_namespace_counts={"ns-kubernetes": 1},
                duration_ms=1.0,
            )

    monkeypatch.setattr(
        api_app_mod, "build_retriever", lambda *_a, **_k: _StubRetriever()
    )

    settings = Settings(
        _env_file=None,
        api_rate_limit_global_rpm=60,
        api_rate_limit_client_rpm=60,
        api_max_concurrent_executions=2,
    )
    app = create_app(settings, allow_live_api=False, warm_up_on_startup=False)
    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"query": "What is a Pod?", "system": "baseline"},
        )
        assert resp.status_code == 503
        assert "live API disabled" in resp.json()["detail"]
    assert httpx_attempts == []
    assert pinecone_attempts == []


def test_fastapi_non_factory_wiring_all_systems_and_gateway_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-factory create_app wires A/B/C and closes gateways on all paths."""
    import src.api.app as api_app_mod

    constructed: list[tuple[str, bool]] = []
    gateway_events: list[str] = []

    class _FakeGateway:
        def close(self) -> None:
            gateway_events.append("closed")

    class _FakeBaseline:
        def __init__(self, _settings: Settings, **kwargs: Any) -> None:
            constructed.append(("baseline", bool(kwargs.get("allow_live_api"))))

        def ask(self, query: str, **_kwargs: Any) -> BaselineRAGResult:
            if query == "TIMEOUT":
                raise GatewayTimeoutError("deadline exceeded")
            return BaselineRAGResult(
                question=query,
                status="answered",
                answer_text="Baseline wired answer.",
                citations=(),
                used_citation_ids=(),
                namespaces_queried=("ns-kubernetes",),
                per_namespace_counts={"ns-kubernetes": 1},
                retrieved_chunks=1,
                omitted_context_chunks=0,
                retrieval_latency_ms=4.0,
                generation_latency_ms=8.0,
                total_latency_ms=12.0,
                model="gemini-3.1-flash-lite",
                provider="google",
                token_usage=TokenUsage(
                    prompt_tokens=11, completion_tokens=7, total_tokens=18
                ),
                llm_calls_used=1,
            )

    class _FakeFlashRank:
        def __init__(self, _settings: Settings, **kwargs: Any) -> None:
            constructed.append(("flashrank", bool(kwargs.get("allow_live_api"))))

        def ask(self, query: str, **_kwargs: Any) -> BaselineRAGResult:
            return BaselineRAGResult(
                question=query,
                status="answered",
                answer_text="FlashRank wired answer.",
                citations=(),
                used_citation_ids=(),
                namespaces_queried=("ns-kubernetes",),
                per_namespace_counts={"ns-kubernetes": 1},
                retrieved_chunks=1,
                omitted_context_chunks=0,
                retrieval_latency_ms=5.0,
                rerank_latency_ms=2.5,
                reranker_model_name="ms-marco-MiniLM-L-12-v2",
                generation_latency_ms=9.0,
                total_latency_ms=16.5,
                model="gemini-3.1-flash-lite",
                provider="google",
                token_usage=TokenUsage(
                    prompt_tokens=12, completion_tokens=6, total_tokens=18
                ),
                llm_calls_used=1,
            )

    class _FakeAgentic:
        def __init__(self, _settings: Settings, **kwargs: Any) -> None:
            constructed.append(("agentic", bool(kwargs.get("allow_live_api"))))

        def ask(self, query: str, **_kwargs: Any) -> AgenticRAGResult:
            return AgenticRAGResult(
                question=query,
                status="answered",
                answer_text="Agentic wired answer.",
                retrieved_chunks=2,
                omitted_context_chunks=0,
                retrieval_latency_ms=6.0,
                rerank_latency_ms=3.0,
                generation_latency_ms=10.0,
                total_latency_ms=19.0,
                model="gemini-3.1-flash-lite",
                provider="google",
                token_usage=TokenUsage(
                    prompt_tokens=20, completion_tokens=10, total_tokens=30
                ),
                llm_calls_used=2,
                retrieval_attempt_count=2,
                query_rewrite_count=1,
                guardrail_decisions=(
                    GuardrailDecision(
                        stage="input",
                        allowed=True,
                        engine="deterministic_actions",
                    ),
                ),
                termination_reason="answered",
            )

    monkeypatch.setattr(api_app_mod, "build_retriever", lambda *_a, **_k: object())
    monkeypatch.setattr(
        api_app_mod, "build_gateway_client", lambda *_a, **_k: _FakeGateway()
    )
    monkeypatch.setattr(api_app_mod, "BaselineRAGService", _FakeBaseline)
    monkeypatch.setattr(api_app_mod, "FlashRankRAGService", _FakeFlashRank)
    monkeypatch.setattr(api_app_mod, "AgenticRAGService", _FakeAgentic)

    settings = Settings(
        _env_file=None,
        api_rate_limit_global_rpm=60,
        api_rate_limit_client_rpm=60,
        api_max_concurrent_executions=2,
    )
    app = create_app(settings, allow_live_api=False, warm_up_on_startup=False)
    with TestClient(app) as client:
        for sys_name in ("baseline", "flashrank", "agentic"):
            r = client.post("/ask", json={"query": "What is TCP?", "system": sys_name})
            assert r.status_code == 200
            body = r.json()
            assert len(body["request_id"]) == 12
            assert body["system"] == sys_name
            assert body["token_usage"]["total_tokens"] > 0

        r_err = client.post(
            "/ask", json={"query": "TIMEOUT", "system": "baseline"}
        )
        assert r_err.status_code == 504

    assert constructed == [
        ("baseline", False),
        ("flashrank", False),
        ("agentic", False),
        ("baseline", False),
    ]
    assert gateway_events == ["closed", "closed", "closed", "closed"]


def test_streamlit_apptest_offline_ui_flows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Streamlit UI rendering, citations, metrics, errors, and state."""
    from streamlit.testing.v1 import AppTest

    posted_requests: list[tuple[str, dict[str, Any]]] = []
    comparison_calls: list[Path] = []
    api_mode = {"fail": False}

    class _FakeHttpClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeHttpClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def post(self, url: str, **kwargs: Any) -> Any:
            payload = kwargs.get("json", {})
            posted_requests.append((url, payload))
            if api_mode["fail"]:
                return SimpleNamespace(
                    status_code=503,
                    text="Service Unavailable",
                    json=lambda: {"detail": "Backend unavailable"},
                )
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "request_id": "abc123def456",
                    "system": payload.get("system", "agentic"),
                    "status": "answered",
                    "answer_text": "Mocked answer with citation [S1].",
                    "citations": [
                        {
                            "citation_id": "S1",
                            "document_id": "k8s-pod",
                            "title": "Kubernetes Pods",
                            "source_url": "https://kubernetes.io/docs/concepts/workloads/pods/",
                            "score": 0.9123,
                        },
                        {
                            "citation_id": "S2",
                            "document_id": "k8s-svc",
                            "title": "Kubernetes Services",
                            "source_url": "https://kubernetes.io/docs/concepts/services-networking/service/",
                            "score": 0.8012,
                        },
                    ],
                    "used_citation_ids": ["S1"],
                    "total_latency_ms": 42.5,
                    "token_usage": {"total_tokens": 123},
                    "llm_calls_used": 2,
                    "retrieval_attempts": 2,
                    "query_rewrites": 1,
                    "guardrail_decisions": [
                        {"stage": "input", "allowed": True},
                        {"stage": "retrieval", "allowed": True},
                        {"stage": "output", "allowed": True},
                    ],
                    "model": "gemini-3.1-flash-lite",
                },
            )

    def _fake_load_rows(runs_dir: Path) -> list[dict[str, Any]]:
        comparison_calls.append(runs_dir)
        return [
            {
                "run_id": "synthetic_dev_run",
                "system_id": "system_b_flashrank",
                "split": "dev",
                "strict_accuracy": 0.75,
                "retrieved_evidence_recall": 0.85,
                "doc_recall_at_5": 0.95,
            },
            {
                "run_id": "synthetic_test_run",
                "system_id": "system_a_baseline",
                "split": "test",
                "strict_accuracy": 0.60,
                "retrieved_evidence_recall": 0.75,
                "doc_recall_at_5": 0.90,
            },
        ]

    monkeypatch.setattr("httpx.Client", _FakeHttpClient)
    monkeypatch.setattr(
        "src.evaluation.reporting.load_comparison_rows", _fake_load_rows
    )

    app_path = Path(__file__).resolve().parents[2] / "src" / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60).run()
    assert not at.exception
    expected_title = (
        "Enterprise Agentic RAG — Technical Documentation Assistant"
    )
    assert at.title[0].value == expected_title
    assert len(at.tabs) == 2
    assert len(comparison_calls) == 1
    assert len(at.tabs[1].dataframe) == 2

    # Select System B ('flashrank') and submit a question.
    at.sidebar.selectbox[0].select("flashrank").run()
    at.chat_input[0].set_value("How does VXLAN work?").run()
    assert not at.exception
    assert posted_requests[-1][1] == {
        "query": "How does VXLAN work?",
        "system": "flashrank",
    }
    rendered_md = "\n".join(m.value for m in at.markdown)
    assert "Mocked answer with citation [S1]." in rendered_md
    assert "**S1** (Used)" in rendered_md
    assert "**S2** (Supplied)" in rendered_md
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Status"] == "answered"
    assert metric_map["Total Latency (ms)"] == "42.5"
    assert metric_map["Total Tokens"] == "123"
    assert metric_map["Attempts / Rewrites"] == "2 / 1"
    captions = "\n".join(c.value for c in at.caption)
    assert "input:pass, retrieval:pass, output:pass" in captions

    # Example-question button triggers pending_query flow on next run.
    example_btn = next(b for b in at.sidebar.button if b.label != "Clear Conversation")
    example_btn.click().run()
    assert not at.exception
    assert posted_requests[-1][1]["query"] == example_btn.label

    # API error handling renders st.error without crashing.
    api_mode["fail"] = True
    at.chat_input[0].set_value("Trigger error").run()
    assert not at.exception
    assert any("API error (503): Backend unavailable" in e.value for e in at.error)

    # Clear Conversation resets session_state.messages.
    clear_btn = next(b for b in at.sidebar.button if b.label == "Clear Conversation")
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["messages"] == []
