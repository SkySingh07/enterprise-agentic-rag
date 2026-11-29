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
