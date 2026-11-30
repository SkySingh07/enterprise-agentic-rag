"""Offline unit tests for physical RequestPacer, gateway pacing, and latency."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from config.settings import Settings
from src.baseline.models import BaselineRAGResult
from src.evaluation.dataset import compute_file_sha256, load_evaluation_dataset
from src.evaluation.metrics import evaluate_run
from src.evaluation.models import EvaluationError
from src.evaluation.ragas_adapter import BudgetedEvalGateway
from src.evaluation.reporting import (
    aggregate_evaluation_batches,
    build_run_metadata,
)
from src.evaluation.results import (
    EvaluationRunConfigSnapshot,
    EvaluationRunResult,
    QuestionEvaluationRecord,
)
from src.evaluation.runner import EvaluationRunner, PartialEvaluationTelemetry
from src.gateway.client import DirectGeminiGatewayClient
from src.gateway.models import GatewayTimeoutError, TokenUsage
from src.gateway.pacing import RequestPacer


class _FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _gemini_ok_transport(counter: list[int]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        counter[0] += 1
        return httpx.Response(
            200,
            json={
                "model": "gemini-3.1-flash-lite",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
            },
        )

    return httpx.MockTransport(_handler)


def test_agentic_multi_call_and_semantic_share_physical_pacer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    clock = _FakeClock(100.0)
    pacer = RequestPacer(12.0, clock=clock, sleep_fn=clock.sleep)  # 5s interval
    hits = [0]
    http_client = httpx.Client(transport=_gemini_ok_transport(hits))
    settings = Settings(
        _env_file=None, portkey_max_retries=0, portkey_cache_enabled=False
    )

    gen_gw = DirectGeminiGatewayClient(
        settings,
        allow_live_api=True,
        http_client=http_client,
        clock=clock,
        sleep_fn=clock.sleep,
        request_pacer=pacer,
    )
    eval_gw = BudgetedEvalGateway(
        settings,
        allow_live_api=True,
        pacer=pacer,
        clock=clock,
        sleep_fn=clock.sleep,
        gateway_client=DirectGeminiGatewayClient(
            settings,
            allow_live_api=True,
            http_client=http_client,
            clock=clock,
            sleep_fn=clock.sleep,
            request_pacer=pacer,
        ),
    )

    # 3 sequential agentic-style calls + 1 semantic call share the 5s pacer.
    r1 = gen_gw.create_chat_completion(
        messages=[{"role": "user", "content": "q1"}], deadline=130.0
    )
    r2 = gen_gw.create_chat_completion(
        messages=[{"role": "user", "content": "q2"}], deadline=130.0
    )
    r3 = gen_gw.create_chat_completion(
        messages=[{"role": "user", "content": "q3"}], deadline=130.0
    )
    eval_gw.invoke(messages=[{"role": "user", "content": "judge prompt"}])

    assert hits[0] == 4
    assert clock.sleeps == [5.0, 5.0, 5.0]
    assert r1.pacing_latency_ms == 0.0
    assert r2.pacing_latency_ms == 5000.0
    assert r3.pacing_latency_ms == 5000.0
    assert gen_gw.pacing_latency_ms == 10000.0
    assert gen_gw.physical_attempts == 3


def test_retries_and_fallback_paced_while_cache_and_rejections_unpaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    clock = _FakeClock(10.0)
    pacer = RequestPacer(12.0, clock=clock, sleep_fn=clock.sleep)  # 5s interval

    attempts = [0]

    def _retry_then_ok(request: httpx.Request) -> httpx.Response:
        attempts[0] += 1
        if attempts[0] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            json={
                "model": "gemini-3.1-flash-lite",
                "choices": [{"message": {"content": "recovered"}}],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "total_tokens": 6,
                },
            },
        )

    settings = Settings(
        _env_file=None,
        portkey_max_retries=1,
        portkey_retry_base_delay_seconds=0.5,
        portkey_cache_enabled=True,
    )
    gw = DirectGeminiGatewayClient(
        settings,
        allow_live_api=True,
        http_client=httpx.Client(transport=httpx.MockTransport(_retry_then_ok)),
        clock=clock,
        sleep_fn=clock.sleep,
        rng=lambda: 1.0,
        request_pacer=pacer,
    )
    resp = gw.create_chat_completion(
        messages=[{"role": "user", "content": "same"}], deadline=50.0
    )
    assert resp.physical_attempts == 2
    assert resp.retry_count == 1
    # 1st attempt: 0s wait; backoff 0.5s; 2nd attempt waits 4.5s for 5.0s interval.
    assert clock.sleeps == [0.5, 4.5]
    assert resp.pacing_latency_ms == 4500.0
    assert resp.backoff_latency_ms == 500.0

    # Cache hit does NOT consume a pacing slot.
    cached = gw.create_chat_completion(
        messages=[{"role": "user", "content": "same"}], deadline=50.0
    )
    assert cached.cache_hit is True
    assert cached.pacing_latency_ms == 0.0
    assert clock.sleeps == [0.5, 4.5]


def test_pacing_respects_deadline_without_sending_expired_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    clock = _FakeClock(10.0)
    pacer = RequestPacer(12.0, clock=clock, sleep_fn=clock.sleep)  # 5s interval
    hits = [0]
    settings = Settings(
        _env_file=None, portkey_max_retries=0, portkey_cache_enabled=False
    )
    gw = DirectGeminiGatewayClient(
        settings,
        allow_live_api=True,
        http_client=httpx.Client(transport=_gemini_ok_transport(hits)),
        clock=clock,
        sleep_fn=clock.sleep,
        request_pacer=pacer,
    )
    gw.create_chat_completion(
        messages=[{"role": "user", "content": "a"}], deadline=20.0
    )
    assert hits[0] == 1

    # Next call has 2s left, pacer needs 5s -> GatewayTimeoutError without HTTP call.
    with pytest.raises(GatewayTimeoutError, match="exceed deadline"):
        gw.create_chat_completion(
            messages=[{"role": "user", "content": "b"}], deadline=12.0
        )
    assert hits[0] == 1
    assert gw.physical_attempts == 1


def test_runner_pacing_latency_metrics_and_batch_revision_checks() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    v2_dev_path = repo_root / "data" / "evaluation" / "v2_dev_questions.json"
    v2_ds = load_evaluation_dataset(v2_dev_path)
    ds_sha = compute_file_sha256(v2_dev_path)
    subset = v2_ds.model_copy(update={"questions": v2_ds.questions[:1]})

    class _FakeSystem:
        system_id = "system_a_baseline"
        uses_transport_pacing = True

        def evaluate_question(self, question: str) -> Any:
            from src.evaluation.runner import SystemEvaluationOutput

            return SystemEvaluationOutput(
                status="answered",
                answer_text="By default, .spec.revisionHistoryLimit is 10.",
                total_latency_ms=5200.0,
                retrieval_latency_ms=50.0,
                generation_latency_ms=150.0,
                llm_calls_used=1,
            )

        def consume_last_partial_telemetry(self) -> PartialEvaluationTelemetry:
            return PartialEvaluationTelemetry(
                pacing_latency_ms=5000.0,
                physical_attempts=1,
                retry_count=0,
                fallback_count=0,
                cache_hits=0,
            )

    settings = Settings(_env_file=None, eval_requests_per_minute=12.0)
    pacer = RequestPacer(12.0, clock=lambda: 0.0, sleep_fn=lambda _: None)
    runner = EvaluationRunner(settings)
    run_res = runner.run(
        subset,
        system=_FakeSystem(),  # type: ignore[arg-type]
        dataset_sha256=ds_sha,
        total_dataset_questions=30,
        pacer=pacer,
    )
    rec = run_res.records[0]
    assert rec.pacing_latency_ms == 5000.0
    assert rec.total_latency_ms == 5200.0
    assert rec.adjusted_latency_ms_excl_pacing == 200.0

    report = evaluate_run(run_res, subset, k=5)
    assert report.operational.pacing_latency is not None
    assert report.operational.pacing_latency.mean_ms == 5000.0
    assert report.operational.adjusted_latency_excl_pacing is not None
    assert report.operational.adjusted_latency_excl_pacing.mean_ms == 200.0

    meta1 = build_run_metadata(
        run_id="r1",
        run_result=run_res,
        settings=settings,
        embedding_revision="rev-1",
        git_commit_sha="abc123",
        git_dirty=False,
    )
    assert meta1.effective_eval_requests_per_minute == 12.0
    assert meta1.total_pacing_latency_ms == 5000.0

    meta_diff_git = meta1.model_copy(update={"git_commit_sha": "def456"})
    with pytest.raises(EvaluationError, match="Git revision"):
        aggregate_evaluation_batches(
            [run_res, run_res],
            v2_ds,
            k=5,
            metadata_list=[meta1, meta_diff_git],
        )

    meta_diff_emb = meta1.model_copy(
        update={
            "embedding_config": {
                **meta1.embedding_config,
                "embedding_revision": "rev-2",
            }
        }
    )
    with pytest.raises(EvaluationError, match="embedding_revision"):
        aggregate_evaluation_batches(
            [run_res, run_res],
            v2_ds,
            k=5,
            metadata_list=[meta1, meta_diff_emb],
        )

    # Historical V1 QuestionEvaluationRecord without pacing fields still loads cleanly.
    v1_rec = QuestionEvaluationRecord(
        question_id="dev-001",
        question="Q",
        system_id="system_a_baseline",
        split="dev",
        status="answered",
        total_latency_ms=100.0,
    )
    assert v1_rec.pacing_latency_ms is None
    assert v1_rec.adjusted_latency_ms_excl_pacing is None
    _ = BaselineRAGResult
    _ = TokenUsage
    _ = datetime.now(UTC)
    _ = EvaluationRunConfigSnapshot
    _ = EvaluationRunResult
