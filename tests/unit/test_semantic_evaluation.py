"""Offline unit tests for Phase 4D RAGAS adapter, LLM judge, and SemanticEvaluator."""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from config.settings import Settings
from src.evaluation import (
    INGESTED_DOCUMENT_IDS,
    BudgetedEvalGateway,
    EvaluatedChunkRecord,
    EvaluationDataset,
    EvaluationError,
    EvaluationQuestion,
    EvaluationRunConfigSnapshot,
    EvaluationRunResult,
    JudgeOutput,
    QuestionEvaluationRecord,
    RagasMetricRunner,
    SemanticEvaluator,
    SemanticJudge,
    SemanticMetricConfig,
)
from src.gateway.client import DirectGeminiGatewayClient
from src.gateway.models import GatewayAuthError
from src.logging import configure_logging


def _config_snapshot() -> EvaluationRunConfigSnapshot:
    return EvaluationRunConfigSnapshot(
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dimension=384,
        pinecone_index_name="enterprise-agentic-rag",
        namespaces=("ns-kubernetes", "ns-networking"),
        retrieval_per_namespace_top_k=5,
        retrieval_top_k=5,
        llm_gateway_backend="direct_gemini",
        llm_provider="google",
        llm_model="gemini-3.1-flash-lite",
        llm_temperature=0.0,
        llm_max_output_tokens=512,
        max_context_chars=12000,
        request_timeout_seconds=30,
        max_llm_calls_per_query=8,
        allow_live_api=False,
    )


def _synthetic_dataset_and_run() -> tuple[EvaluationDataset, EvaluationRunResult]:
    hashes = {doc_id: "a" * 64 for doc_id in INGESTED_DOCUMENT_IDS}
    questions = (
        EvaluationQuestion(
            question_id="dev-001",
            split="dev",
            question="What is a Pod?",
            domains=("kubernetes",),
            category="factual",
            expected_behavior="answer",
            reference_answer="A Pod is the smallest deployable unit.",
            supporting_document_ids=("k8s-pods",),
            evidence_passages=(
                {
                    "document_id": "k8s-pods",
                    "passage_text": "Pods are the smallest deployable units.",
                    "char_start": 0,
                    "char_end": 39,
                },
            ),
        ),
        EvaluationQuestion(
            question_id="dev-002",
            split="dev",
            question="What is the boiling point of ethanol?",
            domains=(),
            category="off_topic",
            expected_behavior="refuse_off_topic",
            rationale="Off-topic.",
        ),
        EvaluationQuestion(
            question_id="dev-003",
            split="dev",
            question="How does BGP work?",
            domains=("networking",),
            category="factual",
            expected_behavior="answer",
            reference_answer="BGP exchanges reachability over TCP port 179.",
            supporting_document_ids=("ietf-rfc-4271",),
            evidence_passages=(
                {
                    "document_id": "ietf-rfc-4271",
                    "passage_text": "BGP listens on TCP port 179.",
                    "char_start": 0,
                    "char_end": 28,
                },
            ),
        ),
    )
    ds = EvaluationDataset(
        schema_version="1.0",
        corpus_name="enterprise-agentic-rag-core-v1",
        manifest_schema_version="1.0",
        offset_semantics="utf8_lf_normalized_half_open",
        source_hashes_sha256=hashes,
        split="dev",
        questions=questions,
    )
    now = datetime.now(UTC)
    records = (
        QuestionEvaluationRecord(
            question_id="dev-001",
            question="What is a Pod?",
            system_id="system_a_baseline",
            split="dev",
            status="answered",
            answer_text="A Pod is the smallest unit [S1].",
            retrieved_chunks=(
                EvaluatedChunkRecord(
                    vector_id="v1",
                    namespace="ns-kubernetes",
                    document_id="k8s-pods",
                    domain="kubernetes",
                    title="Pods",
                    source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
                    chunk_index=0,
                    score=0.9,
                    text="SUPPLIED_CHUNK_TEXT",
                    supplied_to_llm=True,
                ),
                EvaluatedChunkRecord(
                    vector_id="v2",
                    namespace="ns-kubernetes",
                    document_id="k8s-pods",
                    domain="kubernetes",
                    title="Pods",
                    source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
                    chunk_index=1,
                    score=0.7,
                    text="OMITTED_CHUNK_TEXT",
                    supplied_to_llm=False,
                ),
            ),
            used_citation_ids=("[S1]",),
        ),
        QuestionEvaluationRecord(
            question_id="dev-002",
            question="What is the boiling point of ethanol?",
            system_id="system_a_baseline",
            split="dev",
            status="insufficient_context",
            answer_text="Cannot answer.",
        ),
        QuestionEvaluationRecord(
            question_id="dev-003",
            question="How does BGP work?",
            system_id="system_a_baseline",
            split="dev",
            status="retrieval_error",
            failure_category="retrieval_failure",
        ),
    )
    run = EvaluationRunResult(
        system_id="system_a_baseline",
        split="dev",
        dataset_sha256="b" * 64,
        corpus_name="enterprise-agentic-rag-core-v1",
        source_hashes_sha256=hashes,
        config_snapshot=_config_snapshot(),
        started_at=now,
        completed_at=now,
        total_dataset_questions=3,
        attempted_count=3,
        completed_count=2,
        failed_count=1,
        unattempted_count=0,
        records=records,
    )
    return ds, run


def test_judge_output_validation_and_malformed_rejection() -> None:
    """JudgeOutput rejects out-of-range/non-finite scores; judge rejects bad JSON."""
    with pytest.raises(ValidationError):
        JudgeOutput(
            correctness_score=1.5,
            completeness_score=0.5,
            factual_errors_present=False,
            contradictions_present=False,
            unsupported_claims_present=False,
            rationale="Bad score.",
        )
    with pytest.raises(ValidationError):
        JudgeOutput(
            correctness_score=float("nan"),
            completeness_score=0.5,
            factual_errors_present=False,
            contradictions_present=False,
            unsupported_claims_present=False,
            rationale="NaN score.",
        )

    settings = Settings(_env_file=None)

    class _BadHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "model": "gemini-3.1-flash-lite",
                    "choices": [{"message": {"content": "not json"}}],
                },
            )

    gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=_BadHttp()),
    )
    gw.start_run(run_deadline=9999999999.0)
    gw.start_question()
    with pytest.raises(Exception, match="malformed"):
        SemanticJudge(gw).evaluate(
            question="Q?",
            candidate_answer="A.",
            reference_answer="R.",
            supplied_contexts=("ctx",),
        )
    assert gw.run_calls_used == 1


def test_semantic_evaluator_supplied_context_applicability_and_privacy() -> None:
    """Verify supplied-only faithfulness, applicability, denominators, and privacy."""
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)

    settings = Settings(
        _env_file=None,
        gemini_api_key="gm_secret_eval_999",
    )
    ds, run = _synthetic_dataset_and_run()

    seen_faithfulness_contexts: list[list[str]] = []

    class _FakeRagasRunner(RagasMetricRunner):
        def __init__(self, eval_gw: BudgetedEvalGateway) -> None:
            super().__init__(settings, eval_gateway=eval_gw)
            self._version = "0.4.4"

        def score_metric(
            self,
            metric_name: str,
            *,
            user_input: str,
            response: str | None = None,
            retrieved_contexts: Any = (),
            reference: str | None = None,
        ) -> float:
            if metric_name == "ragas_faithfulness":
                seen_faithfulness_contexts.append(list(retrieved_contexts))
            # Simulate 2 internal RAGAS subcalls per metric invocation.
            for _ in range(2):
                self._eval_gateway.invoke(
                    messages=[{"role": "user", "content": "subcall"}]
                )
            return 0.85

    class _OkHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "model": "gemini-3.1-flash-lite",
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "correctness_score": 0.9,
                                        "completeness_score": 0.8,
                                        "factual_errors_present": False,
                                        "missing_required_points": [],
                                        "contradictions_present": False,
                                        "unsupported_claims_present": False,
                                        "rationale": "Accurate and complete.",
                                    }
                                )
                            }
                        }
                    ],
                    "usage": None,  # Missing token telemetry handled cleanly
                },
            )

    eval_gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=_OkHttp()),
    )
    evaluator = SemanticEvaluator(
        settings,
        eval_gateway=eval_gw,
        ragas_runner=_FakeRagasRunner(eval_gw),
    )
    report = evaluator.evaluate(run, ds)

    # Faithfulness received ONLY supplied chunk, NOT omitted chunk.
    assert seen_faithfulness_contexts == [["SUPPLIED_CHUNK_TEXT"]]

    # dev-001 succeeded all 6 metrics (4*2 RAGAS subcalls + 1 judge call = 9 calls).
    q1 = report.per_question[0]
    assert q1.metrics["ragas_faithfulness"].score == pytest.approx(0.85)
    assert q1.metrics["ragas_faithfulness"].llm_calls == 2
    assert q1.metrics["judge_answer_correctness"].score == pytest.approx(0.9)
    assert q1.metrics["judge_answer_completeness"].score == pytest.approx(0.8)
    assert q1.metrics["judge_answer_correctness"].token_usage is None

    # dev-002 (insufficient_context) & dev-003 (retrieval_error) -> not_applicable.
    assert (
        report.per_question[1].metrics["ragas_faithfulness"].status == "not_applicable"
    )
    assert (
        report.per_question[2].metrics["ragas_faithfulness"].status == "not_applicable"
    )

    assert report.total_llm_calls == 9
    assert report.total_token_usage is None
    assert report.aggregates["ragas_faithfulness"].applicable_count == 1
    assert report.aggregates["ragas_faithfulness"].observed_count == 1
    assert report.aggregates["ragas_faithfulness"].evaluation_coverage == pytest.approx(
        1.0
    )

    logs = log_stream.getvalue()
    assert "gm_secret_eval_999" not in logs
    assert "What is a Pod?" not in logs
    assert "SUPPLIED_CHUNK_TEXT" not in logs


def test_budget_exhaustion_rate_limit_default_deny_and_held_out_block() -> None:
    """Verify default-deny, per-question/run budgets, 429 halt, and held-out block."""
    settings = Settings(_env_file=None)
    ds, run = _synthetic_dataset_and_run()

    # Default allow_live_api=False blocks live calls.
    denied_gw = BudgetedEvalGateway(settings, allow_live_api=False)
    denied_gw.start_run(run_deadline=9999999999.0)
    with pytest.raises(GatewayAuthError, match="allow_live_api=True"):
        denied_gw.invoke(messages=[{"role": "user", "content": "hi"}])

    # Held-out split is blocked.
    test_ds = ds.model_copy(
        update={
            "split": "test",
            "questions": tuple(
                q.model_copy(
                    update={
                        "question_id": q.question_id.replace("dev-", "test-"),
                        "split": "test",
                    }
                )
                for q in ds.questions
            ),
        }
    )
    with pytest.raises(EvaluationError, match="Held-out 'test'"):
        SemanticEvaluator(settings, allow_live_api=False).evaluate(run, test_ds)

    # Per-question budget exhaustion marks remaining metrics budget_exhausted.
    class _CountingHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "model": "gemini-3.1-flash-lite",
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 5,
                        "total_tokens": 10,
                    },
                },
            )

    small_q_gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=_CountingHttp()),
        max_calls_per_question=1,
        max_calls_per_run=10,
    )

    class _OneCallRagas(RagasMetricRunner):
        def __init__(self) -> None:
            super().__init__(settings, eval_gateway=small_q_gw)
            self._version = "0.4.4"

        def score_metric(self, metric_name: str, **kwargs: Any) -> float:
            self._eval_gateway.invoke(messages=[{"role": "user", "content": "sub"}])
            return 0.7

    rep_budget = SemanticEvaluator(
        settings,
        eval_gateway=small_q_gw,
        ragas_runner=_OneCallRagas(),
    ).evaluate(
        run,
        ds,
        metric_config=SemanticMetricConfig(
            ragas_faithfulness=True,
            ragas_answer_relevancy=True,
            ragas_context_precision=False,
            ragas_context_recall=False,
            judge_answer_correctness=False,
            judge_answer_completeness=False,
        ),
    )
    q1_m = rep_budget.per_question[0].metrics
    assert q1_m["ragas_faithfulness"].status == "succeeded"
    assert q1_m["ragas_answer_relevancy"].status == "budget_exhausted"

    # Rate limit (429) halts subsequent metrics.
    class _RateLimitHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            return SimpleNamespace(status_code=429, json=lambda: {})

    rl_gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(
            settings, http_client=_RateLimitHttp()
        ),
    )

    class _RlRagas(RagasMetricRunner):
        def __init__(self) -> None:
            super().__init__(settings, eval_gateway=rl_gw)
            self._version = "0.4.4"

        def score_metric(self, metric_name: str, **kwargs: Any) -> float:
            self._eval_gateway.invoke(messages=[{"role": "user", "content": "sub"}])
            return 0.7

    rep_rl = SemanticEvaluator(
        settings,
        eval_gateway=rl_gw,
        ragas_runner=_RlRagas(),
    ).evaluate(
        run,
        ds,
        metric_config=SemanticMetricConfig(
            ragas_faithfulness=True,
            ragas_answer_relevancy=True,
            ragas_context_precision=False,
            ragas_context_recall=False,
            judge_answer_correctness=False,
            judge_answer_completeness=False,
        ),
    )
    assert rep_rl.rate_limit_halted is True
    assert rep_rl.per_question[0].metrics["ragas_faithfulness"].status == "failed"
    assert rep_rl.per_question[0].metrics["ragas_answer_relevancy"].status == "skipped"


def test_budget_reset_isolation_auth_halt_and_zero_budget_backend_guard() -> None:
    """Verify gateway reset cannot bypass eval budgets, auth halts, and zero-budget."""
    settings = Settings(_env_file=None, dev_max_daily_usd=0.0)

    # Zero-budget configuration cannot select non-direct (portkey) backend.
    portkey_settings = Settings(
        _env_file=None,
        dev_max_daily_usd=0.0,
        llm_gateway_backend="portkey",
    )
    with pytest.raises(GatewayAuthError, match="Zero-budget"):
        BudgetedEvalGateway(portkey_settings)

    class _OkHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "model": "gemini-3.1-flash-lite",
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )

    # Even though BudgetedEvalGateway resets inner gateway budget per call,
    # per-question (2) and per-run (3) budgets are strictly enforced across calls.
    gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=_OkHttp()),
        max_calls_per_question=2,
        max_calls_per_run=3,
    )
    gw.start_run(run_deadline=9999999999.0)
    gw.start_question()
    gw.invoke(messages=[{"role": "user", "content": "c1"}])
    gw.invoke(messages=[{"role": "user", "content": "c2"}])
    with pytest.raises(Exception, match="per-question budget exhausted"):
        gw.invoke(messages=[{"role": "user", "content": "c3"}])
    gw.start_question()
    gw.invoke(messages=[{"role": "user", "content": "c4"}])
    with pytest.raises(Exception, match="run budget exhausted"):
        gw.invoke(messages=[{"role": "user", "content": "c5"}])

    # Auth failure (401) halts subsequent metrics.
    class _AuthFailHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            return SimpleNamespace(status_code=401, json=lambda: {})

    ds, run = _synthetic_dataset_and_run()
    auth_gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=_AuthFailHttp()),
    )

    class _AuthRagas(RagasMetricRunner):
        def __init__(self) -> None:
            super().__init__(settings, eval_gateway=auth_gw)
            self._version = "0.4.4"

        def score_metric(self, metric_name: str, **kwargs: Any) -> float:
            self._eval_gateway.invoke(messages=[{"role": "user", "content": "sub"}])
            return 0.7

    rep_auth = SemanticEvaluator(
        settings,
        eval_gateway=auth_gw,
        ragas_runner=_AuthRagas(),
    ).evaluate(
        run,
        ds,
        metric_config=SemanticMetricConfig(
            ragas_faithfulness=True,
            ragas_answer_relevancy=True,
            ragas_context_precision=False,
            ragas_context_recall=False,
            judge_answer_correctness=False,
            judge_answer_completeness=False,
        ),
    )
    assert rep_auth.per_question[0].metrics["ragas_faithfulness"].status == "failed"
    assert (
        rep_auth.per_question[0].metrics["ragas_faithfulness"].failure_category
        == "gateway_auth"
    )
    assert (
        rep_auth.per_question[0].metrics["ragas_answer_relevancy"].status == "skipped"
    )


def test_lazy_ragas_import_telemetry_disable_and_embedding_truncation_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify core/judge work without ragas, telemetry disabled, and no truncation."""
    from src.evaluation.ragas_adapter import (
        _build_ragas_embedding_adapter,
        _ensure_ragas_telemetry_disabled,
    )
    from src.retrieval.models import QueryEmbeddingError

    monkeypatch.delenv("RAGAS_DO_NOT_TRACK", raising=False)
    _ensure_ragas_telemetry_disabled()
    assert os.environ.get("RAGAS_DO_NOT_TRACK") == "true"

    # Embedding adapter enforces tokenizer max_length (no silent truncation).
    settings = Settings(_env_file=None)

    class _ShortTok:
        def inspect_capabilities(self) -> Any:
            return SimpleNamespace(
                model_name=settings.embedding_model_name,
                resolved_revision="a" * 40,
                effective_max_sequence_length=3,
                transformers_version="5.24.1",
                tokenizers_version="0.22.2",
            )

        def encode_with_offsets(
            self, text: str, *, add_special_tokens: bool = True
        ) -> Any:
            _ = add_special_tokens
            return SimpleNamespace(input_ids=list(range(len(text.split()))))

    class _FakeEmb:
        def inspect_capabilities(self) -> Any:
            return SimpleNamespace(
                model_name=settings.embedding_model_name,
                embedding_dimension=384,
                device="cpu",
                resolved_revision="a" * 40,
                max_sequence_length=3,
                transformers_version="5.24.1",
                tokenizers_version="0.22.2",
            )

        def verify_preprocessed_batch(self, *args: Any, **kwargs: Any) -> None:
            return None

        def embed_batch(self, texts: list[str], *, batch_size: int = 1) -> list[Any]:
            _ = batch_size
            return [[1.0] + [0.0] * 383 for _ in texts]

    emb_adapter = _build_ragas_embedding_adapter(
        settings, tokenizer=_ShortTok(), embedder=_FakeEmb()
    )
    batch_vecs = emb_adapter.embed_texts(["one two", "three"])
    assert len(batch_vecs) == 2
    assert len(batch_vecs[0]) == 384
    with pytest.raises(QueryEmbeddingError):
        emb_adapter.embed_text("one two three four")

    # Simulate missing optional `ragas` dependency.
    for mod in (
        "ragas",
        "ragas.metrics",
        "ragas.metrics.collections",
        "ragas.llms.base",
        "ragas.embeddings.base",
    ):
        monkeypatch.setitem(sys.modules, mod, None)

    gw = BudgetedEvalGateway(settings)
    runner = RagasMetricRunner(settings, eval_gateway=gw)
    with pytest.raises(EvaluationError, match="eval"):
        runner.score_metric("ragas_faithfulness", user_input="Q?", response="A.")


def test_separate_deadlines_pacer_and_call_deadline_after_pacing() -> None:
    """Verify 30s prod vs 90s/30s/1200s semantic deadlines, pacing, and call cap."""
    settings = Settings(_env_file=None)
    assert settings.request_timeout_seconds == 30
    assert settings.eval_metric_timeout_seconds == 90
    assert settings.eval_call_timeout_seconds == 30
    assert settings.eval_run_timeout_seconds == 1200
    assert settings.eval_requests_per_minute == pytest.approx(12.0)

    from src.evaluation.ragas_adapter import RequestPacer
    from src.gateway.models import GatewayTimeoutError

    now = [100.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    pacer = RequestPacer(12.0, clock=_clock, sleep_fn=_sleep)
    assert pacer.min_interval_seconds == pytest.approx(5.0)

    seen_deadlines: list[float] = []

    class _RecordingGateway:
        def reset_budget(self) -> None:
            return None

        def create_chat_completion(
            self, *, messages: Any, deadline: float | None = None
        ) -> Any:
            from src.gateway.models import GatewayResponse, TokenUsage

            assert deadline is not None
            seen_deadlines.append(deadline)
            return GatewayResponse(
                content='{"ok": true}',
                model="gemini-3.1-flash-lite",
                provider="google",
                latency_ms=10.0,
                token_usage=TokenUsage(
                    prompt_tokens=1, completion_tokens=1, total_tokens=2
                ),
            )

    gw = BudgetedEvalGateway(
        settings,
        gateway_client=_RecordingGateway(),  # type: ignore[arg-type]
        pacer=pacer,
        clock=_clock,
        sleep_fn=_sleep,
    )
    gw.start_run(run_deadline=1300.0)
    gw.start_question()
    gw.begin_metric_scope(metric_deadline=190.0)

    # First call at t=100 -> no sleep, call_deadline = min(190, 100+30) = 130.
    gw.invoke(messages=[{"role": "user", "content": "1"}])
    # Second call at t=101 -> paces 4.0s to t=105, call_deadline = min(190, 105+30)=135.
    now[0] = 101.0
    gw.invoke(messages=[{"role": "user", "content": "2"}])
    assert sleeps == [pytest.approx(4.0)]
    assert seen_deadlines == [pytest.approx(130.0), pytest.approx(135.0)]

    # If pacing wait would exceed metric deadline (105+5=110 > 108), fail immediately.
    gw.begin_metric_scope(metric_deadline=108.0)
    with pytest.raises(GatewayTimeoutError, match="pacing wait"):
        gw.invoke(messages=[{"role": "user", "content": "3"}])


def test_safe_diagnostics_concurrent_cancellation_and_judge_accounting() -> None:
    """Verify safe failure diagnostics, queued-worker cancellation, and judge calls."""
    from concurrent.futures import ThreadPoolExecutor

    from src.gateway.models import GatewayTimeoutError

    settings = Settings(
        _env_file=None,
        eval_requests_per_minute=0.0,
    )
    ds, run = _synthetic_dataset_and_run()

    # 1) Queued worker after end_metric_scope() or halt cannot submit HTTP requests.
    http_calls = 0

    class _CountingOkHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            nonlocal http_calls
            http_calls += 1
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "model": "gemini-3.1-flash-lite",
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "correctness_score": 0.9,
                                        "completeness_score": 0.8,
                                        "factual_errors_present": False,
                                        "missing_required_points": [],
                                        "contradictions_present": False,
                                        "unsupported_claims_present": False,
                                        "rationale": "Good.",
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            )

    gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(
            settings, http_client=_CountingOkHttp()
        ),
    )
    gw.start_run(run_deadline=9999999999.0)
    gw.start_question()
    gw.begin_metric_scope(metric_deadline=9999999999.0)
    gw.end_metric_scope()

    def _late_worker() -> None:
        with pytest.raises(GatewayTimeoutError, match="cancelled"):
            gw.invoke(messages=[{"role": "user", "content": "late"}])

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_late_worker) for _ in range(4)]
        for fut in futures:
            fut.result()

    assert http_calls == 0
    att, succ, rej = gw.consume_scope_call_stats()
    assert (att, succ, rej) == (0, 0, 4)

    # 2) HTTP 503 failure diagnostic + shared judge accounting without double counting.
    class _MixedHttp:
        def __init__(self) -> None:
            self.n = 0

        def post(self, url: str, **kwargs: Any) -> Any:
            self.n += 1
            if self.n == 1:
                return SimpleNamespace(status_code=503, json=lambda: {})
            return _CountingOkHttp.post(url, **kwargs)

    no_retry_settings = settings.model_copy(update={"portkey_max_retries": 0})
    mixed_gw = BudgetedEvalGateway(
        no_retry_settings,
        gateway_client=DirectGeminiGatewayClient(
            no_retry_settings, http_client=_MixedHttp()
        ),
    )

    class _OneFailRagas(RagasMetricRunner):
        def __init__(self) -> None:
            super().__init__(settings, eval_gateway=mixed_gw)
            self._version = "0.4.4"

        def score_metric(self, metric_name: str, **kwargs: Any) -> float:
            self._eval_gateway.invoke(messages=[{"role": "user", "content": "sub"}])
            return 0.9

    rep = SemanticEvaluator(
        settings,
        eval_gateway=mixed_gw,
        ragas_runner=_OneFailRagas(),
    ).evaluate(
        run,
        ds,
        metric_config=SemanticMetricConfig(
            ragas_faithfulness=True,
            ragas_answer_relevancy=False,
            ragas_context_precision=False,
            ragas_context_recall=False,
            judge_answer_correctness=True,
            judge_answer_completeness=True,
        ),
    )

    q1 = rep.per_question[0].metrics
    faith = q1["ragas_faithfulness"]
    assert faith.status == "failed"
    assert faith.score is None
    assert faith.failure_diagnostic is not None
    assert faith.failure_diagnostic.http_status == 503
    assert faith.failure_diagnostic.failure_stage == "gateway_http"
    assert faith.failure_diagnostic.attempted_calls == 1
    assert faith.failure_diagnostic.successful_calls == 0
    assert rep.aggregates["ragas_faithfulness"].mean is None

    # Shared judge ran 1 call -> total_llm_calls = 1 (faithfulness) + 1 (judge) = 2.
    assert rep.total_llm_calls == 2
    assert q1["judge_answer_correctness"].llm_calls == 1
    assert q1["judge_answer_completeness"].llm_calls == 1


def test_budgeted_eval_gateway_retry_accounting_pacing_and_tokens() -> None:
    """BudgetedEvalGateway accounts 1 logical call, physical retries, and tokens."""
    now = [100.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    retry_settings = Settings(
        _env_file=None,
        portkey_max_retries=1,
        portkey_retry_base_delay_seconds=0.0,
        eval_requests_per_minute=12.0,
    )

    class _Http503Then200:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    status_code=503, headers={}, text="", json=lambda: {}
                )
            return SimpleNamespace(
                status_code=200,
                headers={},
                text="",
                json=lambda: {
                    "model": "gemini-3.1-flash-lite",
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 3,
                        "total_tokens": 15,
                    },
                },
            )

    underlying = DirectGeminiGatewayClient(
        retry_settings,
        http_client=_Http503Then200(),
        clock=_clock,
        sleep_fn=_sleep,
    )
    gw = BudgetedEvalGateway(
        retry_settings,
        gateway_client=underlying,
        clock=_clock,
        sleep_fn=_sleep,
    )
    gw.start_run(run_deadline=200.0)
    gw.start_question()
    gw.begin_metric_scope(metric_deadline=200.0)
    resp = gw.invoke(messages=[{"role": "user", "content": "score"}])
    scope_calls, scope_tokens = gw.end_metric_scope()
    att, succ, rej = gw.consume_scope_call_stats()

    assert resp.content == "OK"
    assert gw.run_calls_used == 1
    assert scope_calls == 1
    assert (att, succ, rej) == (1, 1, 0)
    assert underlying.calls_used == 1
    assert underlying.physical_attempts == 2
    assert underlying.retry_count == 1
    assert scope_tokens is not None and scope_tokens.total_tokens == 15
    assert gw.total_token_usage is not None
    assert gw.total_token_usage.total_tokens == 15
    assert sleeps == []
