"""Offline unit tests for Phase 4E.1 scripts/evaluate.py CLI and safeguards."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import Settings
from scripts.evaluate import run_evaluate_cli
from src.evaluation import (
    BudgetedEvalGateway,
    EvaluatedChunkRecord,
    EvaluationError,
    RagasMetricRunner,
    SemanticEvaluator,
    SemanticMetricConfig,
    SystemEvaluationOutput,
)
from src.gateway.client import DirectGeminiGatewayClient
from src.gateway.models import GatewayError


class _CountingFakeSystem:
    system_id = "system_a_baseline"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def evaluate_question(self, question: str) -> SystemEvaluationOutput:
        self.calls.append(question)
        return SystemEvaluationOutput(
            status="answered",
            answer_text="A Pod is the smallest deployable unit [S1].",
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
                    text="Pods are the smallest deployable units.",
                    supplied_to_llm=True,
                ),
            ),
            used_citation_ids=("[S1]",),
            retrieval_latency_ms=10.0,
            generation_latency_ms=20.0,
            total_latency_ms=30.0,
            provider="google",
            model="gemini-3.1-flash-lite",
            llm_calls_used=1,
        )


def test_default_dry_run_displays_plan_without_live_clients(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Default execution is offline dry-run and writes no artifacts."""
    settings = Settings(_env_file=None)
    rc = run_evaluate_cli(
        max_questions=2,
        semantic=True,
        output_dir=tmp_path,
        settings=settings,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out
    assert "Questions: 2/15" in out
    assert (
        "Estimated LLM calls: logical_gen=2, physical_gen_max=6, "
        "semantic_eval=20 (physical_sem_max=60,"
    ) in out
    assert "total_provider_requests_max=66" in out
    assert list(tmp_path.iterdir()) == []


def test_safeguards_held_out_and_argument_validation(tmp_path: Path) -> None:
    """Verify held-out block, free-tier ack, paid backend rejection, and args."""
    settings = Settings(_env_file=None)

    with pytest.raises(EvaluationError, match="Held-out 'test'"):
        run_evaluate_cli(split="test", settings=settings, output_dir=tmp_path)

    with pytest.raises(ValueError, match="acknowledge-free-tier-eligibility"):
        run_evaluate_cli(live=True, settings=settings, output_dir=tmp_path)

    paid_settings = Settings(_env_file=None, llm_gateway_backend="portkey")
    with pytest.raises(GatewayError, match="direct_gemini"):
        run_evaluate_cli(settings=paid_settings, output_dir=tmp_path)

    with pytest.raises(ValueError, match="--metrics requires --semantic"):
        run_evaluate_cli(
            metrics="ragas_faithfulness", settings=settings, output_dir=tmp_path
        )

    with pytest.raises(ValueError, match="cannot be combined"):
        run_evaluate_cli(
            max_questions=1,
            question_ids=["dev-001"],
            settings=settings,
            output_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="Unknown question_id"):
        run_evaluate_cli(
            question_ids=["dev-999"], settings=settings, output_dir=tmp_path
        )


def test_deterministic_only_and_semantic_generate_once_with_budget_cap(
    tmp_path: Path,
) -> None:
    """Verify generation runs once per question and budget caps are enforced."""
    settings = Settings(
        _env_file=None,
        eval_max_calls_per_question=1,
        eval_max_calls_per_run=5,
    )

    # 1) Deterministic-only with --question-id selection.
    det_sys = _CountingFakeSystem()
    rc_det = run_evaluate_cli(
        question_ids=["dev-001"],
        semantic=False,
        output_dir=tmp_path / "det",
        live=True,
        acknowledge_free_tier=True,
        settings=settings,
        system_factory=lambda _s: det_sys,
    )
    assert rc_det == 0
    assert len(det_sys.calls) == 1
    det_dirs = list((tmp_path / "det").iterdir())
    assert len(det_dirs) == 1
    assert (det_dirs[0] / "deterministic_metrics.json").exists()
    assert not (det_dirs[0] / "semantic_metrics.json").exists()

    # 2) Deterministic + semantic: still generates ONLY ONCE per question.
    sem_sys = _CountingFakeSystem()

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
                                        "completeness_score": 0.85,
                                        "factual_errors_present": False,
                                        "missing_required_points": [],
                                        "contradictions_present": False,
                                        "unsupported_claims_present": False,
                                        "rationale": "Grounded.",
                                    }
                                )
                            }
                        }
                    ],
                },
            )

    def _sem_factory(eff_settings: Settings) -> SemanticEvaluator:
        gw = BudgetedEvalGateway(
            eff_settings,
            gateway_client=DirectGeminiGatewayClient(
                eff_settings, http_client=_OkHttp()
            ),
        )

        class _OneCallRagas(RagasMetricRunner):
            def __init__(self) -> None:
                super().__init__(eff_settings, eval_gateway=gw)
                self._version = "0.4.4"

            def score_metric(self, metric_name: str, **kwargs: Any) -> float:
                self._eval_gateway.invoke(messages=[{"role": "user", "content": "sub"}])
                return 0.9

        return SemanticEvaluator(
            eff_settings,
            eval_gateway=gw,
            ragas_runner=_OneCallRagas(),
            metric_config=SemanticMetricConfig(
                ragas_faithfulness=True,
                ragas_answer_relevancy=False,
                ragas_context_precision=False,
                ragas_context_recall=False,
                judge_answer_correctness=True,
                judge_answer_completeness=True,
            ),
        )

    rc_sem = run_evaluate_cli(
        question_ids=["dev-001"],
        semantic=True,
        metrics="ragas_faithfulness,judge_answer_correctness,judge_answer_completeness",
        output_dir=tmp_path / "sem",
        live=True,
        acknowledge_free_tier=True,
        settings=settings,
        system_factory=lambda _s: sem_sys,
        semantic_evaluator_factory=_sem_factory,
    )
    assert rc_sem == 0
    assert len(sem_sys.calls) == 1
    sem_dirs = list((tmp_path / "sem").iterdir())
    assert len(sem_dirs) == 1
    sem_payload = json.loads(
        (sem_dirs[0] / "semantic_metrics.json").read_text(encoding="utf-8")
    )
    # Per-question eval cap=1 allows faithfulness (1 call) and caps judge.
    q1_m = sem_payload["per_question"][0]["metrics"]
    assert q1_m["ragas_faithfulness"]["status"] == "succeeded"
    assert q1_m["judge_answer_correctness"]["status"] == "budget_exhausted"

    # 3) Single-question selection preserves full dataset size (15) & coverage (1/15).
    det_meta = json.loads(
        (det_dirs[0] / "run_metadata.json").read_text(encoding="utf-8")
    )
    det_report = json.loads(
        (det_dirs[0] / "deterministic_metrics.json").read_text(encoding="utf-8")
    )
    assert det_report["operational"]["total_dataset_questions"] == 15
    assert det_report["operational"]["selected_questions"] == 1
    assert det_report["operational"]["dataset_execution_coverage"] == pytest.approx(
        1.0 / 15.0
    )
    assert det_meta["selected_question_ids"] == ["dev-001"]


def test_warmup_outside_deadline_reuse_and_dry_run_laziness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify dry-run is lazy, while live warms up once and reuses model instances."""
    import scripts.evaluate as eval_mod

    def _boom(_settings: Settings) -> Any:
        raise AssertionError("Dry-run must not warm up local models")

    monkeypatch.setattr(eval_mod, "_warm_up_local_models", _boom)
    settings = Settings(_env_file=None)
    assert (
        run_evaluate_cli(
            question_ids=["dev-001"],
            output_dir=tmp_path / "dry",
            live=False,
            settings=settings,
        )
        == 0
    )

    fake_tok = object()
    fake_emb = object()
    timeline: list[str] = []

    def _fake_warmup(_settings: Settings) -> tuple[Any, Any, str | None, float]:
        timeline.append("warmup")
        return fake_tok, fake_emb, "a" * 40, 123.45

    class _RecordingSystem:
        system_id = "system_a_baseline"

        def evaluate_question(self, question: str) -> SystemEvaluationOutput:
            timeline.append("evaluate_question")
            return _CountingFakeSystem().evaluate_question(question)

    rc = run_evaluate_cli(
        question_ids=["dev-001"],
        output_dir=tmp_path / "warm",
        live=True,
        acknowledge_free_tier=True,
        settings=settings,
        warmup_fn=_fake_warmup,
        system_factory=lambda _s: _RecordingSystem(),
    )
    assert rc == 0
    assert timeline == ["warmup", "evaluate_question"]
    run_dir = next((tmp_path / "warm").iterdir())
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["warmup_duration_ms"] == pytest.approx(123.45)
    assert meta["embedding_config"]["resolved_revision"] == "a" * 40
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "123.45 ms" in summary
    assert "warmed model execution" in summary

    # Verify _build_warmed_baseline_system reuses the exact tokenizer & embedder.
    warmed_adapter = eval_mod._build_warmed_baseline_system(
        settings, tokenizer=fake_tok, embedder=fake_emb
    )
    assert warmed_adapter._service._retriever._tokenizer is fake_tok
    assert warmed_adapter._service._retriever._embedder is fake_emb


def test_partial_telemetry_preserved_on_timeout_and_semantic_halted_on_rate_limit(
    tmp_path: Path,
) -> None:
    """Verify partial telemetry on timeout and semantic halt on 429/auth."""
    from src.baseline.naive_rag import BaselineRAGService
    from src.evaluation.runner import BaselineSystemAdapter, EvaluationRunner
    from src.gateway.models import (
        GatewayAuthError,
        GatewayRateLimitError,
        GatewayTimeoutError,
    )
    from src.retrieval.models import RetrievalResult, RetrievedChunk

    settings = Settings(_env_file=None)
    chunk = RetrievedChunk(
        vector_id="v1",
        namespace="ns-kubernetes",
        document_id="k8s-pods",
        domain="kubernetes",
        title="Pods",
        source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
        chunk_index=0,
        segment_index=0,
        char_start=0,
        char_end=39,
        content_hash_sha256="c" * 64,
        ingestion_fingerprint="d" * 64,
        score=0.91,
        text="Pods are the smallest deployable units.",
    )
    ret_res = RetrievalResult(
        query="What is a Pod?",
        namespaces_queried=("ns-kubernetes",),
        per_namespace_top_k=5,
        top_k=5,
        per_namespace_counts={"ns-kubernetes": 1},
        chunks=(chunk,),
        duration_ms=42.5,
    )

    class _FakeRetriever:
        def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
            return ret_res

    class _FakeGateway:
        def __init__(self, exc: Exception) -> None:
            self.calls_used = 0
            self._exc = exc

        def reset_budget(self) -> None:
            self.calls_used = 0

        def create_chat_completion(self, *args: Any, **kwargs: Any) -> Any:
            self.calls_used += 1
            raise self._exc

    class _FakeGenerator:
        def __init__(self, gw: _FakeGateway) -> None:
            self._gw = gw

        def generate(self, *args: Any, **kwargs: Any) -> Any:
            return self._gw.create_chat_completion()

    # 1) Generation timeout preserves retrieval latency, chunks, & attempted call=1.
    gw_timeout = _FakeGateway(GatewayTimeoutError("timed out"))
    svc_timeout = BaselineRAGService(
        settings,
        retriever=_FakeRetriever(),  # type: ignore[arg-type]
        gateway_client=gw_timeout,  # type: ignore[arg-type]
        generator=_FakeGenerator(gw_timeout),  # type: ignore[arg-type]
    )
    adapter = BaselineSystemAdapter(settings, service=svc_timeout)
    from src.evaluation import load_evaluation_dataset

    dev_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "evaluation"
        / "dev_questions.json"
    )
    ds = load_evaluation_dataset(dev_path)
    sub_ds = ds.model_copy(update={"questions": (ds.questions[0],)})
    run_res = EvaluationRunner(settings, allow_live_api=False).run(
        sub_ds,
        system=adapter,
        total_dataset_questions=len(ds.questions),
    )
    rec = run_res.records[0]
    assert rec.status == "timeout_error"
    assert rec.retrieval_latency_ms == pytest.approx(42.5)
    assert len(rec.retrieved_chunks) == 1
    assert rec.llm_calls_used == 1
    assert rec.generation_latency_ms is None

    # 2) Generation 429 or auth failure skips semantic evaluation completely.
    for exc_obj, expected_reason in (
        (GatewayRateLimitError("429"), "halted_after_generation_rate_limit"),
        (GatewayAuthError("401"), "halted_after_generation_auth_failure"),
    ):
        gw_err = _FakeGateway(exc_obj)
        svc_err = BaselineRAGService(
            settings,
            retriever=_FakeRetriever(),  # type: ignore[arg-type]
            gateway_client=gw_err,  # type: ignore[arg-type]
            generator=_FakeGenerator(gw_err),  # type: ignore[arg-type]
        )
        sem_called = False

        def _sem_should_not_run(_s: Settings) -> Any:
            nonlocal sem_called
            sem_called = True
            raise AssertionError("Semantic evaluator must not run after halt")

        out_sub = tmp_path / expected_reason
        rc = run_evaluate_cli(
            question_ids=["dev-001"],
            semantic=True,
            output_dir=out_sub,
            live=True,
            acknowledge_free_tier=True,
            settings=settings,
            warmup_fn=lambda _s: (object(), object(), "b" * 40, 5.0),
            system_factory=lambda _s, a=svc_err: BaselineSystemAdapter(_s, service=a),
            semantic_evaluator_factory=_sem_should_not_run,
        )
        assert rc == 0
        assert sem_called is False
        run_dir = next(out_sub.iterdir())
        assert not (run_dir / "semantic_metrics.json").exists()
        meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
        assert meta["semantic_skipped_reason"] == expected_reason
