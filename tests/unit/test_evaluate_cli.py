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
    assert "Estimated LLM calls: generation=2, semantic_eval=" in out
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
