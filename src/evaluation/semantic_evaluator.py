"""Phase 4D semantic evaluation orchestrator (RAGAS + LLM-as-a-Judge)."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from config.settings import Settings
from src.evaluation.judge import SemanticJudge
from src.evaluation.models import (
    EvaluationDataset,
    EvaluationError,
    EvaluationQuestion,
)
from src.evaluation.ragas_adapter import (
    BudgetedEvalGateway,
    EvalBudgetExhaustedError,
    RagasMetricRunner,
)
from src.evaluation.results import EvaluationRunResult, QuestionEvaluationRecord
from src.evaluation.semantic_models import (
    QuestionSemanticEvaluation,
    SemanticAggregateSummary,
    SemanticEvaluationReport,
    SemanticFailureDiagnostic,
    SemanticMetricConfig,
    SemanticMetricName,
    SemanticMetricResult,
    SemanticMetricStatus,
)
from src.gateway.models import (
    GatewayAuthError,
    GatewayError,
    GatewayRateLimitError,
    GatewayTimeoutError,
)
from src.logging import get_logger

logger = get_logger(__name__)

_ALL_METRIC_NAMES: tuple[SemanticMetricName, ...] = (
    "ragas_faithfulness",
    "ragas_answer_relevancy",
    "ragas_context_precision",
    "ragas_context_recall",
    "judge_answer_correctness",
    "judge_answer_completeness",
)


def _is_metric_applicable(
    metric_name: SemanticMetricName,
    question: EvaluationQuestion,
    record: QuestionEvaluationRecord,
) -> bool:
    if record.status in (
        "retrieval_error",
        "generation_error",
        "rate_limit_error",
        "timeout_error",
        "unattempted",
    ):
        return False

    supplied = [c for c in record.retrieved_chunks if c.supplied_to_llm]
    if metric_name == "ragas_faithfulness":
        return (
            record.status == "answered" and bool(record.answer_text) and bool(supplied)
        )
    if metric_name == "ragas_answer_relevancy":
        return record.status == "answered" and bool(record.answer_text)
    if metric_name in ("ragas_context_precision", "ragas_context_recall"):
        return bool(question.reference_answer) and bool(record.retrieved_chunks)
    if metric_name in ("judge_answer_correctness", "judge_answer_completeness"):
        return (
            record.status == "answered"
            and bool(record.answer_text)
            and bool(question.reference_answer)
        )
    return False


class SemanticEvaluator:
    """Orchestrates RAGAS and LLM-as-a-Judge metrics under strict budgets."""

    def __init__(
        self,
        settings: Settings,
        *,
        eval_gateway: BudgetedEvalGateway | None = None,
        ragas_runner: RagasMetricRunner | None = None,
        judge: SemanticJudge | None = None,
        allow_live_api: bool = False,
        metric_config: SemanticMetricConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._eval_gateway = eval_gateway or BudgetedEvalGateway(
            settings,
            allow_live_api=allow_live_api,
            clock=clock,
        )
        self._config = metric_config or SemanticMetricConfig()
        self._ragas_runner = ragas_runner or RagasMetricRunner(
            settings,
            eval_gateway=self._eval_gateway,
            answer_relevancy_strictness=self._config.answer_relevancy_strictness,
        )
        self._judge = judge or SemanticJudge(self._eval_gateway)
        self._clock = clock

    def _disabled_or_na(
        self,
        metric_name: SemanticMetricName,
        *,
        status: SemanticMetricStatus,
        failure_category: str | None = None,
    ) -> SemanticMetricResult:
        impl = (
            self._judge.implementation
            if metric_name.startswith("judge_")
            else f"ragas.metrics.collections.{metric_name}"
        )
        ver = (
            self._judge.version
            if metric_name.startswith("judge_")
            else self._ragas_runner.version
        )
        return SemanticMetricResult(
            metric_name=metric_name,
            implementation=impl,
            version=ver,
            score=None,
            status=status,
            duration_ms=0.0,
            llm_calls=0,
            token_usage=None,
            failure_category=failure_category,
        )

    def evaluate(
        self,
        run: EvaluationRunResult,
        dataset: EvaluationDataset,
        *,
        metric_config: SemanticMetricConfig | None = None,
        allow_held_out_test: bool = False,
    ) -> SemanticEvaluationReport:
        """Evaluate completed run records with RAGAS and structured LLM judge."""
        if dataset.split == "test" and not allow_held_out_test:
            raise EvaluationError(
                "Held-out 'test' semantic evaluation is blocked until explicit "
                "final evaluation approval"
            )
        if run.split != dataset.split:
            raise EvaluationError(
                f"Run split {run.split!r} != dataset split {dataset.split!r}"
            )
        if run.corpus_name != dataset.corpus_name:
            raise EvaluationError(
                f"Run corpus_name {run.corpus_name!r} != {dataset.corpus_name!r}"
            )
        if run.source_hashes_sha256 != dataset.source_hashes_sha256:
            raise EvaluationError("Run source_hashes_sha256 disagrees with dataset")
        if not run.records:
            raise EvaluationError("EvaluationRunResult contains no records")

        cfg = metric_config or self._config
        questions_by_id = {q.question_id: q for q in dataset.questions}
        seen_ids: set[str] = set()
        for rec in run.records:
            if rec.question_id in seen_ids:
                raise EvaluationError(
                    f"Duplicate question_id in run records: {rec.question_id!r}"
                )
            seen_ids.add(rec.question_id)
            q = questions_by_id.get(rec.question_id)
            if q is None or rec.question != q.question:
                raise EvaluationError(
                    f"Run record {rec.question_id!r} mismatches dataset"
                )

        started_at = datetime.now(UTC)
        run_deadline = self._clock() + float(self._settings.eval_run_timeout_seconds)
        self._eval_gateway.start_run(run_deadline=run_deadline)

        per_question: list[QuestionSemanticEvaluation] = []
        rate_limit_halted = False
        auth_halted = False

        for rec in run.records:
            q = questions_by_id[rec.question_id]
            self._eval_gateway.start_question()
            q_metrics: dict[SemanticMetricName, SemanticMetricResult] = {}

            # Pre-check disabled / non-applicable / halted states cleanly.
            for m_name in _ALL_METRIC_NAMES:
                if not getattr(cfg, m_name):
                    q_metrics[m_name] = self._disabled_or_na(
                        m_name, status="skipped", failure_category="disabled"
                    )
                elif not _is_metric_applicable(m_name, q, rec):
                    q_metrics[m_name] = self._disabled_or_na(
                        m_name, status="not_applicable"
                    )
                elif rate_limit_halted or auth_halted:
                    q_metrics[m_name] = self._disabled_or_na(
                        m_name,
                        status="skipped",
                        failure_category=(
                            "halted_after_rate_limit"
                            if rate_limit_halted
                            else "halted_after_auth"
                        ),
                    )
                elif self._eval_gateway.run_budget_exhausted:
                    q_metrics[m_name] = self._disabled_or_na(
                        m_name,
                        status="budget_exhausted",
                        failure_category="run_budget_exhausted",
                    )

            # Execute remaining enabled & applicable RAGAS metrics.
            supplied_texts = [c.text for c in rec.retrieved_chunks if c.supplied_to_llm]
            retrieved_texts = [c.text for c in rec.retrieved_chunks]

            for m_name in (
                "ragas_faithfulness",
                "ragas_answer_relevancy",
                "ragas_context_precision",
                "ragas_context_recall",
            ):
                if m_name in q_metrics:
                    continue
                if rate_limit_halted or auth_halted:
                    q_metrics[m_name] = self._disabled_or_na(
                        m_name, status="skipped", failure_category="halted"
                    )
                    continue
                if self._eval_gateway.run_budget_exhausted:
                    q_metrics[m_name] = self._disabled_or_na(
                        m_name,
                        status="budget_exhausted",
                        failure_category="run_budget_exhausted",
                    )
                    continue

                m_start = self._clock()
                m_deadline = min(
                    run_deadline,
                    m_start + float(self._settings.eval_metric_timeout_seconds),
                )
                self._eval_gateway.begin_metric_scope(metric_deadline=m_deadline)
                status: SemanticMetricStatus = "succeeded"
                score: float | None = None
                fail_cat: str | None = None
                fail_exc: Exception | None = None
                try:
                    ctx_arg = (
                        supplied_texts
                        if m_name == "ragas_faithfulness"
                        else retrieved_texts
                    )
                    score = self._ragas_runner.score_metric(
                        m_name,
                        user_input=q.question,
                        response=rec.answer_text,
                        retrieved_contexts=ctx_arg,
                        reference=q.reference_answer,
                    )
                except EvalBudgetExhaustedError as exc:
                    status = "budget_exhausted"
                    fail_cat = "eval_budget_exhausted"
                    fail_exc = exc
                except GatewayRateLimitError as exc:
                    status = "failed"
                    fail_cat = "rate_limit"
                    fail_exc = exc
                    rate_limit_halted = True
                except GatewayAuthError as exc:
                    status = "failed"
                    fail_cat = "gateway_auth"
                    fail_exc = exc
                    auth_halted = True
                except GatewayTimeoutError as exc:
                    status = "failed"
                    fail_cat = "timeout"
                    fail_exc = exc
                except Exception as exc:
                    status = "failed"
                    fail_cat = type(exc).__name__
                    fail_exc = exc
                finally:
                    calls, tok = self._eval_gateway.end_metric_scope()
                    att, succ, rej = self._eval_gateway.consume_scope_call_stats()
                    now_end = self._clock()
                    dur_ms = round(max(0.0, now_end - m_start) * 1000.0, 2)
                    rem_ms = round((m_deadline - now_end) * 1000.0, 2)

                diag: SemanticFailureDiagnostic | None = None
                if fail_exc is not None:
                    gw_stage = (
                        fail_exc.failure_stage
                        if isinstance(fail_exc, GatewayError) and fail_exc.failure_stage
                        else (fail_cat or "unknown")
                    )
                    diag = SemanticFailureDiagnostic(
                        metric_name=m_name,
                        failure_stage=gw_stage,
                        exception_class=type(fail_exc).__name__,
                        http_status=(
                            fail_exc.http_status
                            if isinstance(fail_exc, GatewayError)
                            else None
                        ),
                        validation_category=(
                            fail_exc.validation_category
                            if isinstance(fail_exc, GatewayError)
                            else None
                        ),
                        attempted_calls=att,
                        successful_calls=succ,
                        locally_rejected_calls=rej,
                        elapsed_ms=dur_ms,
                        remaining_deadline_ms=rem_ms,
                    )

                q_metrics[m_name] = SemanticMetricResult(
                    metric_name=m_name,
                    implementation=f"ragas.metrics.collections.{m_name}",
                    version=self._ragas_runner.version,
                    score=score,
                    status=status,
                    duration_ms=dur_ms,
                    llm_calls=calls,
                    attempted_calls=att,
                    successful_calls=succ,
                    locally_rejected_calls=rej,
                    token_usage=tok,
                    failure_category=fail_cat,
                    failure_diagnostic=diag,
                )

            # Execute structured LLM judge (1 call -> correctness & completeness).
            judge_needed = [
                m_name
                for m_name in (
                    "judge_answer_correctness",
                    "judge_answer_completeness",
                )
                if m_name not in q_metrics
            ]
            if judge_needed:
                if rate_limit_halted or auth_halted:
                    for m_name in judge_needed:
                        q_metrics[m_name] = self._disabled_or_na(
                            m_name, status="skipped", failure_category="halted"
                        )
                elif self._eval_gateway.run_budget_exhausted:
                    for m_name in judge_needed:
                        q_metrics[m_name] = self._disabled_or_na(
                            m_name,
                            status="budget_exhausted",
                            failure_category="run_budget_exhausted",
                        )
                else:
                    j_start = self._clock()
                    j_deadline = min(
                        run_deadline,
                        j_start + float(self._settings.eval_metric_timeout_seconds),
                    )
                    self._eval_gateway.begin_metric_scope(metric_deadline=j_deadline)
                    j_status: SemanticMetricStatus = "succeeded"
                    j_out: Any = None
                    j_fail: str | None = None
                    j_exc: Exception | None = None
                    try:
                        j_out = self._judge.evaluate(
                            question=q.question,
                            candidate_answer=rec.answer_text or "",
                            reference_answer=q.reference_answer or "",
                            supplied_contexts=supplied_texts,
                        )
                    except EvalBudgetExhaustedError as exc:
                        j_status = "budget_exhausted"
                        j_fail = "eval_budget_exhausted"
                        j_exc = exc
                    except GatewayRateLimitError as exc:
                        j_status = "failed"
                        j_fail = "rate_limit"
                        j_exc = exc
                        rate_limit_halted = True
                    except GatewayAuthError as exc:
                        j_status = "failed"
                        j_fail = "gateway_auth"
                        j_exc = exc
                        auth_halted = True
                    except GatewayTimeoutError as exc:
                        j_status = "failed"
                        j_fail = "timeout"
                        j_exc = exc
                    except Exception as exc:
                        j_status = "failed"
                        j_fail = type(exc).__name__
                        j_exc = exc
                    finally:
                        j_calls, j_tok = self._eval_gateway.end_metric_scope()
                        j_att, j_succ, j_rej = (
                            self._eval_gateway.consume_scope_call_stats()
                        )
                        j_now = self._clock()
                        j_dur = round(max(0.0, j_now - j_start) * 1000.0, 2)
                        j_rem = round((j_deadline - j_now) * 1000.0, 2)

                    for m_name in judge_needed:
                        val = (
                            (
                                j_out.correctness_score
                                if m_name == "judge_answer_correctness"
                                else j_out.completeness_score
                            )
                            if j_out is not None
                            else None
                        )
                        j_diag: SemanticFailureDiagnostic | None = None
                        if j_exc is not None:
                            j_stage = (
                                j_exc.failure_stage
                                if isinstance(j_exc, GatewayError)
                                and j_exc.failure_stage
                                else (j_fail or "unknown")
                            )
                            j_diag = SemanticFailureDiagnostic(
                                metric_name=m_name,
                                failure_stage=j_stage,
                                exception_class=type(j_exc).__name__,
                                http_status=(
                                    j_exc.http_status
                                    if isinstance(j_exc, GatewayError)
                                    else None
                                ),
                                validation_category=(
                                    j_exc.validation_category
                                    if isinstance(j_exc, GatewayError)
                                    else None
                                ),
                                attempted_calls=j_att,
                                successful_calls=j_succ,
                                locally_rejected_calls=j_rej,
                                elapsed_ms=j_dur,
                                remaining_deadline_ms=j_rem,
                            )
                        q_metrics[m_name] = SemanticMetricResult(
                            metric_name=m_name,
                            implementation=self._judge.implementation,
                            version=self._judge.version,
                            score=val,
                            status=j_status,
                            duration_ms=j_dur,
                            llm_calls=j_calls,
                            attempted_calls=j_att,
                            successful_calls=j_succ,
                            locally_rejected_calls=j_rej,
                            token_usage=j_tok,
                            failure_category=j_fail,
                            failure_diagnostic=j_diag,
                        )

            per_question.append(
                QuestionSemanticEvaluation(
                    question_id=rec.question_id,
                    system_id=rec.system_id,
                    split=rec.split,
                    actual_status=rec.status,
                    metrics=q_metrics,
                )
            )

        aggregates: dict[SemanticMetricName, SemanticAggregateSummary] = {}
        for m_name in _ALL_METRIC_NAMES:
            applicable = [
                q_res.metrics[m_name]
                for q_res in per_question
                if q_res.metrics[m_name].status != "not_applicable"
            ]
            observed = [r.score for r in applicable if r.score is not None]
            app_cnt = len(applicable)
            obs_cnt = len(observed)
            aggregates[m_name] = SemanticAggregateSummary(
                metric_name=m_name,
                mean=(sum(observed) / obs_cnt) if obs_cnt > 0 else None,
                applicable_count=app_cnt,
                observed_count=obs_cnt,
                missing_count=app_cnt - obs_cnt,
                evaluation_coverage=(obs_cnt / app_cnt) if app_cnt > 0 else None,
            )

        completed_at = datetime.now(UTC)
        logger.info(
            "semantic_evaluation_completed",
            system_id=run.system_id,
            split=run.split,
            total_questions=len(per_question),
            total_llm_calls=self._eval_gateway.run_calls_used,
            budget_exhausted=self._eval_gateway.run_budget_exhausted,
            rate_limit_halted=rate_limit_halted,
        )

        return SemanticEvaluationReport(
            system_id=run.system_id,
            split=run.split,
            dataset_sha256=run.dataset_sha256,
            corpus_name=run.corpus_name,
            started_at=started_at,
            completed_at=completed_at,
            total_questions=len(per_question),
            total_llm_calls=self._eval_gateway.run_calls_used,
            total_token_usage=self._eval_gateway.total_token_usage,
            budget_exhausted=self._eval_gateway.run_budget_exhausted,
            rate_limit_halted=rate_limit_halted,
            aggregates=aggregates,
            per_question=tuple(per_question),
        )
