"""Phase 4E.1 reproducibility metadata, atomic artifact writer, and Markdown report."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from src.evaluation.metric_models import (
    AggregateMetricSummary,
    CountMetricStats,
    EvaluationMetricsReport,
    LatencyStats,
)
from src.evaluation.metrics import evaluate_run
from src.evaluation.models import DatasetSplit, EvaluationDataset, EvaluationError
from src.evaluation.results import (
    EvaluationRunResult,
    QuestionEvaluationRecord,
    SystemId,
)
from src.evaluation.semantic_models import (
    SemanticEvaluationReport,
    SemanticMetricConfig,
    SemanticMetricName,
)

_DATA_SENSITIVITY_NOTICE = (
    "Evaluation artifacts may contain questions, generated answers, reference "
    "answers, and retrieved document text; handle and share accordingly. No API "
    "keys, credentials, authorization headers, or complete environment variables "
    "are recorded."
)


class EvaluationRunMetadata(BaseModel):
    """Secret-free reproducibility metadata for one evaluation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    run_id: str
    started_at: datetime
    completed_at: datetime
    system_id: SystemId
    split: DatasetSplit
    dataset_sha256: str
    corpus_name: str
    source_hashes_sha256: dict[str, str]
    git_commit_sha: str | None = None
    git_dirty: bool | None = None
    retrieval_config: dict[str, Any]
    reranker_config: dict[str, Any] | None = None
    embedding_config: dict[str, Any]
    generation_config: dict[str, Any]
    semantic_config: dict[str, Any] | None = None
    judge_config: dict[str, Any] | None = None
    budget_settings: dict[str, Any]
    warmup_duration_ms: float | None = None
    effective_eval_requests_per_minute: float | None = None
    total_pacing_latency_ms: float | None = None
    semantic_skipped_reason: str | None = None
    selected_question_ids: tuple[str, ...]
    attempted_count: int
    completed_count: int
    failed_count: int
    unattempted_count: int
    data_sensitivity_notice: str = _DATA_SENSITIVITY_NOTICE


class EvaluationArtifactPaths(BaseModel):
    """Paths to all artifacts written for a single evaluation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_dir: Path
    run_metadata_json: Path
    generation_results_json: Path
    deterministic_metrics_json: Path
    semantic_metrics_json: Path | None = None
    summary_md: Path


def generate_run_id(
    *,
    system_id: SystemId,
    split: DatasetSplit,
    output_dir: Path,
    now: datetime | None = None,
) -> str:
    """Create a collision-free UTC run identifier not yet present in output_dir."""
    ts = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    for _ in range(16):
        suffix = uuid.uuid4().hex[:8]
        candidate = f"{ts}_{system_id}_{split}_{suffix}"
        if not (output_dir / candidate).exists():
            return candidate
    raise RuntimeError("Unable to allocate unique evaluation run directory")


def inspect_git_state(repo_root: Path | None = None) -> tuple[str | None, bool | None]:
    """Return (HEAD commit sha, is_dirty) if git is available, else (None, None)."""
    cwd = str(repo_root) if repo_root is not None else None
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha_proc.returncode != 0:
            return None, None
        commit_sha = sha_proc.stdout.strip() or None
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = (
            bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        )
        return commit_sha, dirty
    except Exception:
        return None, None


def build_run_metadata(
    *,
    run_id: str,
    run_result: EvaluationRunResult,
    settings: Settings,
    semantic_report: SemanticEvaluationReport | None = None,
    semantic_config: SemanticMetricConfig | None = None,
    embedding_revision: str | None = None,
    warmup_duration_ms: float | None = None,
    rerank_warmup_duration_ms: float | None = None,
    semantic_skipped_reason: str | None = None,
    git_commit_sha: str | None = None,
    git_dirty: bool | None = None,
) -> EvaluationRunMetadata:
    """Construct secret-free reproducibility metadata for an evaluation run."""
    snap = run_result.config_snapshot
    sem_cfg_dict: dict[str, Any] | None = None
    judge_cfg_dict: dict[str, Any] | None = None

    if semantic_report is not None:
        impls: dict[str, dict[str, str]] = {}
        for q_eval in semantic_report.per_question:
            for m_name, m_res in q_eval.metrics.items():
                impls.setdefault(
                    m_name,
                    {"implementation": m_res.implementation, "version": m_res.version},
                )
        sem_cfg_dict = {
            "enabled_metrics": (
                semantic_config.model_dump() if semantic_config is not None else {}
            ),
            "implementations": impls,
        }
        judge_metrics = [
            m
            for m in ("judge_answer_correctness", "judge_answer_completeness")
            if m in impls
        ]
        if judge_metrics:
            first = impls[judge_metrics[0]]
            judge_cfg_dict = {
                "implementation": first["implementation"],
                "version": first["version"],
                "metrics": judge_metrics,
            }

    return EvaluationRunMetadata(
        run_id=run_id,
        effective_eval_requests_per_minute=snap.eval_requests_per_minute,
        total_pacing_latency_ms=(
            round(
                sum(
                    r.pacing_latency_ms
                    for r in run_result.records
                    if r.pacing_latency_ms is not None
                ),
                2,
            )
            if any(r.pacing_latency_ms is not None for r in run_result.records)
            else None
        ),
        started_at=run_result.started_at,
        completed_at=semantic_report.completed_at
        if semantic_report is not None
        else run_result.completed_at,
        system_id=run_result.system_id,
        split=run_result.split,
        dataset_sha256=run_result.dataset_sha256,
        corpus_name=run_result.corpus_name,
        source_hashes_sha256=dict(run_result.source_hashes_sha256),
        git_commit_sha=git_commit_sha,
        git_dirty=git_dirty,
        retrieval_config={
            "pinecone_index_name": snap.pinecone_index_name,
            "namespaces": list(snap.namespaces),
            "retrieval_per_namespace_top_k": snap.retrieval_per_namespace_top_k,
            "retrieval_top_k": snap.retrieval_top_k,
            "max_context_chars": snap.max_context_chars,
        },
        reranker_config=(
            {
                "reranker_model_name": snap.reranker_model_name,
                "reranker_candidate_top_k": snap.reranker_candidate_top_k,
                "final_top_k": snap.retrieval_top_k,
                "rerank_warmup_duration_ms": rerank_warmup_duration_ms,
            }
            if snap.reranker_model_name is not None
            else None
        ),
        embedding_config={
            "embedding_model_name": snap.embedding_model_name,
            "embedding_dimension": snap.embedding_dimension,
            "embedding_device": settings.embedding_device,
            "resolved_revision": embedding_revision,
        },
        generation_config={
            "llm_gateway_backend": snap.llm_gateway_backend,
            "llm_provider": snap.llm_provider,
            "llm_model": snap.llm_model,
            "llm_temperature": snap.llm_temperature,
            "llm_max_output_tokens": snap.llm_max_output_tokens,
        },
        semantic_config=sem_cfg_dict,
        judge_config=judge_cfg_dict,
        budget_settings={
            "request_timeout_seconds": snap.request_timeout_seconds,
            "max_llm_calls_per_query": snap.max_llm_calls_per_query,
            "eval_max_calls_per_question": settings.eval_max_calls_per_question,
            "eval_max_calls_per_run": settings.eval_max_calls_per_run,
            "eval_metric_timeout_seconds": settings.eval_metric_timeout_seconds,
            "eval_call_timeout_seconds": settings.eval_call_timeout_seconds,
            "eval_run_timeout_seconds": settings.eval_run_timeout_seconds,
            "eval_requests_per_minute": settings.eval_requests_per_minute,
            "dev_max_daily_usd": settings.dev_max_daily_usd,
            "allow_live_api": snap.allow_live_api,
        },
        warmup_duration_ms=warmup_duration_ms,
        semantic_skipped_reason=semantic_skipped_reason,
        selected_question_ids=tuple(r.question_id for r in run_result.records),
        attempted_count=run_result.attempted_count,
        completed_count=run_result.completed_count,
        failed_count=run_result.failed_count,
        unattempted_count=run_result.unattempted_count,
    )


def _fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def _fmt_int(value: int | None) -> str:
    if value is None:
        return "N/A"
    return str(value)


def _metric_row(label: str, summary: AggregateMetricSummary) -> str:
    return (
        f"| {label} | {_fmt_float(summary.mean)} | "
        f"{summary.observed_count}/{summary.applicable_count} | "
        f"{summary.missing_count} |"
    )


def _latency_row(label: str, stats: LatencyStats) -> str:
    return (
        f"| {label} | {_fmt_float(stats.mean_ms, 2)} | "
        f"{_fmt_float(stats.p50_ms, 2)} | {_fmt_float(stats.p95_ms, 2)} | "
        f"{stats.observed_count} | {stats.missing_count} |"
    )


def _count_row(label: str, stats: CountMetricStats) -> str:
    return (
        f"| {label} | {_fmt_int(stats.total)} | {_fmt_float(stats.mean, 2)} | "
        f"{stats.observed_count} | {stats.missing_count} |"
    )


def render_markdown_summary(
    *,
    metadata: EvaluationRunMetadata,
    run_result: EvaluationRunResult,
    deterministic_report: EvaluationMetricsReport,
    semantic_report: SemanticEvaluationReport | None = None,
) -> str:
    """Render human-readable Markdown report with explicit N/A handling."""
    op = deterministic_report.operational
    gen_cfg = metadata.generation_config
    ret_cfg = metadata.retrieval_config
    emb_cfg = metadata.embedding_config

    lines: list[str] = [
        f"# Evaluation Summary — `{metadata.run_id}`",
        "",
        (
            "> [!IMPORTANT] **Development Benchmark Only** — These results are from "
            f"the `{metadata.split}` split and must NOT be interpreted as held-out "
            "test performance."
        ),
        "",
        f"> [!NOTE] {metadata.data_sensitivity_notice}",
        "",
        "## 1. Run Configuration",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Run ID | `{metadata.run_id}` |",
        f"| System | `{metadata.system_id}` |",
        f"| Split | `{metadata.split}` |",
        f"| Dataset SHA-256 | `{metadata.dataset_sha256}` |",
        f"| Corpus | `{metadata.corpus_name}` |",
        (
            f"| Git Commit | `{metadata.git_commit_sha or 'N/A'}` "
            f"(dirty={metadata.git_dirty}) |"
        ),
        (
            f"| Generation Model | `{gen_cfg['llm_provider']}/{gen_cfg['llm_model']}` "
            f"(backend=`{gen_cfg['llm_gateway_backend']}`, "
            f"temp={gen_cfg['llm_temperature']}) |"
        ),
        (
            f"| Embedding Model | `{emb_cfg['embedding_model_name']}` "
            f"(dim={emb_cfg['embedding_dimension']}, "
            f"rev=`{emb_cfg['resolved_revision'] or 'N/A'}`) |"
        ),
        (f"| Local Model Warm-Up | {_fmt_float(metadata.warmup_duration_ms, 2)} ms |"),
        (
            f"| Retrieval | index=`{ret_cfg['pinecone_index_name']}`, "
            f"top_k={ret_cfg['retrieval_top_k']}, "
            f"per_ns_top_k={ret_cfg['retrieval_per_namespace_top_k']}, "
            f"max_context_chars={ret_cfg['max_context_chars']} |"
        ),
        *(
            [
                (
                    f"| Reranker | `{metadata.reranker_config['reranker_model_name']}` "
                    "(candidate_top_k="
                    f"{metadata.reranker_config['reranker_candidate_top_k']}, "
                    f"final_top_k={metadata.reranker_config['final_top_k']}, "
                    "warmup="
                    f"{_fmt_float(metadata.reranker_config.get('rerank_warmup_duration_ms'), 2)}"  # noqa: E501
                    " ms) |"
                )
            ]
            if metadata.reranker_config is not None
            else []
        ),
        f"| Allow Live API | `{metadata.budget_settings['allow_live_api']}` |",
        (
            "| Semantic Deadlines & Pacing | "
            f"metric={metadata.budget_settings['eval_metric_timeout_seconds']}s, "
            f"call={metadata.budget_settings['eval_call_timeout_seconds']}s, "
            f"run={metadata.budget_settings['eval_run_timeout_seconds']}s, "
            f"pacing={metadata.budget_settings['eval_requests_per_minute']} RPM |"
        ),
        "",
        "## 2. Dataset Coverage & Execution Outcomes",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Dataset Questions | {op.total_dataset_questions} |",
        f"| Selected Questions | {op.selected_questions} |",
        f"| Attempted | {op.attempted_count} |",
        f"| Completed | {op.completed_count} |",
        f"| Failed | {op.failed_count} |",
        f"| Unattempted | {op.unattempted_count} |",
        (
            f"| Dataset Execution Coverage | "
            f"{_fmt_float(op.dataset_execution_coverage)} |"
        ),
        (
            f"| Selected Execution Coverage | "
            f"{_fmt_float(op.selected_execution_coverage)} |"
        ),
        f"| Attempt Failure Rate | {_fmt_float(op.attempt_failure_rate)} |",
        "",
        "## 3. Behavior Accuracy",
        "",
        (
            f"- **Strict Behavior Accuracy:** "
            f"`{_fmt_float(deterministic_report.strict_behavior_accuracy)}`"
        ),
        (
            f"- **Binary Answer vs Abstention Accuracy:** "
            f"`{_fmt_float(deterministic_report.binary_answer_vs_abstention_accuracy)}`"
        ),
        "",
        "| Category | Total | Strict Accuracy | Binary Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for cat, summary in deterministic_report.per_category_behavior.items():
        lines.append(
            f"| `{cat}` | {summary.total_count} | "
            f"{_fmt_float(summary.strict_accuracy)} | "
            f"{_fmt_float(summary.binary_accuracy)} |"
        )

    lines.extend(
        [
            "",
            "## 4. Retrieval & Evidence Metrics",
            "",
            "| Metric | Mean | Observed / Applicable | Missing |",
            "|---|---:|---:|---:|",
            _metric_row(
                f"Document Precision@{deterministic_report.k}",
                deterministic_report.doc_precision_at_k,
            ),
            _metric_row(
                f"Document Recall@{deterministic_report.k}",
                deterministic_report.doc_recall_at_k,
            ),
            _metric_row(
                "Retrieved Evidence Recall",
                deterministic_report.retrieved_evidence_recall,
            ),
            _metric_row(
                "Retrieved Evidence Coverage",
                deterministic_report.retrieved_evidence_coverage,
            ),
            _metric_row(
                "Supplied Evidence Recall",
                deterministic_report.supplied_evidence_recall,
            ),
            _metric_row(
                "Supplied Evidence Coverage",
                deterministic_report.supplied_evidence_coverage,
            ),
            "",
            "## 5. Citation Metrics",
            "",
            "| Metric | Mean | Observed / Applicable | Missing |",
            "|---|---:|---:|---:|",
            _metric_row("Citation Validity", deterministic_report.citation_validity),
            _metric_row(
                "Citation Document Relevance",
                deterministic_report.citation_document_relevance,
            ),
            _metric_row(
                "Citation Evidence Overlap",
                deterministic_report.citation_evidence_overlap,
            ),
            "",
            "## 6. Semantic Metrics (RAGAS & LLM-as-a-Judge)",
            "",
        ]
    )

    if semantic_report is None:
        if metadata.semantic_skipped_reason:
            lines.append(
                "Semantic evaluation was skipped "
                f"(`{metadata.semantic_skipped_reason}`)."
            )
        else:
            lines.append("Semantic evaluation was not requested (`N/A`).")
    else:
        lines.extend(
            [
                "| Metric | Mean | Observed / Applicable | Missing | Coverage |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        ordered_sem: tuple[SemanticMetricName, ...] = (
            "ragas_faithfulness",
            "ragas_answer_relevancy",
            "ragas_context_precision",
            "ragas_context_recall",
            "judge_answer_correctness",
            "judge_answer_completeness",
        )
        for m_name in ordered_sem:
            agg = semantic_report.aggregates[m_name]
            lines.append(
                f"| `{m_name}` | {_fmt_float(agg.mean)} | "
                f"{agg.observed_count}/{agg.applicable_count} | "
                f"{agg.missing_count} | {_fmt_float(agg.evaluation_coverage)} |"
            )

    eval_calls_str = (
        str(semantic_report.total_llm_calls) if semantic_report is not None else "N/A"
    )
    eval_tok = (
        semantic_report.total_token_usage if semantic_report is not None else None
    )
    eval_tok_str = _fmt_int(eval_tok.total_tokens) if eval_tok is not None else "N/A"

    from src.evaluation.metrics import _compute_latency_stats

    rerank_stats = _compute_latency_stats(
        [r.rerank_latency_ms for r in run_result.records]
    )

    lines.extend(
        [
            "",
            "## 7. Latency, Token Consumption & Separate LLM Call Accounting",
            "",
            "| Latency Stage | Mean (ms) | p50 (ms) | p95 (ms) | Observed | Missing |",
            "|---|---:|---:|---:|---:|---:|",
            _latency_row("Retrieval", op.retrieval_latency),
            *(
                [_latency_row("Rerank (FlashRank)", rerank_stats)]
                if metadata.reranker_config is not None
                else []
            ),
            _latency_row("Generation", op.generation_latency),
            _latency_row("Total", op.total_latency),
            "",
            "| Usage Metric | Total | Mean | Observed | Missing |",
            "|---|---:|---:|---:|---:|",
            _count_row("Generation Prompt Tokens", op.prompt_tokens),
            _count_row("Generation Completion Tokens", op.completion_tokens),
            _count_row("Generation Total Tokens", op.total_tokens),
            _count_row("Generation LLM Calls", op.llm_calls),
            (
                f"| Semantic Evaluation LLM Calls | {eval_calls_str} | N/A | "
                f"{'1' if semantic_report is not None else '0'} | "
                f"{'0' if semantic_report is not None else '1'} |"
            ),
            (
                f"| Semantic Evaluation Total Tokens | {eval_tok_str} | N/A | "
                f"{'1' if eval_tok is not None else '0'} | "
                f"{'0' if eval_tok is not None else '1'} |"
            ),
            "",
            "## 8. Failure Categories, Missing Metrics & Limitations",
            "",
        ]
    )

    if metadata.system_id == "system_c_agentic":
        attempts = [
            r.retrieval_attempt_count
            for r in run_result.records
            if r.retrieval_attempt_count is not None
        ]
        rewrites = [
            r.query_rewrite_count
            for r in run_result.records
            if r.query_rewrite_count is not None
        ]
        term_counts: dict[str, int] = {}
        for r in run_result.records:
            if r.termination_reason:
                term_counts[r.termination_reason] = (
                    term_counts.get(r.termination_reason, 0) + 1
                )
        mean_att = f"{(sum(attempts) / len(attempts)):.2f}" if attempts else "N/A"
        tot_rewrites = str(sum(rewrites)) if rewrites else "N/A"
        lines.extend(
            [
                "",
                "### Agentic Workflow Telemetry (System C)",
                "",
                f"- **Mean Retrieval Attempts:** {mean_att}",
                f"- **Total Query Rewrites:** {tot_rewrites}",
                f"- **Termination Reasons:** {term_counts or 'N/A'}",
            ]
        )

    if op.failure_category_breakdown:
        lines.append("### Failure Category Breakdown")
        lines.append("")
        for cat, cnt in op.failure_category_breakdown.items():
            lines.append(f"- `{cat}`: {cnt}")
        lines.append("")
    else:
        lines.append("- **Failure Categories:** None recorded.")
        lines.append("")

    unattempted_reasons = sorted(
        {
            r.failure_category
            for r in run_result.records
            if r.status == "unattempted" and r.failure_category is not None
        }
    )
    if unattempted_reasons:
        lines.append(
            f"- **Early Termination Reasons:** {', '.join(unattempted_reasons)}"
        )
    if semantic_report is not None and (
        semantic_report.budget_exhausted or semantic_report.rate_limit_halted
    ):
        lines.append(
            "- **Semantic Evaluation Halts:** "
            f"budget_exhausted={semantic_report.budget_exhausted}, "
            f"rate_limit_halted={semantic_report.rate_limit_halted}"
        )
    incomplete_tok_records = sum(
        1
        for r in run_result.records
        if getattr(r, "token_accounting_status", None) in ("partial", "unknown")
    )
    if incomplete_tok_records > 0:
        lines.append(
            "- **Partial Token Accounting:** "
            f"{incomplete_tok_records} record(s) had missing usage fields or "
            "failed calls that may have consumed unreported upstream tokens; "
            "reported token totals reflect observed usage only."
        )
    lines.extend(
        [
            (
                "- **Warm-Up vs Request Latency:** When warm-up is reported, "
                "per-question request latencies reflect warmed model execution and "
                "cold-start initialization is reported separately."
            ),
            (
                "- **Async Worker Cancellation:** When a RAGAS metric times out, "
                "queued worker threads are blocked before submission, though an "
                "already-submitted synchronous HTTP call cannot necessarily be "
                "interrupted mid-flight."
            ),
            (
                "- **Unavailable Metrics Policy:** Missing or non-applicable metrics "
                "are reported as `N/A` and never coerced to `0`."
            ),
            (
                "- **Scope Limitation:** Results reflect the development split only "
                "and must not be used to claim held-out generalization."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_evaluation_artifacts(
    *,
    output_dir: Path,
    run_id: str,
    metadata: EvaluationRunMetadata,
    run_result: EvaluationRunResult,
    deterministic_report: EvaluationMetricsReport,
    semantic_report: SemanticEvaluationReport | None = None,
) -> EvaluationArtifactPaths:
    """Atomically write structured JSON and Markdown artifacts for one run."""
    run_dir = output_dir / run_id
    if run_dir.exists():
        raise FileExistsError(f"Evaluation run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)

    meta_path = run_dir / "run_metadata.json"
    gen_path = run_dir / "generation_results.json"
    det_path = run_dir / "deterministic_metrics.json"
    sem_path = (
        run_dir / "semantic_metrics.json" if semantic_report is not None else None
    )
    summary_path = run_dir / "summary.md"

    _atomic_write_text(meta_path, metadata.model_dump_json(indent=2) + "\n")
    _atomic_write_text(gen_path, run_result.model_dump_json(indent=2) + "\n")
    _atomic_write_text(det_path, deterministic_report.model_dump_json(indent=2) + "\n")
    if semantic_report is not None and sem_path is not None:
        _atomic_write_text(sem_path, semantic_report.model_dump_json(indent=2) + "\n")

    md = render_markdown_summary(
        metadata=metadata,
        run_result=run_result,
        deterministic_report=deterministic_report,
        semantic_report=semantic_report,
    )
    _atomic_write_text(summary_path, md)

    return EvaluationArtifactPaths(
        run_dir=run_dir,
        run_metadata_json=meta_path,
        generation_results_json=gen_path,
        deterministic_metrics_json=det_path,
        semantic_metrics_json=sem_path,
        summary_md=summary_path,
    )


def load_comparison_rows(runs_dir: Path) -> list[dict[str, Any]]:
    """Load non-fabricated comparison metrics from local evaluation run artifacts."""
    if not runs_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        meta_path = run_dir / "run_metadata.json"
        det_path = run_dir / "deterministic_metrics.json"
        if not meta_path.is_file() or not det_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            det = json.loads(det_path.read_text(encoding="utf-8"))
            sem_path = run_dir / "semantic_metrics.json"
            sem = (
                json.loads(sem_path.read_text(encoding="utf-8"))
                if sem_path.is_file()
                else None
            )
        except Exception:
            continue

        op = det.get("operational", {})
        aggs = sem.get("aggregates", {}) if isinstance(sem, dict) else {}
        rows.append(
            {
                "run_id": meta.get("run_id", run_dir.name),
                "system_id": meta.get("system_id"),
                "split": meta.get("split"),
                "completed": op.get("completed_count"),
                "selected": op.get("selected_questions"),
                "strict_accuracy": det.get("strict_behavior_accuracy"),
                "binary_accuracy": det.get("binary_answer_vs_abstention_accuracy"),
                "doc_precision_at_5": det.get("doc_precision_at_k", {}).get("mean"),
                "doc_recall_at_5": det.get("doc_recall_at_k", {}).get("mean"),
                "retrieved_evidence_recall": det.get(
                    "retrieved_evidence_recall", {}
                ).get("mean"),
                "supplied_evidence_recall": det.get("supplied_evidence_recall", {}).get(
                    "mean"
                ),
                "citation_validity": det.get("citation_validity", {}).get("mean"),
                "citation_evidence_overlap": det.get(
                    "citation_evidence_overlap", {}
                ).get("mean"),
                "ragas_faithfulness": aggs.get("ragas_faithfulness", {}).get("mean"),
                "ragas_answer_relevancy": aggs.get("ragas_answer_relevancy", {}).get(
                    "mean"
                ),
                "ragas_context_precision": aggs.get("ragas_context_precision", {}).get(
                    "mean"
                ),
                "ragas_context_recall": aggs.get("ragas_context_recall", {}).get(
                    "mean"
                ),
                "judge_correctness": aggs.get("judge_answer_correctness", {}).get(
                    "mean"
                ),
                "judge_completeness": aggs.get("judge_answer_completeness", {}).get(
                    "mean"
                ),
                "mean_total_latency_ms": op.get("total_latency", {}).get("mean_ms"),
                "p95_total_latency_ms": op.get("total_latency", {}).get("p95_ms"),
                "generation_calls": op.get("llm_calls", {}).get("total"),
                "semantic_calls": sem.get("total_llm_calls")
                if isinstance(sem, dict)
                else None,
            }
        )
    return rows


def aggregate_evaluation_batches(
    batches: Sequence[EvaluationRunResult],
    dataset: EvaluationDataset,
    *,
    k: int,
    metadata_list: Sequence[EvaluationRunMetadata] | None = None,
) -> tuple[EvaluationRunResult, EvaluationMetricsReport]:
    """Combine non-overlapping EvaluationRunResult batches and recompute metrics.

    Rejects duplicate question IDs or incompatible system, dataset,
    configuration snapshots, Git revisions, or model revisions rather than
    averaging batch-level averages.
    """
    if not batches:
        raise EvaluationError("At least one evaluation batch is required")

    if metadata_list is not None:
        if len(metadata_list) != len(batches):
            raise EvaluationError("metadata_list length must match batches length")
        m0 = metadata_list[0]
        emb0 = m0.embedding_config.get("embedding_revision")
        rr0 = (
            m0.reranker_config.get("model_name")
            if isinstance(m0.reranker_config, dict)
            else None
        )
        for m in metadata_list[1:]:
            if m.git_commit_sha != m0.git_commit_sha or m.git_dirty != m0.git_dirty:
                raise EvaluationError(
                    "Cannot aggregate batches with incompatible "
                    "Git revision or dirty state"
                )
            emb_m = m.embedding_config.get("embedding_revision")
            if emb_m != emb0:
                raise EvaluationError(
                    "Cannot aggregate batches with incompatible embedding_revision"
                )
            rr_m = (
                m.reranker_config.get("model_name")
                if isinstance(m.reranker_config, dict)
                else None
            )
            if rr_m != rr0:
                raise EvaluationError(
                    "Cannot aggregate batches with incompatible reranker model"
                )

    first = batches[0]
    seen_ids: set[str] = set()
    by_qid: dict[str, QuestionEvaluationRecord] = {}

    for batch in batches:
        if batch.system_id != first.system_id:
            raise EvaluationError("Cannot aggregate batches from different systems")
        if batch.split != first.split or batch.split != dataset.split:
            raise EvaluationError("Cannot aggregate batches from different splits")
        if batch.dataset_sha256 != first.dataset_sha256:
            raise EvaluationError(
                "Cannot aggregate batches with different dataset_sha256"
            )
        if batch.config_snapshot != first.config_snapshot:
            raise EvaluationError(
                "Cannot aggregate batches with incompatible config_snapshot"
            )
        for rec in batch.records:
            if rec.question_id in seen_ids:
                raise EvaluationError(
                    f"Duplicate question_id across batches: {rec.question_id!r}"
                )
            seen_ids.add(rec.question_id)
            by_qid[rec.question_id] = rec

    ordered_records = tuple(
        by_qid[q.question_id] for q in dataset.questions if q.question_id in by_qid
    )
    completed_statuses = (
        "answered",
        "insufficient_context",
        "clarify",
        "refuse_off_topic",
    )
    completed_count = sum(1 for r in ordered_records if r.status in completed_statuses)
    failed_count = len(ordered_records) - completed_count
    combined = EvaluationRunResult(
        schema_version=first.schema_version,
        system_id=first.system_id,
        split=first.split,
        dataset_sha256=first.dataset_sha256,
        corpus_name=first.corpus_name,
        source_hashes_sha256=first.source_hashes_sha256,
        config_snapshot=first.config_snapshot,
        started_at=min(b.started_at for b in batches),
        completed_at=max(b.completed_at for b in batches),
        total_dataset_questions=len(dataset.questions),
        attempted_count=len(ordered_records),
        completed_count=completed_count,
        failed_count=failed_count,
        unattempted_count=max(0, len(dataset.questions) - len(ordered_records)),
        records=ordered_records,
    )
    dataset_slice = dataset.model_copy(
        update={
            "questions": tuple(
                q for q in dataset.questions if q.question_id in seen_ids
            )
        }
    )
    report = evaluate_run(combined, dataset_slice, k=k)
    return combined, report
