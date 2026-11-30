"""Phase 4E.1 Evaluation CLI and Baseline Reporting."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import Settings, get_settings  # noqa: E402
from src.evaluation.dataset import (  # noqa: E402
    compute_file_sha256,
    load_evaluation_dataset,
)
from src.evaluation.metrics import evaluate_run  # noqa: E402
from src.evaluation.models import EvaluationDataset, EvaluationError  # noqa: E402
from src.evaluation.reporting import (  # noqa: E402
    build_run_metadata,
    generate_run_id,
    inspect_git_state,
    write_evaluation_artifacts,
)
from src.evaluation.runner import (  # noqa: E402
    AgenticSystemAdapter,
    BaselineSystemAdapter,
    EvaluatedSystem,
    EvaluationRunner,
    FlashRankSystemAdapter,
)
from src.evaluation.semantic_evaluator import SemanticEvaluator  # noqa: E402
from src.evaluation.semantic_models import (  # noqa: E402
    SemanticEvaluationReport,
    SemanticMetricConfig,
    SemanticMetricName,
)
from src.gateway.models import GatewayError  # noqa: E402

_DEFAULT_DEV_DATASET = _REPO_ROOT / "data" / "evaluation" / "dev_questions.json"
_DEFAULT_V2_DEV_DATASET = _REPO_ROOT / "data" / "evaluation" / "v2_dev_questions.json"
_DEFAULT_TEST_DATASET = _REPO_ROOT / "data" / "evaluation" / "test_questions.json"
_DEFAULT_V2_TEST_DATASET = _REPO_ROOT / "data" / "evaluation" / "v2_test_questions.json"
_DEFAULT_OUTPUT_DIR = _REPO_ROOT / "data" / "evaluation_runs"

_ALL_SEMANTIC_METRICS: tuple[SemanticMetricName, ...] = (
    "ragas_faithfulness",
    "ragas_answer_relevancy",
    "ragas_context_precision",
    "ragas_context_recall",
    "judge_answer_correctness",
    "judge_answer_completeness",
)


def _parse_metric_config(
    *,
    semantic: bool,
    metrics_arg: str | None,
) -> SemanticMetricConfig | None:
    if metrics_arg is not None and not semantic:
        raise ValueError("--metrics requires --semantic")
    if not semantic:
        return None
    if metrics_arg is None:
        return SemanticMetricConfig()

    requested = [m.strip() for m in metrics_arg.split(",") if m.strip()]
    if not requested:
        raise ValueError("--metrics cannot be empty")
    invalid = [m for m in requested if m not in _ALL_SEMANTIC_METRICS]
    if invalid:
        raise ValueError(f"Unknown semantic metric(s): {', '.join(invalid)}")
    selected = set(requested)
    return SemanticMetricConfig(
        ragas_faithfulness="ragas_faithfulness" in selected,
        ragas_answer_relevancy="ragas_answer_relevancy" in selected,
        ragas_context_precision="ragas_context_precision" in selected,
        ragas_context_recall="ragas_context_recall" in selected,
        judge_answer_correctness="judge_answer_correctness" in selected,
        judge_answer_completeness="judge_answer_completeness" in selected,
    )


def _select_questions(
    dataset: EvaluationDataset,
    *,
    start_index: int = 0,
    max_questions: int | None,
    question_ids: Sequence[str] | None,
) -> EvaluationDataset:
    if start_index < 0 or isinstance(start_index, bool):
        raise ValueError("--start-index must be >= 0")
    if (max_questions is not None or start_index > 0) and question_ids:
        raise ValueError(
            "--max-questions/--start-index and --question-id cannot be combined"
        )
    if max_questions is not None or start_index > 0:
        if max_questions is not None and (
            isinstance(max_questions, bool) or max_questions < 1
        ):
            raise ValueError("--max-questions must be a positive integer")
        end_idx = start_index + max_questions if max_questions is not None else None
        sliced = dataset.questions[start_index:end_idx]
        if not sliced:
            raise ValueError("Selected question slice is empty")
        return dataset.model_copy(update={"questions": sliced})
    if question_ids:
        parsed_ids: list[str] = []
        for item in question_ids:
            for part in item.split(","):
                stripped = part.strip()
                if stripped:
                    parsed_ids.append(stripped)
        if not parsed_ids:
            raise ValueError("--question-id cannot be empty")
        by_id = {q.question_id: q for q in dataset.questions}
        missing = [qid for qid in parsed_ids if qid not in by_id]
        if missing:
            raise ValueError(f"Unknown question_id(s): {', '.join(missing)}")
        seen: set[str] = set()
        wanted = []
        for qid in parsed_ids:
            if qid not in seen:
                seen.add(qid)
                wanted.append(qid)
        selected_set = set(wanted)
        filtered = tuple(q for q in dataset.questions if q.question_id in selected_set)
        return dataset.model_copy(update={"questions": filtered})
    return dataset


def _estimate_semantic_calls(
    *,
    question_count: int,
    semantic_config: SemanticMetricConfig | None,
    settings: Settings,
    top_k: int,
) -> tuple[int, int]:
    """Return (uncapped_estimate, budget_capped_estimate) for semantic calls."""
    if semantic_config is None:
        return 0, 0
    per_q = 0
    if semantic_config.ragas_faithfulness:
        per_q += 2
    if semantic_config.ragas_answer_relevancy:
        per_q += semantic_config.answer_relevancy_strictness
    if semantic_config.ragas_context_precision:
        per_q += top_k
    if semantic_config.ragas_context_recall:
        per_q += 1
    if (
        semantic_config.judge_answer_correctness
        or semantic_config.judge_answer_completeness
    ):
        per_q += 1
    per_q_capped = min(per_q, settings.eval_max_calls_per_question)
    uncapped = per_q * question_count
    capped = min(per_q_capped * question_count, settings.eval_max_calls_per_run)
    return uncapped, capped


def _validate_zero_cost_safeguards(
    *,
    settings: Settings,
    live: bool,
    acknowledge_free_tier: bool,
) -> None:
    if settings.llm_gateway_backend != "direct_gemini":
        raise GatewayError(
            "Phase 4E.1 requires llm_gateway_backend='direct_gemini' "
            f"(got {settings.llm_gateway_backend!r})"
        )
    if settings.llm_provider != "google":
        raise GatewayError(
            f"Phase 4E.1 requires llm_provider='google' (got {settings.llm_provider!r})"
        )
    if live and not acknowledge_free_tier:
        raise ValueError(
            "Live execution requires --acknowledge-free-tier-eligibility; note "
            "that DEV_MAX_DAILY_USD=0 and this acknowledgement are application-side "
            "safeguards and do not guarantee against provider billing."
        )


def _warm_up_local_models(
    settings: Settings,
) -> tuple[Any, Any, str | None, float]:
    """Initialize local tokenizer and embedding model once outside request deadlines."""
    from src.ingestion.embedder import SentenceTransformerEmbedder
    from src.ingestion.tokenizer import HuggingFaceFastTokenizer
    from src.retrieval.retriever import embed_query

    t0 = time.monotonic()
    tokenizer = HuggingFaceFastTokenizer(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    tokenizer.inspect_capabilities()
    emb_caps = embedder.inspect_capabilities()
    embed_query(
        "warmup",
        settings=settings,
        tokenizer=tokenizer,
        embedder=embedder,
    )
    warmup_ms = round(max(0.0, time.monotonic() - t0) * 1000.0, 2)
    return tokenizer, embedder, emb_caps.resolved_revision, warmup_ms


def _generation_halted_reason(run_result: Any) -> str | None:
    """Return halt reason if generation hit rate-limit or auth failure."""
    for rec in run_result.records:
        if rec.status == "rate_limit_error":
            return "halted_after_generation_rate_limit"
        if rec.failure_category == "gateway_auth_or_config":
            return "halted_after_generation_auth_failure"
    return None


def _build_warmed_baseline_system(
    settings: Settings,
    *,
    tokenizer: Any,
    embedder: Any,
    lexical_index: Any = None,
    lexical_index_error: str | None = None,
    request_pacer: Any = None,
) -> BaselineSystemAdapter:
    from src.baseline.naive_rag import BaselineRAGService
    from src.gateway.client import build_gateway_client
    from src.retrieval.retriever import build_retriever

    retriever = build_retriever(
        settings,
        tokenizer=tokenizer,
        embedder=embedder,
        lexical_index=lexical_index,
        lexical_index_error=lexical_index_error,
        allow_live_api=True,
    )
    gateway = build_gateway_client(
        settings,
        allow_live_api=True,
        request_pacer=request_pacer,
    )
    service = BaselineRAGService(
        settings,
        retriever=retriever,
        gateway_client=gateway,
        allow_live_api=True,
    )
    return BaselineSystemAdapter(settings, service=service, allow_live_api=True)


def _build_warmed_flashrank_system(
    settings: Settings,
    *,
    tokenizer: Any,
    embedder: Any,
    reranker: Any,
    lexical_index: Any = None,
    lexical_index_error: str | None = None,
    request_pacer: Any = None,
) -> FlashRankSystemAdapter:
    from src.baseline.reranked_rag import FlashRankRAGService
    from src.gateway.client import build_gateway_client
    from src.retrieval.retriever import build_retriever

    retriever = build_retriever(
        settings,
        tokenizer=tokenizer,
        embedder=embedder,
        lexical_index=lexical_index,
        lexical_index_error=lexical_index_error,
        allow_live_api=True,
    )
    gateway = build_gateway_client(
        settings,
        allow_live_api=True,
        request_pacer=request_pacer,
    )
    service = FlashRankRAGService(
        settings,
        retriever=retriever,
        reranker=reranker,
        gateway_client=gateway,
        allow_live_api=True,
    )
    return FlashRankSystemAdapter(settings, service=service, allow_live_api=True)


def _build_warmed_agentic_system(
    settings: Settings,
    *,
    tokenizer: Any,
    embedder: Any,
    reranker: Any,
    lexical_index: Any = None,
    lexical_index_error: str | None = None,
    request_pacer: Any = None,
) -> AgenticSystemAdapter:
    from src.agent.graph import AgenticRAGService
    from src.gateway.client import build_gateway_client
    from src.retrieval.retriever import build_retriever

    retriever = build_retriever(
        settings,
        tokenizer=tokenizer,
        embedder=embedder,
        lexical_index=lexical_index,
        lexical_index_error=lexical_index_error,
        allow_live_api=True,
    )
    gateway = build_gateway_client(
        settings,
        allow_live_api=True,
        request_pacer=request_pacer,
    )
    service = AgenticRAGService(
        settings,
        retriever=retriever,
        reranker=reranker,
        gateway_client=gateway,
        allow_live_api=True,
    )
    return AgenticSystemAdapter(settings, service=service, allow_live_api=True)


def run_evaluate_cli(
    *,
    system: str = "baseline",
    split: str = "dev",
    dataset_version: str = "v1",
    start_index: int = 0,
    max_questions: int | None = None,
    question_ids: Sequence[str] | None = None,
    top_k: int | None = None,
    per_namespace_top_k: int | None = None,
    candidate_top_k: int | None = None,
    retrieval_strategy: str | None = None,
    fast_intent_routing: bool | None = None,
    portkey_max_retries: int | None = None,
    semantic: bool = False,
    metrics: str | None = None,
    output_dir: Path = _DEFAULT_OUTPUT_DIR,
    live: bool = False,
    acknowledge_free_tier: bool = False,
    allow_held_out_test: bool = False,
    settings: Settings | None = None,
    dataset_path: Path | None = None,
    system_factory: Callable[[Settings], EvaluatedSystem] | None = None,
    semantic_evaluator_factory: Callable[[Settings], SemanticEvaluator] | None = None,
    warmup_fn: Callable[[Settings], tuple[Any, Any, str | None, float]] | None = None,
) -> int:
    """Execute Phase 4E/5/6/8 offline dry-run or live evaluation."""
    if system not in ("baseline", "flashrank", "agentic"):
        raise ValueError(f"Unsupported system: {system!r}")
    if split == "test" and not allow_held_out_test:
        raise EvaluationError(
            "Held-out 'test' split execution is blocked until --allow-held-out-test"
        )
    if split not in ("dev", "test"):
        raise ValueError(f"Unsupported dataset split: {split!r}")

    base_settings = settings or get_settings()
    eff_top_k = top_k if top_k is not None else base_settings.retrieval_top_k
    eff_cand_k = (
        candidate_top_k
        if candidate_top_k is not None
        else base_settings.reranker_candidate_top_k
    )
    uses_reranker = system in ("flashrank", "agentic")
    if system == "baseline" and candidate_top_k is not None:
        raise ValueError(
            "--candidate-top-k is only supported with --system flashrank or agentic"
        )
    if eff_top_k <= 0 or eff_cand_k <= 0:
        raise ValueError("--top-k and --candidate-top-k must be positive")
    if uses_reranker and eff_cand_k < eff_top_k:
        raise ValueError("--candidate-top-k must be >= --top-k")

    default_per_ns = (
        max(base_settings.retrieval_per_namespace_top_k, eff_cand_k)
        if uses_reranker
        else base_settings.retrieval_per_namespace_top_k
    )
    eff_per_ns = (
        per_namespace_top_k if per_namespace_top_k is not None else default_per_ns
    )
    if eff_per_ns <= 0:
        raise ValueError("--per-namespace-top-k must be positive")
    min_per_ns = eff_cand_k if uses_reranker else eff_top_k
    if eff_per_ns < min_per_ns:
        raise ValueError(
            f"--per-namespace-top-k must be >= {min_per_ns} for --system {system}"
        )

    settings_updates: dict[str, Any] = {
        "retrieval_top_k": eff_top_k,
        "retrieval_per_namespace_top_k": eff_per_ns,
        "reranker_candidate_top_k": eff_cand_k,
        "portkey_cache_enabled": False,
    }
    if retrieval_strategy is not None:
        settings_updates["retrieval_strategy"] = retrieval_strategy
    if fast_intent_routing is not None:
        settings_updates["agentic_fast_intent_routing_enabled"] = fast_intent_routing
    if portkey_max_retries is not None:
        settings_updates["portkey_max_retries"] = portkey_max_retries

    effective_settings = base_settings.model_copy(update=settings_updates)
    _validate_zero_cost_safeguards(
        settings=effective_settings,
        live=live,
        acknowledge_free_tier=acknowledge_free_tier,
    )
    semantic_cfg = _parse_metric_config(semantic=semantic, metrics_arg=metrics)

    if dataset_version == "v2":
        default_ds = (
            _DEFAULT_V2_TEST_DATASET if split == "test" else _DEFAULT_V2_DEV_DATASET
        )
    elif dataset_version == "v1":
        default_ds = _DEFAULT_TEST_DATASET if split == "test" else _DEFAULT_DEV_DATASET
    else:
        raise ValueError(f"Unsupported --dataset-version: {dataset_version!r}")
    resolved_dataset_path = dataset_path or default_ds
    full_dataset = load_evaluation_dataset(resolved_dataset_path)
    dataset_sha256 = compute_file_sha256(resolved_dataset_path)
    selected_dataset = _select_questions(
        full_dataset,
        start_index=start_index,
        max_questions=max_questions,
        question_ids=question_ids,
    )
    selected_count = len(selected_dataset.questions)
    est_gen_calls = (
        selected_count * effective_settings.max_llm_calls_per_query
        if system == "agentic"
        else selected_count
    )
    assess_extra_retries = (
        1 + effective_settings.max_retrieval_retries
        if system == "agentic" and effective_settings.portkey_max_retries == 0
        else 0
    )
    per_q_phys_cap = min(
        effective_settings.max_physical_attempts_per_query,
        (effective_settings.max_llm_calls_per_query if system == "agentic" else 1)
        * (1 + effective_settings.portkey_max_retries)
        + assess_extra_retries,
    )
    est_phys_gen_calls = selected_count * per_q_phys_cap
    est_sem_uncapped, est_sem_capped = _estimate_semantic_calls(
        question_count=selected_count,
        semantic_config=semantic_cfg,
        settings=effective_settings,
        top_k=eff_top_k,
    )
    est_phys_sem_calls = est_sem_capped * (1 + effective_settings.portkey_max_retries)
    total_phys_requests = est_phys_gen_calls + est_phys_sem_calls
    est_runtime_min = (
        round(
            total_phys_requests / effective_settings.eval_requests_per_minute,
            2,
        )
        if effective_settings.eval_requests_per_minute > 0.0
        else 0.0
    )

    enabled_sem = (
        [m for m in _ALL_SEMANTIC_METRICS if getattr(semantic_cfg, m)]
        if semantic_cfg is not None
        else []
    )

    if not live:
        print(
            "[DRY-RUN] Offline evaluation plan (no live Pinecone/LLM/embedding calls):"
        )
        print(
            f"  Dataset: {resolved_dataset_path} (split={full_dataset.split}, "
            f"sha256={dataset_sha256})"
        )
        print(
            f"  Questions: {selected_count}/{len(full_dataset.questions)} "
            f"ids={[q.question_id for q in selected_dataset.questions]}"
        )
        rerank_info = (
            f" reranker={effective_settings.reranker_model_name} "
            f"candidate_top_k={eff_cand_k}"
            if uses_reranker
            else ""
        )
        print(
            f"  System: {system} | backend={effective_settings.llm_gateway_backend} "
            f"provider={effective_settings.llm_provider} "
            f"model={effective_settings.llm_model} "
            f"retrieval={effective_settings.retrieval_strategy} "
            f"fast_routing={effective_settings.agentic_fast_intent_routing_enabled} "
            f"retries={effective_settings.portkey_max_retries} "
            f"cache={effective_settings.portkey_cache_enabled} "
            f"top_k={eff_top_k} per_ns_top_k={eff_per_ns}{rerank_info}"
        )
        print(
            f"  Metrics: deterministic=enabled "
            f"semantic={enabled_sem if enabled_sem else 'disabled'}"
        )
        print(
            f"  Estimated LLM calls: logical_gen={est_gen_calls}, "
            f"physical_gen_max={est_phys_gen_calls}, "
            f"semantic_eval={est_sem_capped} (physical_sem_max={est_phys_sem_calls}, "
            f"uncapped_est={est_sem_uncapped}, "
            f"run_cap={effective_settings.eval_max_calls_per_run}), "
            f"total_provider_requests_max={total_phys_requests}, "
            f"est_min_runtime_min={est_runtime_min}"
        )
        print(f"  Output destination: {output_dir}")
        return 0

    print(
        "[LIVE-EVAL] Notice: --acknowledge-free-tier-eligibility and "
        "DEV_MAX_DAILY_USD=0 are application-side safeguards, not a technical "
        "guarantee against provider billing."
    )
    print(
        f"  Estimated LLM calls: generation={est_gen_calls}, "
        f"semantic_eval={est_sem_capped}"
    )

    warmup_ms: float | None = None
    rerank_warmup_ms: float | None = None
    embedding_revision: str | None = None
    tokenizer: Any = None
    embedder: Any = None
    reranker: Any = None
    if warmup_fn is not None:
        tokenizer, embedder, embedding_revision, warmup_ms = warmup_fn(
            effective_settings
        )
    elif system_factory is None:
        tokenizer, embedder, embedding_revision, warmup_ms = _warm_up_local_models(
            effective_settings
        )
        if uses_reranker:
            from src.retrieval.reranker import FlashRankReranker

            reranker = FlashRankReranker(effective_settings, allow_download=False)
            rerank_warmup_ms = reranker.warm_up()

    if warmup_ms is not None:
        print(
            f"  Local model warm-up: {warmup_ms:.2f} ms "
            f"(embedding_revision={embedding_revision or 'N/A'})"
        )
    if rerank_warmup_ms is not None:
        print(
            f"  FlashRank warm-up: {rerank_warmup_ms:.2f} ms "
            f"(model={effective_settings.reranker_model_name})"
        )

    lexical_index: Any = None
    lexical_index_error: str | None = None
    if effective_settings.retrieval_strategy == "hybrid" and system_factory is None:
        from src.retrieval.lexical import LexicalIndexError
        from src.retrieval.retriever import load_verified_lexical_index

        try:
            lexical_index = load_verified_lexical_index(effective_settings)
        except LexicalIndexError as exc:
            lexical_index_error = str(exc)

    shared_pacer = None
    if effective_settings.eval_requests_per_minute > 0.0:
        from src.gateway.pacing import RequestPacer

        shared_pacer = RequestPacer(effective_settings.eval_requests_per_minute)

    if system_factory is not None:
        eval_system = system_factory(effective_settings)
    elif system == "flashrank":
        eval_system = _build_warmed_flashrank_system(
            effective_settings,
            tokenizer=tokenizer,
            embedder=embedder,
            reranker=reranker,
            lexical_index=lexical_index,
            lexical_index_error=lexical_index_error,
            request_pacer=shared_pacer,
        )
    elif system == "agentic":
        eval_system = _build_warmed_agentic_system(
            effective_settings,
            tokenizer=tokenizer,
            embedder=embedder,
            reranker=reranker,
            lexical_index=lexical_index,
            lexical_index_error=lexical_index_error,
            request_pacer=shared_pacer,
        )
    else:
        eval_system = _build_warmed_baseline_system(
            effective_settings,
            tokenizer=tokenizer,
            embedder=embedder,
            lexical_index=lexical_index,
            lexical_index_error=lexical_index_error,
            request_pacer=shared_pacer,
        )
    runner = EvaluationRunner(effective_settings, allow_live_api=True)

    try:
        run_result = runner.run(
            selected_dataset,
            system=eval_system,
            dataset_sha256=dataset_sha256,
            total_dataset_questions=len(full_dataset.questions),
            pacer=shared_pacer,
            allow_held_out_test=allow_held_out_test,
        )
    finally:
        close_fn = getattr(eval_system, "close", None)
        if callable(close_fn):
            close_fn()
    det_report = evaluate_run(
        run_result,
        selected_dataset,
        k=eff_top_k,
    )

    sem_report: SemanticEvaluationReport | None = None
    sem_skipped_reason: str | None = None
    if semantic_cfg is not None:
        gen_halt = _generation_halted_reason(run_result)
        if gen_halt is not None:
            sem_skipped_reason = gen_halt
            print(f"  Semantic evaluation skipped: {gen_halt}")
        else:
            if semantic_evaluator_factory is not None:
                sem_eval = semantic_evaluator_factory(effective_settings)
            else:
                from src.evaluation.ragas_adapter import (
                    BudgetedEvalGateway,
                    RagasMetricRunner,
                )

                eval_gw = BudgetedEvalGateway(
                    effective_settings,
                    allow_live_api=True,
                    pacer=shared_pacer,
                )
                ragas_runner = RagasMetricRunner(
                    effective_settings,
                    eval_gateway=eval_gw,
                    tokenizer=tokenizer,
                    embedder=embedder,
                    answer_relevancy_strictness=semantic_cfg.answer_relevancy_strictness,
                )
                sem_eval = SemanticEvaluator(
                    effective_settings,
                    eval_gateway=eval_gw,
                    ragas_runner=ragas_runner,
                    allow_live_api=True,
                    metric_config=semantic_cfg,
                )
            sem_report = sem_eval.evaluate(
                run_result,
                selected_dataset,
                metric_config=semantic_cfg,
                allow_held_out_test=allow_held_out_test,
            )

    run_id = generate_run_id(
        system_id=run_result.system_id,
        split=run_result.split,
        output_dir=output_dir,
    )
    git_sha, git_dirty = inspect_git_state(_REPO_ROOT)
    metadata = build_run_metadata(
        run_id=run_id,
        run_result=run_result,
        settings=effective_settings,
        semantic_report=sem_report,
        semantic_config=semantic_cfg,
        embedding_revision=embedding_revision,
        warmup_duration_ms=warmup_ms,
        rerank_warmup_duration_ms=rerank_warmup_ms,
        semantic_skipped_reason=sem_skipped_reason,
        git_commit_sha=git_sha,
        git_dirty=git_dirty,
    )
    paths = write_evaluation_artifacts(
        output_dir=output_dir,
        run_id=run_id,
        metadata=metadata,
        run_result=run_result,
        deterministic_report=det_report,
        semantic_report=sem_report,
    )
    print(f"Artifacts written to: {paths.run_dir}")
    print(f"Summary report: {paths.summary_md}")
    return 0


def main() -> int:
    """CLI entrypoint for Phase 4E.1 evaluation."""
    parser = argparse.ArgumentParser(
        description="Run Phase 4E.1 baseline evaluation and generate reports."
    )
    parser.add_argument(
        "--system",
        default="baseline",
        choices=["baseline", "flashrank", "agentic"],
        help="Evaluated system ('baseline'=A, 'flashrank'=B, 'agentic'=C).",
    )
    parser.add_argument(
        "--split",
        default="dev",
        choices=["dev", "test"],
        help="Dataset split ('test' is blocked without --allow-held-out-test).",
    )
    parser.add_argument(
        "--dataset-version",
        default="v1",
        choices=["v1", "v2"],
        help="Evaluation dataset version ('v1' or 'v2').",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Optional explicit evaluation dataset JSON path.",
    )
    parser.add_argument(
        "--retrieval-strategy",
        default=None,
        choices=["dense", "hybrid"],
        help="Optional retrieval strategy override ('dense' or 'hybrid').",
    )
    parser.add_argument(
        "--fast-intent-routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override AGENTIC_FAST_INTENT_ROUTING_ENABLED for System C.",
    )
    parser.add_argument(
        "--portkey-max-retries",
        type=int,
        default=None,
        help="Optional retry cap override (e.g., 0 for conservative pilot runs).",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Starting question index for bounded/resumable evaluation batches.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Optional prefix limit on dataset questions.",
    )
    parser.add_argument(
        "--question-id",
        action="append",
        default=None,
        help="Specific question ID(s) to evaluate (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Global retrieval top-k override.",
    )
    parser.add_argument(
        "--per-namespace-top-k",
        type=int,
        default=None,
        help="Per-namespace retrieval top-k override.",
    )
    parser.add_argument(
        "--candidate-top-k",
        type=int,
        default=None,
        help="Candidate pool size before FlashRank reranking (flashrank/agentic).",
    )
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Enable Phase 4D RAGAS and LLM-as-a-Judge semantic metrics.",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help="Comma-separated semantic metrics subset (requires --semantic).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_DEFAULT_OUTPUT_DIR,
        help="Base directory for evaluation run artifacts.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live Pinecone/Gemini API calls (defaults to offline dry-run).",
    )
    parser.add_argument(
        "--acknowledge-free-tier-eligibility",
        action="store_true",
        help="Required with --live to acknowledge verified free-tier eligibility.",
    )
    parser.add_argument(
        "--allow-held-out-test",
        action="store_true",
        help="Explicit opt-in required to evaluate the frozen held-out test split.",
    )
    args = parser.parse_args()

    try:
        return run_evaluate_cli(
            system=args.system,
            split=args.split,
            dataset_version=args.dataset_version,
            dataset_path=args.dataset_path,
            start_index=args.start_index,
            max_questions=args.max_questions,
            question_ids=args.question_id,
            top_k=args.top_k,
            per_namespace_top_k=args.per_namespace_top_k,
            candidate_top_k=args.candidate_top_k,
            retrieval_strategy=args.retrieval_strategy,
            fast_intent_routing=args.fast_intent_routing,
            portkey_max_retries=args.portkey_max_retries,
            semantic=args.semantic,
            metrics=args.metrics,
            output_dir=args.output_dir,
            live=args.live,
            acknowledge_free_tier=args.acknowledge_free_tier_eligibility,
            allow_held_out_test=args.allow_held_out_test,
        )
    except (ValueError, EvaluationError, GatewayError, FileExistsError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
