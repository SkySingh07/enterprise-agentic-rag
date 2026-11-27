"""Offline unit tests for Phase 4E.1 reporting metadata, artifacts, and Markdown."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from config.settings import Settings
from src.evaluation import (
    INGESTED_DOCUMENT_IDS,
    EvaluatedChunkRecord,
    EvaluationDataset,
    EvaluationQuestion,
    EvaluationRunConfigSnapshot,
    EvaluationRunResult,
    QuestionEvaluationRecord,
    SemanticAggregateSummary,
    SemanticEvaluationReport,
    SemanticMetricConfig,
    SemanticMetricResult,
    build_run_metadata,
    evaluate_run,
    generate_run_id,
    render_markdown_summary,
    write_evaluation_artifacts,
)
from src.evaluation.semantic_models import (
    QuestionSemanticEvaluation,
    SemanticMetricName,
)


def _fixture_data() -> tuple[Settings, EvaluationDataset, EvaluationRunResult]:
    settings = Settings(
        _env_file=None,
        gemini_api_key="gm_secret_should_never_appear",
        pinecone_api_key="pc_secret_should_never_appear",
        portkey_api_key="pk_secret_should_never_appear",
    )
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
            question="How does BGP work?",
            domains=("networking",),
            category="factual",
            expected_behavior="answer",
            reference_answer="BGP uses TCP port 179.",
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
    snap = EvaluationRunConfigSnapshot(
        embedding_model_name=settings.embedding_model_name,
        embedding_dimension=settings.embedding_dimension,
        pinecone_index_name=settings.pinecone_index_name,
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
                    text="Pods are the smallest deployable units.",
                    supplied_to_llm=True,
                ),
            ),
            used_citation_ids=("[S1]",),
            retrieval_latency_ms=12.0,
            generation_latency_ms=34.0,
            total_latency_ms=46.0,
            llm_calls_used=1,
        ),
        QuestionEvaluationRecord(
            question_id="dev-002",
            question="How does BGP work?",
            system_id="system_a_baseline",
            split="dev",
            status="unattempted",
            failure_category="halted_after_rate_limit",
        ),
    )
    run = EvaluationRunResult(
        system_id="system_a_baseline",
        split="dev",
        dataset_sha256="b" * 64,
        corpus_name="enterprise-agentic-rag-core-v1",
        source_hashes_sha256=hashes,
        config_snapshot=snap,
        started_at=now,
        completed_at=now,
        total_dataset_questions=2,
        attempted_count=1,
        completed_count=1,
        failed_count=0,
        unattempted_count=1,
        records=records,
    )
    return settings, ds, run


def test_secret_free_metadata_partial_run_markdown_and_na_handling(
    tmp_path: Path,
) -> None:
    """Verify metadata has no secrets, N/A is never 0, and artifacts serialize."""
    settings, ds, run = _fixture_data()
    det_report = evaluate_run(run, ds, k=5)

    run_id = generate_run_id(
        system_id="system_a_baseline", split="dev", output_dir=tmp_path
    )
    meta = build_run_metadata(
        run_id=run_id,
        run_result=run,
        settings=settings,
        git_commit_sha="1234567890abcdef",
        git_dirty=False,
    )
    paths = write_evaluation_artifacts(
        output_dir=tmp_path,
        run_id=run_id,
        metadata=meta,
        run_result=run,
        deterministic_report=det_report,
        semantic_report=None,
    )

    assert paths.run_metadata_json.exists()
    assert paths.generation_results_json.exists()
    assert paths.deterministic_metrics_json.exists()
    assert paths.semantic_metrics_json is None
    assert not (paths.run_dir / "semantic_metrics.json").exists()
    assert paths.summary_md.exists()

    meta_text = paths.run_metadata_json.read_text(encoding="utf-8")
    summary_text = paths.summary_md.read_text(encoding="utf-8")
    for secret in (
        "gm_secret_should_never_appear",
        "pc_secret_should_never_appear",
        "pk_secret_should_never_appear",
    ):
        assert secret not in meta_text
        assert secret not in summary_text

    parsed_meta = json.loads(meta_text)
    assert parsed_meta["attempted_count"] == 1
    assert parsed_meta["unattempted_count"] == 1
    assert "Development Benchmark Only" in summary_text
    assert "halted_after_rate_limit" in summary_text
    # Unavailable semantic metrics and missing tokens must be N/A, never 0.
    assert "| Generation Prompt Tokens | N/A |" in summary_text
    assert "Semantic evaluation was not requested (`N/A`)." in summary_text


def test_unique_run_id_and_semantic_artifact_rendering(tmp_path: Path) -> None:
    """Verify unique run dirs and semantic artifact + N/A missing metric rendering."""
    settings, ds, run = _fixture_data()
    det_report = evaluate_run(run, ds, k=5)
    now = datetime.now(UTC)

    metric_names: tuple[SemanticMetricName, ...] = (
        "ragas_faithfulness",
        "ragas_answer_relevancy",
        "ragas_context_precision",
        "ragas_context_recall",
        "judge_answer_correctness",
        "judge_answer_completeness",
    )
    q1_metrics = {
        m: SemanticMetricResult(
            metric_name=m,
            implementation=f"impl.{m}",
            version="0.4.4",
            score=None if m == "ragas_answer_relevancy" else 0.85,
            status="failed" if m == "ragas_answer_relevancy" else "succeeded",
            duration_ms=10.0,
            llm_calls=1,
            failure_category="timeout" if m == "ragas_answer_relevancy" else None,
        )
        for m in metric_names
    }
    aggs = {
        m: SemanticAggregateSummary(
            metric_name=m,
            mean=None if m == "ragas_answer_relevancy" else 0.85,
            applicable_count=1,
            observed_count=0 if m == "ragas_answer_relevancy" else 1,
            missing_count=1 if m == "ragas_answer_relevancy" else 0,
            evaluation_coverage=0.0 if m == "ragas_answer_relevancy" else 1.0,
        )
        for m in metric_names
    }
    sem_report = SemanticEvaluationReport(
        system_id="system_a_baseline",
        split="dev",
        dataset_sha256="b" * 64,
        corpus_name="enterprise-agentic-rag-core-v1",
        started_at=now,
        completed_at=now,
        total_questions=1,
        total_llm_calls=5,
        budget_exhausted=False,
        rate_limit_halted=False,
        aggregates=aggs,
        per_question=(
            QuestionSemanticEvaluation(
                question_id="dev-001",
                system_id="system_a_baseline",
                split="dev",
                actual_status="answered",
                metrics=q1_metrics,
            ),
        ),
    )

    id1 = generate_run_id(
        system_id="system_a_baseline", split="dev", output_dir=tmp_path, now=now
    )
    id2 = generate_run_id(
        system_id="system_a_baseline", split="dev", output_dir=tmp_path, now=now
    )
    assert id1 != id2

    meta = build_run_metadata(
        run_id=id1,
        run_result=run,
        settings=settings,
        semantic_report=sem_report,
        semantic_config=SemanticMetricConfig(),
    )
    paths = write_evaluation_artifacts(
        output_dir=tmp_path,
        run_id=id1,
        metadata=meta,
        run_result=run,
        deterministic_report=det_report,
        semantic_report=sem_report,
    )
    assert paths.semantic_metrics_json is not None
    assert paths.semantic_metrics_json.exists()

    md = render_markdown_summary(
        metadata=meta,
        run_result=run,
        deterministic_report=det_report,
        semantic_report=sem_report,
    )
    assert "| `ragas_answer_relevancy` | N/A | 0/1 | 1 |" in md
    assert "| Semantic Evaluation LLM Calls | 5 |" in md

    with pytest.raises(FileExistsError):
        write_evaluation_artifacts(
            output_dir=tmp_path,
            run_id=id1,
            metadata=meta,
            run_result=run,
            deterministic_report=det_report,
        )
