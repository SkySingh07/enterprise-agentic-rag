"""Unit tests for V2 evaluation dataset validation, CLI planning, and aggregation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from scripts.evaluate import run_evaluate_cli
from src.evaluation.dataset import (
    compute_file_sha256,
    find_semantic_near_duplicates,
    load_evaluation_dataset,
    validate_category_distribution,
    verify_dataset_evidence,
)
from src.evaluation.models import EvaluationError
from src.evaluation.reporting import aggregate_evaluation_batches
from src.evaluation.results import (
    EvaluationRunConfigSnapshot,
    EvaluationRunResult,
    QuestionEvaluationRecord,
)
from src.retrieval.models import RetrievalResult, RetrievedChunk
from src.retrieval.retriever import HybridRetriever

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_RAW_ROOT = _REPO_ROOT / "data" / "raw"


def test_v1_hashes_preserved_and_v2_dev_dataset_valid() -> None:
    v1_dev_path = _REPO_ROOT / "data" / "evaluation" / "dev_questions.json"
    v1_test_path = _REPO_ROOT / "data" / "evaluation" / "test_questions.json"
    assert (
        compute_file_sha256(v1_dev_path)
        == "cbbca6584bc10537c008395df4f8be03ca7a5ea43f49e99e68542a0cd523cf39"
    )
    assert (
        compute_file_sha256(v1_test_path)
        == "9e30dbae40290f0b49e8f09c6120e9012adc86d964f155375c41de7ba41b0625"
    )

    v1_dev = load_evaluation_dataset(v1_dev_path)
    assert v1_dev.schema_version == "1.0"
    assert len(v1_dev.questions) == 15

    v2_dev_path = _REPO_ROOT / "data" / "evaluation" / "v2_dev_questions.json"
    v2_dev = load_evaluation_dataset(v2_dev_path)
    assert v2_dev.schema_version == "2.0"
    assert v2_dev.dataset_version == "v2-dev-1.0"
    assert len(v2_dev.questions) == 30

    validate_category_distribution(
        v2_dev,
        {
            "factual": 8,
            "conceptual": 6,
            "multi_doc": 6,
            "ambiguous": 3,
            "insufficient_context": 4,
            "off_topic": 3,
        },
    )

    with pytest.raises(EvaluationError, match="Category distribution"):
        validate_category_distribution(v2_dev, {"factual": 1})

    # Semantic near-duplicate review helper flags identical vectors cleanly.
    flagged = find_semantic_near_duplicates(
        v2_dev,
        None,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        threshold=0.95,
    )
    assert len(flagged) > 0


def test_v2_dev_dataset_evidence_matches_local_raw_corpus() -> None:
    """Verify V2 dev source hashes and verbatim evidence slices locally."""
    if not _RAW_ROOT.exists():
        pytest.skip("Local data/raw corpus not present")

    v2_dev_path = _REPO_ROOT / "data" / "evaluation" / "v2_dev_questions.json"
    v2_dev = load_evaluation_dataset(v2_dev_path)
    verify_dataset_evidence(
        v2_dev,
        manifest_path=_REPO_ROOT / "data" / "corpus_manifest.json",
        raw_root=_RAW_ROOT,
    )


def test_v2_dry_run_planning_and_held_out_safeguard(
    capsys: Any,
    tmp_path: Path,
) -> None:
    settings = Settings(_env_file=None)
    with pytest.raises(EvaluationError, match="allow-held-out-test"):
        run_evaluate_cli(
            system="agentic",
            split="test",
            dataset_version="v2",
            settings=settings,
            output_dir=tmp_path,
        )

    rc = run_evaluate_cli(
        system="agentic",
        split="dev",
        dataset_version="v2",
        question_ids=[
            "dev-v2-001,dev-v2-009,dev-v2-016,dev-v2-021,dev-v2-026,dev-v2-028"
        ],
        top_k=5,
        candidate_top_k=20,
        retrieval_strategy="hybrid",
        fast_intent_routing=True,
        portkey_max_retries=0,
        settings=settings,
        output_dir=tmp_path,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "retrieval=hybrid" in out
    assert "fast_routing=True" in out
    assert "retries=0" in out
    assert "cache=False" in out
    assert "logical_gen=48" in out
    assert "physical_gen_max=66" in out


def test_batch_aggregation_compatibility_and_failure_preservation() -> None:
    v2_dev_path = _REPO_ROOT / "data" / "evaluation" / "v2_dev_questions.json"
    v2_dev = load_evaluation_dataset(v2_dev_path)
    ds_sha = compute_file_sha256(v2_dev_path)

    cfg = EvaluationRunConfigSnapshot(
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dimension=384,
        pinecone_index_name="idx",
        namespaces=("ns-kubernetes", "ns-networking"),
        retrieval_per_namespace_top_k=10,
        retrieval_top_k=5,
        retrieval_strategy="hybrid",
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

    now = datetime.now(UTC)
    r1 = QuestionEvaluationRecord(
        question_id="dev-v2-001",
        split="dev",
        question=v2_dev.questions[0].question,
        system_id="system_b_flashrank",
        status="answered",
        total_latency_ms=100.0,
    )
    r2 = QuestionEvaluationRecord(
        question_id="dev-v2-009",
        split="dev",
        question=v2_dev.questions[8].question,
        system_id="system_b_flashrank",
        status="timeout_error",
        failure_category="gateway_timeout",
        total_latency_ms=30000.0,
    )

    b1 = EvaluationRunResult(
        system_id="system_b_flashrank",
        split="dev",
        dataset_sha256=ds_sha,
        corpus_name=v2_dev.corpus_name,
        source_hashes_sha256=v2_dev.source_hashes_sha256,
        config_snapshot=cfg,
        started_at=now,
        completed_at=now,
        total_dataset_questions=30,
        attempted_count=1,
        completed_count=1,
        failed_count=0,
        unattempted_count=29,
        records=(r1,),
    )
    b2 = EvaluationRunResult(
        system_id="system_b_flashrank",
        split="dev",
        dataset_sha256=ds_sha,
        corpus_name=v2_dev.corpus_name,
        source_hashes_sha256=v2_dev.source_hashes_sha256,
        config_snapshot=cfg,
        started_at=now,
        completed_at=now,
        total_dataset_questions=30,
        attempted_count=1,
        completed_count=0,
        failed_count=1,
        unattempted_count=29,
        records=(r2,),
    )

    combined, report = aggregate_evaluation_batches([b1, b2], v2_dev, k=5)
    assert combined.attempted_count == 2
    assert combined.completed_count == 1
    assert combined.failed_count == 1
    assert report.operational.selected_questions == 2
    assert report.operational.completed_count == 1

    # Duplicate question IDs across batches are rejected.
    with pytest.raises(EvaluationError, match="Duplicate question_id"):
        aggregate_evaluation_batches([b1, b1], v2_dev, k=5)

    # Incompatible config_snapshot is rejected.
    b2_diff = b2.model_copy(
        update={
            "config_snapshot": cfg.model_copy(update={"retrieval_strategy": "dense"})
        }
    )
    with pytest.raises(EvaluationError, match="incompatible config_snapshot"):
        aggregate_evaluation_batches([b1, b2_diff], v2_dev, k=5)


def test_startup_lexical_error_avoids_repeated_disk_loads() -> None:
    c1 = RetrievedChunk(
        vector_id="v1",
        namespace="ns-kubernetes",
        score=0.9,
        text="Kubernetes Pod",
        document_id="k8s-pods",
        domain="kubernetes",
        title="Doc",
        source_url="https://example.com/doc",
        source_version="v1",
        page_number=None,
        chunk_index=0,
        segment_index=0,
        char_start=0,
        char_end=14,
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="1" * 64,
    )

    class _FakeDense:
        def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=5,
                top_k=5,
                chunks=(c1,),
                per_namespace_counts={"ns-kubernetes": 1},
                duration_ms=1.0,
            )

    loader_calls = 0

    def _loader() -> Any:
        nonlocal loader_calls
        loader_calls += 1
        raise AssertionError("loader must not be called when startup error cached")

    settings = Settings(_env_file=None, retrieval_strategy="hybrid")
    hybrid = HybridRetriever(
        settings,
        dense_retriever=_FakeDense(),  # type: ignore[arg-type]
        lexical_index_error="Lexical index file not found",
        lexical_index_loader=_loader,
    )
    res = hybrid.retrieve("Kubernetes Pod")
    assert res.executed_strategy == "dense_fallback"
    assert res.fallback_reason == "lexical_index_missing"
    assert loader_calls == 0
