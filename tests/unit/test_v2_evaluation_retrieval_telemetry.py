"""Regression tests for per-question retrieval telemetry in evaluation artifacts."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from src.baseline.models import BaselineRAGResult, CitationReference
from src.evaluation.dataset import compute_file_sha256, load_evaluation_dataset
from src.evaluation.results import EvaluationRunResult, QuestionEvaluationRecord
from src.evaluation.runner import (
    AgenticSystemAdapter,
    BaselineSystemAdapter,
    EvaluationRunner,
    FlashRankSystemAdapter,
)
from src.gateway.models import GatewayTimeoutError, TokenUsage
from src.retrieval.models import RetrievalResult, RetrievedChunk, VectorQueryError
from src.telemetry import ExecutionTelemetryTracker


def _sample_chunk(vector_id: str = "k8s-deployments__abc__00001") -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=vector_id,
        namespace="ns-kubernetes",
        document_id="k8s-deployments",
        domain="kubernetes",
        title="Kubernetes Concepts: Deployments",
        source_url="https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
        source_version="v1",
        chunk_index=1,
        segment_index=0,
        char_start=0,
        char_end=100,
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="b" * 64,
        score=0.03278689,
        text="By default, .spec.revisionHistoryLimit is 10.",
    )


def _load_one_question_subset() -> tuple[Any, str]:
    repo_root = Path(__file__).resolve().parent.parent.parent
    v2_dev_path = repo_root / "data" / "evaluation" / "v2_dev_questions.json"
    v2_ds = load_evaluation_dataset(v2_dev_path)
    return v2_ds.model_copy(
        update={"questions": v2_ds.questions[:1]}
    ), compute_file_sha256(v2_dev_path)


def _roundtrip_generation_json(
    tmp_path: Path, run_result: EvaluationRunResult
) -> tuple[dict[str, Any], EvaluationRunResult]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    out_path = tmp_path / "generation_results.json"
    out_path.write_text(run_result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    raw_text = out_path.read_text(encoding="utf-8")
    raw_json = json.loads(raw_text)
    loaded = EvaluationRunResult.model_validate_json(raw_text)
    return raw_json, loaded


def _make_baseline_result(
    *,
    question: str,
    chunk: RetrievedChunk,
) -> BaselineRAGResult:
    return BaselineRAGResult(
        question=question,
        status="answered",
        answer_text="By default, .spec.revisionHistoryLimit is 10 [S1].",
        citations=(
            CitationReference(
                citation_id="[S1]",
                vector_id=chunk.vector_id,
                namespace=chunk.namespace,
                document_id=chunk.document_id,
                domain=chunk.domain,
                title=chunk.title,
                source_url=chunk.source_url,
                source_version=chunk.source_version,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
            ),
        ),
        used_citation_ids=("[S1]",),
        namespaces_queried=("ns-kubernetes",),
        per_namespace_counts={"ns-kubernetes": 1},
        retrieved_chunks=1,
        omitted_context_chunks=0,
        retrieval_latency_ms=12.0,
        generation_latency_ms=25.0,
        total_latency_ms=40.0,
        model="gemini-3.1-flash-lite",
        provider="google",
        token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        llm_calls_used=1,
        retrieved_chunk_records=(chunk,),
        supplied_context_text=chunk.text,
    )


@pytest.mark.parametrize(
    ("adapter_cls", "system_id", "retrieval_res", "expected_zero_fields"),
    [
        (
            BaselineSystemAdapter,
            "system_a_baseline",
            RetrievalResult(
                query="q",
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=5,
                top_k=5,
                chunks=(_sample_chunk(),),
                per_namespace_counts={"ns-kubernetes": 1},
                duration_ms=12.5,
                configured_strategy="dense",
                executed_strategy="dense",
                score_type="cosine",
                dense_candidate_count=1,
                lexical_candidate_count=None,
                fused_candidate_count=None,
                dense_latency_ms=12.5,
                lexical_latency_ms=None,
                fusion_latency_ms=None,
                fallback_reason=None,
                lexical_index_fingerprint=None,
            ),
            {},
        ),
        (
            FlashRankSystemAdapter,
            "system_b_flashrank",
            RetrievalResult(
                query="q",
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=20,
                top_k=20,
                chunks=(_sample_chunk(),),
                per_namespace_counts={"ns-kubernetes": 1},
                duration_ms=15.0,
                configured_strategy="hybrid",
                executed_strategy="hybrid",
                score_type="rrf",
                dense_candidate_count=0,
                lexical_candidate_count=18,
                fused_candidate_count=18,
                dense_latency_ms=0.0,
                lexical_latency_ms=3.0,
                fusion_latency_ms=0.0,
                fallback_reason=None,
                lexical_index_fingerprint="fp-b2-1234",
            ),
            {
                "dense_candidate_count": 0,
                "dense_retrieval_latency_ms": 0.0,
                "fusion_latency_ms": 0.0,
            },
        ),
    ],
)
def test_systems_a_and_b_retrieval_telemetry_roundtrips_to_json(
    tmp_path: Path,
    adapter_cls: type[BaselineSystemAdapter] | type[FlashRankSystemAdapter],
    system_id: str,
    retrieval_res: RetrievalResult,
    expected_zero_fields: dict[str, int | float],
) -> None:
    """Verify System A dense and System B hybrid telemetry (and 0 vs None) serialize."""
    subset, ds_sha = _load_one_question_subset()
    settings = Settings(_env_file=None)
    chunk = retrieval_res.chunks[0]

    class _FakeService:
        def __init__(self) -> None:
            self._partial: Any = None
            self.llm_calls = 0

        def ask(self, question: str, **kwargs: Any) -> BaselineRAGResult:
            tracker = ExecutionTelemetryTracker()
            tracker.mark_retrieval_started()
            tracker.mark_retrieval_completed(retrieval_res)
            self.llm_calls += 1
            self._partial = tracker.snapshot()
            return _make_baseline_result(question=question, chunk=chunk)

        def consume_last_partial_telemetry(self) -> Any:
            snap = self._partial
            self._partial = None
            return snap

    svc = _FakeService()
    adapter = adapter_cls(settings, service=svc)  # type: ignore[arg-type]
    run_res = EvaluationRunner(settings).run(
        subset, system=adapter, dataset_sha256=ds_sha, total_dataset_questions=30
    )
    raw_json, loaded = _roundtrip_generation_json(tmp_path, run_res)

    assert svc.llm_calls == 1
    assert raw_json["records"][0]["system_id"] == system_id
    rec = loaded.records[0]
    assert rec.llm_calls_used == 1
    assert rec.configured_retrieval_strategy == retrieval_res.configured_strategy
    assert rec.executed_retrieval_strategy == retrieval_res.executed_strategy
    assert rec.retrieval_score_type == retrieval_res.score_type
    assert rec.dense_candidate_count == retrieval_res.dense_candidate_count
    assert rec.lexical_candidate_count == retrieval_res.lexical_candidate_count
    assert rec.fused_candidate_count == retrieval_res.fused_candidate_count
    assert rec.dense_retrieval_latency_ms == retrieval_res.dense_latency_ms
    assert rec.lexical_retrieval_latency_ms == retrieval_res.lexical_latency_ms
    assert rec.fusion_latency_ms == retrieval_res.fusion_latency_ms
    assert rec.retrieval_fallback_reason is None
    assert rec.lexical_index_fingerprint == retrieval_res.lexical_index_fingerprint
    for field_name, zero_val in expected_zero_fields.items():
        assert getattr(rec, field_name) == zero_val
        assert raw_json["records"][0][field_name] == zero_val


def test_system_c_hybrid_and_intermediate_dense_fallback_serialization(
    tmp_path: Path,
) -> None:
    """Verify System C hybrid and intermediate dense_fallback serialization."""
    from src.agent.models import AgenticRAGResult

    subset, ds_sha = _load_one_question_subset()
    settings = Settings(_env_file=None, retrieval_strategy="hybrid")
    chunk = _sample_chunk()

    def _run_case(
        attempts: list[RetrievalResult], case_dir: Path
    ) -> QuestionEvaluationRecord:
        class _FakeAgenticService:
            def __init__(self) -> None:
                self._partial: Any = None
                self.llm_calls = 0

            def ask(self, question: str, **kwargs: Any) -> AgenticRAGResult:
                tracker = ExecutionTelemetryTracker()
                for res in attempts:
                    tracker.mark_retrieval_started()
                    tracker.mark_retrieval_completed(res)
                self.llm_calls += 1
                self._partial = tracker.snapshot()
                return AgenticRAGResult(
                    question=question,
                    status="answered",
                    answer_text="By default, .spec.revisionHistoryLimit is 10 [S1].",
                    citations=(
                        CitationReference(
                            citation_id="[S1]",
                            vector_id=chunk.vector_id,
                            namespace=chunk.namespace,
                            document_id=chunk.document_id,
                            title=chunk.title,
                            source_url=chunk.source_url,
                            chunk_index=chunk.chunk_index,
                            char_start=chunk.char_start,
                            char_end=chunk.char_end,
                        ),
                    ),
                    used_citation_ids=("[S1]",),
                    retrieved_chunks=1,
                    retrieved_chunk_records=(chunk,),
                    supplied_context_text=chunk.text,
                    total_latency_ms=30.0,
                    model="gemini-3.1-flash-lite",
                    provider="google",
                    llm_calls_used=1,
                )

            def consume_last_partial_telemetry(self) -> Any:
                snap = self._partial
                self._partial = None
                return snap

        svc = _FakeAgenticService()
        adapter = AgenticSystemAdapter(settings, service=svc)  # type: ignore[arg-type]
        run_res = EvaluationRunner(settings).run(
            subset, system=adapter, dataset_sha256=ds_sha, total_dataset_questions=30
        )
        assert svc.llm_calls == 1
        _, loaded = _roundtrip_generation_json(case_dir, run_res)
        return loaded.records[0]

    hybrid_res = RetrievalResult(
        query="q",
        namespaces_queried=("ns-kubernetes",),
        per_namespace_top_k=20,
        top_k=20,
        chunks=(chunk,),
        per_namespace_counts={"ns-kubernetes": 1},
        duration_ms=11.0,
        configured_strategy="hybrid",
        executed_strategy="hybrid",
        score_type="rrf",
        dense_candidate_count=10,
        lexical_candidate_count=15,
        fused_candidate_count=20,
        dense_latency_ms=8.0,
        lexical_latency_ms=2.5,
        fusion_latency_ms=0.5,
        fallback_reason=None,
        lexical_index_fingerprint="fp-c3-9999",
    )
    fallback_res = RetrievalResult(
        query="q",
        namespaces_queried=("ns-kubernetes",),
        per_namespace_top_k=20,
        top_k=20,
        chunks=(chunk,),
        per_namespace_counts={"ns-kubernetes": 1},
        duration_ms=9.0,
        configured_strategy="hybrid",
        executed_strategy="dense_fallback",
        score_type="cosine",
        dense_candidate_count=10,
        lexical_candidate_count=0,
        fused_candidate_count=10,
        dense_latency_ms=8.5,
        lexical_latency_ms=0.5,
        fusion_latency_ms=0.0,
        fallback_reason="lexical_index_missing",
        lexical_index_fingerprint=None,
    )

    rec_c3 = _run_case([hybrid_res], tmp_path / "c3_hybrid")
    assert rec_c3.executed_retrieval_strategy == "hybrid"
    assert rec_c3.retrieval_score_type == "rrf"
    assert rec_c3.lexical_index_fingerprint == "fp-c3-9999"
    assert rec_c3.retrieval_fallback_reason is None

    rec_fallback = _run_case([fallback_res], tmp_path / "c_fallback")
    assert rec_fallback.executed_retrieval_strategy == "dense_fallback"
    assert rec_fallback.retrieval_score_type == "cosine"
    assert rec_fallback.lexical_candidate_count == 0
    assert rec_fallback.retrieval_fallback_reason == "lexical_index_missing"

    rec_mixed = _run_case([fallback_res, hybrid_res], tmp_path / "c_mixed")
    assert rec_mixed.executed_retrieval_strategy == "dense_fallback"
    assert rec_mixed.retrieval_score_type == "mixed"
    assert rec_mixed.retrieval_fallback_reason == "lexical_index_missing"


def test_failure_after_and_before_retrieval_and_v1_backward_compatibility(
    tmp_path: Path,
) -> None:
    """Verify failure telemetry preservation and V1 JSON backward compatibility."""
    subset, ds_sha = _load_one_question_subset()
    settings = Settings(_env_file=None, retrieval_strategy="hybrid")
    chunk = _sample_chunk()

    hybrid_res = RetrievalResult(
        query="q",
        namespaces_queried=("ns-kubernetes",),
        per_namespace_top_k=20,
        top_k=20,
        chunks=(chunk,),
        per_namespace_counts={"ns-kubernetes": 1},
        duration_ms=14.0,
        configured_strategy="hybrid",
        executed_strategy="hybrid",
        score_type="rrf",
        dense_candidate_count=5,
        lexical_candidate_count=7,
        fused_candidate_count=9,
        dense_latency_ms=10.0,
        lexical_latency_ms=3.5,
        fusion_latency_ms=0.5,
        fallback_reason=None,
        lexical_index_fingerprint="fp-fail-after",
    )

    class _FailAfterRetrieval:
        def __init__(self) -> None:
            self._partial: Any = None

        def ask(self, question: str, **kwargs: Any) -> BaselineRAGResult:
            tracker = ExecutionTelemetryTracker()
            tracker.mark_retrieval_started()
            tracker.mark_retrieval_completed(hybrid_res)
            self._partial = tracker.snapshot()
            raise GatewayTimeoutError("LLM generation timed out")

        def consume_last_partial_telemetry(self) -> Any:
            snap = self._partial
            self._partial = None
            return snap

    class _FailBeforeRetrieval:
        def __init__(self) -> None:
            self._partial: Any = None

        def ask(self, question: str, **kwargs: Any) -> BaselineRAGResult:
            tracker = ExecutionTelemetryTracker()
            tracker.mark_retrieval_started()
            self._partial = tracker.snapshot()
            raise VectorQueryError("Pinecone unavailable")

        def consume_last_partial_telemetry(self) -> Any:
            snap = self._partial
            self._partial = None
            return snap

    runner = EvaluationRunner(settings)
    res_after = runner.run(
        subset,
        system=FlashRankSystemAdapter(settings, service=_FailAfterRetrieval()),  # type: ignore[arg-type]
        dataset_sha256=ds_sha,
        total_dataset_questions=30,
    )
    _, loaded_after = _roundtrip_generation_json(tmp_path / "fail_after", res_after)
    rec_after = loaded_after.records[0]
    assert rec_after.status == "timeout_error"
    assert rec_after.configured_retrieval_strategy == "hybrid"
    assert rec_after.executed_retrieval_strategy == "hybrid"
    assert rec_after.retrieval_score_type == "rrf"
    assert rec_after.lexical_candidate_count == 7
    assert rec_after.lexical_index_fingerprint == "fp-fail-after"

    res_before = runner.run(
        subset,
        system=FlashRankSystemAdapter(settings, service=_FailBeforeRetrieval()),  # type: ignore[arg-type]
        dataset_sha256=ds_sha,
        total_dataset_questions=30,
    )
    _, loaded_before = _roundtrip_generation_json(tmp_path / "fail_before", res_before)
    rec_before = loaded_before.records[0]
    assert rec_before.status == "retrieval_error"
    assert rec_before.configured_retrieval_strategy is None
    assert rec_before.executed_retrieval_strategy is None
    assert rec_before.retrieval_score_type is None
    assert rec_before.lexical_candidate_count is None
    assert rec_before.lexical_index_fingerprint is None

    # V1 JSON payload without any of the 11 new fields must deserialize cleanly.
    v1_payload = {
        "schema_version": "1.0",
        "system_id": "system_a_baseline",
        "split": "dev",
        "dataset_sha256": ds_sha,
        "corpus_name": "enterprise-agentic-rag-core-v1",
        "source_hashes_sha256": {"k8s-deployments": "a" * 64},
        "config_snapshot": {
            "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimension": 384,
            "pinecone_index_name": "enterprise-agentic-rag",
            "namespaces": ["ns-kubernetes"],
            "retrieval_per_namespace_top_k": 5,
            "retrieval_top_k": 5,
            "llm_gateway_backend": "direct_gemini",
            "llm_provider": "google",
            "llm_model": "gemini-3.1-flash-lite",
            "llm_temperature": 0.0,
            "llm_max_output_tokens": 512,
            "max_context_chars": 12000,
            "request_timeout_seconds": 30,
            "max_llm_calls_per_query": 8,
            "allow_live_api": False,
        },
        "started_at": datetime.now(UTC).isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "total_dataset_questions": 1,
        "attempted_count": 1,
        "completed_count": 1,
        "failed_count": 0,
        "unattempted_count": 0,
        "records": [
            {
                "question_id": "q-v1-001",
                "question": "Legacy question?",
                "system_id": "system_a_baseline",
                "split": "dev",
                "status": "answered",
                "answer_text": "Legacy answer.",
            }
        ],
    }
    v1_loaded = EvaluationRunResult.model_validate(v1_payload)
    assert v1_loaded.records[0].configured_retrieval_strategy is None
    assert v1_loaded.records[0].executed_retrieval_strategy is None
    assert v1_loaded.records[0].retrieval_score_type is None
