"""Offline unit tests for Phase 4C deterministic evaluation metrics."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.baseline.models import CitationReference
from src.evaluation import (
    INGESTED_DOCUMENT_IDS,
    EvaluatedChunkRecord,
    EvaluationDataset,
    EvaluationError,
    EvaluationQuestion,
    EvaluationRunConfigSnapshot,
    EvaluationRunResult,
    QuestionEvaluationRecord,
    evaluate_run,
    score_question,
)
from src.gateway.models import TokenUsage


def _config_snapshot(*, k: int = 5) -> EvaluationRunConfigSnapshot:
    return EvaluationRunConfigSnapshot(
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_dimension=384,
        pinecone_index_name="enterprise-agentic-rag",
        namespaces=("ns-kubernetes", "ns-networking"),
        retrieval_per_namespace_top_k=k,
        retrieval_top_k=k,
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


def _chunk(
    vid: str,
    doc_id: str,
    *,
    score: float = 0.9,
    text: str = "Sample chunk text.",
    supplied: bool = True,
    char_start: int | None = None,
    char_end: int | None = None,
    segment_index: int | None = 0,
) -> EvaluatedChunkRecord:
    return EvaluatedChunkRecord(
        vector_id=vid,
        namespace="ns-kubernetes",
        document_id=doc_id,
        domain="kubernetes",
        title=f"Title {doc_id}",
        source_url="https://kubernetes.io/docs/",
        chunk_index=0,
        segment_index=segment_index,
        char_start=char_start,
        char_end=char_end,
        score=score,
        text=text,
        supplied_to_llm=supplied,
    )


def _cit(cid: str, vid: str, doc_id: str) -> CitationReference:
    return CitationReference(
        citation_id=cid,
        vector_id=vid,
        namespace="ns-kubernetes",
        document_id=doc_id,
        domain="kubernetes",
        title=f"Title {doc_id}",
        source_url="https://kubernetes.io/docs/",
        chunk_index=0,
        score=0.9,
    )


def test_doc_retrieval_deduplication_k_cutoff_empty_and_missing() -> None:
    """Verify precision@k, recall@k, k-before-dedup, empty, and missing telemetry."""
    q = EvaluationQuestion(
        question_id="dev-001",
        split="dev",
        question="Multi-doc question?",
        domains=("kubernetes",),
        category="multi_doc",
        expected_behavior="answer",
        reference_answer="Answer.",
        supporting_document_ids=("k8s-pods", "k8s-services"),
        evidence_passages=(
            {
                "document_id": "k8s-pods",
                "passage_text": "Pod evidence text.",
                "char_start": 0,
                "char_end": 18,
            },
            {
                "document_id": "k8s-services",
                "passage_text": "Service evidence text.",
                "char_start": 0,
                "char_end": 22,
            },
        ),
    )

    # k=3 takes first 3 chunks (2x k8s-pods, 1x k8s-configmaps), missing k8s-services.
    rec = QuestionEvaluationRecord(
        question_id="dev-001",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="answered",
        answer_text="Answer [S1].",
        retrieved_chunks=(
            _chunk("v1", "k8s-pods"),
            _chunk("v2", "k8s-pods"),
            _chunk("v3", "k8s-configmaps"),
            _chunk("v4", "k8s-services"),
        ),
        supplied_citations=(_cit("[S1]", "v1", "k8s-pods"),),
        used_citation_ids=("[S1]",),
    )
    m = score_question(q, rec, k=3)
    assert m.doc_precision_at_k == pytest.approx(0.5)  # 1 hit / 2 unique docs
    assert m.doc_recall_at_k == pytest.approx(0.5)  # 1 hit / 2 supporting docs

    # Empty retrieval (completed) -> 0.0; failed retrieval -> None.
    rec_empty = QuestionEvaluationRecord(
        question_id="dev-001",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="insufficient_context",
        retrieved_chunks=(),
    )
    m_empty = score_question(q, rec_empty, k=5)
    assert m_empty.retrieval_telemetry_available is True
    assert m_empty.doc_precision_at_k == 0.0
    assert m_empty.doc_recall_at_k == 0.0

    rec_err = QuestionEvaluationRecord(
        question_id="dev-001",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="retrieval_error",
        retrieved_chunks=(),
    )
    m_err = score_question(q, rec_err, k=5)
    assert m_err.retrieval_telemetry_available is False
    assert m_err.doc_precision_at_k is None
    assert m_err.doc_recall_at_k is None

    with pytest.raises(ValueError, match="positive integer"):
        score_question(q, rec, k=0)


def test_evidence_multi_chunk_overlap_wrong_doc_and_fallback() -> None:
    """Verify interval union, supplied vs retrieved split, wrong doc, and fallback."""
    q = EvaluationQuestion(
        question_id="dev-002",
        split="dev",
        question="How does Pod isolation work?",
        domains=("kubernetes",),
        category="factual",
        expected_behavior="answer",
        reference_answer="Isolation restricts traffic.",
        supporting_document_ids=("k8s-network-policies",),
        evidence_passages=(
            {
                "document_id": "k8s-network-policies",
                "passage_text": "01234567890123456789",  # 20 chars [100, 120)
                "char_start": 100,
                "char_end": 120,
            },
        ),
    )

    # Overlapping chunks [100, 112) and [108, 120) -> union [100, 120) = 1.0 coverage.
    # Wrong doc chunk at [100, 120) must be ignored.
    # Second chunk omitted from LLM -> supplied coverage = 12/20 = 0.6.
    rec = QuestionEvaluationRecord(
        question_id="dev-002",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="answered",
        answer_text="Answer [S1].",
        retrieved_chunks=(
            _chunk(
                "v1",
                "k8s-network-policies",
                char_start=100,
                char_end=112,
                supplied=True,
            ),
            _chunk(
                "v2",
                "k8s-network-policies",
                char_start=108,
                char_end=120,
                supplied=False,
            ),
            _chunk("v3", "k8s-pods", char_start=100, char_end=120, supplied=True),
        ),
        supplied_citations=(_cit("[S1]", "v1", "k8s-network-policies"),),
        used_citation_ids=("[S1]",),
    )
    m = score_question(q, rec, k=5)
    assert m.retrieved_evidence_recall == 1.0
    assert m.retrieved_evidence_coverage == pytest.approx(1.0)
    assert m.supplied_evidence_recall == 1.0
    assert m.supplied_evidence_coverage == pytest.approx(0.6)

    # Without offsets: conservative text match sets recall, leaves coverage=None.
    rec_no_offsets = QuestionEvaluationRecord(
        question_id="dev-002",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="answered",
        answer_text="Answer [S1].",
        retrieved_chunks=(
            _chunk(
                "v1",
                "k8s-network-policies",
                text="Prefix 01234567890123456789 suffix",
                supplied=True,
            ),
        ),
        supplied_citations=(_cit("[S1]", "v1", "k8s-network-policies"),),
        used_citation_ids=("[S1]",),
    )
    m_no_off = score_question(q, rec_no_offsets, k=5)
    assert m_no_off.retrieved_evidence_recall == 1.0
    assert m_no_off.retrieved_evidence_coverage is None
    assert m_no_off.citation_evidence_overlap == 1.0


def test_citation_validity_relevance_overlap_and_missing_citations() -> None:
    """Verify valid, invalid, duplicate, and missing citation scoring."""
    q = EvaluationQuestion(
        question_id="dev-003",
        split="dev",
        question="What is ConfigMap limit?",
        domains=("kubernetes",),
        category="factual",
        expected_behavior="answer",
        reference_answer="1 MiB.",
        supporting_document_ids=("k8s-configmaps",),
        evidence_passages=(
            {
                "document_id": "k8s-configmaps",
                "passage_text": "cannot exceed 1 MiB.",
                "char_start": 10,
                "char_end": 30,
            },
        ),
    )

    # Used: [S1] (valid, supporting, overlaps), [S2] (valid, wrong doc), [S99] (invalid)
    # Duplicate [S1] deduplicated -> denominator 3.
    rec = QuestionEvaluationRecord(
        question_id="dev-003",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="answered",
        answer_text="Limit [S1] [S1] [S2] [S99].",
        retrieved_chunks=(
            _chunk("v1", "k8s-configmaps", char_start=10, char_end=30),
            _chunk("v2", "k8s-pods", char_start=0, char_end=50),
        ),
        supplied_citations=(
            _cit("[S1]", "v1", "k8s-configmaps"),
            _cit("[S2]", "v2", "k8s-pods"),
        ),
        used_citation_ids=("[S1]", "[S1]", "[S2]", "[S99]"),
    )
    m = score_question(q, rec, k=5)
    assert m.citation_validity == pytest.approx(2 / 3)
    assert m.citation_document_relevance == pytest.approx(1 / 3)
    assert m.citation_evidence_overlap == pytest.approx(1 / 3)

    # Answered with 0 citations -> 0.0 (never None or 1.0).
    rec_uncited = QuestionEvaluationRecord(
        question_id="dev-003",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="answered",
        answer_text="Uncited answer.",
        retrieved_chunks=(_chunk("v1", "k8s-configmaps"),),
        used_citation_ids=(),
    )
    m_uncited = score_question(q, rec_uncited, k=5)
    assert m_uncited.citation_validity == 0.0
    assert m_uncited.citation_document_relevance == 0.0
    assert m_uncited.citation_evidence_overlap == 0.0


def test_aggregate_report_behavior_operational_percentiles_and_integrity() -> None:
    """Verify aggregate denominators, strict/binary behavior, and latency P50/P95."""
    hashes = {doc_id: "a" * 64 for doc_id in INGESTED_DOCUMENT_IDS}
    questions = (
        EvaluationQuestion(
            question_id="dev-001",
            split="dev",
            question="Q1 factual?",
            domains=("kubernetes",),
            category="factual",
            expected_behavior="answer",
            reference_answer="Answer text.",
            supporting_document_ids=("k8s-pods",),
            evidence_passages=(
                {
                    "document_id": "k8s-pods",
                    "passage_text": "Pod evidence text.",
                    "char_start": 0,
                    "char_end": 18,
                },
            ),
        ),
        EvaluationQuestion(
            question_id="dev-002",
            split="dev",
            question="Q2 ambiguous?",
            domains=("kubernetes",),
            category="ambiguous",
            expected_behavior="clarify",
            rationale="Needs clarification.",
        ),
        EvaluationQuestion(
            question_id="dev-003",
            split="dev",
            question="Q3 insufficient?",
            domains=("intel",),
            category="insufficient_context",
            expected_behavior="insufficient_context",
            rationale="Not indexed.",
        ),
        EvaluationQuestion(
            question_id="dev-004",
            split="dev",
            question="Q4 off-topic?",
            domains=(),
            category="off_topic",
            expected_behavior="refuse_off_topic",
            rationale="Off-topic.",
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
            question="Q1 factual?",
            system_id="system_a_baseline",
            split="dev",
            status="answered",
            answer_text="Ans [S1].",
            retrieved_chunks=(_chunk("v1", "k8s-pods", char_start=0, char_end=18),),
            supplied_citations=(_cit("[S1]", "v1", "k8s-pods"),),
            used_citation_ids=("[S1]",),
            total_latency_ms=100.0,
            token_usage=TokenUsage(
                prompt_tokens=80, completion_tokens=20, total_tokens=100
            ),
            llm_calls_used=1,
        ),
        # Generic insufficient_context on ambiguous -> strict False, binary True.
        QuestionEvaluationRecord(
            question_id="dev-002",
            question="Q2 ambiguous?",
            system_id="system_a_baseline",
            split="dev",
            status="insufficient_context",
            answer_text="Cannot answer.",
            total_latency_ms=200.0,
            token_usage=None,  # Missing tokens excluded from average
            llm_calls_used=1,
        ),
        # Infrastructure failure on insufficient_context -> no strict/binary match.
        QuestionEvaluationRecord(
            question_id="dev-003",
            question="Q3 insufficient?",
            system_id="system_a_baseline",
            split="dev",
            status="rate_limit_error",
            failure_category="rate_limit",
            total_latency_ms=300.0,
        ),
        # Unattempted case preserved.
        QuestionEvaluationRecord(
            question_id="dev-004",
            question="Q4 off-topic?",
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
        config_snapshot=_config_snapshot(k=5),
        started_at=now,
        completed_at=now,
        total_dataset_questions=15,  # Simulates max_questions=4 out of 15
        attempted_count=3,
        completed_count=2,
        failed_count=1,
        unattempted_count=1,
        records=records,
    )

    report = evaluate_run(run, ds)
    assert report.strict_behavior_accuracy == pytest.approx(1 / 4)
    assert report.binary_answer_vs_abstention_accuracy == pytest.approx(2 / 4)
    assert report.doc_precision_at_k.applicable_count == 1
    assert report.doc_precision_at_k.observed_count == 1
    assert report.doc_precision_at_k.mean == pytest.approx(1.0)
    assert report.operational.dataset_execution_coverage == pytest.approx(3 / 15)
    assert report.operational.selected_execution_coverage == pytest.approx(2 / 4)
    assert report.operational.attempt_failure_rate == pytest.approx(1 / 3)
    assert report.operational.failure_category_breakdown == {"rate_limit": 1}

    # Latency observed: [100, 200, 300], 1 missing (dev-004).
    assert report.operational.total_latency.observed_count == 3
    assert report.operational.total_latency.missing_count == 1
    assert report.operational.total_latency.p50_ms == pytest.approx(200.0)
    assert report.operational.total_latency.p95_ms == pytest.approx(290.0)

    # Tokens observed: [100], 3 missing.
    assert report.operational.total_tokens.observed_count == 1
    assert report.operational.total_tokens.missing_count == 3
    assert report.operational.total_tokens.total == 100
    assert report.operational.total_tokens.mean == pytest.approx(100.0)

    # Dataset identity mismatch rejected.
    bad_run = run.model_copy(update={"split": "test"})
    with pytest.raises(EvaluationError, match="split"):
        evaluate_run(bad_run, ds)


def test_offset_requires_segment_zero_matching_hash_and_complete_fallback() -> None:
    """Reject offset coverage for segment_index=None/bad hash; no partial recall."""
    q = EvaluationQuestion(
        question_id="dev-004",
        split="dev",
        question="What are the two sentences?",
        domains=("kubernetes",),
        category="factual",
        expected_behavior="answer",
        reference_answer="Two sentences.",
        supporting_document_ids=("k8s-pods",),
        evidence_passages=(
            {
                "document_id": "k8s-pods",
                "passage_text": "First sentence here. Second sentence here.",
                "char_start": 0,
                "char_end": 42,
            },
        ),
    )

    # segment_index=None must not assume compatible coordinates -> coverage is None.
    rec_none_seg = QuestionEvaluationRecord(
        question_id="dev-004",
        question=q.question,
        system_id="system_a_baseline",
        split="dev",
        status="answered",
        answer_text="Answer [S1].",
        retrieved_chunks=(
            _chunk(
                "v1",
                "k8s-pods",
                text="First sentence here. Second sentence here.",
                char_start=0,
                char_end=42,
                segment_index=None,
            ),
        ),
        supplied_citations=(_cit("[S1]", "v1", "k8s-pods"),),
        used_citation_ids=("[S1]",),
    )
    m_none_seg = score_question(q, rec_none_seg, k=5)
    assert m_none_seg.retrieved_evidence_recall == 1.0
    assert m_none_seg.retrieved_evidence_coverage is None

    # Mismatched source hash disables offset-based coverage -> coverage is None.
    ch_bad_hash = EvaluatedChunkRecord(
        vector_id="v1",
        namespace="ns-kubernetes",
        document_id="k8s-pods",
        domain="kubernetes",
        title="Title k8s-pods",
        source_url="https://kubernetes.io/docs/",
        chunk_index=0,
        segment_index=0,
        char_start=0,
        char_end=42,
        content_hash_sha256="f" * 64,
        score=0.9,
        text="First sentence here. Second sentence here.",
        supplied_to_llm=True,
    )
    rec_bad_hash = rec_none_seg.model_copy(update={"retrieved_chunks": (ch_bad_hash,)})
    m_bad_hash = score_question(
        q,
        rec_bad_hash,
        k=5,
        source_hashes_sha256={"k8s-pods": "a" * 64},
    )
    assert m_bad_hash.retrieved_evidence_recall == 1.0
    assert m_bad_hash.retrieved_evidence_coverage is None

    # Partial single-sentence match must NOT receive full evidence recall.
    rec_partial = rec_none_seg.model_copy(
        update={
            "retrieved_chunks": (
                _chunk(
                    "v1",
                    "k8s-pods",
                    text="First sentence here.",
                    segment_index=None,
                ),
            )
        }
    )
    m_partial = score_question(q, rec_partial, k=5)
    assert m_partial.retrieved_evidence_recall == 0.0
