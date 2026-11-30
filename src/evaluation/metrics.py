"""Deterministic Phase 4C evaluation metrics over Phase 4B run results."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from src.evaluation.metric_models import (
    AggregateMetricSummary,
    CategoryBehaviorSummary,
    CountMetricStats,
    EvaluationMetricsReport,
    LatencyStats,
    OperationalMetricsSummary,
    QuestionMetrics,
)
from src.evaluation.models import (
    EvaluationDataset,
    EvaluationError,
    EvaluationQuestion,
    EvidencePassage,
    ExpectedBehavior,
    QuestionCategory,
)
from src.evaluation.results import (
    EvaluatedChunkRecord,
    EvaluationRunResult,
    QuestionEvaluationRecord,
)

_EXPECTED_TO_ACTUAL_STATUS: dict[ExpectedBehavior, str] = {
    "answer": "answered",
    "insufficient_context": "insufficient_context",
    "clarify": "clarify",
    "refuse_off_topic": "refuse_off_topic",
}
_ABSTENTION_STATUSES = frozenset(
    {"insufficient_context", "clarify", "refuse_off_topic"}
)
_COMPLETED_STATUSES = frozenset({"answered"} | _ABSTENTION_STATUSES)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _has_retrieval_telemetry(record: QuestionEvaluationRecord) -> bool:
    if record.status in _COMPLETED_STATUSES:
        return True
    return bool(record.retrieved_chunks)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _can_use_offset_matching(
    chunks: Sequence[EvaluatedChunkRecord],
    *,
    expected_source_hash: str | None = None,
    offset_semantics: str = "utf8_lf_normalized_half_open",
) -> bool:
    if offset_semantics != "utf8_lf_normalized_half_open":
        return False
    return all(
        c.char_start is not None
        and c.char_end is not None
        and c.char_end > c.char_start
        and c.segment_index == 0
        and (
            expected_source_hash is None
            or c.content_hash_sha256 == expected_source_hash
        )
        for c in chunks
    )


def _conservative_text_match(
    passage_text: str,
    doc_chunks: Sequence[EvaluatedChunkRecord],
) -> bool:
    """Require complete passage or all non-empty clauses to match within the doc."""
    if not doc_chunks:
        return False
    norm_passage = _normalize_ws(passage_text)
    if not norm_passage:
        return False
    norm_chunks = [_normalize_ws(c.text) for c in doc_chunks]
    if any(norm_passage in ct for ct in norm_chunks):
        return True

    clauses = [
        cl.strip() for cl in _SENTENCE_SPLIT_RE.split(norm_passage) if cl.strip()
    ]
    if len(clauses) < 2:
        return False
    return all(any(clause in ct for ct in norm_chunks) for clause in clauses)


def _evaluate_evidence_set(
    passages: tuple[EvidencePassage, ...],
    chunks: Sequence[EvaluatedChunkRecord],
    *,
    source_hashes_sha256: dict[str, str] | None = None,
    offset_semantics: str = "utf8_lf_normalized_half_open",
) -> tuple[float | None, float | None]:
    """Compute (evidence_recall, evidence_coverage) over one chunk set."""
    if not passages:
        return None, None
    if not chunks:
        return 0.0, 0.0

    recalled_count = 0
    total_passage_chars = 0
    total_covered_chars = 0
    coverage_reliable = True

    for ep in passages:
        doc_chunks = [c for c in chunks if c.document_id == ep.document_id]
        ep_len = ep.char_end - ep.char_start
        total_passage_chars += ep_len

        if not doc_chunks:
            continue

        expected_hash = (
            source_hashes_sha256.get(ep.document_id)
            if source_hashes_sha256 is not None
            else None
        )
        if _can_use_offset_matching(
            doc_chunks,
            expected_source_hash=expected_hash,
            offset_semantics=offset_semantics,
        ):
            overlaps: list[tuple[int, int]] = []
            for ch in doc_chunks:
                assert ch.char_start is not None and ch.char_end is not None
                lo = max(ep.char_start, ch.char_start)
                hi = min(ep.char_end, ch.char_end)
                if hi > lo:
                    overlaps.append((lo, hi))
            merged = _merge_intervals(overlaps)
            covered = sum(hi - lo for lo, hi in merged)
            if covered > 0:
                recalled_count += 1
                total_covered_chars += covered
        else:
            coverage_reliable = False
            if _conservative_text_match(ep.passage_text, doc_chunks):
                recalled_count += 1

    recall = recalled_count / len(passages)
    coverage = (
        (total_covered_chars / total_passage_chars)
        if coverage_reliable and total_passage_chars > 0
        else None
    )
    return recall, coverage


def _chunk_overlaps_evidence(
    chunk: EvaluatedChunkRecord,
    passages: tuple[EvidencePassage, ...],
    *,
    source_hashes_sha256: dict[str, str] | None = None,
    offset_semantics: str = "utf8_lf_normalized_half_open",
) -> bool:
    doc_passages = [ep for ep in passages if ep.document_id == chunk.document_id]
    if not doc_passages:
        return False
    expected_hash = (
        source_hashes_sha256.get(chunk.document_id)
        if source_hashes_sha256 is not None
        else None
    )
    if _can_use_offset_matching(
        [chunk],
        expected_source_hash=expected_hash,
        offset_semantics=offset_semantics,
    ):
        assert chunk.char_start is not None and chunk.char_end is not None
        return any(
            min(ep.char_end, chunk.char_end) > max(ep.char_start, chunk.char_start)
            for ep in doc_passages
        )
    return any(
        _conservative_text_match(ep.passage_text, [chunk]) for ep in doc_passages
    )


def _compute_percentile(sorted_vals: list[float], p: float) -> float:
    """Linear interpolation percentile (Hyndman-Fan type 7, NumPy default)."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    idx = p * (n - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _compute_latency_stats(values: Sequence[float | None]) -> LatencyStats:
    observed = sorted(v for v in values if v is not None)
    missing = len(values) - len(observed)
    if not observed:
        return LatencyStats(observed_count=0, missing_count=missing)
    p50 = round(_compute_percentile(observed, 0.50), 4)
    p95 = round(_compute_percentile(observed, 0.95), 4)
    return LatencyStats(
        observed_count=len(observed),
        missing_count=missing,
        mean_ms=round(sum(observed) / len(observed), 4),
        median_ms=p50,
        p50_ms=p50,
        p95_ms=p95,
    )


def _compute_count_stats(values: Sequence[int | None]) -> CountMetricStats:
    observed = [v for v in values if v is not None]
    missing = len(values) - len(observed)
    if not observed:
        return CountMetricStats(observed_count=0, missing_count=missing)
    total = sum(observed)
    return CountMetricStats(
        observed_count=len(observed),
        missing_count=missing,
        total=total,
        mean=round(total / len(observed), 4),
    )


def _aggregate_metric(
    values: Sequence[float | None],
    *,
    applicable_mask: Sequence[bool],
) -> AggregateMetricSummary:
    applicable_vals = [v for v, app in zip(values, applicable_mask, strict=True) if app]
    observed = [v for v in applicable_vals if v is not None]
    applicable_count = len(applicable_vals)
    observed_count = len(observed)
    missing_count = applicable_count - observed_count
    mean = (sum(observed) / observed_count) if observed_count > 0 else None
    return AggregateMetricSummary(
        mean=mean,
        applicable_count=applicable_count,
        observed_count=observed_count,
        missing_count=missing_count,
    )


def score_question(
    question: EvaluationQuestion,
    record: QuestionEvaluationRecord,
    *,
    k: int,
    source_hashes_sha256: dict[str, str] | None = None,
    offset_semantics: str = "utf8_lf_normalized_half_open",
) -> QuestionMetrics:
    """Compute all deterministic Phase 4C metrics for one question record."""
    if isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")

    retrieval_available = _has_retrieval_telemetry(record)
    has_supporting = bool(question.supporting_document_ids)
    has_evidence = bool(question.evidence_passages)

    # 1. Document-level precision@k & recall@k
    doc_prec: float | None = None
    doc_rec: float | None = None
    if has_supporting and retrieval_available:
        top_chunks = record.retrieved_chunks[:k]
        unique_docs = {c.document_id for c in top_chunks}
        if not unique_docs:
            doc_prec = 0.0
            doc_rec = 0.0
        else:
            hits = len(unique_docs & set(question.supporting_document_ids))
            doc_prec = hits / len(unique_docs)
            doc_rec = hits / len(question.supporting_document_ids)

    # 2. Evidence passage recall & coverage (retrieved vs supplied)
    ret_ev_rec: float | None = None
    ret_ev_cov: float | None = None
    sup_ev_rec: float | None = None
    sup_ev_cov: float | None = None
    if has_evidence and retrieval_available:
        ret_ev_rec, ret_ev_cov = _evaluate_evidence_set(
            question.evidence_passages,
            record.retrieved_chunks,
            source_hashes_sha256=source_hashes_sha256,
            offset_semantics=offset_semantics,
        )
        supplied_chunks = [c for c in record.retrieved_chunks if c.supplied_to_llm]
        if supplied_chunks or record.status in _COMPLETED_STATUSES:
            sup_ev_rec, sup_ev_cov = _evaluate_evidence_set(
                question.evidence_passages,
                supplied_chunks,
                source_hashes_sha256=source_hashes_sha256,
                offset_semantics=offset_semantics,
            )

    # 3. Citation metrics
    cit_validity: float | None = None
    cit_doc_rel: float | None = None
    cit_ev_overlap: float | None = None
    used_unique = tuple(dict.fromkeys(record.used_citation_ids))
    supplied_map = {c.citation_id: c for c in record.supplied_citations}
    chunks_by_vid = {c.vector_id: c for c in record.retrieved_chunks}

    if record.status == "answered" and not used_unique:
        cit_validity = 0.0
        if has_supporting:
            cit_doc_rel = 0.0
        if has_evidence:
            cit_ev_overlap = 0.0
    elif used_unique:
        valid_cits = [cid for cid in used_unique if cid in supplied_map]
        cit_validity = len(valid_cits) / len(used_unique)
        if has_supporting:
            supporting_set = set(question.supporting_document_ids)
            rel_hits = sum(
                1
                for cid in valid_cits
                if supplied_map[cid].document_id in supporting_set
            )
            cit_doc_rel = rel_hits / len(used_unique)
        if has_evidence:
            ev_hits = 0
            for cid in valid_cits:
                ch = chunks_by_vid.get(supplied_map[cid].vector_id)
                if ch is not None and _chunk_overlaps_evidence(
                    ch,
                    question.evidence_passages,
                    source_hashes_sha256=source_hashes_sha256,
                    offset_semantics=offset_semantics,
                ):
                    ev_hits += 1
            cit_ev_overlap = ev_hits / len(used_unique)

    # 4. Expected behavior
    expected_status = _EXPECTED_TO_ACTUAL_STATUS[question.expected_behavior]
    strict_match = record.status == expected_status
    if question.expected_behavior == "answer":
        binary_match = record.status == "answered"
    else:
        binary_match = record.status in _ABSTENTION_STATUSES

    return QuestionMetrics(
        question_id=question.question_id,
        category=question.category,
        expected_behavior=question.expected_behavior,
        actual_status=record.status,
        retrieval_telemetry_available=retrieval_available,
        doc_precision_at_k=doc_prec,
        doc_recall_at_k=doc_rec,
        retrieved_evidence_recall=ret_ev_rec,
        retrieved_evidence_coverage=ret_ev_cov,
        supplied_evidence_recall=sup_ev_rec,
        supplied_evidence_coverage=sup_ev_cov,
        citation_validity=cit_validity,
        citation_document_relevance=cit_doc_rel,
        citation_evidence_overlap=cit_ev_overlap,
        strict_behavior_match=strict_match,
        binary_answer_vs_abstention_match=binary_match,
    )


def evaluate_run(
    run: EvaluationRunResult,
    dataset: EvaluationDataset,
    *,
    k: int | None = None,
) -> EvaluationMetricsReport:
    """Validate run/dataset identity and compute full Phase 4C report."""
    effective_k = k if k is not None else run.config_snapshot.retrieval_top_k
    if isinstance(effective_k, bool) or effective_k < 1:
        raise ValueError("k must be a positive integer")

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

    questions_by_id = {q.question_id: q for q in dataset.questions}
    seen_record_ids: set[str] = set()
    per_question: list[QuestionMetrics] = []

    for rec in run.records:
        if rec.question_id in seen_record_ids:
            raise EvaluationError(
                f"Duplicate question_id in run records: {rec.question_id!r}"
            )
        seen_record_ids.add(rec.question_id)

        q = questions_by_id.get(rec.question_id)
        if q is None:
            raise EvaluationError(
                f"Run record {rec.question_id!r} not found in dataset"
            )
        if rec.question != q.question:
            raise EvaluationError(f"Question text mismatch for {rec.question_id!r}")
        if rec.split != dataset.split:
            raise EvaluationError(
                f"Record split {rec.split!r} != dataset split {dataset.split!r}"
            )
        per_question.append(
            score_question(
                q,
                rec,
                k=effective_k,
                source_hashes_sha256=dataset.source_hashes_sha256,
                offset_semantics=dataset.offset_semantics,
            )
        )

    n_selected = len(per_question)
    strict_acc = sum(1 for m in per_question if m.strict_behavior_match) / n_selected
    binary_acc = (
        sum(1 for m in per_question if m.binary_answer_vs_abstention_match) / n_selected
    )

    per_cat: dict[QuestionCategory, CategoryBehaviorSummary] = {}
    for cat in sorted({m.category for m in per_question}):
        cat_items = [m for m in per_question if m.category == cat]
        s_matches = sum(1 for m in cat_items if m.strict_behavior_match)
        b_matches = sum(1 for m in cat_items if m.binary_answer_vs_abstention_match)
        per_cat[cat] = CategoryBehaviorSummary(
            category=cat,
            total_count=len(cat_items),
            strict_matches=s_matches,
            strict_accuracy=s_matches / len(cat_items),
            binary_matches=b_matches,
            binary_accuracy=b_matches / len(cat_items),
        )

    has_supporting_mask = [
        bool(questions_by_id[m.question_id].supporting_document_ids)
        for m in per_question
    ]
    has_evidence_mask = [
        bool(questions_by_id[m.question_id].evidence_passages) for m in per_question
    ]
    cit_valid_mask = [
        m.citation_validity is not None or m.actual_status == "answered"
        for m in per_question
    ]
    cit_rel_mask = [
        cit_v and has_s
        for cit_v, has_s in zip(cit_valid_mask, has_supporting_mask, strict=True)
    ]
    cit_ev_mask = [
        cit_v and has_e
        for cit_v, has_e in zip(cit_valid_mask, has_evidence_mask, strict=True)
    ]

    failure_counts = Counter(
        r.failure_category
        for r in run.records
        if r.failure_category is not None and r.status != "unattempted"
    )
    operational = OperationalMetricsSummary(
        total_dataset_questions=run.total_dataset_questions,
        selected_questions=n_selected,
        attempted_count=run.attempted_count,
        completed_count=run.completed_count,
        failed_count=run.failed_count,
        unattempted_count=run.unattempted_count,
        dataset_execution_coverage=run.attempted_count / run.total_dataset_questions,
        selected_execution_coverage=run.completed_count / n_selected,
        attempt_failure_rate=(
            (run.failed_count / run.attempted_count)
            if run.attempted_count > 0
            else None
        ),
        failure_category_breakdown=dict(sorted(failure_counts.items())),
        retrieval_latency=_compute_latency_stats(
            [r.retrieval_latency_ms for r in run.records]
        ),
        generation_latency=_compute_latency_stats(
            [r.generation_latency_ms for r in run.records]
        ),
        total_latency=_compute_latency_stats([r.total_latency_ms for r in run.records]),
        pacing_latency=_compute_latency_stats(
            [r.pacing_latency_ms for r in run.records]
        ),
        adjusted_latency_excl_pacing=_compute_latency_stats(
            [r.adjusted_latency_ms_excl_pacing for r in run.records]
        ),
        prompt_tokens=_compute_count_stats(
            [
                r.token_usage.prompt_tokens if r.token_usage is not None else None
                for r in run.records
            ]
        ),
        completion_tokens=_compute_count_stats(
            [
                r.token_usage.completion_tokens if r.token_usage is not None else None
                for r in run.records
            ]
        ),
        total_tokens=_compute_count_stats(
            [
                r.token_usage.total_tokens if r.token_usage is not None else None
                for r in run.records
            ]
        ),
        llm_calls=_compute_count_stats([r.llm_calls_used for r in run.records]),
    )

    return EvaluationMetricsReport(
        system_id=run.system_id,
        split=run.split,
        dataset_sha256=run.dataset_sha256,
        corpus_name=run.corpus_name,
        k=effective_k,
        strict_behavior_accuracy=strict_acc,
        binary_answer_vs_abstention_accuracy=binary_acc,
        per_category_behavior=per_cat,
        doc_precision_at_k=_aggregate_metric(
            [m.doc_precision_at_k for m in per_question],
            applicable_mask=has_supporting_mask,
        ),
        doc_recall_at_k=_aggregate_metric(
            [m.doc_recall_at_k for m in per_question],
            applicable_mask=has_supporting_mask,
        ),
        retrieved_evidence_recall=_aggregate_metric(
            [m.retrieved_evidence_recall for m in per_question],
            applicable_mask=has_evidence_mask,
        ),
        retrieved_evidence_coverage=_aggregate_metric(
            [m.retrieved_evidence_coverage for m in per_question],
            applicable_mask=has_evidence_mask,
        ),
        supplied_evidence_recall=_aggregate_metric(
            [m.supplied_evidence_recall for m in per_question],
            applicable_mask=has_evidence_mask,
        ),
        supplied_evidence_coverage=_aggregate_metric(
            [m.supplied_evidence_coverage for m in per_question],
            applicable_mask=has_evidence_mask,
        ),
        citation_validity=_aggregate_metric(
            [m.citation_validity for m in per_question],
            applicable_mask=cit_valid_mask,
        ),
        citation_document_relevance=_aggregate_metric(
            [m.citation_document_relevance for m in per_question],
            applicable_mask=cit_rel_mask,
        ),
        citation_evidence_overlap=_aggregate_metric(
            [m.citation_evidence_overlap for m in per_question],
            applicable_mask=cit_ev_mask,
        ),
        operational=operational,
        per_question=tuple(per_question),
    )
