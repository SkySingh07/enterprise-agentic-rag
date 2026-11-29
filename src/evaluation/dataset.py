"""Offline dataset loading, split isolation, and local evidence verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.evaluation.models import (
    INGESTED_DOCUMENT_IDS,
    EvaluationDataset,
    EvaluationError,
    normalize_question_text,
)
from src.ingestion.discovery import discover_documents


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise EvaluationError(f"Duplicate JSON object key: {key!r}")
        out[key] = val
    return out


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_evaluation_dataset(path: Path) -> EvaluationDataset:
    """Load and strictly validate an evaluation dataset JSON file."""
    raw_text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text, object_pairs_hook=_reject_duplicate_keys)
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(f"Malformed JSON in dataset {path.name}") from exc

    try:
        return EvaluationDataset.model_validate(payload)
    except Exception as exc:
        raise EvaluationError(
            f"Dataset {path.name} failed schema validation: {exc}"
        ) from exc


def verify_cross_split_isolation(
    dev_dataset: EvaluationDataset,
    test_dataset: EvaluationDataset,
) -> None:
    """Verify dev and test splits are disjoint in IDs and normalized questions."""
    if dev_dataset.split != "dev":
        raise EvaluationError("First dataset must have split='dev'")
    if test_dataset.split != "test":
        raise EvaluationError("Second dataset must have split='test'")
    if dev_dataset.source_hashes_sha256 != test_dataset.source_hashes_sha256:
        raise EvaluationError(
            "dev and test datasets record different source_hashes_sha256"
        )

    dev_ids = {q.question_id for q in dev_dataset.questions}
    test_ids = {q.question_id for q in test_dataset.questions}
    overlap_ids = dev_ids & test_ids
    if overlap_ids:
        raise EvaluationError(
            f"Cross-split duplicate question_ids: {sorted(overlap_ids)}"
        )

    dev_norms = {
        normalize_question_text(q.question): q.question_id
        for q in dev_dataset.questions
    }
    for q in test_dataset.questions:
        norm = normalize_question_text(q.question)
        if norm in dev_norms:
            raise EvaluationError(
                f"Cross-split duplicate question between {dev_norms[norm]!r} "
                f"and {q.question_id!r}"
            )


def verify_dataset_evidence(
    dataset: EvaluationDataset,
    *,
    manifest_path: Path,
    raw_root: Path,
) -> None:
    """Verify source hashes and verbatim evidence passages against local raw files."""
    discovery = discover_documents(manifest_path, raw_root)
    docs_by_id = {
        doc.provenance.document_id: doc
        for doc in discovery.documents
        if doc.provenance.document_id in INGESTED_DOCUMENT_IDS
    }
    if set(docs_by_id.keys()) != INGESTED_DOCUMENT_IDS:
        raise EvaluationError("Local corpus is missing one or more ingested documents")

    for doc_id, expected_hash in dataset.source_hashes_sha256.items():
        actual_hash = docs_by_id[doc_id].content_hash_sha256
        if actual_hash != expected_hash:
            raise EvaluationError(
                f"Source SHA-256 mismatch for {doc_id!r}: "
                f"dataset={expected_hash[:12]} != local={actual_hash[:12]}"
            )

    normalized_texts: dict[str, str] = {}
    for doc_id, doc in docs_by_id.items():
        raw_text = doc.resolved_path.read_text(encoding="utf-8")
        normalized_texts[doc_id] = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    for q in dataset.questions:
        for ep in q.evidence_passages:
            doc_text = normalized_texts[ep.document_id]
            if ep.char_end > len(doc_text):
                raise EvaluationError(
                    f"{q.question_id}: offset [{ep.char_start}, {ep.char_end}) "
                    f"out of bounds for {ep.document_id!r}"
                )
            actual_slice = doc_text[ep.char_start : ep.char_end]
            if actual_slice != ep.passage_text:
                raise EvaluationError(
                    f"{q.question_id}: evidence mismatch at "
                    f"[{ep.char_start}, {ep.char_end}) in {ep.document_id!r}"
                )


def validate_category_distribution(
    dataset: EvaluationDataset,
    expected_counts: dict[str, int],
) -> dict[str, int]:
    """Verify dataset category counts match expected distribution."""
    actual: dict[str, int] = {}
    for q in dataset.questions:
        actual[q.category] = actual.get(q.category, 0) + 1
    if actual != expected_counts:
        raise EvaluationError(
            "Category distribution mismatch: "
            f"actual={actual} != expected={expected_counts}"
        )
    return actual


def find_semantic_near_duplicates(
    dataset_a: EvaluationDataset,
    dataset_b: EvaluationDataset | None = None,
    *,
    embed_fn: Any,
    threshold: float = 0.88,
) -> list[tuple[str, str, float]]:
    """Flag potential semantic near-duplicates as review signals."""
    qs_a = list(dataset_a.questions)
    qs_b = list(dataset_b.questions) if dataset_b is not None else qs_a
    if not qs_a or not qs_b:
        return []

    vecs_a = embed_fn([q.question for q in qs_a])
    vecs_b = vecs_a if dataset_b is None else embed_fn([q.question for q in qs_b])

    flagged: list[tuple[str, str, float]] = []
    for i, qa in enumerate(qs_a):
        start_j = i + 1 if dataset_b is None else 0
        for j in range(start_j, len(qs_b)):
            qb = qs_b[j]
            if qa.question_id == qb.question_id:
                continue
            sim = float(sum(x * y for x, y in zip(vecs_a[i], vecs_b[j], strict=True)))
            if sim >= threshold:
                flagged.append((qa.question_id, qb.question_id, round(sim, 4)))
    return flagged
