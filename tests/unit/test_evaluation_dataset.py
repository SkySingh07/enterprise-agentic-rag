"""Offline unit tests for Phase 4A golden evaluation dataset and verification."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.evaluation import (
    INGESTED_DOCUMENT_IDS,
    EvaluationDataset,
    EvaluationError,
    EvaluationQuestion,
    compute_file_sha256,
    load_evaluation_dataset,
    normalize_question_text,
    verify_cross_split_isolation,
    verify_dataset_evidence,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_DIR = _REPO_ROOT / "data" / "evaluation"
_DEV_PATH = _EVAL_DIR / "dev_questions.json"
_TEST_PATH = _EVAL_DIR / "test_questions.json"
_MANIFEST_PATH = _REPO_ROOT / "data" / "corpus_manifest.json"
_RAW_ROOT = _REPO_ROOT / "data" / "raw"


def test_dev_and_test_datasets_meet_distribution_coverage_and_isolation() -> None:
    """Validate counts, 9-doc coverage, no Intel answers, and split isolation."""
    dev_ds = load_evaluation_dataset(_DEV_PATH)
    test_ds = load_evaluation_dataset(_TEST_PATH)

    assert len(dev_ds.questions) == 15
    assert len(test_ds.questions) == 30

    dev_cats = Counter(q.category for q in dev_ds.questions)
    test_cats = Counter(q.category for q in test_ds.questions)
    assert dev_cats == {
        "factual": 4,
        "conceptual": 3,
        "multi_doc": 2,
        "ambiguous": 2,
        "insufficient_context": 2,
        "off_topic": 2,
    }
    assert test_cats == {
        "factual": 8,
        "conceptual": 6,
        "multi_doc": 4,
        "ambiguous": 3,
        "insufficient_context": 4,
        "off_topic": 5,
    }

    for ds in (dev_ds, test_ds):
        covered_docs = {
            doc_id
            for q in ds.questions
            if q.expected_behavior == "answer"
            for doc_id in q.supporting_document_ids
        }
        assert covered_docs == INGESTED_DOCUMENT_IDS
        for q in ds.questions:
            if q.expected_behavior == "answer":
                assert "intel" not in q.domains

    verify_cross_split_isolation(dev_ds, test_ds)
    assert len(compute_file_sha256(_DEV_PATH)) == 64
    assert len(compute_file_sha256(_TEST_PATH)) == 64


def test_dataset_evidence_matches_local_raw_corpus() -> None:
    """Verify exact source SHA-256 hashes and verbatim evidence slices locally."""
    if not _RAW_ROOT.exists():
        pytest.skip("Local data/raw corpus not present")

    dev_ds = load_evaluation_dataset(_DEV_PATH)
    test_ds = load_evaluation_dataset(_TEST_PATH)
    verify_dataset_evidence(dev_ds, manifest_path=_MANIFEST_PATH, raw_root=_RAW_ROOT)
    verify_dataset_evidence(test_ds, manifest_path=_MANIFEST_PATH, raw_root=_RAW_ROOT)


def test_schema_rejects_invalid_questions_and_cross_split_duplicates(
    tmp_path: Path,
) -> None:
    """Reject extra fields, bad behavior, missing evidence, and duplicate questions."""
    base_hashes = {doc_id: "a" * 64 for doc_id in INGESTED_DOCUMENT_IDS}

    # Extra field forbidden.
    with pytest.raises(ValidationError):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-999",
                "split": "dev",
                "question": "Valid question text?",
                "domains": ["kubernetes"],
                "category": "ambiguous",
                "expected_behavior": "clarify",
                "rationale": "Missing detail.",
                "unexpected_extra": True,
            }
        )

    # Multi-doc with only 1 document rejected.
    with pytest.raises(ValidationError, match="at least 2"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-998",
                "split": "dev",
                "question": "Multi-doc with one doc?",
                "domains": ["kubernetes"],
                "category": "multi_doc",
                "expected_behavior": "answer",
                "reference_answer": "Answer text.",
                "supporting_document_ids": ["k8s-pods"],
                "evidence_passages": [
                    {
                        "document_id": "k8s-pods",
                        "passage_text": "Ten+ chars passage.",
                        "char_start": 0,
                        "char_end": 19,
                    }
                ],
            }
        )

    # Intel answerable question rejected.
    with pytest.raises(ValidationError, match="kubernetes/networking only"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-997",
                "split": "dev",
                "question": "Intel answerable?",
                "domains": ["intel"],
                "category": "factual",
                "expected_behavior": "answer",
                "reference_answer": "Answer text.",
                "supporting_document_ids": ["k8s-pods"],
                "evidence_passages": [
                    {
                        "document_id": "k8s-pods",
                        "passage_text": "Ten+ chars passage.",
                        "char_start": 0,
                        "char_end": 19,
                    }
                ],
            }
        )

    # Normalized duplicate detection across splits.
    assert normalize_question_text("What is a Pod?!") == "what is a pod"
    q_dev: dict[str, Any] = {
        "question_id": "dev-001",
        "split": "dev",
        "question": "What is a Pod?",
        "domains": ["kubernetes"],
        "category": "ambiguous",
        "expected_behavior": "clarify",
        "rationale": "Needs context.",
    }
    q_test = dict(
        q_dev, question_id="test-001", split="test", question="what is a pod?!"
    )
    ds_dev = EvaluationDataset(
        schema_version="1.0",
        corpus_name="enterprise-agentic-rag-core-v1",
        manifest_schema_version="1.0",
        offset_semantics="utf8_lf_normalized_half_open",
        source_hashes_sha256=base_hashes,
        split="dev",
        questions=(EvaluationQuestion.model_validate(q_dev),),
    )
    ds_test = EvaluationDataset(
        schema_version="1.0",
        corpus_name="enterprise-agentic-rag-core-v1",
        manifest_schema_version="1.0",
        offset_semantics="utf8_lf_normalized_half_open",
        source_hashes_sha256=base_hashes,
        split="test",
        questions=(EvaluationQuestion.model_validate(q_test),),
    )
    with pytest.raises(EvaluationError, match="Cross-split duplicate question"):
        verify_cross_split_isolation(ds_dev, ds_test)

    # Duplicate JSON key rejected at load time.
    bad_json = tmp_path / "dup.json"
    bad_json.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(EvaluationError, match="Duplicate JSON object key"):
        load_evaluation_dataset(bad_json)


def test_verify_dataset_evidence_rejects_tampered_passage(tmp_path: Path) -> None:
    """Tampered passage text or hash mismatch is caught by verify_dataset_evidence."""
    if not _RAW_ROOT.exists():
        pytest.skip("Local data/raw corpus not present")

    payload = json.loads(_DEV_PATH.read_text(encoding="utf-8"))
    orig_passage = payload["questions"][0]["evidence_passages"][0]["passage_text"]
    payload["questions"][0]["evidence_passages"][0]["passage_text"] = (
        "X" + orig_passage[1:]
    )
    tampered_path = tmp_path / "tampered_dev.json"
    tampered_path.write_text(json.dumps(payload), encoding="utf-8")

    tampered_ds = load_evaluation_dataset(tampered_path)
    with pytest.raises(EvaluationError, match="evidence mismatch"):
        verify_dataset_evidence(
            tampered_ds, manifest_path=_MANIFEST_PATH, raw_root=_RAW_ROOT
        )


def test_negative_schema_duplicates_offsets_and_hash_mismatch(
    tmp_path: Path,
) -> None:
    """Cover invalid category/behavior, missing fields, duplicates, and hashes."""
    base_hashes = {doc_id: "a" * 64 for doc_id in INGESTED_DOCUMENT_IDS}

    # Invalid category.
    with pytest.raises(ValidationError):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-901",
                "split": "dev",
                "question": "Invalid category test?",
                "domains": ["kubernetes"],
                "category": "unknown_category",
                "expected_behavior": "answer",
            }
        )

    # Inconsistent expected_behavior for factual question.
    with pytest.raises(ValidationError, match="expected_behavior='answer'"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-902",
                "split": "dev",
                "question": "Inconsistent behavior test?",
                "domains": ["kubernetes"],
                "category": "factual",
                "expected_behavior": "clarify",
            }
        )

    # Missing reference_answer / evidence_passages for answerable question.
    with pytest.raises(ValidationError, match="require reference_answer"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-903",
                "split": "dev",
                "question": "Missing reference answer?",
                "domains": ["kubernetes"],
                "category": "factual",
                "expected_behavior": "answer",
                "supporting_document_ids": ["k8s-pods"],
            }
        )

    with pytest.raises(ValidationError, match="evidence_passages"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-904",
                "split": "dev",
                "question": "Missing evidence passages?",
                "domains": ["kubernetes"],
                "category": "factual",
                "expected_behavior": "answer",
                "reference_answer": "Valid answer text.",
                "supporting_document_ids": ["k8s-pods"],
            }
        )

    # Invalid supporting_document_id.
    with pytest.raises(ValidationError, match="not an ingested document"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-905",
                "split": "dev",
                "question": "Invalid supporting doc?",
                "domains": ["kubernetes"],
                "category": "factual",
                "expected_behavior": "answer",
                "reference_answer": "Valid answer text.",
                "supporting_document_ids": ["nonexistent-doc"],
            }
        )

    # Invalid evidence offsets (char_end <= char_start and length mismatch).
    with pytest.raises(ValidationError, match="strictly greater"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-906",
                "split": "dev",
                "question": "Bad offset order?",
                "domains": ["kubernetes"],
                "category": "factual",
                "expected_behavior": "answer",
                "reference_answer": "Valid answer text.",
                "supporting_document_ids": ["k8s-pods"],
                "evidence_passages": [
                    {
                        "document_id": "k8s-pods",
                        "passage_text": "Ten+ chars passage.",
                        "char_start": 10,
                        "char_end": 10,
                    }
                ],
            }
        )

    with pytest.raises(ValidationError, match="passage_text length"):
        EvaluationQuestion.model_validate(
            {
                "question_id": "dev-907",
                "split": "dev",
                "question": "Bad offset length?",
                "domains": ["kubernetes"],
                "category": "factual",
                "expected_behavior": "answer",
                "reference_answer": "Valid answer text.",
                "supporting_document_ids": ["k8s-pods"],
                "evidence_passages": [
                    {
                        "document_id": "k8s-pods",
                        "passage_text": "Ten+ chars passage.",
                        "char_start": 0,
                        "char_end": 5,
                    }
                ],
            }
        )

    # Within-split duplicate question_id and normalized duplicate question.
    q1 = EvaluationQuestion.model_validate(
        {
            "question_id": "dev-001",
            "split": "dev",
            "question": "What is a Pod?",
            "domains": ["kubernetes"],
            "category": "ambiguous",
            "expected_behavior": "clarify",
            "rationale": "Needs context.",
        }
    )
    q1_dup_id = EvaluationQuestion.model_validate(
        {
            "question_id": "dev-001",
            "split": "dev",
            "question": "Different question text?",
            "domains": ["kubernetes"],
            "category": "ambiguous",
            "expected_behavior": "clarify",
            "rationale": "Needs context.",
        }
    )
    with pytest.raises(ValidationError, match="Duplicate question_id"):
        EvaluationDataset(
            schema_version="1.0",
            corpus_name="enterprise-agentic-rag-core-v1",
            manifest_schema_version="1.0",
            offset_semantics="utf8_lf_normalized_half_open",
            source_hashes_sha256=base_hashes,
            split="dev",
            questions=(q1, q1_dup_id),
        )

    q1_dup_text = EvaluationQuestion.model_validate(
        {
            "question_id": "dev-002",
            "split": "dev",
            "question": "  what is a pod?! ",
            "domains": ["kubernetes"],
            "category": "ambiguous",
            "expected_behavior": "clarify",
            "rationale": "Needs context.",
        }
    )
    with pytest.raises(ValidationError, match="Duplicate normalized question"):
        EvaluationDataset(
            schema_version="1.0",
            corpus_name="enterprise-agentic-rag-core-v1",
            manifest_schema_version="1.0",
            offset_semantics="utf8_lf_normalized_half_open",
            source_hashes_sha256=base_hashes,
            split="dev",
            questions=(q1, q1_dup_text),
        )

    if _RAW_ROOT.exists():
        # Source SHA-256 mismatch.
        payload = json.loads(_DEV_PATH.read_text(encoding="utf-8"))
        payload["source_hashes_sha256"]["k8s-pods"] = "0" * 64
        bad_hash_path = tmp_path / "bad_hash.json"
        bad_hash_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(EvaluationError, match="Source SHA-256 mismatch"):
            verify_dataset_evidence(
                load_evaluation_dataset(bad_hash_path),
                manifest_path=_MANIFEST_PATH,
                raw_root=_RAW_ROOT,
            )

        # Out-of-bounds offset.
        payload2 = json.loads(_DEV_PATH.read_text(encoding="utf-8"))
        ep = payload2["questions"][0]["evidence_passages"][0]
        ep["char_start"] = 9_999_999
        ep["char_end"] = 9_999_999 + len(ep["passage_text"])
        oob_path = tmp_path / "oob.json"
        oob_path.write_text(json.dumps(payload2), encoding="utf-8")
        with pytest.raises(EvaluationError, match="out of bounds"):
            verify_dataset_evidence(
                load_evaluation_dataset(oob_path),
                manifest_path=_MANIFEST_PATH,
                raw_root=_RAW_ROOT,
            )
