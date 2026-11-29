"""Strict Pydantic models for the Phase 4A golden evaluation dataset."""

from __future__ import annotations

import re
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.ingestion.models import Domain

DatasetSplit = Literal["dev", "test"]
QuestionCategory = Literal[
    "factual",
    "conceptual",
    "multi_doc",
    "ambiguous",
    "insufficient_context",
    "off_topic",
]
ExpectedBehavior = Literal[
    "answer",
    "insufficient_context",
    "clarify",
    "refuse_off_topic",
]

INGESTED_DOCUMENT_IDS: frozenset[str] = frozenset(
    {
        "k8s-pods",
        "k8s-deployments",
        "k8s-services",
        "k8s-configmaps",
        "k8s-network-policies",
        "ietf-rfc-9293",
        "ietf-rfc-791",
        "ietf-rfc-7348",
        "ietf-rfc-4271",
    }
)

_QUESTION_ID_PATTERN = re.compile(r"^(dev|test)(-v2)?-[0-9]{3}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_question_text(text: str) -> str:
    """Normalize case, punctuation, and whitespace for duplicate detection."""
    lowered = text.lower().strip()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


class EvaluationError(Exception):
    """Base exception for evaluation dataset validation and verification."""


class EvidencePassage(BaseModel):
    """Verbatim source passage with half-open LF-normalized character offsets."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str = Field(min_length=3, max_length=64)
    passage_text: str = Field(min_length=10)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_doc_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("document_id must be a string")
        stripped = value.strip()
        if stripped not in INGESTED_DOCUMENT_IDS:
            raise ValueError(
                f"document_id {stripped!r} is not in the 9 ingested corpus documents"
            )
        return stripped

    @model_validator(mode="after")
    def _validate_offsets(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be strictly greater than char_start")
        expected_len = self.char_end - self.char_start
        if len(self.passage_text) != expected_len:
            raise ValueError(
                f"passage_text length ({len(self.passage_text)}) must equal "
                f"char_end - char_start ({expected_len})"
            )
        return self


class EvaluationQuestion(BaseModel):
    """Single curated evaluation question with expected behavior and evidence."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    question_id: str = Field(pattern=_QUESTION_ID_PATTERN)
    split: DatasetSplit
    question: str = Field(min_length=5, max_length=500)
    domains: tuple[Domain, ...]
    category: QuestionCategory
    expected_behavior: ExpectedBehavior
    reference_answer: str | None = Field(default=None, min_length=5, max_length=2000)
    rationale: str | None = Field(default=None, min_length=5, max_length=1000)
    supporting_document_ids: tuple[str, ...] = ()
    evidence_passages: tuple[EvidencePassage, ...] = ()

    @field_validator("question", "reference_answer", "rationale", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Text field must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Text field must not be empty")
        return stripped

    @field_validator("supporting_document_ids", mode="after")
    @classmethod
    def _validate_supporting_docs(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for doc_id in value:
            if doc_id not in INGESTED_DOCUMENT_IDS:
                raise ValueError(
                    f"supporting_document_id {doc_id!r} is not an ingested document"
                )
        if len(set(value)) != len(value):
            raise ValueError("supporting_document_ids must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _validate_category_and_behavior(self) -> Self:
        if not self.question_id.startswith(f"{self.split}-"):
            raise ValueError(
                f"question_id {self.question_id!r} must start with '{self.split}-'"
            )

        if self.category in ("factual", "conceptual", "multi_doc"):
            if self.expected_behavior != "answer":
                raise ValueError(
                    f"Category {self.category!r} requires expected_behavior='answer'"
                )
            if not self.domains or "intel" in self.domains:
                raise ValueError(
                    "Answerable questions must target kubernetes/networking only"
                )
            if self.reference_answer is None:
                raise ValueError("Answerable questions require reference_answer")
            if not self.supporting_document_ids or not self.evidence_passages:
                raise ValueError(
                    "Answerable questions require supporting_document_ids and "
                    "evidence_passages"
                )
            evidence_docs = {ep.document_id for ep in self.evidence_passages}
            if evidence_docs != set(self.supporting_document_ids):
                raise ValueError(
                    "evidence_passages document_ids must match supporting_document_ids"
                )
            if (
                self.category == "multi_doc"
                and len(set(self.supporting_document_ids)) < 2
            ):
                raise ValueError(
                    "multi_doc questions require at least 2 distinct supporting docs"
                )
            return self

        # Non-answerable categories
        expected_map = {
            "ambiguous": "clarify",
            "insufficient_context": "insufficient_context",
            "off_topic": "refuse_off_topic",
        }
        if self.expected_behavior != expected_map[self.category]:
            raise ValueError(
                f"Category {self.category!r} requires "
                f"expected_behavior={expected_map[self.category]!r}"
            )
        if self.rationale is None:
            raise ValueError(
                f"Non-answerable category {self.category!r} requires rationale"
            )
        if self.reference_answer is not None:
            raise ValueError(
                f"Non-answerable category {self.category!r} must not fabricate "
                "reference_answer"
            )
        if self.supporting_document_ids or self.evidence_passages:
            raise ValueError(
                f"Non-answerable category {self.category!r} must not declare "
                "supporting_document_ids or evidence_passages"
            )
        if self.category == "off_topic" and self.domains:
            raise ValueError("off_topic questions must have empty domains")
        return self


class EvaluationDataset(BaseModel):
    """Top-level golden evaluation dataset split with corpus provenance."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    schema_version: Literal["1.0", "2.0"]
    dataset_version: str | None = Field(default=None, min_length=1, max_length=32)
    authoring_notes: str | None = Field(default=None, min_length=1, max_length=1000)
    corpus_name: Literal["enterprise-agentic-rag-core-v1"]
    manifest_schema_version: Literal["1.0"]
    offset_semantics: Literal["utf8_lf_normalized_half_open"]
    source_hashes_sha256: dict[str, str]
    split: DatasetSplit
    questions: tuple[EvaluationQuestion, ...] = Field(min_length=1)

    @field_validator("source_hashes_sha256")
    @classmethod
    def _validate_source_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        if set(value.keys()) != INGESTED_DOCUMENT_IDS:
            raise ValueError(
                "source_hashes_sha256 must contain exactly the 9 ingested documents"
            )
        for doc_id, digest in value.items():
            if not _SHA256_PATTERN.match(digest):
                raise ValueError(f"Invalid SHA-256 hex digest for {doc_id!r}")
        return value

    @model_validator(mode="after")
    def _validate_split_and_uniqueness(self) -> Self:
        seen_ids: set[str] = set()
        seen_norm_questions: set[str] = set()
        for q in self.questions:
            if q.split != self.split:
                raise ValueError(
                    f"Question {q.question_id!r} split {q.split!r} != {self.split!r}"
                )
            if q.question_id in seen_ids:
                raise ValueError(f"Duplicate question_id: {q.question_id!r}")
            seen_ids.add(q.question_id)

            norm = normalize_question_text(q.question)
            if norm in seen_norm_questions:
                raise ValueError(
                    f"Duplicate normalized question detected: {q.question_id!r}"
                )
            seen_norm_questions.add(norm)
        return self
