"""Pydantic models, provenance contracts, and typed errors for Phases 2C–2G.

This module defines immutable contracts and typed exceptions for Phase 2C
discovery/provenance, Phase 2D document parsing, Phase 2E tokenizer-aware
chunking, Phase 2F CPU embeddings, and Phase 2G Pinecone vector storage contracts
(no registry internals). All model validators operate strictly in memory without
filesystem or network I/O.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

Domain = Literal["kubernetes", "intel", "networking"]
SupportedFileType = Literal["md", "txt", "pdf"]
ParserHint = Literal["auto", "local", "llamaparse"]

SUPPORTED_EXTENSION_TO_TYPE: dict[str, SupportedFileType] = {
    ".md": "md",
    ".txt": "txt",
    ".pdf": "pdf",
}

_DOCUMENT_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
_SHA256_HEX_PATTERN = re.compile(r"\A[0-9a-f]{64}\Z")
_COMMIT_HASH_PATTERN = re.compile(r"\A[0-9a-f]{40}\Z")
_INVALID_PATH_CHARS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        # Windows also treats superscript digits 1, 2, 3 as legacy COM/LPT devices
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
    }
)


class IngestionError(Exception):
    """Base exception for all document ingestion pipeline failures."""


class ManifestValidationError(IngestionError):
    """Raised when a corpus manifest is malformed or violates schema/metadata rules."""


class PathSecurityError(IngestionError):
    """Raised on unsafe relative path declarations or filesystem boundary escapes."""


class DiscoveryError(IngestionError):
    """Raised when a target document is missing, empty, unreadable, or modified."""


class ParsingError(IngestionError):
    """Raised when document verification-to-parse, decoding, or parsing fails."""


class ParsingSourceError(ParsingError):
    """Raised when source reads fail (missing, drifted, or oversized file)."""


class ParsingSecurityError(ParsingError):
    """Raised when pre-parse containment, link, or reparse security checks fail."""


class ChunkingError(IngestionError):
    """Raised when tokenizer loading, capability verification, or chunking fails."""


class TokenizerCacheMissError(ChunkingError):
    """Raised when cached offline tokenizer artifacts are genuinely absent."""


class EmbeddingError(IngestionError):
    """Raised when embedding initialization, verification, or inference fails."""


class EmbeddingModelCacheMissError(EmbeddingError):
    """Raised when cached offline embedding model artifacts are absent."""


class VectorStoreError(IngestionError):
    """Raised when Pinecone validation, connection, write, or deletion fails."""

    def __init__(
        self,
        message: str,
        *,
        recovery: VectorOperationRecoveryDetail | None = None,
    ) -> None:
        super().__init__(message)
        self.recovery = recovery


class VectorStoreAuthError(VectorStoreError):
    """Raised when live Pinecone access is unauthorized or credentials are invalid."""


class VectorStorePartialWriteError(VectorStoreError):
    """Raised when one or more batches succeeded before a confirmed later rejection."""


class VectorStoreAmbiguousWriteError(VectorStoreError):
    """Raised when a remote write/delete fails with an uncertain server outcome."""


class VectorStoreVerificationError(VectorStoreError):
    """Raised when bounded fetch verification detects missing or mismatched vectors."""

    def __init__(
        self,
        message: str,
        *,
        missing_ids: tuple[str, ...] = (),
        mismatched_ids: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.missing_ids = missing_ids
        self.mismatched_ids = mismatched_ids


def _reject_bool_int(value: Any, *, field_name: str = "integer field") -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must not be a boolean")
    return value


def _validate_parser_metadata_consistency(
    *,
    parser_name: ParserName,
    file_type: SupportedFileType,
    sdk_version: str | None,
    requested_parser_version: str | None,
    actual_parser_version: str | None,
    parsing_config: ParsingConfigSnapshot,
) -> None:
    if parser_name != parsing_config.parser_name:
        raise ValueError("parser_name must match parsing_config.parser_name")
    if parser_name == "local_text":
        if file_type not in ("md", "txt"):
            raise ValueError("local_text parser only supports md and txt files")
        if sdk_version is not None:
            raise ValueError("local_text document cannot declare sdk_version")
        if requested_parser_version is not None:
            raise ValueError(
                "local_text document cannot declare requested_parser_version"
            )
        if actual_parser_version is None:
            raise ValueError(
                "local_text document must explicitly record actual_parser_version"
            )
    else:
        if file_type != "pdf":
            raise ValueError("llamaparse parser only supports pdf files")
        if requested_parser_version != parsing_config.llamaparse_version:
            raise ValueError(
                "requested_parser_version must match parsing_config.llamaparse_version"
            )


_LLAMAPARSE_VERSION_PATTERN = re.compile(r"\A(latest|\d{4}-\d{2}-\d{2})\Z")


def _validate_portable_relative_path(raw: Any) -> str:
    """Validate raw relative path strings before normalization.

    Rejects non-strings, whitespace padding, leading slashes, UNC paths,
    backslashes, drive letters, Windows alternate data streams (``:``), invalid
    filename characters, trailing spaces/periods, traversal segments, and
    Windows reserved device names (including space-padded stems and superscript
    COM/LPT variants).
    """
    if not isinstance(raw, str):
        raise PydanticCustomError("path_security", "relative_path must be a string")
    if not raw or raw != raw.strip():
        raise PydanticCustomError(
            "path_security",
            "relative_path must be non-empty without leading or trailing spaces",
        )
    if len(raw) > 240:
        raise PydanticCustomError(
            "path_security", "relative_path exceeds maximum length of 240 characters"
        )
    if any(ord(ch) < 32 for ch in raw):
        raise PydanticCustomError(
            "path_security", "relative_path must not contain control characters"
        )
    if "\\" in raw:
        raise PydanticCustomError(
            "path_security", "relative_path must use forward slashes ('/')"
        )
    if raw.startswith("//") or raw.startswith("/"):
        raise PydanticCustomError(
            "path_security", "relative_path must not be an absolute or UNC path"
        )
    if ":" in raw:
        raise PydanticCustomError(
            "path_security",
            "relative_path must not contain drive prefixes or alternate data streams",
        )
    if any(ch in _INVALID_PATH_CHARS for ch in raw):
        raise PydanticCustomError(
            "path_security", "relative_path contains invalid filename characters"
        )

    segments = raw.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise PydanticCustomError(
            "path_security",
            "relative_path must not contain empty, '.', or '..' segments",
        )

    for seg in segments:
        if seg.endswith(" ") or seg.endswith("."):
            raise PydanticCustomError(
                "path_security",
                "path segments must not end with spaces or periods",
            )
        stem = seg.split(".", 1)[0].rstrip(" ").upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise PydanticCustomError(
                "path_security",
                "path segment uses a reserved operating system device name",
            )

    return raw


class ManifestEntry(BaseModel):
    """Curator-supplied provenance record for one authoritative corpus document.

    Parser compatibility rules (enforced here as metadata invariants; parsing
    itself is deferred to Phase 2D):
        - ``"local"`` requires ``md`` or ``txt`` files.
        - ``"llamaparse"`` requires ``pdf`` files.
        - ``"auto"`` is valid for all supported file types.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str = Field(
        min_length=3,
        max_length=64,
        description="Stable logical document identifier independent of content.",
    )
    domain: Domain = Field(
        description="Primary technical domain for namespace routing.",
    )
    title: str = Field(
        min_length=1,
        max_length=256,
        description="Human-readable official document title.",
    )
    source_url: AnyHttpUrl = Field(
        description=(
            "Authoritative HTTP/HTTPS provenance URL (validated syntactically only; "
            "neither contacted nor treated as proof of authenticity or licensing)."
        ),
    )
    relative_path: str = Field(
        description="Portable POSIX relative path under the raw corpus directory.",
    )
    file_type: SupportedFileType | None = Field(
        default=None,
        description="Optional explicit file type; must match relative_path extension.",
    )
    source_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional upstream release, revision, or RFC identifier.",
    )
    publication_date: date | None = Field(
        default=None,
        description="Optional upstream publication or revision date.",
    )
    license_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional declared document license identifier.",
    )
    supersedes: tuple[Annotated[str, Field(min_length=1, max_length=64)], ...] = Field(
        default=(),
        max_length=20,
        description="Optional list of superseded document/standard identifiers.",
    )
    parser_hint: ParserHint = Field(
        default="auto",
        description="Preferred Phase 2D parser strategy.",
    )

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_document_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("document_id must be a string")
        stripped = value.strip()
        if not _DOCUMENT_ID_PATTERN.match(stripped):
            raise ValueError("document_id must match ^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
        return stripped

    @field_validator("title", "source_version", "license_name", mode="before")
    @classmethod
    def _strip_text_fields(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("textual metadata field must be a string")
        return value.strip()

    @field_validator("supersedes", mode="before")
    @classmethod
    def _strip_supersedes(cls, value: Any) -> Any:
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(
                item.strip() if isinstance(item, str) else item for item in value
            )
        return value

    @field_validator("source_url", mode="before")
    @classmethod
    def _validate_source_url(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ValueError("source_url must be an HTTP/HTTPS URL string")
        stripped = value.strip()
        if not stripped or len(stripped) > 2048 or any(ch.isspace() for ch in stripped):
            raise ValueError("source_url must be a non-empty URL without whitespace")
        parsed = urlsplit(stripped)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError("source_url scheme must be http or https")
        if not parsed.hostname:
            raise ValueError("source_url must include a valid host")
        if (
            parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
        ):
            raise ValueError("source_url must not contain embedded credentials")
        return stripped

    @field_validator("relative_path", mode="before")
    @classmethod
    def _validate_relative_path(cls, value: Any) -> str:
        return _validate_portable_relative_path(value)

    @field_validator("publication_date", mode="before")
    @classmethod
    def _reject_bool_for_date(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("publication_date cannot be a boolean")
        return value

    @model_validator(mode="after")
    def _validate_extension_and_domain_rules(self) -> Self:
        posix_path = PurePosixPath(self.relative_path)
        ext = posix_path.suffix.lower()
        derived_type = SUPPORTED_EXTENSION_TO_TYPE.get(ext)
        if derived_type is None:
            raise ValueError(
                "Unsupported file extension; allowed extensions are .md, .txt, .pdf"
            )

        if self.file_type is not None and self.file_type != derived_type:
            raise ValueError(
                f"Declared file_type {self.file_type!r} "
                "does not match relative_path extension"
            )

        if self.parser_hint == "local" and derived_type == "pdf":
            raise ValueError("parser_hint='local' is incompatible with pdf files")
        if self.parser_hint == "llamaparse" and derived_type != "pdf":
            raise ValueError("parser_hint='llamaparse' is only supported for pdf files")

        if posix_path.parts[0] != self.domain:
            raise ValueError(
                f"relative_path top-level directory must match domain {self.domain!r}"
            )

        return self


class CorpusManifest(BaseModel):
    """Top-level manifest declaring authoritative documents for discovery."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    schema_version: Literal["1.0"] = Field(
        description="Explicit manifest schema version (must be '1.0').",
    )
    corpus_name: str = Field(
        min_length=1,
        max_length=128,
        description="Human-readable corpus identifier.",
    )
    description: str | None = Field(
        default=None,
        min_length=1,
        max_length=1000,
        description="Optional corpus overview.",
    )
    documents: tuple[ManifestEntry, ...] = Field(
        min_length=1,
        description="Non-empty list of curated source document entries.",
    )

    @field_validator("corpus_name", "description", mode="before")
    @classmethod
    def _strip_manifest_text(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("manifest textual field must be a string")
        return value.strip()

    @model_validator(mode="after")
    def _validate_uniqueness(self) -> Self:
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()

        for entry in self.documents:
            if entry.document_id in seen_ids:
                raise ValueError("Duplicate document_id detected in manifest")
            seen_ids.add(entry.document_id)

            normalized_path = entry.relative_path.casefold()
            if normalized_path in seen_paths:
                raise ValueError("Duplicate relative_path detected in manifest")
            seen_paths.add(normalized_path)

        return self


class DiscoveredDocument(BaseModel):
    """Runtime-verified local document ready for future parsing (Phase 2D)."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    provenance: ManifestEntry
    resolved_path: Path
    portable_relative_path: str
    file_type: SupportedFileType
    content_hash_sha256: str = Field(pattern=_SHA256_HEX_PATTERN)
    file_size_bytes: int = Field(ge=1)
    discovered_at: datetime

    @field_validator("resolved_path")
    @classmethod
    def _require_absolute_resolved_path(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("resolved_path must be an absolute path")
        return value

    @field_validator("discovered_at")
    @classmethod
    def _normalize_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("discovered_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_provenance_consistency(self) -> Self:
        if self.portable_relative_path != self.provenance.relative_path:
            raise ValueError(
                "portable_relative_path must match provenance.relative_path"
            )
        ext = PurePosixPath(self.provenance.relative_path).suffix.lower()
        derived_type = SUPPORTED_EXTENSION_TO_TYPE.get(ext)
        if derived_type is None or self.file_type != derived_type:
            raise ValueError(
                "file_type must match supported extension derived from provenance"
            )
        return self


class DiscoveryResult(BaseModel):
    """Deterministic output of manifest-driven local corpus discovery."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    manifest_schema_version: Literal["1.0"]
    corpus_name: str
    raw_root: Path
    documents: tuple[DiscoveredDocument, ...]
    unlisted_files: tuple[str, ...] = ()

    @field_validator("raw_root")
    @classmethod
    def _require_absolute_raw_root(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("raw_root must be an absolute path")
        return value


ParserName = Literal["local_text", "llamaparse"]
LlamaParseTier = Literal["fast", "cost_effective", "agentic", "agentic_plus"]


class ParsingConfigSnapshot(BaseModel):
    """Immutable snapshot of parsing settings relevant to future fingerprints."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    parser_name: ParserName
    llamaparse_tier: LlamaParseTier | None = None
    llamaparse_version: str | None = None
    encoding: Literal["utf-8"] | None = None
    newline_normalization: Literal["lf"] = "lf"

    @field_validator("llamaparse_version", mode="before")
    @classmethod
    def _validate_llamaparse_version(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("llamaparse_version must be a string when set")
        stripped = value.strip()
        if not _LLAMAPARSE_VERSION_PATTERN.match(stripped):
            raise ValueError(
                "llamaparse_version must be 'latest' or YYYY-MM-DD formatted"
            )
        return stripped

    @model_validator(mode="after")
    def _validate_parser_specific_fields(self) -> Self:
        if self.parser_name == "local_text":
            if self.encoding != "utf-8":
                raise ValueError(
                    "local_text parsing config must explicitly record encoding='utf-8'"
                )
            if self.llamaparse_tier is not None or self.llamaparse_version is not None:
                raise ValueError(
                    "local_text parsing config cannot define llamaparse settings"
                )
        else:
            if self.encoding is not None:
                raise ValueError(
                    "llamaparse parsing config must not declare local encoding"
                )
            if self.llamaparse_tier is None or self.llamaparse_version is None:
                raise ValueError(
                    "llamaparse parsing config requires both llamaparse_tier and "
                    "llamaparse_version"
                )
        return self


class ParsedSegment(BaseModel):
    """Immutable extracted text unit produced during Phase 2D parsing.

    ``page_number`` uses 1-based indexing when supplied by the parser (such as
    PDF pages) and remains ``None`` when unavailable (such as native Markdown or
    plain-text files).
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    segment_index: int = Field(ge=0)
    text: str
    page_number: int | None = Field(default=None, ge=1)

    @field_validator("segment_index", "page_number", mode="before")
    @classmethod
    def _reject_booleans(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Numeric segment fields must not be booleans")
        return value

    @field_validator("text")
    @classmethod
    def _require_non_blank_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("ParsedSegment text must be non-empty and non-whitespace")
        return value


class ParsedDocument(BaseModel):
    """Immutable parsed representation of a verified discovered document."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str
    provenance: ManifestEntry
    file_type: SupportedFileType
    content_hash_sha256: str
    file_size_bytes: int = Field(gt=0)
    parser_name: ParserName
    sdk_version: str | None = Field(default=None, min_length=1, max_length=128)
    requested_parser_version: str | None = Field(
        default=None, min_length=1, max_length=64
    )
    actual_parser_version: str | None = Field(
        default=None, min_length=1, max_length=128
    )
    parsing_config: ParsingConfigSnapshot
    segments: tuple[ParsedSegment, ...] = Field(min_length=1)
    parsed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_doc_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("document_id must be a string")
        stripped = value.strip()
        if not _DOCUMENT_ID_PATTERN.match(stripped):
            raise ValueError("document_id must match ^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
        return stripped

    @field_validator("content_hash_sha256", mode="before")
    @classmethod
    def _validate_sha256(cls, value: Any) -> str:
        if not isinstance(value, str) or not _SHA256_HEX_PATTERN.fullmatch(value):
            raise ValueError(
                "content_hash_sha256 must be a 64-character lowercase hex digest"
            )
        return value

    @field_validator("file_size_bytes", mode="before")
    @classmethod
    def _reject_bool_file_size(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("file_size_bytes must be an integer")
        return value

    @field_validator(
        "sdk_version",
        "requested_parser_version",
        "actual_parser_version",
        mode="before",
    )
    @classmethod
    def _strip_optional_version_fields(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("parser version metadata field must be a string when set")
        stripped = value.strip()
        if not stripped:
            raise ValueError("parser version metadata field must not be blank")
        return stripped

    @field_validator("parsed_at")
    @classmethod
    def _normalize_parsed_at_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("parsed_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_parsed_consistency(self) -> Self:
        if self.document_id != self.provenance.document_id:
            raise ValueError("document_id must match provenance.document_id")

        ext = PurePosixPath(self.provenance.relative_path).suffix.lower()
        derived_type = SUPPORTED_EXTENSION_TO_TYPE.get(ext)
        if derived_type is None or self.file_type != derived_type:
            raise ValueError(
                "file_type must match supported extension derived from provenance"
            )

        _validate_parser_metadata_consistency(
            parser_name=self.parser_name,
            file_type=self.file_type,
            sdk_version=self.sdk_version,
            requested_parser_version=self.requested_parser_version,
            actual_parser_version=self.actual_parser_version,
            parsing_config=self.parsing_config,
        )

        previous_page: int | None = None
        for expected_idx, segment in enumerate(self.segments):
            if segment.segment_index != expected_idx:
                raise ValueError(
                    "segments must have sequential 0-based segment_index values"
                )
            if self.parser_name == "local_text" and segment.page_number is not None:
                raise ValueError(
                    "local_text parser segments must not define fabricated page_number"
                )
            if segment.page_number is not None:
                if previous_page is not None and segment.page_number <= previous_page:
                    raise ValueError(
                        "segment page_number values must be unique and strictly "
                        "increasing"
                    )
                previous_page = segment.page_number

        return self

    @property
    def full_text(self) -> str:
        """Return full extracted document text derived from immutable segments."""
        return "\n\n".join(segment.text for segment in self.segments)


ChunkingAlgorithmName = Literal["token_sliding_window"]


class ChunkingConfigSnapshot(BaseModel):
    """Immutable snapshot of tokenizer-aware chunking configuration."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    algorithm_name: ChunkingAlgorithmName = "token_sliding_window"
    algorithm_version: str = Field(default="1.0", min_length=1, max_length=64)
    tokenizer_model_name: str = Field(min_length=1, max_length=200)
    tokenizer_revision: str | None = Field(default=None, min_length=1, max_length=128)
    transformers_version: str | None = Field(default=None, min_length=1, max_length=64)
    tokenizers_version: str | None = Field(default=None, min_length=1, max_length=64)
    chunk_size_tokens: StrictInt = Field(ge=1)
    chunk_overlap_tokens: StrictInt = Field(ge=0)
    max_sequence_length: StrictInt = Field(ge=3)
    special_token_count: StrictInt = Field(ge=0)
    input_prefix: str = ""
    prefix_token_count: StrictInt = Field(default=0, ge=0)

    @field_validator(
        "algorithm_version",
        "tokenizer_model_name",
        mode="before",
    )
    @classmethod
    def _strip_required_strings(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Configuration string field must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Configuration string field must not be blank")
        return stripped

    @field_validator(
        "tokenizer_revision",
        "transformers_version",
        "tokenizers_version",
        mode="before",
    )
    @classmethod
    def _strip_optional_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Optional configuration metadata field must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Optional configuration metadata field must not be blank")
        return stripped

    @field_validator(
        "chunk_size_tokens",
        "chunk_overlap_tokens",
        "max_sequence_length",
        "special_token_count",
        "prefix_token_count",
        mode="before",
    )
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="ChunkingConfigSnapshot integer")

    @model_validator(mode="after")
    def _validate_token_budget_invariants(self) -> Self:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be strictly less than chunk_size_tokens"
            )
        total_conservative = (
            self.chunk_size_tokens + self.special_token_count + self.prefix_token_count
        )
        if total_conservative > self.max_sequence_length:
            raise ValueError(
                "chunk_size_tokens + special_token_count + prefix_token_count "
                "exceeds max_sequence_length"
            )
        return self


class DocumentChunk(BaseModel):
    """Immutable chunk preserving exact source slice, provenance, and token counts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str
    provenance: ManifestEntry
    content_hash_sha256: str
    chunk_index: StrictInt = Field(ge=0)
    segment_index: StrictInt = Field(ge=0)
    page_number: StrictInt | None = Field(default=None, ge=1)
    char_start: StrictInt = Field(ge=0)
    char_end: StrictInt = Field(gt=0)
    text: str
    payload_token_count: StrictInt = Field(ge=1)
    input_token_count: StrictInt = Field(ge=1)

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_doc_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("document_id must be a string")
        stripped = value.strip()
        if not _DOCUMENT_ID_PATTERN.match(stripped):
            raise ValueError("document_id must match ^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
        return stripped

    @field_validator("content_hash_sha256", mode="before")
    @classmethod
    def _validate_sha256(cls, value: Any) -> str:
        if not isinstance(value, str) or not _SHA256_HEX_PATTERN.fullmatch(value):
            raise ValueError(
                "content_hash_sha256 must be a 64-character lowercase hex digest"
            )
        return value

    @field_validator(
        "chunk_index",
        "segment_index",
        "page_number",
        "char_start",
        "char_end",
        "payload_token_count",
        "input_token_count",
        mode="before",
    )
    @classmethod
    def _reject_bool_fields(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="DocumentChunk integer field")

    @field_validator("text")
    @classmethod
    def _require_non_blank_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("DocumentChunk text must be non-empty and non-whitespace")
        return value

    @model_validator(mode="after")
    def _validate_chunk_consistency(self) -> Self:
        if self.document_id != self.provenance.document_id:
            raise ValueError("document_id must match provenance.document_id")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be strictly greater than char_start")
        expected_len = self.char_end - self.char_start
        if len(self.text) != expected_len:
            raise ValueError(
                "text length must match half-open slice length (char_end - char_start)"
            )
        return self


def _validate_chunk_sequence_consistency(
    chunks: tuple[DocumentChunk, ...],
    *,
    document_id: str,
    provenance: ManifestEntry,
    content_hash_sha256: str,
    parser_name: ParserName,
    chunking_config: ChunkingConfigSnapshot,
) -> None:
    """Verify ordering, provenance, page rules, and budgets across chunk sequences."""
    prev_seg_index: int | None = None
    prev_seg_page: int | None = None
    current_seg_page: int | None = None
    prev_char_start: int = -1
    prev_char_end: int = -1

    for expected_idx, chunk in enumerate(chunks):
        if chunk.chunk_index != expected_idx:
            raise ValueError("chunks must have sequential 0-based chunk_index values")
        if chunk.document_id != document_id:
            raise ValueError("chunk document_id must match document")
        if chunk.provenance != provenance:
            raise ValueError("chunk provenance must match document")
        if chunk.content_hash_sha256 != content_hash_sha256:
            raise ValueError("chunk content_hash_sha256 must match document")
        if chunk.payload_token_count > chunking_config.chunk_size_tokens:
            raise ValueError("chunk payload_token_count exceeds chunk_size_tokens")
        if chunk.input_token_count > chunking_config.max_sequence_length:
            raise ValueError("chunk input_token_count exceeds max_sequence_length")

        if parser_name == "local_text" and chunk.page_number is not None:
            raise ValueError("local_text document chunks must not declare page_number")
        if parser_name == "llamaparse" and chunk.page_number is None:
            raise ValueError(
                "llamaparse document chunks must declare a positive page_number"
            )

        if prev_seg_index is None:
            if chunk.segment_index != 0:
                raise ValueError("chunks must start at contiguous segment_index 0")
            prev_seg_index = 0
            if chunk.page_number is not None:
                prev_seg_page = chunk.page_number
            current_seg_page = chunk.page_number
            prev_char_start = chunk.char_start
            prev_char_end = chunk.char_end
        elif chunk.segment_index == prev_seg_index + 1:
            if chunk.page_number is not None:
                if prev_seg_page is not None and chunk.page_number <= prev_seg_page:
                    raise ValueError(
                        "chunk page_number values must strictly increase across "
                        "segments"
                    )
                prev_seg_page = chunk.page_number
            prev_seg_index = chunk.segment_index
            current_seg_page = chunk.page_number
            prev_char_start = chunk.char_start
            prev_char_end = chunk.char_end
        elif chunk.segment_index == prev_seg_index:
            if chunk.page_number != current_seg_page:
                raise ValueError(
                    "chunks from the same segment must share the same page_number"
                )
            if chunk.char_start <= prev_char_start or chunk.char_end <= prev_char_end:
                raise ValueError(
                    "chunks within a segment must advance strictly in "
                    "character coverage"
                )
            prev_char_start = chunk.char_start
            prev_char_end = chunk.char_end
        else:
            raise ValueError(
                "chunk segment_index values must be contiguous and zero-based"
            )


class ChunkedDocument(BaseModel):
    """Immutable sequence of token-bounded chunks produced from a ParsedDocument."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str
    provenance: ManifestEntry
    file_type: SupportedFileType
    content_hash_sha256: str
    file_size_bytes: StrictInt = Field(gt=0)
    parser_name: ParserName
    sdk_version: str | None = Field(default=None, min_length=1, max_length=128)
    requested_parser_version: str | None = Field(
        default=None, min_length=1, max_length=64
    )
    actual_parser_version: str | None = Field(
        default=None, min_length=1, max_length=128
    )
    parsing_config: ParsingConfigSnapshot
    chunking_config: ChunkingConfigSnapshot
    chunks: tuple[DocumentChunk, ...] = Field(min_length=1)
    chunked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_doc_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("document_id must be a string")
        stripped = value.strip()
        if not _DOCUMENT_ID_PATTERN.match(stripped):
            raise ValueError("document_id must match ^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
        return stripped

    @field_validator("content_hash_sha256", mode="before")
    @classmethod
    def _validate_sha256(cls, value: Any) -> str:
        if not isinstance(value, str) or not _SHA256_HEX_PATTERN.fullmatch(value):
            raise ValueError(
                "content_hash_sha256 must be a 64-character lowercase hex digest"
            )
        return value

    @field_validator("file_size_bytes", mode="before")
    @classmethod
    def _reject_bool_file_size(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="file_size_bytes")

    @field_validator(
        "sdk_version",
        "requested_parser_version",
        "actual_parser_version",
        mode="before",
    )
    @classmethod
    def _strip_optional_parser_versions(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("parser version metadata field must be a string when set")
        stripped = value.strip()
        if not stripped:
            raise ValueError("parser version metadata field must not be blank")
        return stripped

    @field_validator("chunked_at")
    @classmethod
    def _normalize_chunked_at_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("chunked_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_chunked_document_consistency(self) -> Self:
        if self.document_id != self.provenance.document_id:
            raise ValueError("document_id must match provenance.document_id")

        ext = PurePosixPath(self.provenance.relative_path).suffix.lower()
        derived_type = SUPPORTED_EXTENSION_TO_TYPE.get(ext)
        if derived_type is None or self.file_type != derived_type:
            raise ValueError(
                "file_type must match supported extension derived from provenance"
            )

        _validate_parser_metadata_consistency(
            parser_name=self.parser_name,
            file_type=self.file_type,
            sdk_version=self.sdk_version,
            requested_parser_version=self.requested_parser_version,
            actual_parser_version=self.actual_parser_version,
            parsing_config=self.parsing_config,
        )
        _validate_chunk_sequence_consistency(
            self.chunks,
            document_id=self.document_id,
            provenance=self.provenance,
            content_hash_sha256=self.content_hash_sha256,
            parser_name=self.parser_name,
            chunking_config=self.chunking_config,
        )
        return self


EmbeddingNormalizationStrategy = Literal["l2"]


class EmbeddingConfigSnapshot(BaseModel):
    """Immutable snapshot of embedding model identity, precision, and normalization."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    model_name: str = Field(min_length=1, max_length=200)
    model_revision: str | None = Field(default=None, min_length=1, max_length=128)
    revision_verified: StrictBool = False
    embedding_dimension: StrictInt = Field(ge=1)
    max_sequence_length: StrictInt = Field(ge=3)
    device: Literal["cpu"] = "cpu"
    batch_size: StrictInt = Field(ge=1, le=256)
    normalization: EmbeddingNormalizationStrategy = "l2"
    normalization_algorithm_version: str = Field(
        default="l2-hypot-v1", min_length=1, max_length=64
    )
    normalization_tolerance: float = 1e-4
    min_vector_norm: float = 1e-12
    has_architectural_normalize: StrictBool = False
    parameter_dtype: str | None = Field(default=None, min_length=1, max_length=64)
    requested_output_precision: Literal["float32"] = "float32"
    observed_output_dtype: str | None = Field(default=None, min_length=1, max_length=64)
    sentence_transformers_version: str | None = Field(
        default=None, min_length=1, max_length=64
    )
    torch_version: str | None = Field(default=None, min_length=1, max_length=64)
    transformers_version: str | None = Field(default=None, min_length=1, max_length=64)
    tokenizers_version: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("model_name", "normalization_algorithm_version", mode="before")
    @classmethod
    def _strip_required_embed_strings(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Embedding configuration string must be non-empty")
        return value.strip()

    @field_validator(
        "model_revision",
        "parameter_dtype",
        "observed_output_dtype",
        "sentence_transformers_version",
        "torch_version",
        "transformers_version",
        "tokenizers_version",
        mode="before",
    )
    @classmethod
    def _strip_optional_embed_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Optional embedding metadata field must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Optional embedding metadata field must not be blank")
        return stripped

    @field_validator("normalization_tolerance", "min_vector_norm", mode="before")
    @classmethod
    def _validate_positive_finite_float(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Tolerance/threshold must be a finite float or int")
        as_float = float(value)
        if not math.isfinite(as_float) or as_float <= 0.0:
            raise ValueError("Tolerance/threshold must be finite and > 0")
        return as_float

    @model_validator(mode="after")
    def _validate_tolerance_and_revision_flags(self) -> Self:
        if self.normalization_tolerance > 1e-2:
            raise ValueError("normalization_tolerance must not exceed 1e-2")
        if self.min_vector_norm > 1e-4:
            raise ValueError("min_vector_norm must not exceed 1e-4")
        if self.revision_verified and (
            self.model_revision is None
            or not _COMMIT_HASH_PATTERN.fullmatch(self.model_revision)
        ):
            raise ValueError(
                "revision_verified requires model_revision to be a lowercase "
                "40-character hexadecimal commit SHA"
            )
        return self


class EmbeddedChunk(BaseModel):
    """Immutable chunk paired with its validated, L2-normalized dense vector."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    chunk: DocumentChunk
    embedding: tuple[float, ...] = Field(min_length=1)

    @field_validator("embedding", mode="before")
    @classmethod
    def _validate_strict_finite_vector(cls, value: Any) -> tuple[float, ...]:
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
            raise ValueError("embedding must be an iterable sequence of numbers")
        cleaned: list[float] = []
        for coord in value:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise ValueError(
                    "embedding coordinates must be strict ints or floats (no bool/str)"
                )
            as_float = float(coord)
            if not math.isfinite(as_float):
                raise ValueError("embedding coordinates must be finite")
            cleaned.append(as_float)
        if not cleaned:
            raise ValueError("embedding vector must be non-empty")
        return tuple(cleaned)

    @model_validator(mode="after")
    def _require_nonzero_finite_norm(self) -> Self:
        norm = math.hypot(*self.embedding)
        if not math.isfinite(norm) or norm <= 0.0:
            raise ValueError("embedding vector must have a finite, positive L2 norm")
        return self


class EmbeddedDocument(BaseModel):
    """Immutable embedded representation preserving full ingestion provenance."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str
    provenance: ManifestEntry
    file_type: SupportedFileType
    content_hash_sha256: str
    file_size_bytes: StrictInt = Field(gt=0)
    parser_name: ParserName
    sdk_version: str | None = Field(default=None, min_length=1, max_length=128)
    requested_parser_version: str | None = Field(
        default=None, min_length=1, max_length=64
    )
    actual_parser_version: str | None = Field(
        default=None, min_length=1, max_length=128
    )
    parsing_config: ParsingConfigSnapshot
    chunking_config: ChunkingConfigSnapshot
    embedding_config: EmbeddingConfigSnapshot
    chunks: tuple[EmbeddedChunk, ...] = Field(min_length=1)
    embedded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_doc_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("document_id must be a string")
        stripped = value.strip()
        if not _DOCUMENT_ID_PATTERN.match(stripped):
            raise ValueError("document_id must match ^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
        return stripped

    @field_validator("content_hash_sha256", mode="before")
    @classmethod
    def _validate_sha256(cls, value: Any) -> str:
        if not isinstance(value, str) or not _SHA256_HEX_PATTERN.fullmatch(value):
            raise ValueError(
                "content_hash_sha256 must be a 64-character lowercase hex digest"
            )
        return value

    @field_validator(
        "sdk_version",
        "requested_parser_version",
        "actual_parser_version",
        mode="before",
    )
    @classmethod
    def _strip_optional_parser_versions(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("parser version metadata field must be a string when set")
        stripped = value.strip()
        if not stripped:
            raise ValueError("parser version metadata field must not be blank")
        return stripped

    @field_validator("embedded_at")
    @classmethod
    def _normalize_embedded_at_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("embedded_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_embedded_document_consistency(self) -> Self:
        if self.document_id != self.provenance.document_id:
            raise ValueError("document_id must match provenance.document_id")

        ext = PurePosixPath(self.provenance.relative_path).suffix.lower()
        derived_type = SUPPORTED_EXTENSION_TO_TYPE.get(ext)
        if derived_type is None or self.file_type != derived_type:
            raise ValueError(
                "file_type must match supported extension derived from provenance"
            )

        _validate_parser_metadata_consistency(
            parser_name=self.parser_name,
            file_type=self.file_type,
            sdk_version=self.sdk_version,
            requested_parser_version=self.requested_parser_version,
            actual_parser_version=self.actual_parser_version,
            parsing_config=self.parsing_config,
        )

        if (
            self.chunking_config.tokenizer_model_name
            != self.embedding_config.model_name
        ):
            raise ValueError(
                "chunking_config.tokenizer_model_name must match "
                "embedding_config.model_name"
            )
        if (
            self.chunking_config.max_sequence_length
            != self.embedding_config.max_sequence_length
        ):
            raise ValueError(
                "chunking_config.max_sequence_length must match "
                "embedding_config.max_sequence_length"
            )

        tok_rev = self.chunking_config.tokenizer_revision
        emb_rev = self.embedding_config.model_revision
        if (tok_rev is not None or emb_rev is not None) and (
            tok_rev is None or emb_rev is None or tok_rev != emb_rev
        ):
            raise ValueError(
                "chunking tokenizer_revision and embedding model_revision "
                "must match when either is known"
            )

        doc_chunks = tuple(ec.chunk for ec in self.chunks)
        _validate_chunk_sequence_consistency(
            doc_chunks,
            document_id=self.document_id,
            provenance=self.provenance,
            content_hash_sha256=self.content_hash_sha256,
            parser_name=self.parser_name,
            chunking_config=self.chunking_config,
        )

        expected_dim = self.embedding_config.embedding_dimension
        min_norm = self.embedding_config.min_vector_norm
        tol = self.embedding_config.normalization_tolerance
        for ec in self.chunks:
            if len(ec.embedding) != expected_dim:
                raise ValueError(
                    "embedding vector length must match embedding_dimension"
                )
            norm = math.hypot(*ec.embedding)
            if not math.isfinite(norm) or norm < min_norm:
                raise ValueError("embedding vector norm is zero or sub-minimum")
            if abs(norm - 1.0) > tol:
                raise ValueError(
                    "embedding vector L2 norm deviates outside normalization tolerance"
                )

        return self


_VECTOR_ID_MAX_LEN = 512
_NAMESPACE_MAX_LEN = 512
_SAFE_JS_INT_MIN = -(2**53 - 1)
_SAFE_JS_INT_MAX = 2**53 - 1
_PINECONE_METADATA_MAX_KEY_BYTES = 64
_PINECONE_METADATA_MAX_BYTES = 40_960
_PINECONE_MAX_BATCH_RECORDS = 1000
_PINECONE_MAX_REQUEST_BYTES = 1_800_000
_VECTOR_NORM_TOLERANCE = 1e-4

_REQUIRED_VECTOR_METADATA_KEYS = frozenset(
    {
        "document_id",
        "domain",
        "title",
        "source_url",
        "content_hash_sha256",
        "ingestion_fingerprint",
        "chunk_index",
        "segment_index",
        "char_start",
        "char_end",
        "text",
        "embedding_model_name",
    }
)
_OPTIONAL_VECTOR_METADATA_KEYS = frozenset(
    {"source_version", "page_number", "embedding_model_revision"}
)
_EXACT_INT_METADATA_KEYS = frozenset(
    {"chunk_index", "segment_index", "char_start", "char_end", "page_number"}
)

MetadataScalar = str | int | float | bool | tuple[str, ...]


def _serialize_immutable_metadata(
    mapping: MappingProxyType[str, Any],
) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in mapping.items()}


ImmutableMetadata = Annotated[
    MappingProxyType[str, MetadataScalar],
    PlainSerializer(_serialize_immutable_metadata, return_type=dict[str, Any]),
]


def _validate_ascii_identifier(value: Any, *, max_len: int, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{field_name} must be non-empty without outer whitespace")
    if len(value) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length of {max_len}")
    if not value.isascii() or "\x00" in value:
        raise ValueError(f"{field_name} must contain safe printable ASCII characters")
    return value


def _validate_https_index_host(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("index_host must be a non-empty string")
    candidate = value.strip()
    if any(ch.isspace() or ord(ch) < 32 for ch in candidate):
        raise ValueError("index_host contains unsafe whitespace or control characters")
    parsed = urlsplit(candidate)
    if parsed.scheme != "https":
        raise ValueError("index_host must use https scheme")
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("index_host must include host without embedded credentials")
    if "@" in parsed.netloc:
        raise ValueError("index_host must not contain userinfo '@' delimiter")
    if parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        raise ValueError("index_host must not include path, query, or fragment")
    port_suffix = f":{parsed.port}" if parsed.port is not None else ""
    return f"https://{parsed.hostname}{port_suffix}"


def _validate_unique_vector_id_tuple(
    values: Any, *, field_name: str
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ValueError(f"{field_name} must be a sequence of vector IDs")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        vid = _validate_ascii_identifier(
            item, max_len=_VECTOR_ID_MAX_LEN, field_name=field_name
        )
        if vid in seen:
            raise ValueError(f"Duplicate vector_id detected in {field_name}")
        seen.add(vid)
        cleaned.append(vid)
    return tuple(cleaned)


VectorFailureClassification = Literal[
    "confirmed_rejection",
    "ambiguous_transport",
    "ambiguous_response",
    "deadline_before_submit",
    "late_confirmed_deadline",
    "post_confirmation_error",
    "auth_rejected",
]


class VectorOperationRecoveryDetail(BaseModel):
    """Structured non-sensitive state for partial/ambiguous write or delete failures."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    operation: Literal["upsert", "delete"]
    index_name: str = Field(min_length=1, max_length=45, pattern=r"^[a-z0-9-]+$")
    index_host: str
    namespace: str
    confirmed_vector_ids: tuple[str, ...] = ()
    uncertain_or_failed_vector_ids: tuple[str, ...] = ()
    unattempted_vector_ids: tuple[str, ...] = ()
    failed_batch_index: StrictInt = Field(ge=0)
    classification: VectorFailureClassification

    @field_validator("index_host", mode="before")
    @classmethod
    def _check_host(cls, value: Any) -> str:
        return _validate_https_index_host(value)

    @field_validator("namespace", mode="before")
    @classmethod
    def _check_namespace(cls, value: Any) -> str:
        return _validate_ascii_identifier(
            value, max_len=_NAMESPACE_MAX_LEN, field_name="namespace"
        )

    @field_validator(
        "confirmed_vector_ids",
        "uncertain_or_failed_vector_ids",
        "unattempted_vector_ids",
        mode="before",
    )
    @classmethod
    def _check_id_groups(cls, value: Any) -> tuple[str, ...]:
        return _validate_unique_vector_id_tuple(value, field_name="recovery vector IDs")

    @field_validator("failed_batch_index", mode="before")
    @classmethod
    def _reject_bool_batch_idx(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="failed_batch_index")

    @model_validator(mode="after")
    def _require_disjoint_sets(self) -> Self:
        c_set = set(self.confirmed_vector_ids)
        u_set = set(self.uncertain_or_failed_vector_ids)
        r_set = set(self.unattempted_vector_ids)
        if (c_set & u_set) or (c_set & r_set) or (u_set & r_set):
            raise ValueError("Recovery vector ID groups must be mutually disjoint")
        if self.classification == "deadline_before_submit":
            if u_set:
                raise ValueError(
                    "deadline_before_submit must not mark unsubmitted IDs as "
                    "uncertain_or_failed"
                )
            if not r_set:
                raise ValueError(
                    "deadline_before_submit requires unattempted_vector_ids"
                )
        elif self.classification in (
            "late_confirmed_deadline",
            "post_confirmation_error",
        ):
            if u_set:
                raise ValueError(
                    f"{self.classification} must not mark confirmed IDs as uncertain"
                )
            if not c_set:
                raise ValueError(f"{self.classification} requires confirmed_vector_ids")
        elif not u_set:
            raise ValueError(
                "uncertain_or_failed_vector_ids must contain at least one ID"
            )
        return self


class VectorStoreConfigSnapshot(BaseModel):
    """Immutable snapshot of Pinecone target configuration and operational limits."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    provider: Literal["pinecone"] = "pinecone"
    index_name: str = Field(min_length=1, max_length=45, pattern=r"^[a-z0-9-]+$")
    index_host: str | None = None
    namespace: str
    dimension: Literal[384] = 384
    metric: Literal["cosine"] = "cosine"
    batch_size: StrictInt = Field(default=50, ge=1, le=_PINECONE_MAX_BATCH_RECORDS)
    max_request_bytes: StrictInt = Field(
        default=_PINECONE_MAX_REQUEST_BYTES,
        ge=1024,
        le=2_000_000,
    )
    max_metadata_bytes: StrictInt = Field(
        default=_PINECONE_METADATA_MAX_BYTES,
        ge=256,
        le=_PINECONE_METADATA_MAX_BYTES,
    )
    timeout_seconds: float = Field(gt=0.0, le=120.0)
    verification_max_polls: StrictInt = Field(default=5, ge=1, le=20)
    max_retries: Literal[0] = 0

    @field_validator("index_host", mode="before")
    @classmethod
    def _check_optional_host(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_https_index_host(value)

    @field_validator("namespace", mode="before")
    @classmethod
    def _check_namespace(cls, value: Any) -> str:
        return _validate_ascii_identifier(
            value, max_len=_NAMESPACE_MAX_LEN, field_name="namespace"
        )

    @field_validator("timeout_seconds", mode="before")
    @classmethod
    def _validate_finite_timeout(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("timeout_seconds must be a finite numeric value")
        as_float = float(value)
        if not math.isfinite(as_float) or as_float <= 0.0:
            raise ValueError("timeout_seconds must be finite and > 0")
        return as_float

    @field_validator(
        "dimension",
        "batch_size",
        "max_request_bytes",
        "max_metadata_bytes",
        "verification_max_polls",
        "max_retries",
        mode="before",
    )
    @classmethod
    def _reject_bool_cfg_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="VectorStoreConfigSnapshot integer")


class VectorRecord(BaseModel):
    """Deeply immutable, Pinecone-validated vector record with provenance metadata."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        arbitrary_types_allowed=True,
    )

    vector_id: str
    values: tuple[float, ...] = Field(min_length=384, max_length=384)
    metadata: ImmutableMetadata

    @field_validator("vector_id", mode="before")
    @classmethod
    def _validate_vector_id(cls, value: Any) -> str:
        return _validate_ascii_identifier(
            value, max_len=_VECTOR_ID_MAX_LEN, field_name="vector_id"
        )

    @field_validator("values", mode="before")
    @classmethod
    def _validate_strict_unit_values(cls, value: Any) -> tuple[float, ...]:
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
            raise ValueError("values must be an iterable of floats")
        coords: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError("vector coordinates must be strict ints or floats")
            as_float = float(item)
            if not math.isfinite(as_float):
                raise ValueError("vector coordinates must be finite")
            coords.append(as_float)
        if len(coords) != 384:
            raise ValueError("vector values must have exact length 384")
        norm = math.hypot(*coords)
        if not math.isfinite(norm) or abs(norm - 1.0) > _VECTOR_NORM_TOLERANCE:
            raise ValueError("vector values must be L2-normalized within tolerance")
        return tuple(coords)

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_and_freeze_metadata(cls, value: Any) -> MappingProxyType[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("metadata must be a mapping")
        cleaned: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            if (
                not isinstance(raw_key, str)
                or not raw_key
                or raw_key != raw_key.strip()
            ):
                raise ValueError("metadata keys must be non-empty trimmed strings")
            if len(raw_key.encode("utf-8")) > _PINECONE_METADATA_MAX_KEY_BYTES:
                raise ValueError("metadata key exceeds 64 UTF-8 bytes")
            if raw_val is None:
                raise ValueError(
                    "metadata values must not be None (omit optional keys)"
                )
            if isinstance(raw_val, Mapping):
                raise ValueError("metadata must not contain nested mapping objects")
            if isinstance(raw_val, bool):
                cleaned[raw_key] = raw_val
            elif isinstance(raw_val, int):
                if not (_SAFE_JS_INT_MIN <= raw_val <= _SAFE_JS_INT_MAX):
                    raise ValueError(
                        "integer metadata value exceeds exact float64 representability"
                    )
                cleaned[raw_key] = raw_val
            elif isinstance(raw_val, float):
                if not math.isfinite(raw_val):
                    raise ValueError("float metadata value must be finite")
                cleaned[raw_key] = raw_val
            elif isinstance(raw_val, str):
                cleaned[raw_key] = raw_val
            elif isinstance(raw_val, (list, tuple)):
                str_items: list[str] = []
                for elem in raw_val:
                    if not isinstance(elem, str):
                        raise ValueError(
                            "sequence metadata values must contain only strings"
                        )
                    str_items.append(elem)
                cleaned[raw_key] = tuple(str_items)
            else:
                raise ValueError("unsupported metadata value type for Pinecone")

        missing = _REQUIRED_VECTOR_METADATA_KEYS - cleaned.keys()
        if missing:
            raise ValueError("metadata is missing required provenance/citation keys")

        allowed = _REQUIRED_VECTOR_METADATA_KEYS | _OPTIONAL_VECTOR_METADATA_KEYS
        unexpected = set(cleaned.keys()) - allowed
        if unexpected:
            raise ValueError("metadata contains unrecognized keys")

        for int_key in _EXACT_INT_METADATA_KEYS:
            if int_key in cleaned:
                val = cleaned[int_key]
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"metadata.{int_key} must be an integer")
                if int_key == "page_number" and val < 1:
                    raise ValueError("metadata.page_number must be >= 1")
                if (
                    int_key in ("chunk_index", "segment_index", "char_start")
                    and val < 0
                ):
                    raise ValueError(f"metadata.{int_key} must be >= 0")
                if int_key == "char_end" and val <= cleaned["char_start"]:
                    raise ValueError("metadata.char_end must exceed char_start")

        text_val = cleaned["text"]
        if not isinstance(text_val, str) or not text_val or not text_val.strip():
            raise ValueError("metadata.text must be a non-empty non-whitespace string")
        if len(text_val) != (cleaned["char_end"] - cleaned["char_start"]):
            raise ValueError("metadata.text length must equal (char_end - char_start)")

        serialized = _serialize_immutable_metadata(MappingProxyType(cleaned))
        encoded_len = len(
            json.dumps(
                serialized,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        )
        if encoded_len > _PINECONE_METADATA_MAX_BYTES:
            raise ValueError("Serialized record metadata exceeds 40,960 byte limit")

        return MappingProxyType(cleaned)

    @model_validator(mode="after")
    def _validate_id_matches_metadata(self) -> Self:
        doc_id = self.metadata["document_id"]
        fp = self.metadata["ingestion_fingerprint"]
        c_idx = self.metadata["chunk_index"]
        sha = self.metadata["content_hash_sha256"]
        if not isinstance(doc_id, str) or not _DOCUMENT_ID_PATTERN.match(doc_id):
            raise ValueError("metadata.document_id format is invalid")
        if not isinstance(sha, str) or not _SHA256_HEX_PATTERN.fullmatch(sha):
            raise ValueError("metadata.content_hash_sha256 must be 64-hex SHA-256")
        if not isinstance(fp, str) or not _SHA256_HEX_PATTERN.fullmatch(fp):
            raise ValueError("metadata.ingestion_fingerprint must be 64-hex SHA-256")
        expected_id = f"{doc_id}__{fp}__{c_idx:05d}"
        if self.vector_id != expected_id:
            raise ValueError(
                "vector_id must match {document_id}__{fingerprint}__{chunk_index:05d}"
            )
        return self

    def to_sdk_payload(self) -> dict[str, Any]:
        """Return a fresh mutable dictionary copy formatted for Pinecone upsert."""
        return {
            "id": self.vector_id,
            "values": list(self.values),
            "metadata": _serialize_immutable_metadata(self.metadata),
        }


class UpsertResult(BaseModel):
    """Immutable audit record returned after deterministic Pinecone batch upserts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str
    content_hash_sha256: str
    ingestion_fingerprint: str
    index_name: str = Field(min_length=1, max_length=45, pattern=r"^[a-z0-9-]+$")
    index_host: str
    namespace: str
    attempted_count: StrictInt = Field(ge=1)
    upserted_count: StrictInt = Field(ge=1)
    batch_count: StrictInt = Field(ge=1)
    vector_ids: tuple[str, ...] = Field(min_length=1)
    lsn_committed: StrictInt | None = Field(default=None, ge=0)
    duration_ms: float = Field(ge=0.0)
    upserted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_doc_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not _DOCUMENT_ID_PATTERN.match(value.strip()):
            raise ValueError("document_id must match ^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
        return value.strip()

    @field_validator("content_hash_sha256", "ingestion_fingerprint", mode="before")
    @classmethod
    def _validate_hex64(cls, value: Any) -> str:
        if not isinstance(value, str) or not _SHA256_HEX_PATTERN.fullmatch(value):
            raise ValueError(
                "digest field must be a 64-character lowercase hex SHA-256"
            )
        return value

    @field_validator("index_host", mode="before")
    @classmethod
    def _check_host(cls, value: Any) -> str:
        return _validate_https_index_host(value)

    @field_validator("namespace", mode="before")
    @classmethod
    def _check_namespace(cls, value: Any) -> str:
        return _validate_ascii_identifier(
            value, max_len=_NAMESPACE_MAX_LEN, field_name="namespace"
        )

    @field_validator("vector_ids", mode="before")
    @classmethod
    def _check_vector_ids(cls, value: Any) -> tuple[str, ...]:
        return _validate_unique_vector_id_tuple(value, field_name="vector_ids")

    @field_validator("duration_ms", mode="before")
    @classmethod
    def _check_duration(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("duration_ms must be a finite number")
        as_float = float(value)
        if not math.isfinite(as_float) or as_float < 0.0:
            raise ValueError("duration_ms must be finite and >= 0")
        return as_float

    @field_validator(
        "attempted_count",
        "upserted_count",
        "batch_count",
        "lsn_committed",
        mode="before",
    )
    @classmethod
    def _reject_bool_counts(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="UpsertResult integer")

    @field_validator("upserted_at")
    @classmethod
    def _normalize_upserted_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("upserted_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_upsert_counts(self) -> Self:
        if (
            self.attempted_count != len(self.vector_ids)
            or self.upserted_count != self.attempted_count
        ):
            raise ValueError(
                "attempted_count, upserted_count, and len(vector_ids) must match"
            )
        return self


class VerificationResult(BaseModel):
    """Immutable result of bounded fetch-by-ID verification against expected records."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    document_id: str | None = None
    index_name: str = Field(min_length=1, max_length=45, pattern=r"^[a-z0-9-]+$")
    index_host: str
    namespace: str
    expected_ids: tuple[str, ...] = Field(min_length=1)
    verified_ids: tuple[str, ...] = ()
    missing_ids: tuple[str, ...] = ()
    mismatched_ids: tuple[str, ...] = ()
    polls_used: StrictInt = Field(ge=1)
    verified: StrictBool
    duration_ms: float = Field(ge=0.0)
    verified_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("document_id", mode="before")
    @classmethod
    def _validate_optional_doc_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not _DOCUMENT_ID_PATTERN.match(value.strip()):
            raise ValueError("document_id must match ^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
        return value.strip()

    @field_validator("index_host", mode="before")
    @classmethod
    def _check_host(cls, value: Any) -> str:
        return _validate_https_index_host(value)

    @field_validator("namespace", mode="before")
    @classmethod
    def _check_namespace(cls, value: Any) -> str:
        return _validate_ascii_identifier(
            value, max_len=_NAMESPACE_MAX_LEN, field_name="namespace"
        )

    @field_validator(
        "expected_ids",
        "verified_ids",
        "missing_ids",
        "mismatched_ids",
        mode="before",
    )
    @classmethod
    def _check_id_groups(cls, value: Any) -> tuple[str, ...]:
        return _validate_unique_vector_id_tuple(
            value, field_name="verification vector IDs"
        )

    @field_validator("duration_ms", mode="before")
    @classmethod
    def _check_duration(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("duration_ms must be a finite number")
        as_float = float(value)
        if not math.isfinite(as_float) or as_float < 0.0:
            raise ValueError("duration_ms must be finite and >= 0")
        return as_float

    @field_validator("polls_used", mode="before")
    @classmethod
    def _reject_bool_polls(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="polls_used")

    @field_validator("verified_at")
    @classmethod
    def _normalize_verified_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("verified_at must be timezone-aware")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validate_verification_consistency(self) -> Self:
        expected_set = set(self.expected_ids)
        verified_set = set(self.verified_ids)
        missing_set = set(self.missing_ids)
        mismatched_set = set(self.mismatched_ids)
        if (verified_set | missing_set | mismatched_set) != expected_set:
            raise ValueError(
                "verified_ids, missing_ids, and mismatched_ids must partition "
                "expected_ids"
            )
        if (
            (verified_set & missing_set)
            or (verified_set & mismatched_set)
            or (missing_set & mismatched_set)
        ):
            raise ValueError(
                "verified_ids, missing_ids, and mismatched_ids must be disjoint"
            )
        if self.verified != (
            len(self.missing_ids) == 0 and len(self.mismatched_ids) == 0
        ):
            raise ValueError("verified flag disagreed with missing/mismatched IDs")
        return self


class DeleteResult(BaseModel):
    """Immutable audit record returned after explicit by-ID Pinecone deletions."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    index_name: str = Field(min_length=1, max_length=45, pattern=r"^[a-z0-9-]+$")
    index_host: str
    namespace: str
    deleted_ids: tuple[str, ...] = Field(min_length=1)
    batch_count: StrictInt = Field(ge=1)
    duration_ms: float = Field(ge=0.0)
    deleted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("index_host", mode="before")
    @classmethod
    def _check_host(cls, value: Any) -> str:
        return _validate_https_index_host(value)

    @field_validator("namespace", mode="before")
    @classmethod
    def _check_namespace(cls, value: Any) -> str:
        return _validate_ascii_identifier(
            value, max_len=_NAMESPACE_MAX_LEN, field_name="namespace"
        )

    @field_validator("deleted_ids", mode="before")
    @classmethod
    def _check_deleted_ids(cls, value: Any) -> tuple[str, ...]:
        return _validate_unique_vector_id_tuple(value, field_name="deleted_ids")

    @field_validator("duration_ms", mode="before")
    @classmethod
    def _check_duration(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("duration_ms must be a finite number")
        as_float = float(value)
        if not math.isfinite(as_float) or as_float < 0.0:
            raise ValueError("duration_ms must be finite and >= 0")
        return as_float

    @field_validator("batch_count", mode="before")
    @classmethod
    def _reject_bool_batch_count(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="batch_count")

    @field_validator("deleted_at")
    @classmethod
    def _normalize_deleted_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("deleted_at must be timezone-aware")
        return value.astimezone(UTC)
