"""Pydantic models, provenance contracts, and typed errors for Phases 2C–2D.

This module defines immutable contracts and typed exceptions for Phase 2C
discovery/provenance and Phase 2D document parsing (no chunking, embedding,
vector-store, or registry internals).
All model validators operate strictly in memory without filesystem or network I/O.
"""

import re
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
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

        if self.parser_name != self.parsing_config.parser_name:
            raise ValueError("parser_name must match parsing_config.parser_name")

        if self.parser_name == "local_text":
            if self.file_type not in ("md", "txt"):
                raise ValueError("local_text parser only supports md and txt files")
            if self.sdk_version is not None:
                raise ValueError("local_text document cannot declare sdk_version")
            if self.requested_parser_version is not None:
                raise ValueError(
                    "local_text document cannot declare requested_parser_version"
                )
            if self.actual_parser_version is None:
                raise ValueError(
                    "local_text document must explicitly record actual_parser_version"
                )
        else:
            if self.file_type != "pdf":
                raise ValueError("llamaparse parser only supports pdf files")
            if self.requested_parser_version != self.parsing_config.llamaparse_version:
                raise ValueError(
                    "requested_parser_version must match "
                    "parsing_config.llamaparse_version"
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
