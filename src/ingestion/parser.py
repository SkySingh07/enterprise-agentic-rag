"""Phase 2D document parsing implementations and deterministic parser routing.

Design Notes:
    - ``LocalTextParser`` parses verified UTF-8 Markdown and plain-text documents
      locally without inventing page numbers (``page_number=None``) and preserves
      all leading indentation, trailing whitespace, blank lines, and final
      newlines after normalizing CRLF/CR line endings to LF.
    - ``LlamaCloudPdfParser`` uses explicit ``allow_live_api=True`` opt-in,
      disables hidden SDK retries (``max_retries=0``), starts an end-to-end
      monotonic deadline before snapshot verification and client initialization,
      checks remaining time before and after every external step, validates
      initial job status and returned ``job.id``, and preserves extracted page
      formatting identically after LF normalization.
    - Version Provenance: ``sdk_version`` records the locally installed
      ``llama-cloud`` package version via ``importlib.metadata.version``,
      ``requested_parser_version`` records the configured requested version, and
      ``actual_parser_version`` remains ``None`` for ``LlamaCloudPdfParser``
      because installed SDK response models (``Job`` / ``ParsingGetResponse``)
      do not expose a reliably documented actual backend parser version. An
      accepted requested version is not proof of the actual backend version.
    - Completeness Limitation: When ``metadata.document.confidence_breakdown``
      provides ``total_pages``, it is validated against the returned page count.
      When that optional metadata is absent, contiguous returned page numbers
      ``1..N`` alone cannot establish whether trailing pages are missing.
    - Deadline Limitation: Synchronous ``llama-cloud`` SDK calls cannot cancel
      an in-flight HTTP request mid-flight or auto-cancel a remote job when a
      local deadline expires.
    - Dependency Injection Note: Caller-injected ``client``, ``client_factory``,
      ``local_parser``, and ``pdf_parser`` objects are trusted test or application
      seams, while external/SDK exception messages (including externally raised
      ``ParsingError`` instances) are sanitized at the parser boundary via
      ``from None``.
"""

from __future__ import annotations

import importlib.metadata
import math
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import SecretStr

from config.settings import Settings
from src.ingestion.discovery import read_verified_document_bytes
from src.ingestion.models import (
    DiscoveredDocument,
    DiscoveryError,
    LlamaParseTier,
    ParsedDocument,
    ParsedSegment,
    ParsingConfigSnapshot,
    ParsingError,
    ParsingSecurityError,
    ParsingSourceError,
    PathSecurityError,
)
from src.logging import get_logger

logger = get_logger(__name__)

_LLAMAPARSE_VERSION_PATTERN = re.compile(r"\A(latest|\d{4}-\d{2}-\d{2})\Z")
_VALID_TIERS = frozenset({"fast", "cost_effective", "agentic", "agentic_plus"})
_VALID_INITIAL_JOB_STATUSES = frozenset({"PENDING", "RUNNING", "COMPLETED"})


def _validate_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _get_installed_llama_cloud_sdk_version() -> str | None:
    """Return installed llama-cloud SDK distribution version when available."""
    try:
        version_str = importlib.metadata.version("llama-cloud").strip()
    except importlib.metadata.PackageNotFoundError:
        return None
    return version_str or None


def _translate_discovery_error(exc: DiscoveryError) -> ParsingSourceError:
    """Map DiscoveryError categories to sanitized ParsingSourceError messages."""
    msg = str(exc)
    if "exceeds maximum" in msg:
        return ParsingSourceError(
            "Verified document exceeds maximum allowed byte size before parsing"
        )
    if (
        "changed since discovery" in msg
        or "during hashing" in msg
        or "during opening" in msg
        or "changed identity" in msg
        or "replaced on disk" in msg
    ):
        return ParsingSourceError(
            "Verified document content or metadata changed since discovery"
        )
    if "empty" in msg:
        return ParsingSourceError("Verified document file is empty before parsing")
    if (
        "does not exist" in msg
        or "not a regular file" in msg
        or "not an existing directory" in msg
        or "Unable to open" in msg
        or "unreadable" in msg
    ):
        return ParsingSourceError(
            "Verified document is missing or unreadable before parsing"
        )
    return ParsingSourceError(
        "Verified document snapshot failed integrity verification before parsing"
    )


def _read_verified_bytes_for_parsing(
    document: DiscoveredDocument,
    *,
    raw_root: Path,
    max_bytes: int,
) -> bytes:
    """Read verified document bytes and translate snapshot errors consistently."""
    try:
        return read_verified_document_bytes(
            document,
            raw_root=raw_root,
            max_bytes=max_bytes,
        )
    except PathSecurityError:
        raise ParsingSecurityError(
            "Document failed containment, link, or reparse verification before parsing"
        ) from None
    except DiscoveryError as exc:
        raise _translate_discovery_error(exc) from None
    except (TypeError, ValueError):
        raise
    except Exception:
        raise ParsingSourceError(
            "Unexpected error during verified document snapshot read"
        ) from None


@runtime_checkable
class DocumentParser(Protocol):
    """Protocol implemented by deterministic Phase 2D document parsers."""

    parser_name: str

    def parse(
        self,
        document: DiscoveredDocument,
        *,
        raw_root: Path,
    ) -> ParsedDocument:
        """Verify and parse a discovered document into structured segments."""
        ...


class LocalTextParser:
    """Deterministic local UTF-8 parser for Markdown and plain-text documents."""

    parser_name: str = "local_text"
    actual_parser_version: str = "1.0"

    def __init__(self, *, max_document_bytes: int = 26_214_400) -> None:
        self._max_document_bytes = _validate_positive_int(
            max_document_bytes, name="max_document_bytes"
        )

    def parse(
        self,
        document: DiscoveredDocument,
        *,
        raw_root: Path,
    ) -> ParsedDocument:
        """Read verified UTF-8 text and return an immutable ``ParsedDocument``."""
        if document.file_type not in ("md", "txt"):
            raise ParsingError(
                "LocalTextParser supports only Markdown (.md) and plain-text (.txt) "
                "documents"
            )

        raw_bytes = _read_verified_bytes_for_parsing(
            document,
            raw_root=raw_root,
            max_bytes=self._max_document_bytes,
        )

        try:
            decoded = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ParsingError("Document is not valid UTF-8 encoded text") from None

        normalized_text = _normalize_newlines(decoded)
        if not normalized_text.strip():
            raise ParsingError("Decoded document text is empty or whitespace-only")

        snapshot = ParsingConfigSnapshot(
            parser_name="local_text",
            encoding="utf-8",
            newline_normalization="lf",
        )
        segment = ParsedSegment(
            segment_index=0,
            text=normalized_text,
            page_number=None,
        )
        parsed = ParsedDocument(
            document_id=document.provenance.document_id,
            provenance=document.provenance,
            file_type=document.file_type,
            content_hash_sha256=document.content_hash_sha256,
            file_size_bytes=document.file_size_bytes,
            parser_name="local_text",
            sdk_version=None,
            requested_parser_version=None,
            actual_parser_version=self.actual_parser_version,
            parsing_config=snapshot,
            segments=(segment,),
        )
        logger.info(
            "document_parsed",
            document_id=parsed.document_id,
            parser_name=parsed.parser_name,
            segment_count=len(parsed.segments),
            content_hash_prefix=parsed.content_hash_sha256[:12],
        )
        return parsed


class LlamaCloudPdfParser:
    """LlamaCloud PDF parser with explicit live-API opt-in and end-to-end deadlines.

    Safety & Operational Guarantees:
        - Requires ``allow_live_api=True`` to run; defaults to ``False`` so offline
          configuration or test runs never perform accidental network requests or
          incur cloud parsing charges.
        - Enforces an end-to-end monotonic deadline starting before snapshot
          verification and client initialization, re-checking remaining budget
          before and after every external call and before returning output.
        - Instantiates ``LlamaCloud`` with ``max_retries=0`` and never
          automatically resubmits failed uploads or job creations.
        - Never logs raw API keys, file bytes, extracted text, local paths, or
          remote ``job_id`` values by default.
    """

    parser_name: str = "llamaparse"

    def __init__(
        self,
        *,
        api_key: SecretStr | None = None,
        tier: LlamaParseTier = "cost_effective",
        version: str = "2026-11-19",
        timeout_seconds: int = 180,
        max_document_bytes: int = 26_214_400,
        allow_live_api: bool = False,
        poll_interval_seconds: float = 0.5,
        max_poll_interval_seconds: float = 5.0,
        max_polls: int = 120,
        client: Any | None = None,
        client_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if tier not in _VALID_TIERS:
            raise ValueError("Unsupported LlamaParse tier")
        if not isinstance(version, str) or not _LLAMAPARSE_VERSION_PATTERN.fullmatch(
            version.strip()
        ):
            raise ValueError("version must be 'latest' or YYYY-MM-DD formatted")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int)
            or timeout_seconds < 10
            or timeout_seconds > 600
        ):
            raise ValueError("timeout_seconds must be an integer between 10 and 600")
        self._max_document_bytes = _validate_positive_int(
            max_document_bytes, name="max_document_bytes"
        )
        if not isinstance(allow_live_api, bool):
            raise ValueError("allow_live_api must be a boolean")
        if (
            isinstance(poll_interval_seconds, bool)
            or not isinstance(poll_interval_seconds, (int, float))
            or not math.isfinite(poll_interval_seconds)
            or poll_interval_seconds <= 0
        ):
            raise ValueError(
                "poll_interval_seconds must be a finite number greater than zero"
            )
        if (
            isinstance(max_poll_interval_seconds, bool)
            or not isinstance(max_poll_interval_seconds, (int, float))
            or not math.isfinite(max_poll_interval_seconds)
            or max_poll_interval_seconds < poll_interval_seconds
        ):
            raise ValueError(
                "max_poll_interval_seconds must be finite and >= poll_interval_seconds"
            )
        self._max_polls = _validate_positive_int(max_polls, name="max_polls")
        if client is not None and client_factory is not None:
            raise ValueError("Specify either client or client_factory, not both")

        self._api_key = api_key
        self._tier: LlamaParseTier = tier
        self._version = version.strip()
        self._timeout_seconds = timeout_seconds
        self._allow_live_api = allow_live_api
        self._poll_interval_seconds = float(poll_interval_seconds)
        self._max_poll_interval_seconds = float(max_poll_interval_seconds)
        self._client = client
        self._client_factory = client_factory
        self._clock = clock
        self._sleep_fn = sleep_fn

    def _resolve_client(self) -> Any:
        if self._client is not None:
            return self._client

        if self._client_factory is not None:
            try:
                return self._client_factory()
            except Exception:
                raise ParsingError(
                    "Failed to create LlamaCloud client from factory"
                ) from None

        if self._api_key is None:
            raise ParsingError(
                "LLAMA_CLOUD_API_KEY is required for LlamaCloud PDF parsing"
            )
        raw_api_key = self._api_key.get_secret_value().strip()
        if not raw_api_key:
            raise ParsingError(
                "LLAMA_CLOUD_API_KEY is required for LlamaCloud PDF parsing"
            )

        try:
            from llama_cloud import LlamaCloud
        except ImportError:
            raise ParsingError(
                "llama-cloud package is not installed; install the optional "
                "'ingest' extra to parse PDFs"
            ) from None

        try:
            return LlamaCloud(
                api_key=raw_api_key,
                timeout=float(self._timeout_seconds),
                max_retries=0,
            )
        except Exception:
            raise ParsingError("Failed to initialize LlamaCloud client") from None

    def _remaining_timeout(self, deadline: float, phase_message: str) -> float:
        remaining = deadline - float(self._clock())
        if remaining <= 0:
            raise ParsingError(phase_message)
        return remaining

    @staticmethod
    def _extract_validated_segments(response: Any) -> tuple[ParsedSegment, ...]:
        markdown_obj = getattr(response, "markdown", None)
        pages = getattr(markdown_obj, "pages", None)
        if (
            not isinstance(pages, Sequence)
            or isinstance(pages, (str, bytes))
            or not pages
        ):
            raise ParsingError(
                "LlamaCloud completed response contained no markdown pages"
            )

        # In llama-cloud ParsingGetResponse, metadata.document.confidence_breakdown
        # defines total_pages as "Total number of pages in the parsed document".
        # When present, verify completeness against returned page count.
        metadata_obj = getattr(response, "metadata", None)
        doc_meta = getattr(metadata_obj, "document", None)
        breakdown = getattr(doc_meta, "confidence_breakdown", None)
        reported_total_pages = getattr(breakdown, "total_pages", None)
        if reported_total_pages is not None:
            if (
                isinstance(reported_total_pages, bool)
                or not isinstance(reported_total_pages, int)
                or reported_total_pages < 1
            ):
                raise ParsingError(
                    "LlamaCloud response contained invalid metadata total_pages"
                )
            if len(pages) != reported_total_pages:
                raise ParsingError(
                    "LlamaCloud response page count does not match metadata total_pages"
                )

        seen_pages: set[int] = set()
        page_numbers: list[int] = []
        for page in pages:
            page_number = getattr(page, "page_number", None)
            if (
                isinstance(page_number, bool)
                or not isinstance(page_number, int)
                or page_number < 1
            ):
                raise ParsingError(
                    "LlamaCloud response contained an invalid page_number"
                )
            if page_number in seen_pages:
                raise ParsingError(
                    "LlamaCloud response contained duplicate page numbers"
                )
            seen_pages.add(page_number)
            page_numbers.append(page_number)

        for prev, curr in zip(page_numbers, page_numbers[1:], strict=False):
            if curr <= prev:
                raise ParsingError(
                    "LlamaCloud response pages are not strictly increasing"
                )

        for expected_page_number, page_number in enumerate(page_numbers, start=1):
            if page_number != expected_page_number:
                raise ParsingError(
                    "LlamaCloud response omitted expected sequential pages"
                )

        segments: list[ParsedSegment] = []
        for page_number, page in zip(page_numbers, pages, strict=True):
            page_success = getattr(page, "success", None)
            if page_success is False:
                raise ParsingError("LlamaCloud reported a failed page during parsing")
            if page_success is not True:
                raise ParsingError(
                    "LlamaCloud returned a page without success confirmation"
                )

            raw_markdown = getattr(page, "markdown", None)
            if not isinstance(raw_markdown, str):
                raise ParsingError("LlamaCloud returned a page without markdown text")

            normalized_page_text = _normalize_newlines(raw_markdown)
            if normalized_page_text.strip():
                segments.append(
                    ParsedSegment(
                        segment_index=len(segments),
                        text=normalized_page_text,
                        page_number=page_number,
                    )
                )

        if not segments:
            raise ParsingError("LlamaCloud parsing produced only blank output")

        return tuple(segments)

    def parse(
        self,
        document: DiscoveredDocument,
        *,
        raw_root: Path,
    ) -> ParsedDocument:
        """Verify PDF bytes under ``raw_root`` and parse via LlamaCloud."""
        if document.file_type != "pdf":
            raise ParsingError("LlamaCloudPdfParser supports only PDF documents")

        if not self._allow_live_api:
            raise ParsingError(
                "Live LlamaCloud parsing is disabled; set allow_live_api=True to "
                "enable remote PDF parsing"
            )

        # Start monotonic budget before snapshot verification and client initialization.
        deadline = float(self._clock()) + float(self._timeout_seconds)

        pdf_bytes = _read_verified_bytes_for_parsing(
            document,
            raw_root=raw_root,
            max_bytes=self._max_document_bytes,
        )
        self._remaining_timeout(
            deadline, "LlamaCloud parsing deadline exceeded after snapshot verification"
        )

        client = self._resolve_client()
        upload_timeout = self._remaining_timeout(
            deadline, "LlamaCloud parsing deadline exceeded after client initialization"
        )

        sanitized_filename = f"{document.provenance.document_id}.pdf"
        try:
            uploaded_file = client.files.create(
                file=(sanitized_filename, pdf_bytes, "application/pdf"),
                purpose="parse",
                timeout=upload_timeout,
            )
        except Exception:
            raise ParsingError("LlamaCloud PDF upload failed") from None

        create_timeout = self._remaining_timeout(
            deadline, "LlamaCloud parsing deadline exceeded after upload"
        )
        file_id = getattr(uploaded_file, "id", None)
        if not isinstance(file_id, str) or not file_id.strip():
            raise ParsingError("LlamaCloud file upload returned an invalid response")

        try:
            created_job = client.parsing.create(
                tier=self._tier,
                version=self._version,
                file_id=file_id,
                timeout=create_timeout,
            )
        except Exception:
            raise ParsingError("LlamaCloud parsing job submission failed") from None

        self._remaining_timeout(
            deadline, "LlamaCloud parsing deadline exceeded after job submission"
        )

        job_id = getattr(created_job, "id", None)
        if not isinstance(job_id, str) or not job_id.strip():
            raise ParsingError("LlamaCloud job submission returned an invalid response")

        initial_status = getattr(created_job, "status", None)
        if initial_status not in _VALID_INITIAL_JOB_STATUSES:
            raise ParsingError(
                "LlamaCloud job submission returned non-pollable initial status"
            )

        poll_count = 0
        current_interval = self._poll_interval_seconds
        completed_response: Any | None = None

        while True:
            poll_timeout = self._remaining_timeout(
                deadline, "LlamaCloud parsing deadline exceeded before poll"
            )
            if poll_count >= self._max_polls:
                raise ParsingError("LlamaCloud parsing exceeded maximum poll attempts")

            poll_count += 1
            try:
                response = client.parsing.get(
                    job_id,
                    expand=["markdown", "metadata"],
                    timeout=poll_timeout,
                )
            except Exception:
                raise ParsingError("LlamaCloud parsing status poll failed") from None

            remaining_after_poll = self._remaining_timeout(
                deadline, "LlamaCloud parsing deadline exceeded after poll response"
            )

            job_obj = getattr(response, "job", None)
            if job_obj is None:
                raise ParsingError("LlamaCloud poll response missed job metadata")

            returned_job_id = getattr(job_obj, "id", None)
            if returned_job_id != job_id:
                raise ParsingError(
                    "LlamaCloud response job identity did not match submitted job"
                )

            status = getattr(job_obj, "status", None)
            if status == "COMPLETED":
                completed_response = response
                break

            if status in ("FAILED", "CANCELLED"):
                logger.warning(
                    "llamaparse_job_failed",
                    document_id=document.provenance.document_id,
                    status=status,
                )
                raise ParsingError(f"LlamaCloud parsing job ended with status {status}")

            if status not in ("PENDING", "RUNNING"):
                raise ParsingError(
                    "LlamaCloud parsing returned an unexpected job status"
                )

            if poll_count >= self._max_polls:
                raise ParsingError("LlamaCloud parsing exceeded maximum poll attempts")

            sleep_duration = min(current_interval, remaining_after_poll)
            self._sleep_fn(sleep_duration)
            current_interval = min(
                current_interval * 2.0, self._max_poll_interval_seconds
            )

        segments = self._extract_validated_segments(completed_response)
        self._remaining_timeout(
            deadline, "LlamaCloud parsing deadline exceeded after output validation"
        )

        snapshot = ParsingConfigSnapshot(
            parser_name="llamaparse",
            llamaparse_tier=self._tier,
            llamaparse_version=self._version,
            encoding=None,
            newline_normalization="lf",
        )
        parsed = ParsedDocument(
            document_id=document.provenance.document_id,
            provenance=document.provenance,
            file_type=document.file_type,
            content_hash_sha256=document.content_hash_sha256,
            file_size_bytes=document.file_size_bytes,
            parser_name="llamaparse",
            sdk_version=_get_installed_llama_cloud_sdk_version(),
            requested_parser_version=self._version,
            actual_parser_version=None,
            parsing_config=snapshot,
            segments=segments,
        )
        logger.info(
            "document_parsed",
            document_id=parsed.document_id,
            parser_name=parsed.parser_name,
            segment_count=len(parsed.segments),
            poll_count=poll_count,
            content_hash_prefix=parsed.content_hash_sha256[:12],
        )
        return parsed


def parse_discovered_document(
    document: DiscoveredDocument,
    *,
    raw_root: Path,
    settings: Settings,
    local_parser: DocumentParser | None = None,
    pdf_parser: DocumentParser | None = None,
    allow_live_api: bool = False,
) -> ParsedDocument:
    """Deterministically route a discovered document to its Phase 2D parser."""
    if not isinstance(document, DiscoveredDocument):
        raise TypeError("document must be a DiscoveredDocument instance")
    if not isinstance(settings, Settings):
        raise TypeError("settings must be a Settings instance")

    hint = document.provenance.parser_hint
    file_type = document.file_type

    if file_type in ("md", "txt"):
        if hint == "llamaparse":
            raise ParsingError(
                "Manifest parser_hint='llamaparse' is not supported for Markdown or "
                "plain-text documents"
            )
        selected_local = local_parser or LocalTextParser(
            max_document_bytes=settings.max_document_bytes
        )
        return selected_local.parse(document, raw_root=raw_root)

    if file_type == "pdf":
        if hint == "local":
            raise ParsingError(
                "Manifest parser_hint='local' is not supported for PDF documents"
            )
        selected_pdf = pdf_parser or LlamaCloudPdfParser(
            api_key=settings.llama_cloud_api_key,
            tier=settings.llamaparse_tier,
            version=settings.llamaparse_version,
            timeout_seconds=settings.ingestion_parse_timeout_seconds,
            max_document_bytes=settings.max_document_bytes,
            allow_live_api=allow_live_api,
        )
        return selected_pdf.parse(document, raw_root=raw_root)

    raise ParsingError(f"Unsupported file type for parsing: {file_type}")
