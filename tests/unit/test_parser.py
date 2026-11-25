"""Offline unit tests for Phase 2D document parsing and consistency checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import logging
import math
import socket
import sys
import traceback
import types
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

import src.ingestion.discovery as discovery_mod
import src.ingestion.parser as parser_mod
from config.settings import Settings
from src.ingestion.discovery import discover_documents, read_verified_document_bytes
from src.ingestion.models import (
    DiscoveredDocument,
    DiscoveryError,
    ManifestEntry,
    ParsedDocument,
    ParsedSegment,
    ParsingConfigSnapshot,
    ParsingError,
    ParsingSecurityError,
    ParsingSourceError,
    PathSecurityError,
)
from src.ingestion.parser import (
    LlamaCloudPdfParser,
    LocalTextParser,
    parse_discovered_document,
)
from src.logging import configure_logging


class _FakeClock:
    """Deterministic monotonic clock controlled cleanly in unit tests."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.now += duration


class _FakePage:
    def __init__(
        self,
        *,
        page_number: int,
        markdown: str = "",
        success: bool = True,
        error: str = "",
    ) -> None:
        self.page_number = page_number
        self.markdown = markdown
        self.success = success
        self.error = error


class _FakeJob:
    def __init__(self, *, job_id: str, status: str) -> None:
        self.id = job_id
        self.status = status


class _FakeConfidenceBreakdown:
    def __init__(self, total_pages: int | None) -> None:
        self.total_pages = total_pages


class _FakeDocumentMetadata:
    def __init__(self, total_pages: int | None) -> None:
        self.confidence_breakdown = _FakeConfidenceBreakdown(total_pages)


class _FakeMetadata:
    def __init__(self, total_pages: int | None) -> None:
        self.document = _FakeDocumentMetadata(total_pages)


class _FakeMarkdown:
    def __init__(self, pages: Any) -> None:
        self.pages = pages


class _FakeParsingResponse:
    def __init__(
        self,
        *,
        job_id: str = "job-secret-999",
        status: str = "COMPLETED",
        pages: Any = None,
        total_pages: int | None = None,
        raw_parameters: Any = None,
        job_metadata: Any = None,
    ) -> None:
        self.job = _FakeJob(job_id=job_id, status=status)
        self.markdown = _FakeMarkdown(pages) if pages is not None else None
        self.metadata = _FakeMetadata(total_pages) if total_pages is not None else None
        self.raw_parameters = raw_parameters
        self.job_metadata = job_metadata


class _RecordingLlamaCloudClient:
    """Offline stand-in for llama_cloud.LlamaCloud recording calls and arguments."""

    def __init__(
        self,
        *,
        responses: list[Any] | None = None,
        upload_exc: Exception | None = None,
        create_exc: Exception | None = None,
        get_exc: Exception | None = None,
        clock: _FakeClock | None = None,
        advance_on_upload: float = 0.0,
        advance_on_create: float = 0.0,
        advance_on_get: float = 0.0,
        initial_job_status: str = "PENDING",
    ) -> None:
        self.upload_calls: list[dict[str, Any]] = []
        self.create_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []
        self._responses = list(responses or [])
        self._upload_exc = upload_exc
        self._create_exc = create_exc
        self._get_exc = get_exc
        self._clock = clock
        self._advance_on_upload = advance_on_upload
        self._advance_on_create = advance_on_create
        self._advance_on_get = advance_on_get
        self._initial_job_status = initial_job_status

        outer = self

        class _FilesResource:
            def create(self, **kwargs: Any) -> Any:
                outer.upload_calls.append(kwargs)
                if outer._clock is not None and outer._advance_on_upload:
                    outer._clock.now += outer._advance_on_upload
                if outer._upload_exc is not None:
                    raise outer._upload_exc
                return types.SimpleNamespace(id="file-123")

        class _ParsingResource:
            def create(self, **kwargs: Any) -> Any:
                outer.create_calls.append(kwargs)
                if outer._clock is not None and outer._advance_on_create:
                    outer._clock.now += outer._advance_on_create
                if outer._create_exc is not None:
                    raise outer._create_exc
                return _FakeJob(
                    job_id="job-secret-999", status=outer._initial_job_status
                )

            def get(self, job_id: str, **kwargs: Any) -> Any:
                outer.get_calls.append({"job_id": job_id, **kwargs})
                if outer._clock is not None and outer._advance_on_get:
                    outer._clock.now += outer._advance_on_get
                if outer._get_exc is not None:
                    raise outer._get_exc
                if outer._responses:
                    return outer._responses.pop(0)
                return _FakeParsingResponse(status="COMPLETED", pages=[])

        self.files = _FilesResource()
        self.parsing = _ParsingResource()


def _create_discovered_corpus_doc(
    tmp_path: Path,
    *,
    document_id: str = "k8s-services",
    domain: str = "kubernetes",
    relative_path: str = "kubernetes/services.md",
    content: bytes = (
        b"# Kubernetes Services\r\n\r\n```yaml\r\nkind: Service\r\n```\r\n"
    ),
    parser_hint: str = "auto",
) -> tuple[Path, DiscoveredDocument]:
    import json

    raw_root = tmp_path / "raw"
    target = raw_root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)

    manifest_path = tmp_path / "manifest.json"
    manifest_payload = {
        "schema_version": "1.0",
        "corpus_name": "phase2d-test-corpus",
        "documents": [
            {
                "document_id": document_id,
                "domain": domain,
                "title": "Test Document Title",
                "source_url": "https://kubernetes.io/docs/concepts/services-networking/service/",
                "relative_path": relative_path,
                "parser_hint": parser_hint,
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
    result = discover_documents(manifest_path, raw_root)
    return raw_root, result.documents[0]


def _make_manifest_entry(
    *,
    document_id: str = "doc-sample",
    relative_path: str = "networking/rfc9293.txt",
    parser_hint: str = "auto",
) -> ManifestEntry:
    return ManifestEntry(
        document_id=document_id,
        domain="networking",
        title="Sample Document",
        source_url="https://www.rfc-editor.org/rfc/rfc9293",
        relative_path=relative_path,
        parser_hint=parser_hint,  # type: ignore[arg-type]
    )


def test_parsed_models_invariants_immutability_and_derived_text() -> None:
    """Parsed models validate consistency, UTC normalization, and derived full_text."""
    entry = _make_manifest_entry(relative_path="networking/rfc9293.pdf")
    digest = hashlib.sha256(b"%PDF-1.7\n").hexdigest()
    snapshot = ParsingConfigSnapshot(
        parser_name="llamaparse",
        llamaparse_tier="cost_effective",
        llamaparse_version="2026-11-19",
    )
    plus_five = timezone(timedelta(hours=5, minutes=30))
    parsed = ParsedDocument(
        document_id="doc-sample",
        provenance=entry,
        file_type="pdf",
        content_hash_sha256=digest,
        file_size_bytes=128,
        parser_name="llamaparse",
        sdk_version="2.20.0",
        requested_parser_version="2026-11-19",
        actual_parser_version=None,
        parsing_config=snapshot,
        segments=(
            ParsedSegment(segment_index=0, text="Page one body.", page_number=1),
            ParsedSegment(segment_index=1, text="Page three body.", page_number=3),
        ),
        parsed_at=datetime(2026, 11, 25, 10, 30, 0, tzinfo=plus_five),
    )

    assert parsed.full_text == "Page one body.\n\nPage three body."
    assert parsed.parsed_at.tzinfo == UTC
    assert parsed.parsed_at.hour == 5
    assert parsed.sdk_version == "2.20.0"
    assert parsed.requested_parser_version == "2026-11-19"
    assert parsed.actual_parser_version is None

    with pytest.raises(ValidationError):
        parsed.parser_name = "local_text"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        parsed.full_text = "override"  # type: ignore[misc]

    # local_text must record encoding='utf-8' and forbid cloud settings.
    with pytest.raises(ValidationError):
        ParsingConfigSnapshot(parser_name="local_text")

    with pytest.raises(ValidationError):
        ParsingConfigSnapshot(
            parser_name="local_text",
            encoding="utf-8",
            llamaparse_tier="cost_effective",
        )

    # llamaparse must forbid local encoding and require tier + version.
    with pytest.raises(ValidationError):
        ParsingConfigSnapshot(
            parser_name="llamaparse",
            llamaparse_tier="cost_effective",
            llamaparse_version="2026-11-19",
            encoding="utf-8",
        )

    with pytest.raises(ValidationError):
        ParsingConfigSnapshot(
            parser_name="llamaparse",
            llamaparse_tier="cost_effective",
        )

    with pytest.raises(ValidationError):
        ParsedSegment(segment_index=0, text="   \n\t ")

    with pytest.raises(ValidationError):
        ParsedSegment(segment_index=True, text="valid")  # type: ignore[arg-type]

    # SHA-256 validator uses fullmatch and rejects trailing newline.
    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest + "\n",
            file_size_bytes=10,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=snapshot,
            segments=(ParsedSegment(segment_index=0, text="A", page_number=1),),
        )

    # local_text disallowed for PDF; llamaparse disallowed for md/txt.
    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="local_text",
            actual_parser_version="1.0",
            parsing_config=ParsingConfigSnapshot(
                parser_name="local_text", encoding="utf-8"
            ),
            segments=(ParsedSegment(segment_index=0, text="A", page_number=None),),
        )

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=_make_manifest_entry(relative_path="networking/rfc9293.txt"),
            file_type="txt",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=snapshot,
            segments=(ParsedSegment(segment_index=0, text="A", page_number=1),),
        )

    # local_text forbids sdk_version, requested_parser_version, and missing actual.
    txt_entry = _make_manifest_entry(relative_path="networking/rfc9293.txt")
    txt_cfg = ParsingConfigSnapshot(parser_name="local_text", encoding="utf-8")
    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=txt_entry,
            file_type="txt",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="local_text",
            sdk_version="2.20.0",
            actual_parser_version="1.0",
            parsing_config=txt_cfg,
            segments=(ParsedSegment(segment_index=0, text="A", page_number=None),),
        )

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=txt_entry,
            file_type="txt",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="local_text",
            requested_parser_version="2026-11-19",
            actual_parser_version="1.0",
            parsing_config=txt_cfg,
            segments=(ParsedSegment(segment_index=0, text="A", page_number=None),),
        )

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=txt_entry,
            file_type="txt",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="local_text",
            actual_parser_version=None,
            parsing_config=txt_cfg,
            segments=(ParsedSegment(segment_index=0, text="A", page_number=None),),
        )

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=txt_entry,
            file_type="txt",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="local_text",
            actual_parser_version="1.0",
            parsing_config=txt_cfg,
            segments=(
                ParsedSegment(segment_index=0, text="Has fake page", page_number=1),
            ),
        )

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=snapshot,
            segments=(
                ParsedSegment(segment_index=0, text="A", page_number=1),
                ParsedSegment(segment_index=2, text="B", page_number=2),
            ),
        )

    # Duplicate or non-increasing page numbers rejected; blank gaps [1, 3] allowed.
    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=snapshot,
            segments=(
                ParsedSegment(segment_index=0, text="A", page_number=1),
                ParsedSegment(segment_index=1, text="B", page_number=1),
            ),
        )

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=snapshot,
            segments=(
                ParsedSegment(segment_index=0, text="A", page_number=2),
                ParsedSegment(segment_index=1, text="B", page_number=1),
            ),
        )

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="doc-sample",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=10,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=snapshot,
            segments=(ParsedSegment(segment_index=0, text="A", page_number=1),),
            parsed_at=datetime(2026, 11, 25, 10, 0, 0),
        )


def test_local_text_parser_preserves_exact_formatting_and_bom(
    tmp_path: Path,
) -> None:
    """LocalTextParser preserves indentation, spaces, blank lines, and final LF."""
    md_payload = (
        "\ufeff  # Service Routing  \r\n\r\n"
        "    indented code block\r\n"
        "    line two with trailing spaces  \r\n\r\n"
        "```bash\r\nkubectl get svc\r\n```\r"
        "\r\n"
    ).encode("utf-8")
    expected_text = (
        "  # Service Routing  \n\n"
        "    indented code block\n"
        "    line two with trailing spaces  \n\n"
        "```bash\nkubectl get svc\n```\n\n"
    )
    raw_root, doc = _create_discovered_corpus_doc(
        tmp_path,
        relative_path="kubernetes/services.md",
        content=md_payload,
    )

    parser = LocalTextParser()
    parsed = parser.parse(doc, raw_root=raw_root)

    assert parsed.parser_name == "local_text"
    assert parsed.sdk_version is None
    assert parsed.requested_parser_version is None
    assert parsed.actual_parser_version == "1.0"
    assert parsed.parsing_config.encoding == "utf-8"
    assert parsed.parsing_config.newline_normalization == "lf"
    assert len(parsed.segments) == 1
    assert parsed.segments[0].segment_index == 0
    assert parsed.segments[0].page_number is None
    assert parsed.segments[0].text == expected_text
    assert parsed.full_text == expected_text


def test_local_text_parser_rejects_invalid_utf8_blank_and_pdf(tmp_path: Path) -> None:
    """LocalTextParser rejects non-UTF-8 payloads, blank text, and PDFs."""
    raw_root_bad, bad_utf8_doc = _create_discovered_corpus_doc(
        tmp_path / "bad_utf8",
        domain="networking",
        relative_path="networking/rfc.txt",
        content=b"\xff\xfe\xfa\xfb",
    )
    with pytest.raises(ParsingError, match="UTF-8"):
        LocalTextParser().parse(bad_utf8_doc, raw_root=raw_root_bad)

    raw_root_blank, blank_doc = _create_discovered_corpus_doc(
        tmp_path / "blank",
        domain="networking",
        relative_path="networking/blank.txt",
        content="\ufeff   \r\n\t  \n".encode("utf-8"),
    )
    with pytest.raises(ParsingError, match="empty or whitespace-only"):
        LocalTextParser().parse(blank_doc, raw_root=raw_root_blank)

    raw_root_pdf, pdf_doc = _create_discovered_corpus_doc(
        tmp_path / "pdf_case",
        domain="intel",
        relative_path="intel/manual.pdf",
        content=b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n",
    )
    with pytest.raises(ParsingError, match="Markdown"):
        LocalTextParser().parse(pdf_doc, raw_root=raw_root_pdf)


def test_read_verified_document_bytes_detects_drift_containment_and_size_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verified reads reject drift, wrong raw_root, and oversized files."""
    raw_root, doc = _create_discovered_corpus_doc(
        tmp_path,
        domain="networking",
        relative_path="networking/rfc9293.txt",
        content=b"TCP Specification v1\n",
    )

    assert (
        read_verified_document_bytes(doc, raw_root=raw_root)
        == b"TCP Specification v1\n"
    )

    with pytest.raises(DiscoveryError, match="exceeds maximum"):
        read_verified_document_bytes(doc, raw_root=raw_root, max_bytes=5)

    wrong_root = tmp_path / "other_raw"
    wrong_root.mkdir()
    with pytest.raises(PathSecurityError, match="outside raw_root"):
        read_verified_document_bytes(doc, raw_root=wrong_root)

    # Simulate post-discovery modification on disk.
    doc.resolved_path.write_bytes(b"TAMPERED PAYLOAD!!!!")
    with pytest.raises(DiscoveryError, match="changed since discovery"):
        read_verified_document_bytes(doc, raw_root=raw_root)

    # Simulate concurrent mid-stream file growth during chunked reading.
    doc.resolved_path.write_bytes(b"TCP Specification v1\n")

    class _GrowingStream:
        def __init__(self, real_fd: int) -> None:
            self._fd = real_fd
            self._reads = 0

        def fileno(self) -> int:
            return self._fd

        def read(self, _size: int) -> bytes:
            self._reads += 1
            if self._reads <= 2:
                return b"1234567890" * 2
            return b""

        def __enter__(self) -> _GrowingStream:
            return self

        def __exit__(self, *_args: Any) -> None:
            import os

            os.close(self._fd)

    monkeypatch.setattr(
        discovery_mod.os,
        "fdopen",
        lambda fd, _mode: _GrowingStream(fd),
    )
    with pytest.raises(DiscoveryError, match="exceeds maximum"):
        read_verified_document_bytes(doc, raw_root=raw_root, max_bytes=25)


def test_llamaparse_default_deny_and_missing_credentials_or_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LlamaCloudPdfParser requires allow_live_api=True, extra, and API key."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-qat",
        domain="intel",
        relative_path="intel/qat.pdf",
        content=b"%PDF-1.7\n%mock\n",
    )

    recording_client = _RecordingLlamaCloudClient()
    default_deny = LlamaCloudPdfParser(
        api_key=SecretStr("llx-test-secret-do-not-leak"),
        client=recording_client,
    )
    with pytest.raises(ParsingError, match="allow_live_api=True"):
        default_deny.parse(pdf_doc, raw_root=raw_root)
    assert recording_client.upload_calls == []
    assert recording_client.create_calls == []

    missing_key = LlamaCloudPdfParser(api_key=None, allow_live_api=True)
    with pytest.raises(ParsingError, match="LLAMA_CLOUD_API_KEY"):
        missing_key.parse(pdf_doc, raw_root=raw_root)

    # Simulate missing optional `llama_cloud` package cleanly.
    real_import = __import__

    def _missing_llama_cloud(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "llama_cloud":
            raise ImportError("No module named 'llama_cloud'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "llama_cloud", raising=False)
    monkeypatch.setattr("builtins.__import__", _missing_llama_cloud)

    missing_extra = LlamaCloudPdfParser(
        api_key=SecretStr("llx-test-secret"),
        allow_live_api=True,
    )
    with pytest.raises(ParsingError, match="ingest"):
        missing_extra.parse(pdf_doc, raw_root=raw_root)


def test_llamaparse_live_client_configuration_and_secret_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LlamaCloud client uses max_retries=0 and sanitizes initialization errors."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-800",
        domain="intel",
        relative_path="intel/ethernet-800.pdf",
        content=b"%PDF-1.7\ncontent\n",
    )

    captured_kwargs: dict[str, Any] = {}
    recording_client = _RecordingLlamaCloudClient(
        responses=[
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[_FakePage(page_number=1, markdown="# Intel E800")],
                total_pages=1,
            )
        ]
    )

    def _fake_llama_cloud_ctor(**kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return recording_client

    fake_module = types.SimpleNamespace(LlamaCloud=_fake_llama_cloud_ctor)
    monkeypatch.setitem(sys.modules, "llama_cloud", fake_module)

    parser = LlamaCloudPdfParser(
        api_key=SecretStr("llx-secret-token-999"),
        timeout_seconds=95,
        allow_live_api=True,
    )
    parsed = parser.parse(pdf_doc, raw_root=raw_root)

    assert captured_kwargs == {
        "api_key": "llx-secret-token-999",
        "timeout": 95.0,
        "max_retries": 0,
    }
    assert parsed.full_text == "# Intel E800"

    # Error from client constructor must be sanitized via `from None`.
    def _failing_ctor(**_kwargs: Any) -> Any:
        raise RuntimeError("boom with llx-secret-token-999 leaked")

    monkeypatch.setitem(
        sys.modules,
        "llama_cloud",
        types.SimpleNamespace(LlamaCloud=_failing_ctor),
    )
    with pytest.raises(ParsingError) as exc_info:
        LlamaCloudPdfParser(
            api_key=SecretStr("llx-secret-token-999"),
            allow_live_api=True,
        ).parse(pdf_doc, raw_root=raw_root)
    assert "llx-secret-token-999" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_llamaparse_mocked_polling_page_mapping_and_privacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """LlamaCloudPdfParser polls with backoff, maps 1-based pages, and redacts logs."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-dpdk",
        domain="intel",
        relative_path="intel/dpdk.pdf",
        content=b"%PDF-1.7\nDPDK\n",
    )

    # Guard against any real socket usage during mocked parsing tests.
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Unexpected network socket call")
        ),
    )

    clock = _FakeClock(initial=1000.0)
    client = _RecordingLlamaCloudClient(
        clock=clock,
        advance_on_upload=2.0,
        advance_on_create=3.0,
        advance_on_get=1.0,
        responses=[
            _FakeParsingResponse(status="PENDING"),
            _FakeParsingResponse(status="RUNNING"),
            _FakeParsingResponse(
                status="COMPLETED",
                total_pages=3,
                raw_parameters={"version": "2026-11-19"},
                job_metadata={"version": "9.9.9", "parser_version": "ignored"},
                pages=[
                    _FakePage(
                        page_number=1,
                        markdown="  # DPDK Intro  \r\n    indented line\r\n\r\n",
                    ),
                    _FakePage(page_number=2, markdown="   \n  "),
                    _FakePage(page_number=3, markdown="## Mempool\nThird page  \n"),
                ],
            ),
        ],
    )

    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)
    caplog.set_level(logging.INFO)

    parser = LlamaCloudPdfParser(
        tier="cost_effective",
        version="2026-11-19",
        timeout_seconds=60,
        poll_interval_seconds=2.0,
        max_poll_interval_seconds=3.0,
        max_polls=5,
        allow_live_api=True,
        client=client,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    parsed = parser.parse(pdf_doc, raw_root=raw_root)

    # Sanitized upload filename must NOT reveal local paths or directories.
    uploaded_file_arg = client.upload_calls[0]["file"]
    assert uploaded_file_arg[0] == "intel-dpdk.pdf"
    assert uploaded_file_arg[1] == b"%PDF-1.7\nDPDK\n"
    assert uploaded_file_arg[2] == "application/pdf"
    assert client.upload_calls[0]["purpose"] == "parse"
    assert client.upload_calls[0]["timeout"] == 60.0
    assert client.create_calls[0]["tier"] == "cost_effective"
    assert client.create_calls[0]["version"] == "2026-11-19"
    assert client.create_calls[0]["timeout"] == 58.0
    assert len(client.get_calls) == 3
    # Remaining timeouts decrease monotonically across polls + capped backoff.
    assert client.get_calls[0]["timeout"] == 55.0
    assert client.get_calls[1]["timeout"] == 52.0  # 55 - 1 - 2.0 sleep
    assert client.get_calls[2]["timeout"] == 48.0  # 52 - 1 - min(4.0, 3.0) sleep

    assert parsed.parser_name == "llamaparse"
    assert parsed.sdk_version == importlib.metadata.version("llama-cloud")
    assert parsed.requested_parser_version == "2026-11-19"
    # Never infer backend version from raw_parameters or job_metadata.
    assert parsed.actual_parser_version is None
    assert len(parsed.segments) == 2
    assert parsed.segments[0] == ParsedSegment(
        segment_index=0,
        text="  # DPDK Intro  \n    indented line\n\n",
        page_number=1,
    )
    assert parsed.segments[1] == ParsedSegment(
        segment_index=1,
        text="## Mempool\nThird page  \n",
        page_number=3,
    )
    assert (
        parsed.full_text
        == "  # DPDK Intro  \n    indented line\n\n\n\n## Mempool\nThird page  \n"
    )

    # Privacy check: logs must not leak job_id, extracted text, source_url,
    # or local filesystem path.
    joined_logs = (
        log_stream.getvalue()
        + "\n"
        + "\n".join(record.getMessage() for record in caplog.records)
    )
    assert "document_parsed" in joined_logs
    assert "job-secret-999" not in joined_logs
    assert "DPDK Intro" not in joined_logs
    assert str(raw_root) not in joined_logs
    assert "kubernetes.io" not in joined_logs


@pytest.mark.parametrize("terminal_status", ["FAILED", "CANCELLED", "UNKNOWN"])
def test_llamaparse_terminal_failures_and_sdk_exception_sanitization(
    tmp_path: Path, terminal_status: str
) -> None:
    """LlamaCloud failures and SDK errors raise sanitized ParsingError."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-fail",
        domain="intel",
        relative_path="intel/fail.pdf",
        content=b"%PDF-1.7\n",
    )

    clock = _FakeClock()
    client = _RecordingLlamaCloudClient(
        responses=[_FakeParsingResponse(status=terminal_status)],
        clock=clock,
    )
    parser = LlamaCloudPdfParser(
        allow_live_api=True, client=client, clock=clock, sleep_fn=clock.sleep
    )
    with pytest.raises(ParsingError):
        parser.parse(pdf_doc, raw_root=raw_root)

    failing_upload = _RecordingLlamaCloudClient(
        upload_exc=RuntimeError("sensitive-key-inside-sdk-error"),
        clock=clock,
    )
    with pytest.raises(ParsingError) as exc_info:
        LlamaCloudPdfParser(
            allow_live_api=True, client=failing_upload, clock=clock
        ).parse(pdf_doc, raw_root=raw_root)
    assert "sensitive-key-inside-sdk-error" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_llamaparse_deadlines_and_max_polls_exhaustion(tmp_path: Path) -> None:
    """LlamaCloudPdfParser stops on monotonic deadline or max_polls."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-timeout",
        domain="intel",
        relative_path="intel/timeout.pdf",
        content=b"%PDF-1.7\n",
    )

    # Deadline expires before upload/create finishes.
    clock_deadline = _FakeClock(initial=0.0)
    slow_client = _RecordingLlamaCloudClient(
        clock=clock_deadline,
        advance_on_upload=12.0,
    )
    with pytest.raises(ParsingError, match="deadline exceeded"):
        LlamaCloudPdfParser(
            timeout_seconds=10,
            allow_live_api=True,
            client=slow_client,
            clock=clock_deadline,
            sleep_fn=clock_deadline.sleep,
        ).parse(pdf_doc, raw_root=raw_root)

    # Max polls exhaustion stops polling without exceeding max_polls.
    clock_polls = _FakeClock(initial=0.0)
    always_pending = _RecordingLlamaCloudClient(
        responses=[
            _FakeParsingResponse(status="PENDING"),
            _FakeParsingResponse(status="RUNNING"),
            _FakeParsingResponse(status="PENDING"),
        ],
        clock=clock_polls,
    )
    with pytest.raises(ParsingError, match="maximum poll attempts"):
        LlamaCloudPdfParser(
            timeout_seconds=100,
            poll_interval_seconds=1.0,
            max_poll_interval_seconds=2.0,
            max_polls=2,
            allow_live_api=True,
            client=always_pending,
            clock=clock_polls,
            sleep_fn=clock_polls.sleep,
        ).parse(pdf_doc, raw_root=raw_root)
    assert len(always_pending.get_calls) == 2


@pytest.mark.parametrize(
    ("bad_response", "error_match"),
    [
        (_FakeParsingResponse(status="COMPLETED", pages=[]), "no markdown pages"),
        (
            _FakeParsingResponse(
                status="COMPLETED",
                total_pages=2,
                pages=[_FakePage(page_number=1, markdown="Only one")],
            ),
            "does not match metadata total_pages",
        ),
        (
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[
                    _FakePage(
                        page_number=1,
                        success=False,
                        error="OCR failure",
                        markdown="",
                    )
                ],
            ),
            "failed page",
        ),
        (
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[
                    _FakePage(page_number=1, markdown="A"),
                    _FakePage(page_number=1, markdown="B"),
                ],
            ),
            "duplicate page numbers",
        ),
        (
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[
                    _FakePage(page_number=2, markdown="B"),
                    _FakePage(page_number=1, markdown="A"),
                ],
            ),
            "not strictly increasing",
        ),
        (
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[
                    _FakePage(page_number=1, markdown="A"),
                    _FakePage(page_number=3, markdown="C"),
                ],
            ),
            "omitted expected sequential pages",
        ),
        (
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[_FakePage(page_number=0, markdown="Zero-indexed")],
            ),
            "invalid page_number",
        ),
        (
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[
                    _FakePage(page_number=1, markdown="   "),
                    _FakePage(page_number=2, markdown="\n\t"),
                ],
            ),
            "only blank output",
        ),
    ],
)
def test_llamaparse_output_validation_rejects_corrupt_pages(
    tmp_path: Path, bad_response: _FakeParsingResponse, error_match: str
) -> None:
    """LlamaCloudPdfParser rejects corrupt, failed, duplicate, or blank pages."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-corrupt",
        domain="intel",
        relative_path="intel/corrupt.pdf",
        content=b"%PDF-1.7\n",
    )

    clock = _FakeClock()
    client = _RecordingLlamaCloudClient(responses=[bad_response], clock=clock)
    parser = LlamaCloudPdfParser(
        allow_live_api=True, client=client, clock=clock, sleep_fn=clock.sleep
    )
    with pytest.raises(ParsingError, match=error_match):
        parser.parse(pdf_doc, raw_root=raw_root)


def test_parse_discovered_document_routing_and_timeout_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Router dispatches deterministically using ingestion_parse_timeout_seconds."""
    settings = Settings(
        llama_cloud_api_key="llx-router-key",
        llamaparse_tier="cost_effective",
        llamaparse_version="2026-11-19",
        ingestion_parse_timeout_seconds=145,
        vector_store_timeout_seconds=12,
        max_document_bytes=4096,
    )

    # Local routing for Markdown/TXT
    raw_root_md, md_doc = _create_discovered_corpus_doc(
        tmp_path / "md_case",
        document_id="k8s-md",
        relative_path="kubernetes/pod.md",
        content=b"# Pods\nDetails\n",
        parser_hint="auto",
    )
    parsed_md = parse_discovered_document(
        md_doc, raw_root=raw_root_md, settings=settings
    )
    assert parsed_md.parser_name == "local_text"

    # Incompatible parser_hint rejected explicitly even if bypassed in memory.
    bad_md_provenance = ManifestEntry.model_construct(
        **{**md_doc.provenance.model_dump(), "parser_hint": "llamaparse"}
    )
    bad_md = DiscoveredDocument.model_construct(
        **{**md_doc.model_dump(), "provenance": bad_md_provenance}
    )
    with pytest.raises(ParsingError, match="llamaparse"):
        parse_discovered_document(bad_md, raw_root=raw_root_md, settings=settings)

    raw_root_pdf, pdf_doc = _create_discovered_corpus_doc(
        tmp_path / "pdf_case",
        document_id="intel-pdf",
        domain="intel",
        relative_path="intel/spec.pdf",
        content=b"%PDF-1.7\nSpec\n",
        parser_hint="auto",
    )
    bad_pdf_provenance = ManifestEntry.model_construct(
        **{**pdf_doc.provenance.model_dump(), "parser_hint": "local"}
    )
    bad_pdf = DiscoveredDocument.model_construct(
        **{**pdf_doc.model_dump(), "provenance": bad_pdf_provenance}
    )
    with pytest.raises(ParsingError, match="local"):
        parse_discovered_document(bad_pdf, raw_root=raw_root_pdf, settings=settings)

    # Default allow_live_api=False blocks live PDF call even through router.
    with pytest.raises(ParsingError, match="allow_live_api=True"):
        parse_discovered_document(pdf_doc, raw_root=raw_root_pdf, settings=settings)

    # Verify router passes ingestion_parse_timeout_seconds (145),
    # not vector_store_timeout_seconds (12).
    captured_init: dict[str, Any] = {}
    recording_client = _RecordingLlamaCloudClient(
        responses=[
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[_FakePage(page_number=1, markdown="# Parsed Spec")],
                total_pages=1,
            )
        ]
    )

    def _fake_ctor(**kwargs: Any) -> Any:
        captured_init.update(kwargs)
        return recording_client

    monkeypatch.setitem(
        sys.modules,
        "llama_cloud",
        types.SimpleNamespace(LlamaCloud=_fake_ctor),
    )

    parsed_pdf = parse_discovered_document(
        pdf_doc,
        raw_root=raw_root_pdf,
        settings=settings,
        allow_live_api=True,
    )
    assert parsed_pdf.parser_name == "llamaparse"
    assert captured_init["timeout"] == 145.0
    assert captured_init["max_retries"] == 0
    assert parsed_pdf.parsing_config.llamaparse_version == "2026-11-19"
    assert parsed_pdf.requested_parser_version == "2026-11-19"
    assert parsed_pdf.actual_parser_version is None


def test_parser_exception_boundary_and_traceback_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Snapshot errors translate to ParsingError subclasses cleanly."""
    raw_root_md, md_doc = _create_discovered_corpus_doc(
        tmp_path / "md_boundary",
        document_id="k8s-sec",
        domain="kubernetes",
        relative_path="kubernetes/svc.md",
        content=b"# Services\n",
    )

    # read_verified_document_bytes itself preserves DiscoveryError/PathSecurityError.
    wrong_root = tmp_path / "wrong_root"
    wrong_root.mkdir()
    with pytest.raises(PathSecurityError):
        read_verified_document_bytes(md_doc, raw_root=wrong_root)

    # LocalTextParser translates PathSecurityError -> ParsingSecurityError (from None).
    with pytest.raises(ParsingSecurityError) as sec_exc:
        LocalTextParser().parse(md_doc, raw_root=wrong_root)
    sec_tb = "".join(traceback.format_exception(sec_exc.value))
    assert str(wrong_root) not in sec_tb
    assert str(raw_root_md) not in sec_tb
    assert sec_exc.value.__cause__ is None

    # LocalTextParser translates DiscoveryError -> ParsingSourceError (from None).
    md_doc.resolved_path.write_bytes(b"MODIFIED-RAW-SECRET-CONTENT")
    with pytest.raises(ParsingSourceError) as src_exc:
        LocalTextParser().parse(md_doc, raw_root=raw_root_md)
    src_tb = "".join(traceback.format_exception(src_exc.value))
    assert str(raw_root_md) not in src_tb
    assert "MODIFIED-RAW-SECRET-CONTENT" not in src_tb
    assert src_exc.value.__cause__ is None

    # LlamaCloudPdfParser sanitizes injected client/factory ParsingError tracebacks.
    raw_root_pdf, pdf_doc = _create_discovered_corpus_doc(
        tmp_path / "pdf_boundary",
        document_id="intel-sec",
        domain="intel",
        relative_path="intel/sec.pdf",
        content=b"%PDF-1.7\n",
    )

    def _leaking_factory() -> Any:
        raise ParsingError("secret-token-factory-xyz /local/path/leak")

    with pytest.raises(ParsingError) as fac_exc:
        LlamaCloudPdfParser(allow_live_api=True, client_factory=_leaking_factory).parse(
            pdf_doc, raw_root=raw_root_pdf
        )
    fac_tb = "".join(traceback.format_exception(fac_exc.value))
    assert "secret-token-factory-xyz" not in str(fac_exc.value)
    assert "secret-token-factory-xyz" not in fac_tb
    assert "/local/path/leak" not in fac_tb
    assert fac_exc.value.__cause__ is None

    # Ambiguous upload or submission failure performs exactly one attempt, no retry.
    failing_create_client = _RecordingLlamaCloudClient(
        create_exc=ParsingError("leaked-create-token-abc C:\\secret\\file.pdf")
    )
    with pytest.raises(ParsingError) as create_exc:
        LlamaCloudPdfParser(allow_live_api=True, client=failing_create_client).parse(
            pdf_doc, raw_root=raw_root_pdf
        )
    create_tb = "".join(traceback.format_exception(create_exc.value))
    assert len(failing_create_client.upload_calls) == 1
    assert len(failing_create_client.create_calls) == 1
    assert len(failing_create_client.get_calls) == 0
    assert "leaked-create-token-abc" not in create_tb
    assert "secret" not in create_tb.lower()

    # Check PackageNotFoundError fallback for sdk_version cleanly.
    def _missing_dist(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("llama-cloud")

    monkeypatch.setattr(importlib.metadata, "version", _missing_dist)
    ok_client = _RecordingLlamaCloudClient(
        responses=[
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[_FakePage(page_number=1, markdown="# Spec\n")],
            )
        ]
    )
    parsed_no_dist = LlamaCloudPdfParser(allow_live_api=True, client=ok_client).parse(
        pdf_doc, raw_root=raw_root_pdf
    )
    assert parsed_no_dist.sdk_version is None
    assert parsed_no_dist.requested_parser_version == "2026-11-19"
    assert parsed_no_dist.actual_parser_version is None


def test_llamaparse_end_to_end_deadline_stages_and_interval_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Monotonic deadline bounds snapshot, client init, upload, submit, and poll."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-deadline",
        domain="intel",
        relative_path="intel/deadline.pdf",
        content=b"%PDF-1.7\n",
    )

    # 1. Reject NaN and infinite polling intervals.
    for bad_interval in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            LlamaCloudPdfParser(poll_interval_seconds=bad_interval)
        with pytest.raises(ValueError, match="finite"):
            LlamaCloudPdfParser(
                poll_interval_seconds=1.0,
                max_poll_interval_seconds=bad_interval,
            )

    # 2. Snapshot verification consumes full deadline -> client_factory never called.
    clock_snap = _FakeClock(initial=0.0)
    factory_called = False

    def _slow_read(*_a: Any, **_kw: Any) -> bytes:
        clock_snap.now += 15.0
        return b"%PDF-1.7\n"

    def _recording_factory() -> Any:
        nonlocal factory_called
        factory_called = True
        return _RecordingLlamaCloudClient()

    with monkeypatch.context() as mp:
        mp.setattr(parser_mod, "read_verified_document_bytes", _slow_read)
        with pytest.raises(ParsingError, match="after snapshot verification"):
            LlamaCloudPdfParser(
                timeout_seconds=10,
                allow_live_api=True,
                client_factory=_recording_factory,
                clock=clock_snap,
            ).parse(pdf_doc, raw_root=raw_root)
    assert factory_called is False

    # 3. Client initialization consumes full deadline -> no upload called.
    clock_init = _FakeClock(initial=0.0)
    init_client = _RecordingLlamaCloudClient(clock=clock_init)

    def _slow_factory() -> Any:
        clock_init.now += 12.0
        return init_client

    with pytest.raises(ParsingError, match="after client initialization"):
        LlamaCloudPdfParser(
            timeout_seconds=10,
            allow_live_api=True,
            client_factory=_slow_factory,
            clock=clock_init,
        ).parse(pdf_doc, raw_root=raw_root)
    assert init_client.upload_calls == []

    # 4. Upload exceeds deadline -> parsing.create NOT called.
    clock_up = _FakeClock(initial=0.0)
    up_client = _RecordingLlamaCloudClient(clock=clock_up, advance_on_upload=12.0)
    with pytest.raises(ParsingError, match="after upload"):
        LlamaCloudPdfParser(
            timeout_seconds=10,
            allow_live_api=True,
            client=up_client,
            clock=clock_up,
        ).parse(pdf_doc, raw_root=raw_root)
    assert len(up_client.upload_calls) == 1
    assert up_client.create_calls == []

    # 5. Job submission exceeds deadline -> parsing.get NOT called.
    clock_sub = _FakeClock(initial=0.0)
    sub_client = _RecordingLlamaCloudClient(
        clock=clock_sub, advance_on_upload=2.0, advance_on_create=10.0
    )
    with pytest.raises(ParsingError, match="after job submission"):
        LlamaCloudPdfParser(
            timeout_seconds=10,
            allow_live_api=True,
            client=sub_client,
            clock=clock_sub,
        ).parse(pdf_doc, raw_root=raw_root)
    assert len(sub_client.create_calls) == 1
    assert sub_client.get_calls == []

    # 6. COMPLETED response arriving after deadline expiration is rejected.
    clock_comp = _FakeClock(initial=0.0)
    comp_client = _RecordingLlamaCloudClient(
        clock=clock_comp,
        advance_on_get=12.0,
        responses=[
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[_FakePage(page_number=1, markdown="# Too late")],
            )
        ],
    )
    with pytest.raises(ParsingError, match="after poll response"):
        LlamaCloudPdfParser(
            timeout_seconds=10,
            allow_live_api=True,
            client=comp_client,
            clock=clock_comp,
        ).parse(pdf_doc, raw_root=raw_root)

    # 7. Deadline expired after output validation before returning ParsedDocument.
    clock_post_val = _FakeClock(initial=0.0)
    post_val_client = _RecordingLlamaCloudClient(
        clock=clock_post_val,
        responses=[
            _FakeParsingResponse(
                status="COMPLETED",
                pages=[_FakePage(page_number=1, markdown="# Just finished")],
            )
        ],
    )
    post_val_parser = LlamaCloudPdfParser(
        timeout_seconds=10,
        allow_live_api=True,
        client=post_val_client,
        clock=clock_post_val,
    )
    orig_extract = post_val_parser._extract_validated_segments

    def _slow_extract(resp: Any) -> tuple[ParsedSegment, ...]:
        clock_post_val.now += 11.0
        return orig_extract(resp)

    with monkeypatch.context() as mp:
        mp.setattr(post_val_parser, "_extract_validated_segments", _slow_extract)
        with pytest.raises(ParsingError, match="after output validation"):
            post_val_parser.parse(pdf_doc, raw_root=raw_root)


def test_llamaparse_initial_status_and_job_id_mismatch_rejected(
    tmp_path: Path,
) -> None:
    """LlamaCloudPdfParser validates initial create status and returned job.id."""
    raw_root, pdf_doc = _create_discovered_corpus_doc(
        tmp_path,
        document_id="intel-jobcheck",
        domain="intel",
        relative_path="intel/jobcheck.pdf",
        content=b"%PDF-1.7\n",
    )

    for bad_status in ("FAILED", "CANCELLED", "GARBAGE"):
        bad_init_client = _RecordingLlamaCloudClient(initial_job_status=bad_status)
        with pytest.raises(ParsingError, match="non-pollable initial status"):
            LlamaCloudPdfParser(allow_live_api=True, client=bad_init_client).parse(
                pdf_doc, raw_root=raw_root
            )
        assert bad_init_client.get_calls == []

    mismatched_client = _RecordingLlamaCloudClient(
        responses=[
            _FakeParsingResponse(
                job_id="different-job-id-000",
                status="COMPLETED",
                pages=[_FakePage(page_number=1, markdown="# Wrong job")],
            )
        ]
    )
    with pytest.raises(ParsingError, match="job identity did not match"):
        LlamaCloudPdfParser(allow_live_api=True, client=mismatched_client).parse(
            pdf_doc, raw_root=raw_root
        )
