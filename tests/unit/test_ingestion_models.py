"""Offline unit tests for Phase 2C ingestion manifest and discovery models."""

from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import src.ingestion as ingestion_pkg
from src.ingestion.models import (
    AbsenceVerificationResult,
    CorpusManifest,
    DiscoveredDocument,
    DiscoveryResult,
    IdPresenceVerificationResult,
    IngestionRegistryEntry,
    IngestionRegistryState,
    ManifestEntry,
    RegistryNamespaceMap,
    RegistryTargetScope,
)


def _valid_entry(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "document_id": "k8s-services-v1-31",
        "domain": "kubernetes",
        "title": "Kubernetes Services Networking",
        "source_url": "https://kubernetes.io/docs/concepts/services-networking/service/",
        "relative_path": "kubernetes/services.md",
    }
    base.update(overrides)
    return base


def _valid_manifest(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "1.0",
        "corpus_name": "enterprise-tech-docs",
        "documents": [_valid_entry()],
    }
    base.update(overrides)
    return base


def test_valid_manifest_entry_and_corpus_manifest() -> None:
    """Valid manifest and optional provenance fields construct cleanly."""
    manifest = CorpusManifest.model_validate(
        _valid_manifest(
            description="Official K8s, Intel, and IETF specs.",
            documents=[
                _valid_entry(
                    document_id="ietf-rfc-9293",
                    domain="networking",
                    title="Transmission Control Protocol (TCP)",
                    source_url="https://www.rfc-editor.org/rfc/rfc9293.txt",
                    relative_path="networking/rfc9293.txt",
                    file_type="txt",
                    source_version="RFC 9293",
                    publication_date="2022-08-01",
                    license_name="IETF-Trust",
                    supersedes=["RFC 793", "RFC 879"],
                    parser_hint="local",
                )
            ],
        )
    )

    assert manifest.schema_version == "1.0"
    entry = manifest.documents[0]
    assert entry.document_id == "ietf-rfc-9293"
    assert entry.publication_date == date(2022, 8, 1)
    assert entry.supersedes == ("RFC 793", "RFC 879")
    assert entry.parser_hint == "local"


def test_models_are_frozen_and_immutable(tmp_path: Path) -> None:
    """ManifestEntry, CorpusManifest, and DiscoveredDocument reject mutation."""
    manifest = CorpusManifest.model_validate(_valid_manifest())
    entry = manifest.documents[0]

    assert isinstance(manifest.documents, tuple)
    assert isinstance(entry.supersedes, tuple)

    with pytest.raises(ValidationError):
        entry.title = "Mutated Title"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        manifest.corpus_name = "mutated"  # type: ignore[misc]

    doc = DiscoveredDocument(
        provenance=entry,
        resolved_path=tmp_path / "kubernetes/services.md",
        portable_relative_path="kubernetes/services.md",
        file_type="md",
        content_hash_sha256="a" * 64,
        file_size_bytes=128,
        discovered_at=datetime.now(UTC),
    )
    with pytest.raises(ValidationError):
        doc.file_size_bytes = 256  # type: ignore[misc]


@pytest.mark.parametrize(
    "missing_field",
    ["document_id", "domain", "title", "source_url", "relative_path"],
)
def test_manifest_entry_required_fields(missing_field: str) -> None:
    """Missing required ManifestEntry fields are rejected."""
    payload = _valid_entry()
    del payload[missing_field]
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(payload)


def test_missing_and_unsupported_schema_version_rejected() -> None:
    """schema_version is mandatory and unsupported versions are rejected."""
    missing = _valid_manifest()
    del missing["schema_version"]
    with pytest.raises(ValidationError):
        CorpusManifest.model_validate(missing)

    with pytest.raises(ValidationError):
        CorpusManifest.model_validate(_valid_manifest(schema_version="2.0"))


def test_unknown_manifest_fields_rejected() -> None:
    """Unknown keys are rejected at both manifest and entry levels."""
    with pytest.raises(ValidationError):
        CorpusManifest.model_validate(_valid_manifest(unexpected="value"))

    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(_valid_entry(unexpected="value"))


@pytest.mark.parametrize(
    ("field_name", "blank_value"),
    [
        ("title", "   "),
        ("source_version", "  \t "),
        ("license_name", ""),
        ("document_id", "   "),
    ],
)
def test_blank_textual_fields_rejected(field_name: str, blank_value: str) -> None:
    """Blank or whitespace-only text fields fail validation."""
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(_valid_entry(**{field_name: blank_value}))


def test_blank_corpus_name_and_description_rejected() -> None:
    """Blank corpus_name or description strings fail validation."""
    with pytest.raises(ValidationError):
        CorpusManifest.model_validate(_valid_manifest(corpus_name="   "))

    with pytest.raises(ValidationError):
        CorpusManifest.model_validate(_valid_manifest(description="  "))


def test_invalid_domain_and_file_types_rejected() -> None:
    """Unsupported domains, extensions, and parser hints fail validation."""
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(_valid_entry(domain="cloud-aws"))

    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(
            _valid_entry(relative_path="kubernetes/diagram.png")
        )

    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(_valid_entry(file_type="txt"))

    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(
            _valid_entry(
                domain="intel",
                relative_path="intel/spec.pdf",
                parser_hint="local",
            )
        )

    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(_valid_entry(parser_hint="llamaparse"))


def test_uppercase_extensions_supported_consistently() -> None:
    """Supported extensions normalize case-insensitively."""
    entry = ManifestEntry.model_validate(
        _valid_entry(
            domain="intel",
            relative_path="intel/DPDK_Guide.PDF",
            file_type="pdf",
            parser_hint="llamaparse",
        )
    )
    assert entry.file_type == "pdf"


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file.md",
        "javascript:alert(1)",
        "https://example.com/has space.md",
        "not-a-url",
        "https://user:secretpass999@example.com/doc.md",
        "http://tokenonly@example.com/doc.md",
    ],
)
def test_source_url_validation_and_credential_rejection(bad_url: str) -> None:
    """Invalid schemes, malformed URLs, and embedded credentials are rejected."""
    with pytest.raises(ValidationError) as exc_info:
        ManifestEntry.model_validate(_valid_entry(source_url=bad_url))

    assert "secretpass999" not in str(exc_info.value)


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "/kubernetes/services.md",
        "//server/share/services.md",
        "kubernetes\\services.md",
        "C:kubernetes/services.md",
        "C:/kubernetes/services.md",
        "kubernetes/../intel/spec.md",
        "kubernetes/./services.md",
        "kubernetes//services.md",
        "kubernetes/services.md/",
        " kubernetes/services.md",
        "kubernetes/services.md ",
        "kubernetes/services.md:Zone.Identifier",
        "kubernetes/services.md:$DATA",
        "kubernetes/CON.md",
        "kubernetes/aux.txt",
        "kubernetes/LPT1.pdf",
        "kubernetes/COM\u00b9.md",
        "networking/LPT\u00b2.txt",
        "intel/COM\u00b3.pdf",
        "kubernetes/CON .md",
        "intel/NUL  .txt",
        "kubernetes/bad<name>.md",
        "kubernetes/trailing /doc.md",
        "kubernetes/doc.md ",
        "kubernetes/doc.md.",
    ],
)
def test_unsafe_relative_paths_rejected(unsafe_path: str) -> None:
    """Absolute, UNC, traversal, reserved, and Windows-unsafe paths fail."""
    with pytest.raises(ValidationError):
        ManifestEntry.model_validate(_valid_entry(relative_path=unsafe_path))


def test_domain_path_consistency_enforced() -> None:
    """Top-level directory in relative_path must match declared domain."""
    with pytest.raises(ValidationError, match="domain"):
        ManifestEntry.model_validate(
            _valid_entry(domain="intel", relative_path="kubernetes/services.md")
        )


def test_duplicate_ids_and_case_insensitive_duplicate_paths_rejected() -> None:
    """Duplicate document_id and case-colliding relative_path values fail."""
    doc_a = _valid_entry(document_id="doc-a", relative_path="kubernetes/Doc.md")
    doc_b = _valid_entry(document_id="doc-a", relative_path="kubernetes/other.md")
    with pytest.raises(ValidationError, match="Duplicate document_id"):
        CorpusManifest.model_validate(_valid_manifest(documents=[doc_a, doc_b]))

    doc_c = _valid_entry(document_id="doc-b", relative_path="kubernetes/doc.md")
    with pytest.raises(ValidationError, match="Duplicate relative_path"):
        CorpusManifest.model_validate(_valid_manifest(documents=[doc_a, doc_c]))


def test_ingestion_package_public_exports() -> None:
    """src.ingestion exposes expected public Phase 2C, 2D, and 2E interfaces."""
    expected = {
        "TargetScopeMismatchError",
        "VectorStoreHostMismatchError",
        "GlobalConfigurationError",
        "MINILM_MAX_SEQUENCE_LENGTH",
        "MINILM_MODEL_NAME",
        "ChunkedDocument",
        "ChunkingAlgorithmName",
        "ChunkingConfigSnapshot",
        "ChunkingError",
        "CorpusManifest",
        "DiscoveredDocument",
        "DiscoveryError",
        "DiscoveryResult",
        "DocumentChunk",
        "DocumentParser",
        "Domain",
        "EmbeddedChunk",
        "EmbeddedDocument",
        "EmbeddingBackend",
        "EmbeddingCapabilities",
        "EmbeddingConfigSnapshot",
        "EmbeddingError",
        "EmbeddingModelCacheMissError",
        "EmbeddingNormalizationStrategy",
        "HuggingFaceFastTokenizer",
        "IngestionError",
        "LlamaCloudPdfParser",
        "LlamaParseTier",
        "LocalTextParser",
        "ManifestEntry",
        "ManifestValidationError",
        "ParsedDocument",
        "ParsedSegment",
        "ParserHint",
        "ParserName",
        "ParsingConfigSnapshot",
        "ParsingError",
        "ParsingSecurityError",
        "ParsingSourceError",
        "PathSecurityError",
        "SentenceTransformerEmbedder",
        "SupportedFileType",
        "TokenizerAdapter",
        "TokenizerCacheMissError",
        "TokenizerCapabilities",
        "TokenizerEncoding",
        "UpsertResult",
        "VectorFailureClassification",
        "VectorOperationRecoveryDetail",
        "VectorRecord",
        "VectorStoreAmbiguousWriteError",
        "VectorStoreAuthError",
        "VectorStoreClient",
        "VectorStoreConfigSnapshot",
        "VectorStoreError",
        "VectorStoreIndexClient",
        "VectorStoreIndexesControlClient",
        "VectorStorePartialWriteError",
        "VectorStoreVerificationError",
        "VerificationResult",
        "FINGERPRINT_SCHEMA_VERSION",
        "DeleteResult",
        "PineconeVectorStore",
        "PreparedDocumentVectors",
        "chunk_parsed_document",
        "compute_ingestion_fingerprint",
        "compute_sha256_streaming",
        "discover_documents",
        "embed_chunked_document",
        "estimate_fetch_uri_bytes",
        "estimate_upsert_request_bytes",
        "format_vector_id",
        "parse_discovered_document",
        "prepare_vector_records",
        "read_verified_document_bytes",
        "resolve_namespace_for_domain",
        "DEFAULT_MAX_RECOVERY_ATTEMPTS",
        "DEFAULT_REGISTRY_DIR",
        "LOCK_SCHEMA_VERSION",
        "REGISTRY_SCHEMA_VERSION",
        "STAGING_SCHEMA_VERSION",
        "AbsenceVerificationResult",
        "CorpusIngestionResult",
        "CorpusRecoveryResult",
        "DocumentIngestionOutcomeStatus",
        "DocumentIngestionResult",
        "IdPresenceVerificationResult",
        "IngestionLifecycleState",
        "IngestionLockError",
        "IngestionLockHandle",
        "IngestionLockMetadata",
        "IngestionPipeline",
        "IngestionPipelineError",
        "IngestionRecoveryError",
        "IngestionRegistry",
        "IngestionRegistryEntry",
        "IngestionRegistryState",
        "InvalidStateTransitionError",
        "RegistryCorruptionError",
        "RegistryError",
        "RegistryNamespaceMap",
        "RegistryPersistenceError",
        "RegistryStatusReport",
        "RegistryTargetScope",
        "StagedPreparedVectors",
        "build_target_scope",
        "compute_preprocessing_config_digest",
        "validate_state_transition",
        "validate_target_scope_compatibility",
    }
    assert set(ingestion_pkg.__all__) == expected
    for name in expected:
        assert hasattr(ingestion_pkg, name)


def test_discovered_document_consistency_and_timezone_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DiscoveredDocument enforces invariants in memory and normalizes UTC."""
    import os

    def _forbid_fs(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Model validation must not touch the filesystem")

    monkeypatch.setattr(os, "stat", _forbid_fs)
    monkeypatch.setattr(os, "lstat", _forbid_fs)

    entry = ManifestEntry.model_validate(_valid_entry())
    abs_target = tmp_path / "kubernetes/services.md"
    offset_tz = timezone(timedelta(hours=5, minutes=30))
    aware_ts = datetime(2026, 11, 25, 12, 0, 0, tzinfo=offset_tz)

    doc = DiscoveredDocument(
        provenance=entry,
        resolved_path=abs_target,
        portable_relative_path="kubernetes/services.md",
        file_type="md",
        content_hash_sha256="b" * 64,
        file_size_bytes=42,
        discovered_at=aware_ts,
    )
    assert doc.discovered_at.tzinfo == UTC
    assert doc.discovered_at.hour == 6
    assert doc.discovered_at.minute == 30

    # Relative resolved_path rejected
    with pytest.raises(ValidationError, match="absolute"):
        DiscoveredDocument(
            provenance=entry,
            resolved_path=Path("kubernetes/services.md"),
            portable_relative_path="kubernetes/services.md",
            file_type="md",
            content_hash_sha256="b" * 64,
            file_size_bytes=42,
            discovered_at=aware_ts,
        )

    # Mismatched portable_relative_path rejected
    with pytest.raises(ValidationError, match="portable_relative_path"):
        DiscoveredDocument(
            provenance=entry,
            resolved_path=abs_target,
            portable_relative_path="kubernetes/other.md",
            file_type="md",
            content_hash_sha256="b" * 64,
            file_size_bytes=42,
            discovered_at=aware_ts,
        )

    # Mismatched file_type rejected
    with pytest.raises(ValidationError, match="file_type"):
        DiscoveredDocument(
            provenance=entry,
            resolved_path=abs_target,
            portable_relative_path="kubernetes/services.md",
            file_type="txt",
            content_hash_sha256="b" * 64,
            file_size_bytes=42,
            discovered_at=aware_ts,
        )

    # Naive discovered_at rejected
    with pytest.raises(ValidationError, match="timezone-aware"):
        DiscoveredDocument(
            provenance=entry,
            resolved_path=abs_target,
            portable_relative_path="kubernetes/services.md",
            file_type="md",
            content_hash_sha256="b" * 64,
            file_size_bytes=42,
            discovered_at=datetime(2026, 11, 25, 12, 0, 0),
        )


def test_discovery_result_requires_v1_schema_and_absolute_raw_root(
    tmp_path: Path,
) -> None:
    """DiscoveryResult requires schema '1.0' and absolute raw_root."""
    with pytest.raises(ValidationError):
        DiscoveryResult(
            manifest_schema_version="2.0",  # type: ignore[arg-type]
            corpus_name="c",
            raw_root=tmp_path,
            documents=(),
        )

    with pytest.raises(ValidationError, match="absolute"):
        DiscoveryResult(
            manifest_schema_version="1.0",
            corpus_name="c",
            raw_root=Path("relative/raw"),
            documents=(),
        )


def test_phase2h_registry_and_verification_contracts_and_exports() -> None:
    """Validate deep immutability, state invariants, and package exports."""
    assert hasattr(ingestion_pkg, "IngestionPipeline")
    assert hasattr(ingestion_pkg, "IngestionRegistry")
    assert hasattr(ingestion_pkg, "compute_preprocessing_config_digest")

    scope = RegistryTargetScope(
        index_name="enterprise-agentic-rag",
        index_host="https://enterprise-agentic-rag-abc.svc.pinecone.io",
        namespaces=RegistryNamespaceMap(
            kubernetes="ns-kubernetes",
            intel="ns-intel",
            networking="ns-networking",
        ),
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        revision_verified=True,
    )
    fp = "a" * 64
    vid = f"k8s-doc__{fp}__00000"
    entry = IngestionRegistryEntry(
        document_id="k8s-doc",
        domain="kubernetes",
        namespace="ns-kubernetes",
        state="COMPLETED",
        active_source_hash_sha256="b" * 64,
        active_pre_config_digest="c" * 64,
        active_ingestion_fingerprint=fp,
        active_vector_ids=(vid,),
    )
    state = IngestionRegistryState(
        target_scope=scope,
        entries={"k8s-doc": entry},
    )
    with pytest.raises(TypeError):
        state.entries["other"] = entry  # type: ignore[index]

    # Disallow cross-document ownership leakage inside retirement or recovery IDs.
    with pytest.raises(ValidationError):
        IngestionRegistryEntry(
            document_id="k8s-doc",
            domain="kubernetes",
            namespace="ns-kubernetes",
            state="VERIFIED_PENDING_RETIRE",
            active_source_hash_sha256="b" * 64,
            active_pre_config_digest="c" * 64,
            active_ingestion_fingerprint=fp,
            active_vector_ids=(vid,),
            pending_staging_filename=f"k8s-doc__{fp}.staging.json",
            pending_staging_sha256="d" * 64,
            previous_vector_ids_pending_retire=(f"other-doc__{'e' * 64}__00000",),
        )

    # Disallow overlapping active and retire IDs.
    with pytest.raises(ValidationError, match="disjoint"):
        IngestionRegistryEntry(
            document_id="k8s-doc",
            domain="kubernetes",
            namespace="ns-kubernetes",
            state="VERIFIED_PENDING_RETIRE",
            active_source_hash_sha256="b" * 64,
            active_pre_config_digest="c" * 64,
            active_ingestion_fingerprint=fp,
            active_vector_ids=(vid,),
            pending_staging_filename=f"k8s-doc__{fp}.staging.json",
            pending_staging_sha256="d" * 64,
            previous_vector_ids_pending_retire=(vid,),
        )

    id_ver = IdPresenceVerificationResult(
        document_id="k8s-doc",
        index_name="enterprise-agentic-rag",
        index_host="https://enterprise-agentic-rag-abc.svc.pinecone.io",
        namespace="ns-kubernetes",
        checked_ids=(vid,),
        present_ids=(vid,),
        missing_ids=(),
        polls_used=1,
        all_present=True,
        duration_ms=2.0,
    )
    assert id_ver.verification_mode == "id_presence_only"

    abs_ver = AbsenceVerificationResult(
        document_id="k8s-doc",
        index_name="enterprise-agentic-rag",
        index_host="https://enterprise-agentic-rag-abc.svc.pinecone.io",
        namespace="ns-kubernetes",
        checked_ids=(vid,),
        absent_ids=(vid,),
        remaining_ids=(),
        polls_used=2,
        all_absent=True,
        duration_ms=5.0,
    )
    assert abs_ver.verification_mode == "fetch_absence_only"
