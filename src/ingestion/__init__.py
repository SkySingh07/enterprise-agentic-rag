"""Document ingestion package (Phase 2C: models, discovery, and provenance)."""

from src.ingestion.discovery import compute_sha256_streaming, discover_documents
from src.ingestion.models import (
    CorpusManifest,
    DiscoveredDocument,
    DiscoveryError,
    DiscoveryResult,
    Domain,
    IngestionError,
    ManifestEntry,
    ManifestValidationError,
    ParserHint,
    PathSecurityError,
    SupportedFileType,
)

__all__ = [
    "CorpusManifest",
    "DiscoveredDocument",
    "DiscoveryError",
    "DiscoveryResult",
    "Domain",
    "IngestionError",
    "ManifestEntry",
    "ManifestValidationError",
    "ParserHint",
    "PathSecurityError",
    "SupportedFileType",
    "compute_sha256_streaming",
    "discover_documents",
]
