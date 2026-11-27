"""Phase 2G Pinecone vector storage adapter with deterministic IDs & verification.

Design Notes:
    - Lazy, default-deny external access: constructing ``PineconeVectorStore``
      performs zero SDK imports, credential accesses, or network calls.
      ``allow_live_api=False`` by default; live client creation requires
      explicit ``allow_live_api=True`` and non-empty ``settings.pinecone_api_key``.
      Injected fake/mock clients are trusted test doubles, not a security sandbox.
    - No hidden retries: initializes ``Pinecone(..., retry_config=RetryConfig(0))``
      (``max_retries=0``) and performs zero application-level automatic write retries.
      calls bound per-call timeouts to the remaining monotonic deadline, while
      acknowledging that synchronous HTTP calls cannot hard-cancel mid-flight and
      that multi-batch writes are not atomic across batches.
    - Host and schema validation: inspects ``pc.indexes.describe(name)`` via the
      installed ``pinecone==10.3.0`` API, verifies readiness, exact dense-vector
      schema (``dimension=384``, ``metric="cosine"``, rejecting hybrid/multi-vector
      ambiguity), and strict HTTPS host without credentials/queries/paths before
      opening ``pc.index(host=...)``. Never creates, modifies, or deletes indexes.
    - Deterministic ingestion fingerprint & vector IDs: canonical JSON + IEEE-754
      binary64 vector digest hashed with SHA-256 produces immutable 64-character
      fingerprints and ``{document_id}__{fingerprint}__{chunk_index:05d}`` IDs.
      The fingerprint identifies the exact prepared ingestion state and does not
      constitute cryptographic verification of local model weights on disk.
    - Metadata privacy notice: Pinecone metadata stores exact chunk text and
      citation provenance for Phase 3–6 retrieval, exposing uploaded text to
      third-party managed infrastructure. Logs and exceptions never emit API keys,
      raw chunk text, vector coordinates, source URLs, request payloads, or raw
      SDK exception details.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, Protocol, runtime_checkable
from urllib.parse import urlencode

from config.settings import Settings
from src.ingestion.models import (
    _DOCUMENT_ID_PATTERN,
    _PINECONE_MAX_BATCH_RECORDS,
    _PINECONE_MAX_REQUEST_BYTES,
    _SHA256_HEX_PATTERN,
    _VECTOR_ID_MAX_LEN,
    _VECTOR_NORM_TOLERANCE,
    AbsenceVerificationResult,
    DeleteResult,
    Domain,
    EmbeddedDocument,
    IdPresenceVerificationResult,
    UpsertResult,
    VectorFailureClassification,
    VectorOperationRecoveryDetail,
    VectorRecord,
    VectorStoreAmbiguousWriteError,
    VectorStoreAuthError,
    VectorStoreConfigSnapshot,
    VectorStoreError,
    VectorStoreHostMismatchError,
    VectorStorePartialWriteError,
    VectorStoreVerificationError,
    VerificationResult,
    _validate_ascii_identifier,
    _validate_https_index_host,
    _validate_unique_vector_id_tuple,
)
from src.logging import get_logger

logger = get_logger(__name__)

FINGERPRINT_SCHEMA_VERSION = "1.0"
DEFAULT_UPSERT_BATCH_SIZE = 50
DEFAULT_DELETE_BATCH_SIZE = 100
DEFAULT_FETCH_BATCH_SIZE = 50
DEFAULT_FETCH_MAX_URI_BYTES = 2048
DEFAULT_POLL_INTERVAL_SECONDS = 0.5
_PINECONE_MAX_DIMENSION = 384
_PINECONE_METRIC = "cosine"
_FLOAT_VERIFY_TOLERANCE = 1e-4

_AMBIGUOUS_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_STATUS_CODES = frozenset({401, 403})


@runtime_checkable
class VectorStoreIndexClient(Protocol):
    """Protocol for Pinecone data-plane operations exercised by Phase 2G."""

    def upsert(
        self,
        *,
        vectors: Sequence[Mapping[str, Any]],
        namespace: str = "",
        batch_size: int | None = None,
        show_progress: bool = False,
        timeout: float | None = None,
    ) -> Any:
        """Upsert a single request batch synchronously."""
        ...

    def fetch(
        self,
        *,
        ids: Sequence[str],
        namespace: str = "",
        timeout: float | None = None,
    ) -> Any:
        """Fetch stored vectors and metadata by explicit ID list."""
        ...

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        delete_all: bool = False,
        filter: Mapping[str, Any] | None = None,
        namespace: str = "",
        timeout: float | None = None,
    ) -> Any:
        """Delete explicit vector IDs from a namespace."""
        ...


@runtime_checkable
class VectorStoreIndexesControlClient(Protocol):
    """Protocol matching ``pinecone.Pinecone.indexes`` control-plane client."""

    def describe(self, name: str) -> Any:
        """Return index description model containing status, schema, and host."""
        ...


@runtime_checkable
class VectorStoreClient(Protocol):
    """Protocol matching installed ``pinecone==10.3.0`` top-level client."""

    @property
    def indexes(self) -> VectorStoreIndexesControlClient:
        """Return control-plane indexes handle."""
        ...

    def index(self, name: str = "", *, host: str = "") -> VectorStoreIndexClient:
        """Open a data-plane client bound to the resolved index host."""
        ...


@dataclass(frozen=True, slots=True)
class PreparedDocumentVectors:
    """Deterministic pre-flight bundle ready for Pinecone upload and Phase 2H."""

    document_id: str
    content_hash_sha256: str
    ingestion_fingerprint: str
    namespace: str
    records: tuple[VectorRecord, ...]
    config_snapshot: VectorStoreConfigSnapshot


def _validate_positive_timeout(
    value: Any, *, field_name: str = "timeout_seconds"
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite numeric value")
    as_float = float(value)
    if not math.isfinite(as_float) or as_float <= 0.0:
        raise ValueError(f"{field_name} must be finite and > 0")
    return as_float


def _validate_non_negative_interval(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite numeric value")
    as_float = float(value)
    if not math.isfinite(as_float) or as_float < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0")
    return as_float


def _validate_strict_batch_size(value: Any, *, field_name: str = "batch_size") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be a strict integer")
    if value < 1 or value > _PINECONE_MAX_BATCH_RECORDS:
        raise ValueError(
            f"{field_name} must be between 1 and {_PINECONE_MAX_BATCH_RECORDS}"
        )
    return value


def _validate_strict_max_polls(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("max_polls must be a strict integer")
    if value < 1 or value > 20:
        raise ValueError("max_polls must be between 1 and 20")
    return value


def resolve_namespace_for_domain(domain: Domain, *, settings: Settings) -> str:
    """Resolve the strictly configured Pinecone namespace for a corpus domain."""
    if not isinstance(settings, Settings):
        raise TypeError("settings must be a Settings instance")
    mapping = {
        "kubernetes": settings.pinecone_namespace_kubernetes,
        "intel": settings.pinecone_namespace_intel,
        "networking": settings.pinecone_namespace_networking,
    }
    if domain not in mapping:
        raise VectorStoreError(
            "Unsupported corpus domain for Pinecone namespace routing"
        )
    return mapping[domain]


def _require_authorized_namespace(namespace: Any, *, settings: Settings) -> str:
    ns = _validate_ascii_identifier(namespace, max_len=512, field_name="namespace")
    allowed = {
        settings.pinecone_namespace_kubernetes,
        settings.pinecone_namespace_intel,
        settings.pinecone_namespace_networking,
    }
    if ns not in allowed:
        raise VectorStoreError(
            "Target namespace is not in configured production domain namespaces"
        )
    return ns


def _canonical_vectors_digest(embedded: EmbeddedDocument) -> str:
    """Compute canonical SHA-256 over ordered chunk embeddings as IEEE-754 float64.

    Normalizes ``-0.0`` to ``+0.0`` and rejects booleans or non-finite values.
    """
    hasher = hashlib.sha256()
    for ec in embedded.chunks:
        coords: list[float] = []
        for coord in ec.embedding:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise VectorStoreError("Embedding vector contains non-numeric value")
            as_float = float(coord)
            if not math.isfinite(as_float):
                raise VectorStoreError("Embedding vector contains non-finite value")
            coords.append(0.0 if as_float == 0.0 else as_float)
        hasher.update(struct.pack(">I", len(coords)))
        hasher.update(struct.pack(f">{len(coords)}d", *coords))
    return hasher.hexdigest()


def compute_ingestion_fingerprint(embedded: EmbeddedDocument) -> str:
    """Compute a deterministic 64-char canonical SHA-256 ingestion fingerprint.

    Includes provenance, source content digest/size, parser metadata/config,
    chunking/tokenizer metadata/config, embedding config/runtime metadata
    (excluding operational ``batch_size`` and machine timestamps), ordered chunk
    text/offsets, and the canonical binary64 ordered vector digest.
    """
    if not isinstance(embedded, EmbeddedDocument):
        raise TypeError("embedded must be an EmbeddedDocument instance")

    vector_digest = _canonical_vectors_digest(embedded)
    prov = embedded.provenance
    p_cfg = embedded.parsing_config
    c_cfg = embedded.chunking_config
    e_cfg = embedded.embedding_config

    for val in (e_cfg.normalization_tolerance, e_cfg.min_vector_norm):
        if isinstance(val, bool) or not math.isfinite(val):
            raise VectorStoreError(
                "Embedding configuration contains non-finite numeric tolerance"
            )

    canonical_payload = {
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "document": {
            "document_id": embedded.document_id,
            "domain": prov.domain,
            "title": prov.title,
            "source_url": str(prov.source_url),
            "relative_path": prov.relative_path,
            "file_type": embedded.file_type,
            "source_version": prov.source_version,
            "publication_date": (
                prov.publication_date.isoformat()
                if prov.publication_date is not None
                else None
            ),
            "license_name": prov.license_name,
            "supersedes": list(prov.supersedes),
            "parser_hint": prov.parser_hint,
            "content_hash_sha256": embedded.content_hash_sha256,
            "file_size_bytes": embedded.file_size_bytes,
        },
        "parsing": {
            "parser_name": embedded.parser_name,
            "sdk_version": embedded.sdk_version,
            "requested_parser_version": embedded.requested_parser_version,
            "actual_parser_version": embedded.actual_parser_version,
            "parsing_config": {
                "parser_name": p_cfg.parser_name,
                "llamaparse_tier": p_cfg.llamaparse_tier,
                "llamaparse_version": p_cfg.llamaparse_version,
                "encoding": p_cfg.encoding,
                "newline_normalization": p_cfg.newline_normalization,
            },
        },
        "chunking": {
            "algorithm_name": c_cfg.algorithm_name,
            "algorithm_version": c_cfg.algorithm_version,
            "tokenizer_model_name": c_cfg.tokenizer_model_name,
            "tokenizer_revision": c_cfg.tokenizer_revision,
            "transformers_version": c_cfg.transformers_version,
            "tokenizers_version": c_cfg.tokenizers_version,
            "chunk_size_tokens": c_cfg.chunk_size_tokens,
            "chunk_overlap_tokens": c_cfg.chunk_overlap_tokens,
            "max_sequence_length": c_cfg.max_sequence_length,
            "special_token_count": c_cfg.special_token_count,
            "input_prefix": c_cfg.input_prefix,
            "prefix_token_count": c_cfg.prefix_token_count,
        },
        "embedding": {
            "model_name": e_cfg.model_name,
            "model_revision": e_cfg.model_revision,
            "revision_verified": e_cfg.revision_verified,
            "embedding_dimension": e_cfg.embedding_dimension,
            "max_sequence_length": e_cfg.max_sequence_length,
            "device": e_cfg.device,
            "normalization": e_cfg.normalization,
            "normalization_algorithm_version": e_cfg.normalization_algorithm_version,
            "normalization_tolerance": e_cfg.normalization_tolerance,
            "min_vector_norm": e_cfg.min_vector_norm,
            "has_architectural_normalize": e_cfg.has_architectural_normalize,
            "parameter_dtype": e_cfg.parameter_dtype,
            "requested_output_precision": e_cfg.requested_output_precision,
            "observed_output_dtype": e_cfg.observed_output_dtype,
            "sentence_transformers_version": e_cfg.sentence_transformers_version,
            "torch_version": e_cfg.torch_version,
            "transformers_version": e_cfg.transformers_version,
            "tokenizers_version": e_cfg.tokenizers_version,
        },
        "ordered_chunks": [
            {
                "chunk_index": ec.chunk.chunk_index,
                "segment_index": ec.chunk.segment_index,
                "page_number": ec.chunk.page_number,
                "char_start": ec.chunk.char_start,
                "char_end": ec.chunk.char_end,
                "text": ec.chunk.text,
                "payload_token_count": ec.chunk.payload_token_count,
                "input_token_count": ec.chunk.input_token_count,
            }
            for ec in embedded.chunks
        ],
        "ordered_vectors_digest": vector_digest,
    }
    try:
        serialized = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        raise VectorStoreError(
            "Canonical ingestion fingerprint serialization failed"
        ) from None
    return hashlib.sha256(serialized).hexdigest()


def format_vector_id(
    *,
    document_id: str,
    ingestion_fingerprint: str,
    chunk_index: int,
) -> str:
    """Build deterministic ``{document_id}__{full_64_sha256}__{chunk_index:05d}`` ID.

    Independently validates ``document_id``, ``ingestion_fingerprint`` (64-char
    lowercase SHA-256 hex), and non-negative ``int`` ``chunk_index`` without
    truncating the fingerprint.
    """
    if not isinstance(document_id, str) or not _DOCUMENT_ID_PATTERN.fullmatch(
        document_id
    ):
        raise ValueError(
            "document_id must be 3-64 lowercase alphanumeric or hyphen characters"
        )
    if not isinstance(ingestion_fingerprint, str) or not _SHA256_HEX_PATTERN.fullmatch(
        ingestion_fingerprint
    ):
        raise ValueError(
            "ingestion_fingerprint must be a 64-character lowercase hexadecimal SHA-256"
        )
    if (
        isinstance(chunk_index, bool)
        or not isinstance(chunk_index, int)
        or chunk_index < 0
    ):
        raise ValueError("chunk_index must be a non-negative integer")
    vid = f"{document_id}__{ingestion_fingerprint}__{chunk_index:05d}"
    return _validate_ascii_identifier(
        vid, max_len=_VECTOR_ID_MAX_LEN, field_name="vector_id"
    )


def estimate_upsert_request_bytes(
    records: Sequence[VectorRecord],
    *,
    namespace: str,
) -> int:
    """Conservatively measure UTF-8 compact JSON request payload size.

    Note: ``pinecone==10.3.0`` encodes the request envelope via ``orjson.dumps``;
    stdlib compact JSON UTF-8 byte sizing gives a close conservative estimate against
    the 1,800,000-byte ceiling cleanly below Pinecone's 2 MB cap.
    """
    body = {
        "vectors": [rec.to_sdk_payload() for rec in records],
        "namespace": namespace,
    }
    try:
        encoded = json.dumps(
            body,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        raise VectorStoreError(
            "Upsert request envelope is not JSON serializable"
        ) from None
    return len(encoded)


def estimate_fetch_uri_bytes(ids: Sequence[str], *, namespace: str) -> int:
    """Conservatively estimate HTTP GET path + query string byte size."""
    params: list[tuple[str, str]] = [("ids", vid) for vid in ids]
    if namespace:
        params.append(("namespace", namespace))
    query = urlencode(params)
    return len(f"/vectors/fetch?{query}".encode("ascii"))


def _split_upsert_batches(
    records: Sequence[VectorRecord],
    *,
    namespace: str,
    batch_size: int,
    max_request_bytes: int,
) -> list[tuple[VectorRecord, ...]]:
    """Split records sequentially respecting count and request-envelope size caps."""
    batches: list[tuple[VectorRecord, ...]] = []
    current: list[VectorRecord] = []

    for rec in records:
        single_size = estimate_upsert_request_bytes([rec], namespace=namespace)
        if single_size > max_request_bytes:
            raise VectorStoreError(
                "Single vector record request envelope exceeds maximum allowed size"
            )
        candidate = [*current, rec]
        if current and (
            len(candidate) > batch_size
            or estimate_upsert_request_bytes(candidate, namespace=namespace)
            > max_request_bytes
        ):
            batches.append(tuple(current))
            current = [rec]
        else:
            current = candidate

    if current:
        batches.append(tuple(current))
    return batches


def _split_fetch_batches(
    ids: Sequence[str],
    *,
    namespace: str,
    max_ids_per_batch: int = DEFAULT_FETCH_BATCH_SIZE,
    max_uri_bytes: int = DEFAULT_FETCH_MAX_URI_BYTES,
) -> list[tuple[str, ...]]:
    """Split fetch IDs respecting count and conservative GET URI length bounds."""
    batches: list[tuple[str, ...]] = []
    current: list[str] = []

    for vid in ids:
        single_uri = estimate_fetch_uri_bytes([vid], namespace=namespace)
        if single_uri > max_uri_bytes:
            raise VectorStoreError(
                "Single vector ID fetch URI exceeds maximum allowed GET URI size"
            )
        candidate = [*current, vid]
        if current and (
            len(candidate) > max_ids_per_batch
            or estimate_fetch_uri_bytes(candidate, namespace=namespace) > max_uri_bytes
        ):
            batches.append(tuple(current))
            current = [vid]
        else:
            current = candidate

    if current:
        batches.append(tuple(current))
    return batches


def prepare_vector_records(
    embedded: EmbeddedDocument,
    *,
    settings: Settings,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    timeout_seconds: float | None = None,
    max_polls: int | None = None,
) -> PreparedDocumentVectors:
    """Deterministically build and validate Phase 2G VectorRecords prior to I/O."""
    if not isinstance(embedded, EmbeddedDocument):
        raise TypeError("embedded must be an EmbeddedDocument instance")
    if not isinstance(settings, Settings):
        raise TypeError("settings must be a Settings instance")

    validated_bs = _validate_strict_batch_size(batch_size)
    validated_timeout = (
        float(settings.vector_store_timeout_seconds)
        if timeout_seconds is None
        else _validate_positive_timeout(timeout_seconds)
    )
    validated_polls = (
        settings.ingestion_verification_max_polls
        if max_polls is None
        else _validate_strict_max_polls(max_polls)
    )

    if settings.pinecone_metric != _PINECONE_METRIC:
        raise VectorStoreError("Configured Pinecone metric must be cosine")
    if settings.embedding_dimension != _PINECONE_MAX_DIMENSION:
        raise VectorStoreError("Configured embedding_dimension must be 384")
    # Matching dimensionality/metric alone does not establish embedding-space
    # compatibility; require explicit agreement with configured model identity and
    # persist model name/verified revision in record metadata for downstream checks.
    if embedded.embedding_config.model_name != settings.embedding_model_name:
        raise VectorStoreError(
            "EmbeddedDocument embedding model_name is incompatible with configured "
            "Settings.embedding_model_name"
        )
    if embedded.chunking_config.tokenizer_model_name != settings.embedding_model_name:
        raise VectorStoreError(
            "EmbeddedDocument chunking tokenizer_model_name is incompatible with "
            "configured Settings.embedding_model_name"
        )
    if (
        embedded.embedding_config.embedding_dimension != _PINECONE_MAX_DIMENSION
        or embedded.embedding_config.device != "cpu"
        or embedded.embedding_config.normalization != "l2"
    ):
        raise VectorStoreError(
            "EmbeddedDocument configuration is incompatible with 384d CPU L2 storage"
        )

    namespace = resolve_namespace_for_domain(
        embedded.provenance.domain, settings=settings
    )
    fingerprint = compute_ingestion_fingerprint(embedded)
    prov = embedded.provenance

    ordered_chunks = sorted(embedded.chunks, key=lambda ec: ec.chunk.chunk_index)
    records: list[VectorRecord] = []
    seen_ids: set[str] = set()

    for expected_idx, ec in enumerate(ordered_chunks):
        chunk = ec.chunk
        if chunk.chunk_index != expected_idx:
            raise VectorStoreError(
                "Embedded chunks must have sequential chunk_index values"
            )
        vid = format_vector_id(
            document_id=embedded.document_id,
            ingestion_fingerprint=fingerprint,
            chunk_index=chunk.chunk_index,
        )
        if vid in seen_ids:
            raise VectorStoreError("Duplicate deterministic vector_id generated")
        seen_ids.add(vid)

        meta: dict[str, Any] = {
            "document_id": embedded.document_id,
            "domain": prov.domain,
            "title": prov.title,
            "source_url": str(prov.source_url),
            "content_hash_sha256": embedded.content_hash_sha256,
            "ingestion_fingerprint": fingerprint,
            "chunk_index": chunk.chunk_index,
            "segment_index": chunk.segment_index,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "text": chunk.text,
            "embedding_model_name": embedded.embedding_config.model_name,
        }
        if prov.source_version is not None:
            meta["source_version"] = prov.source_version
        if chunk.page_number is not None:
            meta["page_number"] = chunk.page_number
        if embedded.embedding_config.model_revision is not None:
            meta["embedding_model_revision"] = embedded.embedding_config.model_revision

        try:
            record = VectorRecord(vector_id=vid, values=ec.embedding, metadata=meta)
        except Exception:
            raise VectorStoreError(
                "Prepared VectorRecord failed Pinecone invariant validation"
            ) from None

        single_size = estimate_upsert_request_bytes([record], namespace=namespace)
        if single_size > _PINECONE_MAX_REQUEST_BYTES:
            raise VectorStoreError(
                "Prepared vector record exceeds maximum encoded request envelope limit"
            )
        records.append(record)

    config_snapshot = VectorStoreConfigSnapshot(
        index_name=settings.pinecone_index_name,
        namespace=namespace,
        batch_size=validated_bs,
        max_request_bytes=_PINECONE_MAX_REQUEST_BYTES,
        timeout_seconds=validated_timeout,
        verification_max_polls=validated_polls,
        max_retries=0,
    )

    return PreparedDocumentVectors(
        document_id=embedded.document_id,
        content_hash_sha256=embedded.content_hash_sha256,
        ingestion_fingerprint=fingerprint,
        namespace=namespace,
        records=tuple(records),
        config_snapshot=config_snapshot,
    )


def _extract_index_dimension_and_metric(
    desc: Any,
) -> tuple[int | None, str | None]:
    """Extract dense vector schema dimension & metric cleanly for Pinecone 10.3.0."""
    schema = getattr(desc, "schema", None)
    fields = getattr(schema, "fields", None) if schema is not None else None

    if isinstance(fields, Mapping):
        if not fields:
            raise VectorStoreError("Pinecone index schema declares no fields")
        dense_cfgs: list[tuple[str, Any]] = []
        has_reserved_sparse = False
        for field_name, field_obj in fields.items():
            f_type = (
                field_obj.get("type")
                if isinstance(field_obj, Mapping)
                else getattr(field_obj, "type", None)
            )
            cls_name = type(field_obj).__name__
            if cls_name == "DenseVectorField" or f_type == "dense_vector":
                dense_cfgs.append((field_name, field_obj))
            elif cls_name == "SparseVectorField" or f_type == "sparse_vector":
                if field_name == "_sparse_values":
                    has_reserved_sparse = True
                else:
                    raise VectorStoreError(
                        "Pinecone index schema contains unsupported "
                        "sparse/semantic field"
                    )
            elif cls_name == "SemanticTextField" or f_type == "semantic_text":
                raise VectorStoreError(
                    "Pinecone index schema contains unsupported sparse/semantic field"
                )
            elif cls_name == "StringField" or f_type == "string":
                embed_attr = (
                    field_obj.get("embed")
                    if isinstance(field_obj, Mapping)
                    else getattr(field_obj, "embed", None)
                )
                if embed_attr is not None:
                    raise VectorStoreError(
                        "Integrated string embedding schemas are unsupported"
                    )
        if len(dense_cfgs) != 1:
            raise VectorStoreError(
                "Pinecone index schema must define exactly one dense vector field"
            )
        dense_name, dense = dense_cfgs[0]
        if has_reserved_sparse and dense_name != "_values":
            raise VectorStoreError(
                "Pinecone index schema contains unsupported sparse/semantic field"
            )
        dim = (
            dense.get("dimension")
            if isinstance(dense, Mapping)
            else getattr(dense, "dimension", None)
        )
        metric = (
            dense.get("metric")
            if isinstance(dense, Mapping)
            else getattr(dense, "metric", None)
        )
        return dim, metric

    # Fallback when test fake exposes scalar attributes without schema.fields.
    return getattr(desc, "dimension", None), getattr(desc, "metric", None)


def _validate_index_description(desc: Any, *, settings: Settings) -> str:
    """Validate index identity, readiness, 384d cosine schema, and safe HTTPS host."""
    if desc is None:
        raise VectorStoreError("Pinecone index description response was empty")
    idx_name = getattr(desc, "name", None)
    if idx_name != settings.pinecone_index_name:
        raise VectorStoreError("Described Pinecone index name did not match Settings")

    status = getattr(desc, "status", None)
    ready = (
        status.get("ready")
        if isinstance(status, Mapping)
        else getattr(status, "ready", None)
    )
    if ready is not True:
        raise VectorStoreError("Target Pinecone index is not ready for operations")

    dim, metric = _extract_index_dimension_and_metric(desc)
    if (
        isinstance(dim, bool)
        or not isinstance(dim, int)
        or dim != settings.embedding_dimension
    ):
        raise VectorStoreError(
            "Target Pinecone index dimension disagreed with configured dimension"
        )
    if (
        not isinstance(metric, str)
        or metric.strip().lower() != settings.pinecone_metric
    ):
        raise VectorStoreError(
            "Target Pinecone index metric disagreed with Settings.pinecone_metric"
        )

    raw_host = getattr(desc, "host", None)
    try:
        return _validate_https_index_host(raw_host)
    except Exception:
        raise VectorStoreError(
            "Target Pinecone index returned invalid or insecure host"
        ) from None


def _extract_safe_http_status(exc: Exception) -> int | None:
    """Extract a validated numeric HTTP status code from an exception, if present."""
    for attr in ("status", "status_code"):
        val = getattr(exc, attr, None)
        if not isinstance(val, bool) and isinstance(val, int) and 100 <= val <= 599:
            return val
    return None


def _classify_remote_exception(exc: Exception) -> VectorFailureClassification:
    """Classify remote exception conservatively without leaking error payloads."""
    status = getattr(exc, "status", None)
    exc_name = type(exc).__name__

    if status in _AUTH_STATUS_CODES or exc_name in {
        "UnauthorizedError",
        "UnauthorizedException",
        "ForbiddenError",
        "ForbiddenException",
        "PineconeApiKeyError",
    }:
        return "auth_rejected"

    if status in (400, 404, 409, 413, 422) or exc_name in {
        "NotFoundError",
        "NotFoundException",
        "PayloadTooLargeError",
        "ConflictError",
        "FailedPreconditionError",
        "PineconeValueError",
        "ValidationError",
        "PineconeTypeError",
    }:
        return "confirmed_rejection"

    if (
        isinstance(exc, TimeoutError)
        or status in _AMBIGUOUS_STATUS_CODES
        or exc_name
        in {
            "PineconeTimeoutError",
            "PineconeConnectionError",
            "PineconeProtocolError",
            "RateLimitError",
            "RateLimitException",
            "ServiceError",
            "ServiceException",
        }
    ):
        return "ambiguous_transport"

    return "ambiguous_transport"


def _metadata_int_equals(actual: Any, expected: int) -> bool:
    """Compare expected int against JSON/protobuf number representation cleanly."""
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    if isinstance(actual, int):
        return actual == expected
    if not math.isfinite(actual) or not actual.is_integer():
        return False
    return int(actual) == expected


def _metadata_matches_expected(
    returned_meta: Any,
    expected_record: VectorRecord,
) -> bool:
    if not isinstance(returned_meta, Mapping):
        return False
    expected_meta = expected_record.metadata
    if set(returned_meta.keys()) != set(expected_meta.keys()):
        return False
    for key, exp_val in expected_meta.items():
        if key not in returned_meta:
            return False
        act_val = returned_meta[key]
        if isinstance(exp_val, bool):
            if not isinstance(act_val, bool) or act_val is not exp_val:
                return False
        elif isinstance(exp_val, int):
            if not _metadata_int_equals(act_val, exp_val):
                return False
        elif isinstance(exp_val, float):
            if (
                isinstance(act_val, bool)
                or not isinstance(act_val, (int, float))
                or not math.isfinite(act_val)
                or not math.isclose(float(act_val), exp_val, rel_tol=1e-6, abs_tol=1e-6)
            ):
                return False
        elif isinstance(exp_val, tuple):
            if isinstance(act_val, (str, bytes)) or not isinstance(
                act_val, (list, tuple)
            ):
                return False
            if tuple(act_val) != exp_val:
                return False
        else:
            if not isinstance(act_val, str) or act_val != exp_val:
                return False
    return True


def _vector_values_match_expected(
    returned_vals: Any,
    expected_vals: tuple[float, ...],
) -> bool:
    if isinstance(returned_vals, (str, bytes)) or not isinstance(
        returned_vals, Sequence
    ):
        return False
    if len(returned_vals) != len(expected_vals):
        return False
    coords: list[float] = []
    for item in returned_vals:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return False
        as_float = float(item)
        if not math.isfinite(as_float):
            return False
        coords.append(as_float)
    norm = math.hypot(*coords)
    if not math.isfinite(norm) or abs(norm - 1.0) > _VECTOR_NORM_TOLERANCE:
        return False
    return all(
        math.isclose(
            act,
            exp,
            rel_tol=_FLOAT_VERIFY_TOLERANCE,
            abs_tol=_FLOAT_VERIFY_TOLERANCE,
        )
        for act, exp in zip(coords, expected_vals, strict=True)
    )


class PineconeVectorStore:
    """Lazy, default-deny Pinecone adapter for Phase 2G writes, fetches, and deletes.

    Notes:
        - Injected ``client`` instances are trusted testing dependencies and do
          not enforce credential or network boundaries themselves.
        - Configured with ``RetryConfig(max_retries=0)`` and executes sequential
          per-batch HTTP requests with explicit monotonic deadline clamping.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        allow_live_api: bool = False,
        client: VectorStoreClient | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance")
        if not isinstance(allow_live_api, bool):
            raise ValueError("allow_live_api must be a strict boolean")
        if not callable(clock) or not callable(sleep_fn):
            raise ValueError("clock and sleep_fn must be callable")

        self._settings = settings
        self._allow_live_api = allow_live_api
        self._client: VectorStoreClient | None = client
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._verified_host: str | None = None
        self._index_client: VectorStoreIndexClient | None = None

    def _check_deadline(self, deadline: float, message: str) -> float:
        """Return remaining positive budget or raise a sanitized deadline error."""
        remaining = deadline - self._clock()
        if remaining <= 0.0:
            raise VectorStoreError(message)
        return remaining

    def _raise_recovery_error(
        self,
        *,
        operation: Literal["upsert", "delete"],
        resolved_host: str,
        namespace: str,
        confirmed_ids: Sequence[str],
        uncertain_ids: Sequence[str],
        unattempted_ids: Sequence[str],
        failed_batch_index: int,
        classification: VectorFailureClassification,
        message: str,
    ) -> NoReturn:
        detail = VectorOperationRecoveryDetail(
            operation=operation,
            index_name=self._settings.pinecone_index_name,
            index_host=resolved_host,
            namespace=namespace,
            confirmed_vector_ids=tuple(confirmed_ids),
            uncertain_or_failed_vector_ids=tuple(uncertain_ids),
            unattempted_vector_ids=tuple(unattempted_ids),
            failed_batch_index=failed_batch_index,
            classification=classification,
        )
        if classification == "auth_rejected":
            raise VectorStoreAuthError(message, recovery=detail) from None
        if classification in ("ambiguous_transport", "ambiguous_response"):
            raise VectorStoreAmbiguousWriteError(message, recovery=detail) from None
        if classification == "confirmed_rejection":
            if confirmed_ids:
                raise VectorStorePartialWriteError(message, recovery=detail) from None
            raise VectorStoreError(message, recovery=detail) from None
        if classification == "deadline_before_submit":
            if confirmed_ids:
                raise VectorStorePartialWriteError(message, recovery=detail) from None
            raise VectorStoreError(message, recovery=detail) from None
        if unattempted_ids:
            raise VectorStorePartialWriteError(message, recovery=detail) from None
        raise VectorStoreError(message, recovery=detail) from None

    def _build_client(
        self, *, client_timeout: float, deadline: float
    ) -> VectorStoreClient:
        if self._client is not None:
            self._check_deadline(
                deadline,
                "Operation deadline exceeded before Pinecone client verification",
            )
            return self._client
        if not self._allow_live_api:
            raise VectorStoreAuthError(
                "Live Pinecone API access requires explicit allow_live_api=True"
            )
        secret = self._settings.pinecone_api_key
        api_key = secret.get_secret_value().strip() if secret is not None else ""
        if not api_key:
            raise VectorStoreAuthError(
                "PINECONE_API_KEY is required for live Pinecone API operations"
            )
        self._check_deadline(
            deadline,
            "Operation deadline exceeded before Pinecone client initialization",
        )
        try:
            from pinecone import Pinecone, RetryConfig

            client = Pinecone(
                api_key=api_key,
                timeout=client_timeout,
                retry_config=RetryConfig(max_retries=0),
            )
        except Exception as exc:
            cls = _classify_remote_exception(exc)
            if cls == "auth_rejected":
                raise VectorStoreAuthError(
                    "Pinecone client authentication initialization failed"
                ) from None
            raise VectorStoreError("Failed to initialize Pinecone client") from None
        self._check_deadline(
            deadline,
            "Operation deadline exceeded after Pinecone client initialization",
        )
        return client

    def _ensure_ready_index(
        self,
        *,
        deadline: float,
        force_revalidate: bool = False,
    ) -> tuple[VectorStoreIndexClient, str]:
        if (
            self._index_client is not None
            and self._verified_host is not None
            and not force_revalidate
        ):
            self._check_deadline(
                deadline,
                "Operation deadline exceeded before cached Pinecone index operation",
            )
            return self._index_client, self._verified_host

        remaining = self._check_deadline(
            deadline,
            "Operation deadline exceeded before Pinecone index verification",
        )

        # In pinecone==10.3.0, indexes.describe(name) takes only name without a
        # per-call timeout kwarg and relies on client-level timeout; synchronous
        # HTTP requests cannot be cancelled mid-flight once dispatched.
        call_timeout = min(
            float(self._settings.vector_store_timeout_seconds), remaining
        )
        client = self._build_client(client_timeout=call_timeout, deadline=deadline)
        self._check_deadline(
            deadline,
            "Operation deadline exceeded before Pinecone index inspection",
        )

        try:
            desc = client.indexes.describe(self._settings.pinecone_index_name)
        except Exception as exc:
            cls = _classify_remote_exception(exc)
            exc_cls = type(exc).__name__
            http_status = _extract_safe_http_status(exc)
            if cls == "auth_rejected":
                raise VectorStoreAuthError(
                    "Pinecone authorization failed during index inspection",
                    failure_stage="describe",
                    cause_exception_class=exc_cls,
                    http_status=http_status,
                ) from None
            raise VectorStoreError(
                "Failed to inspect target Pinecone index description",
                failure_stage="describe",
                cause_exception_class=exc_cls,
                http_status=http_status,
            ) from None

        self._check_deadline(
            deadline,
            "Operation deadline exceeded during Pinecone index inspection",
        )

        host = _validate_index_description(desc, settings=self._settings)
        if self._verified_host is not None and host != self._verified_host:
            raise VectorStoreHostMismatchError(
                "Pinecone target index resolved host changed unexpectedly during "
                "revalidation"
            )

        self._check_deadline(
            deadline,
            "Operation deadline exceeded after Pinecone index validation",
        )

        try:
            idx_client = client.index(host=host)
        except Exception as exc:
            cls = _classify_remote_exception(exc)
            exc_cls = type(exc).__name__
            http_status = _extract_safe_http_status(exc)
            if cls == "auth_rejected":
                raise VectorStoreAuthError(
                    "Pinecone authorization failed opening data-plane index client",
                    failure_stage="index_initialization",
                    cause_exception_class=exc_cls,
                    http_status=http_status,
                ) from None
            raise VectorStoreError(
                "Failed to open Pinecone data-plane client for verified host",
                failure_stage="index_initialization",
                cause_exception_class=exc_cls,
                http_status=http_status,
            ) from None

        self._check_deadline(
            deadline,
            "Operation deadline exceeded after opening Pinecone data-plane client",
        )

        self._client = client
        self._verified_host = host
        self._index_client = idx_client
        return idx_client, host

    def revalidate_target_index(self, *, timeout_seconds: float | None = None) -> str:
        """Re-describe and validate target Pinecone index, refusing host switches."""
        start_time = self._clock()
        budget = (
            float(self._settings.vector_store_timeout_seconds)
            if timeout_seconds is None
            else _validate_positive_timeout(timeout_seconds)
        )
        deadline = start_time + budget
        _, resolved_host = self._ensure_ready_index(
            deadline=deadline, force_revalidate=True
        )
        return resolved_host

    def _validate_prepared_for_upsert(
        self, prepared: PreparedDocumentVectors
    ) -> PreparedDocumentVectors:
        """Revalidate staged/prepared vector records and target compatibility."""
        if not isinstance(prepared, PreparedDocumentVectors):
            raise TypeError("prepared must be a PreparedDocumentVectors instance")
        if self._settings.pinecone_metric != _PINECONE_METRIC:
            raise VectorStoreError("Configured Pinecone metric must be cosine")
        if self._settings.embedding_dimension != _PINECONE_MAX_DIMENSION:
            raise VectorStoreError("Configured embedding_dimension must be 384")
        cfg = prepared.config_snapshot
        if not isinstance(cfg, VectorStoreConfigSnapshot):
            raise TypeError(
                "prepared.config_snapshot must be VectorStoreConfigSnapshot"
            )
        if cfg.index_name != self._settings.pinecone_index_name:
            raise VectorStoreError(
                "PreparedDocumentVectors index_name disagrees with configured "
                "pinecone_index_name"
            )
        ns = _require_authorized_namespace(prepared.namespace, settings=self._settings)
        if cfg.namespace != ns:
            raise VectorStoreError(
                "PreparedDocumentVectors namespace disagrees with config_snapshot"
            )
        if cfg.dimension != _PINECONE_MAX_DIMENSION or cfg.metric != _PINECONE_METRIC:
            raise VectorStoreError(
                "PreparedDocumentVectors target schema is incompatible with 384d cosine"
            )
        if not prepared.records:
            raise VectorStoreError(
                "PreparedDocumentVectors must contain at least 1 record"
            )

        validated_records: list[VectorRecord] = []
        seen_ids: set[str] = set()
        for expected_idx, rec in enumerate(prepared.records):
            vrec = (
                rec
                if isinstance(rec, VectorRecord)
                else VectorRecord.model_validate(rec)
            )
            if vrec.vector_id in seen_ids:
                raise VectorStoreError("Duplicate vector_id in PreparedDocumentVectors")
            seen_ids.add(vrec.vector_id)
            meta = vrec.metadata
            if meta["document_id"] != prepared.document_id:
                raise VectorStoreError("Prepared record document_id mismatch")
            if meta["content_hash_sha256"] != prepared.content_hash_sha256:
                raise VectorStoreError("Prepared record content_hash_sha256 mismatch")
            if meta["ingestion_fingerprint"] != prepared.ingestion_fingerprint:
                raise VectorStoreError("Prepared record ingestion_fingerprint mismatch")
            if meta["chunk_index"] != expected_idx:
                raise VectorStoreError(
                    "Prepared records must have sequential chunk_index values"
                )
            if meta["embedding_model_name"] != self._settings.embedding_model_name:
                raise VectorStoreError(
                    "Prepared record embedding_model_name disagrees with Settings"
                )
            single_size = estimate_upsert_request_bytes([vrec], namespace=ns)
            if single_size > cfg.max_request_bytes:
                raise VectorStoreError(
                    "Prepared vector record exceeds configured max_request_bytes"
                )
            validated_records.append(vrec)

        return PreparedDocumentVectors(
            document_id=prepared.document_id,
            content_hash_sha256=prepared.content_hash_sha256,
            ingestion_fingerprint=prepared.ingestion_fingerprint,
            namespace=ns,
            records=tuple(validated_records),
            config_snapshot=cfg,
        )

    def _upsert_prepared_internal(
        self,
        prepared: PreparedDocumentVectors,
        *,
        start_time: float,
        deadline: float,
    ) -> UpsertResult:
        all_ids = [rec.vector_id for rec in prepared.records]
        batches = _split_upsert_batches(
            prepared.records,
            namespace=prepared.namespace,
            batch_size=prepared.config_snapshot.batch_size,
            max_request_bytes=prepared.config_snapshot.max_request_bytes,
        )
        self._check_deadline(
            deadline,
            "Operation deadline exceeded during vector payload preparation",
        )

        index_client, resolved_host = self._ensure_ready_index(deadline=deadline)
        self._check_deadline(
            deadline,
            "Operation deadline exceeded before first batch upsert submission",
        )

        confirmed_ids: list[str] = []
        lsn_committed: int | None = None

        for batch_idx, batch in enumerate(batches):
            batch_ids = [rec.vector_id for rec in batch]
            unattempted_from_here = all_ids[len(confirmed_ids) :]
            unattempted_after_batch = all_ids[len(confirmed_ids) + len(batch_ids) :]

            payloads = [rec.to_sdk_payload() for rec in batch]
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                self._raise_recovery_error(
                    operation="upsert",
                    resolved_host=resolved_host,
                    namespace=prepared.namespace,
                    confirmed_ids=confirmed_ids,
                    uncertain_ids=(),
                    unattempted_ids=unattempted_from_here,
                    failed_batch_index=batch_idx,
                    classification="deadline_before_submit",
                    message=(
                        "Pinecone upsert deadline exceeded before batch submission"
                    ),
                )

            per_call_timeout = min(
                float(self._settings.vector_store_timeout_seconds), remaining
            )
            try:
                resp = index_client.upsert(
                    vectors=payloads,
                    namespace=prepared.namespace,
                    batch_size=None,
                    show_progress=False,
                    timeout=per_call_timeout,
                )
            except Exception as exc:
                cls = _classify_remote_exception(exc)
                msg_by_cls = {
                    "auth_rejected": (
                        "Pinecone rejected credentials during batch upsert"
                    ),
                    "confirmed_rejection": (
                        "Pinecone rejected a subsequent upsert batch after earlier "
                        "batches committed"
                        if confirmed_ids
                        else "Pinecone rejected batch upsert request"
                    ),
                }
                self._raise_recovery_error(
                    operation="upsert",
                    resolved_host=resolved_host,
                    namespace=prepared.namespace,
                    confirmed_ids=confirmed_ids,
                    uncertain_ids=batch_ids,
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification=cls,
                    message=msg_by_cls.get(
                        cls,
                        "Pinecone batch upsert failed with an ambiguous outcome",
                    ),
                )

            try:
                upserted_count = getattr(resp, "upserted_count", None)
                resp_info = getattr(resp, "response_info", None)
                raw_lsn = (
                    getattr(resp_info, "lsn_committed", None)
                    if resp_info is not None
                    else None
                )
            except Exception:
                self._raise_recovery_error(
                    operation="upsert",
                    resolved_host=resolved_host,
                    namespace=prepared.namespace,
                    confirmed_ids=confirmed_ids,
                    uncertain_ids=batch_ids,
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification="ambiguous_response",
                    message=(
                        "Failed while inspecting Pinecone batch upsert response payload"
                    ),
                )

            if (
                isinstance(upserted_count, bool)
                or not isinstance(upserted_count, int)
                or upserted_count != len(batch)
            ):
                self._raise_recovery_error(
                    operation="upsert",
                    resolved_host=resolved_host,
                    namespace=prepared.namespace,
                    confirmed_ids=confirmed_ids,
                    uncertain_ids=batch_ids,
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification="ambiguous_response",
                    message=(
                        "Pinecone upsert response count mismatched submitted batch"
                    ),
                )

            confirmed_ids.extend(batch_ids)
            if (
                not isinstance(raw_lsn, bool)
                and isinstance(raw_lsn, int)
                and raw_lsn >= 0
            ):
                lsn_committed = raw_lsn

            try:
                after_batch_time = self._clock()
            except Exception:
                self._raise_recovery_error(
                    operation="upsert",
                    resolved_host=resolved_host,
                    namespace=prepared.namespace,
                    confirmed_ids=confirmed_ids,
                    uncertain_ids=(),
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification="post_confirmation_error",
                    message=(
                        "Internal error evaluating clock after Pinecone batch upsert"
                    ),
                )

            if after_batch_time > deadline:
                self._raise_recovery_error(
                    operation="upsert",
                    resolved_host=resolved_host,
                    namespace=prepared.namespace,
                    confirmed_ids=confirmed_ids,
                    uncertain_ids=(),
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification="late_confirmed_deadline",
                    message=(
                        "Pinecone upsert batch confirmed after operation deadline "
                        "elapsed"
                    ),
                )

        last_batch_idx = len(batches) - 1
        try:
            end_time = self._clock()
        except Exception:
            self._raise_recovery_error(
                operation="upsert",
                resolved_host=resolved_host,
                namespace=prepared.namespace,
                confirmed_ids=confirmed_ids,
                uncertain_ids=(),
                unattempted_ids=(),
                failed_batch_index=last_batch_idx,
                classification="post_confirmation_error",
                message=("Internal error finalizing Pinecone upsert operation timing"),
            )

        if end_time > deadline:
            self._raise_recovery_error(
                operation="upsert",
                resolved_host=resolved_host,
                namespace=prepared.namespace,
                confirmed_ids=confirmed_ids,
                uncertain_ids=(),
                unattempted_ids=(),
                failed_batch_index=last_batch_idx,
                classification="late_confirmed_deadline",
                message=("Pinecone upsert completed after operation deadline elapsed"),
            )

        try:
            duration_ms = round(max(0.0, end_time - start_time) * 1000.0, 2)
            result = UpsertResult(
                document_id=prepared.document_id,
                content_hash_sha256=prepared.content_hash_sha256,
                ingestion_fingerprint=prepared.ingestion_fingerprint,
                index_name=self._settings.pinecone_index_name,
                index_host=resolved_host,
                namespace=prepared.namespace,
                attempted_count=len(all_ids),
                upserted_count=len(confirmed_ids),
                batch_count=len(batches),
                vector_ids=tuple(confirmed_ids),
                lsn_committed=lsn_committed,
                duration_ms=duration_ms,
            )
        except Exception:
            self._raise_recovery_error(
                operation="upsert",
                resolved_host=resolved_host,
                namespace=prepared.namespace,
                confirmed_ids=confirmed_ids,
                uncertain_ids=(),
                unattempted_ids=(),
                failed_batch_index=last_batch_idx,
                classification="post_confirmation_error",
                message=(
                    "Failed constructing validated UpsertResult after Pinecone write"
                ),
            )

        logger.info(
            "vectors_upserted",
            document_id=result.document_id,
            namespace=result.namespace,
            upserted_count=result.upserted_count,
            batch_count=result.batch_count,
            fingerprint_prefix=result.ingestion_fingerprint[:12],
            duration_ms=result.duration_ms,
        )
        return result

    def upsert_prepared_vectors(
        self,
        prepared: PreparedDocumentVectors,
        *,
        timeout_seconds: float | None = None,
    ) -> UpsertResult:
        """Revalidate and upsert exact staged/prepared ``PreparedDocumentVectors``."""
        start_time = self._clock()
        validated = self._validate_prepared_for_upsert(prepared)
        budget = (
            float(validated.config_snapshot.timeout_seconds)
            if timeout_seconds is None
            else _validate_positive_timeout(timeout_seconds)
        )
        deadline = start_time + budget
        return self._upsert_prepared_internal(
            validated, start_time=start_time, deadline=deadline
        )

    def upsert_embedded_document(
        self,
        embedded: EmbeddedDocument,
        *,
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
        timeout_seconds: float | None = None,
    ) -> UpsertResult:
        """Prepare, validate, and upsert an EmbeddedDocument in sequential batches."""
        start_time = self._clock()
        budget = (
            float(self._settings.vector_store_timeout_seconds)
            if timeout_seconds is None
            else _validate_positive_timeout(timeout_seconds)
        )
        deadline = start_time + budget

        prepared = prepare_vector_records(
            embedded,
            settings=self._settings,
            batch_size=batch_size,
            timeout_seconds=budget,
        )
        return self._upsert_prepared_internal(
            prepared, start_time=start_time, deadline=deadline
        )

    def _fetch_batches_once(
        self,
        *,
        index_client: VectorStoreIndexClient,
        fetch_batches: Sequence[tuple[str, ...]],
        validated_ns: str,
        expected_ids: tuple[str, ...],
        deadline: float,
        last_missing: tuple[str, ...],
    ) -> dict[str, Any]:
        """Execute one deadline-bounded fetch pass across URI-split batches."""
        fetched_vectors: dict[str, Any] = {}
        for batch_ids in fetch_batches:
            batch_expected_set = set(batch_ids)
            rem_batch = deadline - self._clock()
            if rem_batch <= 0.0:
                raise VectorStoreVerificationError(
                    "Pinecone fetch verification exceeded deadline mid-poll",
                    missing_ids=last_missing,
                )
            call_timeout = min(
                float(self._settings.vector_store_timeout_seconds), rem_batch
            )
            try:
                resp = index_client.fetch(
                    ids=list(batch_ids),
                    namespace=validated_ns,
                    timeout=call_timeout,
                )
            except Exception as exc:
                cls = _classify_remote_exception(exc)
                if cls == "auth_rejected":
                    raise VectorStoreAuthError(
                        "Pinecone rejected credentials during vector fetch"
                    ) from None
                raise VectorStoreVerificationError(
                    "Pinecone fetch verification request failed",
                    missing_ids=last_missing,
                ) from None

            if self._clock() > deadline:
                raise VectorStoreVerificationError(
                    "Pinecone fetch response returned after operation deadline",
                    missing_ids=last_missing,
                )

            try:
                resp_ns = getattr(resp, "namespace", None)
                vectors_map = getattr(resp, "vectors", None)
            except Exception:
                raise VectorStoreVerificationError(
                    "Pinecone fetch verification failed processing response envelope",
                    missing_ids=last_missing,
                ) from None

            if not isinstance(resp_ns, str) or resp_ns != validated_ns:
                raise VectorStoreVerificationError(
                    "Pinecone fetch response returned missing or mismatched namespace",
                    missing_ids=expected_ids,
                )

            if not isinstance(vectors_map, Mapping):
                raise VectorStoreVerificationError(
                    "Pinecone fetch response returned malformed vectors container",
                    missing_ids=expected_ids,
                )
            for key, vec_obj in vectors_map.items():
                if (
                    not isinstance(key, str)
                    or key not in batch_expected_set
                    or key in fetched_vectors
                ):
                    raise VectorStoreVerificationError(
                        "Pinecone fetch response contained unexpected or "
                        "out-of-batch vector ID",
                        missing_ids=last_missing,
                    )
                fetched_vectors[key] = vec_obj
        return fetched_vectors

    def verify_vectors_present(
        self,
        expected_records: Sequence[VectorRecord],
        *,
        namespace: str,
        document_id: str | None = None,
        max_polls: int | None = None,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float | None = None,
    ) -> VerificationResult:
        """Poll fetch-by-ID strictly verifying IDs, namespace, metadata, and vectors."""
        start_time = self._clock()
        if (
            isinstance(expected_records, (str, bytes))
            or not isinstance(expected_records, Sequence)
            or not expected_records
        ):
            raise ValueError(
                "expected_records must be a non-empty sequence of VectorRecord"
            )
        records_list: list[VectorRecord] = []
        seen_ids: set[str] = set()
        for rec in expected_records:
            if not isinstance(rec, VectorRecord):
                raise TypeError("expected_records items must be VectorRecord instances")
            if rec.vector_id in seen_ids:
                raise ValueError("Duplicate vector_id in expected_records")
            seen_ids.add(rec.vector_id)
            records_list.append(rec)

        validated_ns = _require_authorized_namespace(namespace, settings=self._settings)
        effective_polls = (
            self._settings.ingestion_verification_max_polls
            if max_polls is None
            else _validate_strict_max_polls(max_polls)
        )
        interval = _validate_non_negative_interval(
            poll_interval_seconds, field_name="poll_interval_seconds"
        )
        budget = (
            float(self._settings.vector_store_timeout_seconds)
            if timeout_seconds is None
            else _validate_positive_timeout(timeout_seconds)
        )
        deadline = start_time + budget

        expected_by_id = {rec.vector_id: rec for rec in records_list}
        expected_ids = tuple(rec.vector_id for rec in records_list)
        fetch_batches = _split_fetch_batches(expected_ids, namespace=validated_ns)
        if self._clock() > deadline:
            raise VectorStoreVerificationError(
                "Pinecone fetch verification exceeded operation deadline before start",
                missing_ids=expected_ids,
            )

        index_client, resolved_host = self._ensure_ready_index(deadline=deadline)
        if self._clock() > deadline:
            raise VectorStoreVerificationError(
                "Pinecone fetch verification exceeded deadline after index validation",
                missing_ids=expected_ids,
            )

        polls_used = 0
        last_missing: tuple[str, ...] = expected_ids

        for poll_idx in range(1, effective_polls + 1):
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                raise VectorStoreVerificationError(
                    "Pinecone fetch verification exceeded operation deadline",
                    missing_ids=last_missing,
                )

            polls_used = poll_idx
            fetched_vectors = self._fetch_batches_once(
                index_client=index_client,
                fetch_batches=fetch_batches,
                validated_ns=validated_ns,
                expected_ids=expected_ids,
                deadline=deadline,
                last_missing=last_missing,
            )

            verified_now: list[str] = []
            missing_now: list[str] = []
            mismatched_now: list[str] = []

            try:
                for vid in expected_ids:
                    vec_obj = fetched_vectors.get(vid)
                    if vec_obj is None:
                        missing_now.append(vid)
                        continue
                    returned_id = getattr(vec_obj, "id", None)
                    returned_meta = getattr(vec_obj, "metadata", None)
                    returned_vals = getattr(vec_obj, "values", None)
                    exp_rec = expected_by_id[vid]
                    if (
                        not isinstance(returned_id, str)
                        or returned_id != vid
                        or not _metadata_matches_expected(returned_meta, exp_rec)
                        or not _vector_values_match_expected(
                            returned_vals, exp_rec.values
                        )
                    ):
                        mismatched_now.append(vid)
                    else:
                        verified_now.append(vid)
            except Exception:
                raise VectorStoreVerificationError(
                    "Pinecone fetch verification failed inspecting fetched records",
                    missing_ids=last_missing,
                ) from None

            if mismatched_now:
                raise VectorStoreVerificationError(
                    "Pinecone fetch verification detected vector identity, metadata, "
                    "or float value mismatch",
                    missing_ids=tuple(missing_now),
                    mismatched_ids=tuple(mismatched_now),
                )

            last_missing = tuple(missing_now)

            if not missing_now:
                try:
                    end_time = self._clock()
                except Exception:
                    raise VectorStoreVerificationError(
                        "Internal error evaluating clock after vector verification",
                        missing_ids=(),
                    ) from None
                if end_time > deadline:
                    raise VectorStoreVerificationError(
                        "Pinecone fetch verification exceeded deadline prior to "
                        "completion",
                        missing_ids=(),
                    )
                try:
                    duration_ms = round(max(0.0, end_time - start_time) * 1000.0, 2)
                    result = VerificationResult(
                        document_id=document_id,
                        index_name=self._settings.pinecone_index_name,
                        index_host=resolved_host,
                        namespace=validated_ns,
                        expected_ids=expected_ids,
                        verified_ids=tuple(verified_now),
                        missing_ids=(),
                        mismatched_ids=(),
                        polls_used=polls_used,
                        verified=True,
                        duration_ms=duration_ms,
                    )
                except Exception:
                    raise VectorStoreVerificationError(
                        "Failed constructing validated VerificationResult",
                        missing_ids=(),
                    ) from None
                logger.info(
                    "vectors_verified",
                    document_id=document_id,
                    namespace=validated_ns,
                    verified_count=len(result.verified_ids),
                    polls_used=polls_used,
                    duration_ms=duration_ms,
                )
                return result

            if poll_idx < effective_polls and interval > 0.0:
                rem_after_poll = deadline - self._clock()
                if rem_after_poll <= 0.0:
                    raise VectorStoreVerificationError(
                        "Pinecone fetch verification exhausted deadline before retry",
                        missing_ids=last_missing,
                    )
                self._sleep_fn(min(interval, rem_after_poll))

        raise VectorStoreVerificationError(
            "Pinecone fetch verification exhausted maximum polls with missing records",
            missing_ids=last_missing,
        )

    def verify_ids_present(
        self,
        vector_ids: Sequence[str],
        *,
        namespace: str,
        document_id: str | None = None,
        max_polls: int | None = None,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float | None = None,
    ) -> IdPresenceVerificationResult:
        """Poll fetch-by-ID checking only remote ID existence (no metadata/float check).

        Callers must not treat ``IdPresenceVerificationResult`` as strict full
        content/vector verification.
        """
        start_time = self._clock()
        expected_ids = _validate_unique_vector_id_tuple(
            vector_ids, field_name="vector_ids"
        )
        if not expected_ids:
            raise ValueError("vector_ids must be non-empty for verify_ids_present")
        validated_ns = _require_authorized_namespace(namespace, settings=self._settings)
        effective_polls = (
            self._settings.ingestion_verification_max_polls
            if max_polls is None
            else _validate_strict_max_polls(max_polls)
        )
        interval = _validate_non_negative_interval(
            poll_interval_seconds, field_name="poll_interval_seconds"
        )
        budget = (
            float(self._settings.vector_store_timeout_seconds)
            if timeout_seconds is None
            else _validate_positive_timeout(timeout_seconds)
        )
        deadline = start_time + budget
        fetch_batches = _split_fetch_batches(expected_ids, namespace=validated_ns)

        if self._clock() > deadline:
            raise VectorStoreVerificationError(
                "Pinecone ID-presence check exceeded operation deadline before start",
                missing_ids=expected_ids,
            )
        index_client, resolved_host = self._ensure_ready_index(deadline=deadline)
        if self._clock() > deadline:
            raise VectorStoreVerificationError(
                "Pinecone ID-presence check exceeded deadline after index validation",
                missing_ids=expected_ids,
            )

        polls_used = 0
        last_missing: tuple[str, ...] = expected_ids

        for poll_idx in range(1, effective_polls + 1):
            if (deadline - self._clock()) <= 0.0:
                raise VectorStoreVerificationError(
                    "Pinecone ID-presence check exceeded operation deadline",
                    missing_ids=last_missing,
                )
            polls_used = poll_idx
            fetched_vectors = self._fetch_batches_once(
                index_client=index_client,
                fetch_batches=fetch_batches,
                validated_ns=validated_ns,
                expected_ids=expected_ids,
                deadline=deadline,
                last_missing=last_missing,
            )

            present_now: list[str] = []
            missing_now: list[str] = []
            mismatched_now: list[str] = []
            try:
                for vid in expected_ids:
                    vec_obj = fetched_vectors.get(vid)
                    if vec_obj is None:
                        missing_now.append(vid)
                        continue
                    returned_id = getattr(vec_obj, "id", None)
                    if not isinstance(returned_id, str) or returned_id != vid:
                        mismatched_now.append(vid)
                    else:
                        present_now.append(vid)
            except Exception:
                raise VectorStoreVerificationError(
                    "Pinecone ID-presence check failed inspecting fetched records",
                    missing_ids=last_missing,
                ) from None

            if mismatched_now:
                raise VectorStoreVerificationError(
                    "Pinecone ID-presence check detected returned vector.id mismatch",
                    missing_ids=tuple(missing_now),
                    mismatched_ids=tuple(mismatched_now),
                )

            last_missing = tuple(missing_now)
            if not missing_now:
                try:
                    end_time = self._clock()
                except Exception:
                    raise VectorStoreVerificationError(
                        "Internal error evaluating clock after ID-presence check",
                        missing_ids=(),
                    ) from None
                if end_time > deadline:
                    raise VectorStoreVerificationError(
                        "Pinecone ID-presence check exceeded deadline before "
                        "completion",
                        missing_ids=(),
                    )
                try:
                    duration_ms = round(max(0.0, end_time - start_time) * 1000.0, 2)
                    result = IdPresenceVerificationResult(
                        document_id=document_id,
                        index_name=self._settings.pinecone_index_name,
                        index_host=resolved_host,
                        namespace=validated_ns,
                        checked_ids=expected_ids,
                        present_ids=tuple(present_now),
                        missing_ids=(),
                        polls_used=polls_used,
                        all_present=True,
                        duration_ms=duration_ms,
                    )
                except Exception:
                    raise VectorStoreVerificationError(
                        "Failed constructing IdPresenceVerificationResult",
                        missing_ids=(),
                    ) from None
                logger.info(
                    "vectors_id_presence_verified",
                    document_id=document_id,
                    namespace=validated_ns,
                    checked_count=len(expected_ids),
                    polls_used=polls_used,
                    duration_ms=duration_ms,
                )
                return result

            if poll_idx < effective_polls and interval > 0.0:
                rem_after_poll = deadline - self._clock()
                if rem_after_poll <= 0.0:
                    raise VectorStoreVerificationError(
                        "Pinecone ID-presence check exhausted deadline before retry",
                        missing_ids=last_missing,
                    )
                self._sleep_fn(min(interval, rem_after_poll))

        raise VectorStoreVerificationError(
            "Pinecone ID-presence check exhausted maximum polls with missing IDs",
            missing_ids=last_missing,
        )

    def verify_vectors_absent(
        self,
        vector_ids: Sequence[str],
        *,
        namespace: str,
        document_id: str | None = None,
        max_polls: int | None = None,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        timeout_seconds: float | None = None,
    ) -> AbsenceVerificationResult:
        """Poll fetch-by-ID confirming retired IDs are absent from fetch reads.

        Note: Confirmed fetch absence does not guarantee immediate query-index
        compaction or query-time invisibility on Pinecone Serverless.
        """
        start_time = self._clock()
        checked_ids = _validate_unique_vector_id_tuple(
            vector_ids, field_name="vector_ids"
        )
        if not checked_ids:
            raise ValueError("vector_ids must be non-empty for verify_vectors_absent")
        validated_ns = _require_authorized_namespace(namespace, settings=self._settings)
        effective_polls = (
            self._settings.ingestion_verification_max_polls
            if max_polls is None
            else _validate_strict_max_polls(max_polls)
        )
        interval = _validate_non_negative_interval(
            poll_interval_seconds, field_name="poll_interval_seconds"
        )
        budget = (
            float(self._settings.vector_store_timeout_seconds)
            if timeout_seconds is None
            else _validate_positive_timeout(timeout_seconds)
        )
        deadline = start_time + budget
        fetch_batches = _split_fetch_batches(checked_ids, namespace=validated_ns)

        if self._clock() > deadline:
            raise VectorStoreVerificationError(
                "Pinecone absence verification exceeded operation deadline before "
                "start",
                mismatched_ids=checked_ids,
            )
        index_client, resolved_host = self._ensure_ready_index(deadline=deadline)
        if self._clock() > deadline:
            raise VectorStoreVerificationError(
                "Pinecone absence verification exceeded deadline after index "
                "validation",
                mismatched_ids=checked_ids,
            )

        polls_used = 0
        last_remaining: tuple[str, ...] = checked_ids

        for poll_idx in range(1, effective_polls + 1):
            if (deadline - self._clock()) <= 0.0:
                raise VectorStoreVerificationError(
                    "Pinecone absence verification exceeded operation deadline",
                    mismatched_ids=last_remaining,
                )
            polls_used = poll_idx
            fetched_vectors = self._fetch_batches_once(
                index_client=index_client,
                fetch_batches=fetch_batches,
                validated_ns=validated_ns,
                expected_ids=checked_ids,
                deadline=deadline,
                last_missing=(),
            )

            remaining_now: list[str] = []
            bad_id_now: list[str] = []
            try:
                for vid in checked_ids:
                    vec_obj = fetched_vectors.get(vid)
                    if vec_obj is None:
                        continue
                    returned_id = getattr(vec_obj, "id", None)
                    if not isinstance(returned_id, str) or returned_id != vid:
                        bad_id_now.append(vid)
                    else:
                        remaining_now.append(vid)
            except Exception:
                raise VectorStoreVerificationError(
                    "Pinecone absence verification failed inspecting fetched records",
                    mismatched_ids=last_remaining,
                ) from None

            if bad_id_now:
                raise VectorStoreVerificationError(
                    "Pinecone absence verification detected returned vector.id "
                    "mismatch",
                    mismatched_ids=tuple(bad_id_now),
                )

            last_remaining = tuple(remaining_now)
            if not remaining_now:
                try:
                    end_time = self._clock()
                except Exception:
                    raise VectorStoreVerificationError(
                        "Internal error evaluating clock after absence verification",
                        mismatched_ids=(),
                    ) from None
                if end_time > deadline:
                    raise VectorStoreVerificationError(
                        "Pinecone absence verification exceeded deadline before "
                        "completion",
                        mismatched_ids=(),
                    )
                try:
                    duration_ms = round(max(0.0, end_time - start_time) * 1000.0, 2)
                    result = AbsenceVerificationResult(
                        document_id=document_id,
                        index_name=self._settings.pinecone_index_name,
                        index_host=resolved_host,
                        namespace=validated_ns,
                        checked_ids=checked_ids,
                        absent_ids=checked_ids,
                        remaining_ids=(),
                        polls_used=polls_used,
                        all_absent=True,
                        duration_ms=duration_ms,
                    )
                except Exception:
                    raise VectorStoreVerificationError(
                        "Failed constructing AbsenceVerificationResult",
                        mismatched_ids=(),
                    ) from None
                logger.info(
                    "vectors_absence_verified",
                    document_id=document_id,
                    namespace=validated_ns,
                    checked_count=len(checked_ids),
                    polls_used=polls_used,
                    duration_ms=duration_ms,
                )
                return result

            if poll_idx < effective_polls and interval > 0.0:
                rem_after_poll = deadline - self._clock()
                if rem_after_poll <= 0.0:
                    raise VectorStoreVerificationError(
                        "Pinecone absence verification exhausted deadline before retry",
                        mismatched_ids=last_remaining,
                    )
                self._sleep_fn(min(interval, rem_after_poll))

        raise VectorStoreVerificationError(
            "Pinecone absence verification exhausted maximum polls with remaining IDs",
            mismatched_ids=last_remaining,
            remaining_ids=last_remaining,
        )

    def delete_vectors(
        self,
        vector_ids: Sequence[str],
        *,
        namespace: str,
        batch_size: int = DEFAULT_DELETE_BATCH_SIZE,
        timeout_seconds: float | None = None,
        revalidate_index: bool = False,
    ) -> DeleteResult:
        """Request explicit vector deletion without delete_all or filters.

        Returning ``DeleteResult`` confirms only that Pinecone accepted explicit
        delete requests; callers must not treat deletion acknowledgement as verified
        immediate remote absence without separate fetch verification.
        """
        if not isinstance(revalidate_index, bool):
            raise ValueError("revalidate_index must be a strict boolean")
        start_time = self._clock()
        validated_ids = _validate_unique_vector_id_tuple(
            vector_ids, field_name="vector_ids"
        )
        if not validated_ids:
            raise ValueError("vector_ids must be non-empty for explicit deletion")
        validated_ns = _require_authorized_namespace(namespace, settings=self._settings)
        validated_bs = _validate_strict_batch_size(batch_size)
        budget = (
            float(self._settings.vector_store_timeout_seconds)
            if timeout_seconds is None
            else _validate_positive_timeout(timeout_seconds)
        )
        deadline = start_time + budget

        batches = [
            validated_ids[idx : idx + validated_bs]
            for idx in range(0, len(validated_ids), validated_bs)
        ]
        self._check_deadline(
            deadline,
            "Operation deadline exceeded during vector deletion batch planning",
        )

        index_client, resolved_host = self._ensure_ready_index(
            deadline=deadline, force_revalidate=revalidate_index
        )
        self._check_deadline(
            deadline,
            "Operation deadline exceeded before first vector deletion submission",
        )
        confirmed_deleted: list[str] = []

        for batch_idx, batch in enumerate(batches):
            unattempted_from_here = validated_ids[len(confirmed_deleted) :]
            unattempted_after_batch = validated_ids[
                len(confirmed_deleted) + len(batch) :
            ]
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                self._raise_recovery_error(
                    operation="delete",
                    resolved_host=resolved_host,
                    namespace=validated_ns,
                    confirmed_ids=confirmed_deleted,
                    uncertain_ids=(),
                    unattempted_ids=unattempted_from_here,
                    failed_batch_index=batch_idx,
                    classification="deadline_before_submit",
                    message=(
                        "Pinecone deletion deadline exceeded before batch submission"
                    ),
                )

            per_call_timeout = min(
                float(self._settings.vector_store_timeout_seconds), remaining
            )
            try:
                index_client.delete(
                    ids=list(batch),
                    delete_all=False,
                    filter=None,
                    namespace=validated_ns,
                    timeout=per_call_timeout,
                )
            except Exception as exc:
                cls = _classify_remote_exception(exc)
                msg_by_cls = {
                    "auth_rejected": (
                        "Pinecone rejected credentials during vector deletion"
                    ),
                    "confirmed_rejection": (
                        "Pinecone rejected a deletion batch after earlier batches"
                        if confirmed_deleted
                        else "Pinecone rejected vector deletion request"
                    ),
                }
                self._raise_recovery_error(
                    operation="delete",
                    resolved_host=resolved_host,
                    namespace=validated_ns,
                    confirmed_ids=confirmed_deleted,
                    uncertain_ids=batch,
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification=cls,
                    message=msg_by_cls.get(
                        cls,
                        "Pinecone vector deletion failed with an ambiguous outcome",
                    ),
                )

            confirmed_deleted.extend(batch)
            try:
                after_batch_time = self._clock()
            except Exception:
                self._raise_recovery_error(
                    operation="delete",
                    resolved_host=resolved_host,
                    namespace=validated_ns,
                    confirmed_ids=confirmed_deleted,
                    uncertain_ids=(),
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification="post_confirmation_error",
                    message=(
                        "Internal error evaluating clock after Pinecone batch deletion"
                    ),
                )

            if after_batch_time > deadline:
                self._raise_recovery_error(
                    operation="delete",
                    resolved_host=resolved_host,
                    namespace=validated_ns,
                    confirmed_ids=confirmed_deleted,
                    uncertain_ids=(),
                    unattempted_ids=unattempted_after_batch,
                    failed_batch_index=batch_idx,
                    classification="late_confirmed_deadline",
                    message=(
                        "Pinecone deletion batch acknowledged after operation deadline "
                        "elapsed"
                    ),
                )

        last_batch_idx = len(batches) - 1
        try:
            end_time = self._clock()
        except Exception:
            self._raise_recovery_error(
                operation="delete",
                resolved_host=resolved_host,
                namespace=validated_ns,
                confirmed_ids=confirmed_deleted,
                uncertain_ids=(),
                unattempted_ids=(),
                failed_batch_index=last_batch_idx,
                classification="post_confirmation_error",
                message=("Internal error finalizing Pinecone vector deletion timing"),
            )

        if end_time > deadline:
            self._raise_recovery_error(
                operation="delete",
                resolved_host=resolved_host,
                namespace=validated_ns,
                confirmed_ids=confirmed_deleted,
                uncertain_ids=(),
                unattempted_ids=(),
                failed_batch_index=last_batch_idx,
                classification="late_confirmed_deadline",
                message=(
                    "Pinecone vector deletion completed after operation deadline "
                    "elapsed"
                ),
            )

        try:
            duration_ms = round(max(0.0, end_time - start_time) * 1000.0, 2)
            result = DeleteResult(
                index_name=self._settings.pinecone_index_name,
                index_host=resolved_host,
                namespace=validated_ns,
                deleted_ids=validated_ids,
                batch_count=len(batches),
                duration_ms=duration_ms,
            )
        except Exception:
            self._raise_recovery_error(
                operation="delete",
                resolved_host=resolved_host,
                namespace=validated_ns,
                confirmed_ids=confirmed_deleted,
                uncertain_ids=(),
                unattempted_ids=(),
                failed_batch_index=last_batch_idx,
                classification="post_confirmation_error",
                message=(
                    "Failed constructing validated DeleteResult after Pinecone deletion"
                ),
            )

        logger.info(
            "vectors_delete_requested",
            namespace=validated_ns,
            deleted_count=len(validated_ids),
            batch_count=len(batches),
            duration_ms=duration_ms,
        )
        return result

    def query_namespace(
        self,
        *,
        vector: Sequence[float],
        namespace: str,
        top_k: int,
        deadline: float | None = None,
    ) -> Any:
        """Execute a deadline-bounded dense similarity query on one namespace."""
        validated_ns = _require_authorized_namespace(namespace, settings=self._settings)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise VectorStoreError("top_k must be a positive integer")
        if len(vector) != self._settings.embedding_dimension:
            raise VectorStoreError(
                "Query vector dimension did not match configured embedding dimension"
            )

        effective_deadline = (
            deadline
            if deadline is not None
            else self._clock() + float(self._settings.vector_store_timeout_seconds)
        )
        index_client, _ = self._ensure_ready_index(deadline=effective_deadline)
        remaining = self._check_deadline(
            effective_deadline,
            "Operation deadline exceeded before Pinecone query submission",
        )
        call_timeout = min(
            float(self._settings.vector_store_timeout_seconds),
            remaining,
        )
        try:
            response = index_client.query(
                top_k=top_k,
                vector=[float(v) for v in vector],
                namespace=validated_ns,
                include_values=False,
                include_metadata=True,
                timeout=call_timeout,
            )
        except Exception as exc:
            cls = _classify_remote_exception(exc)
            exc_cls = type(exc).__name__
            http_status = _extract_safe_http_status(exc)
            if cls == "auth_rejected":
                raise VectorStoreAuthError(
                    "Pinecone rejected credentials during vector query",
                    failure_stage="query",
                    cause_exception_class=exc_cls,
                    http_status=http_status,
                ) from None
            if (
                isinstance(exc, TimeoutError)
                or type(exc).__name__ == "PineconeTimeoutError"
            ):
                raise VectorStoreError(
                    f"Pinecone vector query timed out for namespace {validated_ns!r}",
                    failure_stage="query",
                    cause_exception_class=exc_cls,
                    http_status=http_status,
                ) from None
            raise VectorStoreError(
                f"Pinecone vector query failed for namespace {validated_ns!r}",
                failure_stage="query",
                cause_exception_class=exc_cls,
                http_status=http_status,
            ) from None

        self._check_deadline(
            effective_deadline,
            "Pinecone vector query completed after operation deadline elapsed",
        )
        return response
