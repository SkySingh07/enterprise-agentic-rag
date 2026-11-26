"""Phase 2H recoverable, idempotent ingestion pipeline orchestration.

Design Notes:
    - Lazy, default-deny construction: instantiating ``IngestionPipeline`` performs
      zero model downloads, tokenizer/embedder initialization, filesystem writes,
      or Pinecone/LlamaCloud network calls. Default-created dependencies inherit
      ``allow_live_api=False`` and ``allow_download=False``.
    - Trusted injected dependencies: caller-supplied parser, tokenizer, embedder,
      or vector-store doubles are treated as trusted test/integration dependencies
      and do not enforce credential/sandbox boundaries on their own.
    - Fail-closed consistency: corpus execution acquires a single-writer lock,
      aborts immediately on registry corruption, lock loss, ambiguous registry
      persistence, or storage-target mismatch, retains staging artifacts until
      ``COMPLETED`` is durably persisted, and requires verified fetch absence
      before completing previous-version retirement.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from config.settings import Settings
from src.ingestion.chunker import chunk_parsed_document
from src.ingestion.discovery import discover_documents, read_verified_document_bytes
from src.ingestion.embedder import (
    _DEFAULT_MIN_VECTOR_NORM,
    _DEFAULT_NORMALIZATION_TOLERANCE,
    _NORMALIZATION_ALGORITHM_VERSION,
    EmbeddingBackend,
    EmbeddingCapabilities,
    SentenceTransformerEmbedder,
    embed_chunked_document,
)
from src.ingestion.models import (
    AbsenceVerificationResult,
    CorpusIngestionResult,
    CorpusRecoveryResult,
    DiscoveredDocument,
    DocumentIngestionResult,
    GlobalConfigurationError,
    IdPresenceVerificationResult,
    IngestionError,
    IngestionLifecycleState,
    IngestionLockError,
    IngestionPipelineError,
    IngestionRecoveryError,
    IngestionRegistryEntry,
    IngestionRegistryState,
    RegistryCorruptionError,
    RegistryPersistenceError,
    RegistryStatusReport,
    RegistryTargetScope,
    TargetScopeMismatchError,
    VectorStoreAuthError,
    VectorStoreError,
    VectorStoreHostMismatchError,
    VectorStoreVerificationError,
    VerificationResult,
)
from src.ingestion.parser import (
    DocumentParser,
    LlamaCloudPdfParser,
    LocalTextParser,
    parse_discovered_document,
)
from src.ingestion.registry import (
    DEFAULT_REGISTRY_DIR,
    IngestionLockHandle,
    IngestionRegistry,
    build_target_scope,
)
from src.ingestion.tokenizer import (
    HuggingFaceFastTokenizer,
    TokenizerAdapter,
    TokenizerCapabilities,
)
from src.ingestion.vector_store import (
    DEFAULT_UPSERT_BATCH_SIZE,
    FINGERPRINT_SCHEMA_VERSION,
    PineconeVectorStore,
    PreparedDocumentVectors,
    prepare_vector_records,
    resolve_namespace_for_domain,
)
from src.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_RECOVERY_ATTEMPTS = 3


def _package_version_or_none(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sanitize_error_code(exc: Exception) -> str:
    cls = getattr(getattr(exc, "recovery", None), "classification", None)
    if isinstance(cls, str) and cls:
        cleaned = cls.lower().replace("-", "_")[:64]
        return cleaned
    return type(exc).__name__.lower()[:64]


def _sanitize_public_error_message(exc: Exception) -> str:
    if isinstance(exc, RegistryCorruptionError):
        return "Registry state corruption detected; aborted to protect integrity"
    if isinstance(exc, RegistryPersistenceError):
        return "Registry atomic persistence failure; aborted pending fresh inspection"
    if isinstance(exc, IngestionLockError):
        return "Single-writer ingestion lock unavailable or compromised"
    if isinstance(exc, VectorStoreAuthError):
        return "Vector store authentication or authorization failed"
    if isinstance(exc, IngestionRecoveryError):
        return (
            "Interrupted ingestion recovery halted safely without destructive mutation"
        )
    if isinstance(exc, VectorStoreVerificationError):
        return "Remote vector verification failed"
    if isinstance(exc, VectorStoreError):
        return "Vector store remote operation failed"
    if isinstance(exc, IngestionPipelineError):
        return "Ingestion pipeline contract or target validation failed"
    if isinstance(exc, IngestionError):
        return f"Ingestion stage failed with {type(exc).__name__}"
    return "Unexpected internal ingestion pipeline failure"


def compute_preprocessing_config_digest(
    document: DiscoveredDocument,
    *,
    settings: Settings,
    namespace: str,
    tokenizer_caps: TokenizerCapabilities,
    embedding_caps: EmbeddingCapabilities,
    pdf_parser: DocumentParser | None = None,
    input_prefix: str = "",
    prefix_token_count: int = 0,
) -> tuple[str, tuple[str, ...]]:
    """Compute canonical SHA-256 pre-processing identity & reproducibility warnings.

    Incorporates source provenance/content identity, effective parser identity and
    configuration/SDK versions, tokenizer identity/verified revision, chunking
    algorithm/configuration, exact ``input_prefix``, embedding configuration/runtime
    versions, target storage parameters, and ``FINGERPRINT_SCHEMA_VERSION``. Excludes
    operational timestamps, credentials, and machine-specific absolute paths.
    """
    warnings: list[str] = []
    prov = document.provenance

    effective_parser = "llamaparse" if document.file_type == "pdf" else "local_text"
    if effective_parser == "llamaparse":
        tier = getattr(pdf_parser, "tier", settings.llamaparse_tier)
        req_ver = getattr(pdf_parser, "version", settings.llamaparse_version)
        sdk_ver = getattr(pdf_parser, "sdk_version", None)
        if sdk_ver is None:
            sdk_ver = _package_version_or_none("llama-cloud")
        actual_ver = None
        parsing_info: dict[str, Any] = {
            "parser_name": "llamaparse",
            "llamaparse_tier": tier,
            "requested_parser_version": req_ver,
            "actual_parser_version": actual_ver,
            "sdk_version": sdk_ver,
            "encoding": None,
            "newline_normalization": "lf",
        }
        warnings.append(
            "llamaparse_actual_backend_version_unknown"
            if req_ver != "latest"
            else "llamaparse_latest_non_reproducible"
        )
    else:
        parsing_info = {
            "parser_name": "local_text",
            "llamaparse_tier": None,
            "requested_parser_version": None,
            "actual_parser_version": "local_text_utf8_1.0",
            "sdk_version": None,
            "encoding": "utf-8",
            "newline_normalization": "lf",
        }

    if tokenizer_caps.resolved_revision is None:
        warnings.append("tokenizer_revision_unverified")
    if not embedding_caps.revision_verified or embedding_caps.resolved_revision is None:
        warnings.append("embedding_revision_unverified")

    payload = {
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "document": {
            "document_id": document.provenance.document_id,
            "domain": prov.domain,
            "title": prov.title,
            "source_url": str(prov.source_url),
            "relative_path": prov.relative_path,
            "file_type": document.file_type,
            "source_version": prov.source_version,
            "publication_date": (
                prov.publication_date.isoformat()
                if prov.publication_date is not None
                else None
            ),
            "license_name": prov.license_name,
            "supersedes": list(prov.supersedes),
            "parser_hint": prov.parser_hint,
            "content_hash_sha256": document.content_hash_sha256,
            "file_size_bytes": document.file_size_bytes,
        },
        "target": {
            "index_name": settings.pinecone_index_name,
            "namespace": namespace,
            "embedding_dimension": settings.embedding_dimension,
            "pinecone_metric": settings.pinecone_metric,
        },
        "parsing": parsing_info,
        "chunking": {
            "algorithm_name": "token_sliding_window",
            "algorithm_version": "1.0",
            "tokenizer_model_name": tokenizer_caps.model_name,
            "tokenizer_revision": tokenizer_caps.resolved_revision,
            "tokenizer_revision_verified": tokenizer_caps.resolved_revision is not None,
            "transformers_version": tokenizer_caps.transformers_version,
            "tokenizers_version": tokenizer_caps.tokenizers_version,
            "chunk_size_tokens": settings.chunk_size_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "max_sequence_length": tokenizer_caps.effective_max_sequence_length,
            "special_token_count": tokenizer_caps.special_token_count,
            "input_prefix": input_prefix,
            "prefix_token_count": prefix_token_count,
        },
        "embedding": {
            "model_name": embedding_caps.model_name,
            "model_revision": embedding_caps.resolved_revision,
            "revision_verified": embedding_caps.revision_verified,
            "embedding_dimension": embedding_caps.embedding_dimension,
            "max_sequence_length": embedding_caps.max_sequence_length,
            "device": embedding_caps.device,
            "normalization": "l2",
            "normalization_algorithm_version": _NORMALIZATION_ALGORITHM_VERSION,
            "normalization_tolerance": _DEFAULT_NORMALIZATION_TOLERANCE,
            "min_vector_norm": _DEFAULT_MIN_VECTOR_NORM,
            "has_architectural_normalize": embedding_caps.has_architectural_normalize,
            "parameter_dtype": embedding_caps.parameter_dtype,
            "requested_output_precision": "float32",
            "sentence_transformers_version": (
                embedding_caps.sentence_transformers_version
            ),
            "torch_version": embedding_caps.torch_version,
            "transformers_version": embedding_caps.transformers_version,
            "tokenizers_version": embedding_caps.tokenizers_version,
        },
    }
    try:
        serialized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        raise IngestionPipelineError(
            "Canonical pre-processing configuration serialization failed"
        ) from None
    return hashlib.sha256(serialized).hexdigest(), tuple(warnings)


class IngestionPipeline:
    """Orchestrator linking Phases 2C–2G with persistent state & safe recovery."""

    def __init__(
        self,
        settings: Settings,
        *,
        registry: IngestionRegistry | None = None,
        registry_dir: Path = DEFAULT_REGISTRY_DIR,
        vector_store: PineconeVectorStore | None = None,
        local_parser: DocumentParser | None = None,
        pdf_parser: DocumentParser | None = None,
        tokenizer: TokenizerAdapter | None = None,
        embedder: EmbeddingBackend | None = None,
        allow_live_api: bool = False,
        allow_download: bool = False,
        input_prefix: str = "",
        max_recovery_attempts: int = DEFAULT_MAX_RECOVERY_ATTEMPTS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(settings, Settings):
            raise TypeError("settings must be a Settings instance")
        if not isinstance(allow_live_api, bool):
            raise ValueError("allow_live_api must be a strict boolean")
        if not isinstance(allow_download, bool):
            raise ValueError("allow_download must be a strict boolean")
        if not isinstance(input_prefix, str):
            raise TypeError("input_prefix must be a string")
        if (
            isinstance(max_recovery_attempts, bool)
            or not isinstance(max_recovery_attempts, int)
            or max_recovery_attempts < 1
            or max_recovery_attempts > 100
        ):
            raise ValueError("max_recovery_attempts must be an int between 1 and 100")
        if not callable(clock):
            raise ValueError("clock must be callable")
        if registry is not None and not isinstance(registry, IngestionRegistry):
            raise TypeError("registry must be an IngestionRegistry instance")

        self._settings = settings
        self._registry = (
            registry if registry is not None else IngestionRegistry(registry_dir)
        )
        self._vector_store = vector_store
        self._local_parser = local_parser
        self._pdf_parser = pdf_parser
        self._tokenizer = tokenizer
        self._embedder = embedder
        self._allow_live_api = allow_live_api
        self._allow_download = allow_download
        self._input_prefix = input_prefix
        self._max_recovery_attempts = max_recovery_attempts
        self._clock = clock

    def _get_vector_store(self) -> PineconeVectorStore:
        if self._vector_store is None:
            self._vector_store = PineconeVectorStore(
                self._settings,
                allow_live_api=self._allow_live_api,
                clock=self._clock,
            )
        return self._vector_store

    def _get_local_parser(self) -> DocumentParser:
        if self._local_parser is None:
            self._local_parser = LocalTextParser(
                max_document_bytes=self._settings.max_document_bytes
            )
        return self._local_parser

    def _get_pdf_parser(self) -> DocumentParser:
        if self._pdf_parser is None:
            self._pdf_parser = LlamaCloudPdfParser(
                api_key=self._settings.llama_cloud_api_key,
                tier=self._settings.llamaparse_tier,
                version=self._settings.llamaparse_version,
                timeout_seconds=self._settings.ingestion_parse_timeout_seconds,
                max_document_bytes=self._settings.max_document_bytes,
                allow_live_api=self._allow_live_api,
            )
        return self._pdf_parser

    def _get_tokenizer(self) -> TokenizerAdapter:
        if self._tokenizer is None:
            self._tokenizer = HuggingFaceFastTokenizer(
                model_name=self._settings.embedding_model_name,
                allow_download=self._allow_download,
            )
        return self._tokenizer

    def _get_embedder(self) -> EmbeddingBackend:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder(
                model_name=self._settings.embedding_model_name,
                allow_download=self._allow_download,
            )
        return self._embedder

    def _resolve_target_scope(self) -> RegistryTargetScope:
        """Inspect actual target index host and embedding space once per run."""
        store = self._get_vector_store()
        try:
            resolved_host = store.revalidate_target_index()
        except VectorStoreHostMismatchError:
            raise
        except Exception:
            raise
        embedder = self._get_embedder()
        emb_caps = embedder.inspect_capabilities()
        if emb_caps.model_name != self._settings.embedding_model_name:
            raise TargetScopeMismatchError(
                "Active embedder model_name disagrees with configured "
                "Settings.embedding_model_name"
            )
        if emb_caps.embedding_dimension != self._settings.embedding_dimension:
            raise TargetScopeMismatchError(
                "Active embedder dimension disagrees with configured "
                "Settings.embedding_dimension"
            )
        if emb_caps.device != self._settings.embedding_device:
            raise TargetScopeMismatchError(
                "Active embedder device disagrees with configured "
                "Settings.embedding_device"
            )
        return build_target_scope(
            settings=self._settings,
            index_host=resolved_host,
            embedding_model_revision=emb_caps.resolved_revision,
            revision_verified=emb_caps.revision_verified,
        )

    def _save_state_checked(
        self,
        state: IngestionRegistryState,
        *,
        lock_handle: IngestionLockHandle,
    ) -> IngestionRegistryState:
        """Persist updated registry state via IngestionRegistry."""
        return self._registry.save_state(state, lock_handle=lock_handle)

    def _record_entry_error_state(
        self,
        state: IngestionRegistryState,
        entry: IngestionRegistryEntry,
        *,
        lock_handle: IngestionLockHandle,
        error_code: str,
        recovery_detail: Any = None,
    ) -> IngestionRegistryState:
        """Persist failure/recovery metadata cleanly when possible."""
        kwargs: dict[str, Any] = {
            "last_error_code": error_code,
            "updated_at": datetime.now(UTC),
        }
        if recovery_detail is not None:
            kwargs["recovery_detail"] = recovery_detail
        failed_entry = entry.validated_update(**kwargs)
        next_state = self._registry.with_updated_entry(state, failed_entry)
        return self._save_state_checked(next_state, lock_handle=lock_handle)

    def _verify_and_promote_and_retire(
        self,
        *,
        state: IngestionRegistryState,
        entry: IngestionRegistryEntry,
        prepared: PreparedDocumentVectors,
        lock_handle: IngestionLockHandle,
        outcome_status: Literal["ingested", "updated", "recovered"],
        reproducibility_warnings: tuple[str, ...],
        start_time: float,
        preverified_content: VerificationResult | None = None,
    ) -> tuple[IngestionRegistryState, DocumentIngestionResult]:
        """Verify replacement records strictly, promote state, and retire old IDs."""
        store = self._get_vector_store()
        if entry.state == "PENDING_UPSERT":
            unverified_entry = entry.validated_update(
                state="UPSERTED_UNVERIFIED",
                updated_at=datetime.now(UTC),
            )
            state = self._save_state_checked(
                self._registry.with_updated_entry(state, unverified_entry),
                lock_handle=lock_handle,
            )
            entry = unverified_entry

        if preverified_content is not None:
            content_ver = preverified_content
        else:
            try:
                content_ver = store.verify_vectors_present(
                    prepared.records,
                    namespace=entry.namespace,
                    document_id=entry.document_id,
                )
            except Exception as exc:
                err_code = _sanitize_error_code(exc)
                state = self._record_entry_error_state(
                    state, entry, lock_handle=lock_handle, error_code=err_code
                )
                if isinstance(exc, (VectorStoreAuthError, IngestionPipelineError)):
                    raise
                if isinstance(exc, VectorStoreError):
                    raise VectorStoreVerificationError(
                        "Replacement vector verification failed before retirement; "
                        "previous version preserved",
                        missing_ids=getattr(exc, "missing_ids", ()),
                        mismatched_ids=getattr(exc, "mismatched_ids", ()),
                    ) from None
                raise IngestionPipelineError(
                    "Unexpected failure verifying replacement vectors"
                ) from None

        new_id_set = set(
            prepared.records[i].vector_id for i in range(len(prepared.records))
        )
        retire_ids = tuple(
            vid for vid in entry.active_vector_ids if vid not in new_id_set
        )
        new_active_ids = tuple(rec.vector_id for rec in prepared.records)
        assert entry.pending_staging_filename is not None
        staging_filename = entry.pending_staging_filename

        if not retire_ids:
            completed_entry = IngestionRegistryEntry(
                document_id=entry.document_id,
                domain=entry.domain,
                namespace=entry.namespace,
                state="COMPLETED",
                active_source_hash_sha256=entry.pending_source_hash_sha256,
                active_pre_config_digest=entry.pending_pre_config_digest,
                active_ingestion_fingerprint=entry.pending_ingestion_fingerprint,
                active_vector_ids=new_active_ids,
                pending_source_hash_sha256=None,
                pending_pre_config_digest=None,
                pending_ingestion_fingerprint=None,
                pending_vector_ids=(),
                pending_staging_filename=None,
                pending_staging_sha256=None,
                previous_vector_ids_pending_retire=(),
                retire_delete_acknowledged=False,
                recovery_detail=None,
                recovery_attempts=0,
                last_error_code=None,
                last_verified_at=content_ver.verified_at,
                last_retired_at=entry.last_retired_at,
                updated_at=datetime.now(UTC),
            )
            state = self._save_state_checked(
                self._registry.with_updated_entry(state, completed_entry),
                lock_handle=lock_handle,
            )
            self._registry.remove_staging_file(
                staging_filename, lock_handle=lock_handle
            )
            duration_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
            return state, DocumentIngestionResult(
                document_id=completed_entry.document_id,
                domain=completed_entry.domain,
                namespace=completed_entry.namespace,
                status=outcome_status,
                state=completed_entry.state,
                source_hash_sha256=completed_entry.active_source_hash_sha256,
                pre_config_digest=completed_entry.active_pre_config_digest,
                ingestion_fingerprint=completed_entry.active_ingestion_fingerprint,
                active_vector_ids=completed_entry.active_vector_ids,
                retired_vector_ids=(),
                content_verification=content_ver,
                reproducibility_warnings=reproducibility_warnings,
                duration_ms=duration_ms,
            )

        # Persist VERIFIED_PENDING_RETIRE preserving staging artifact before deleting!
        retire_entry = IngestionRegistryEntry(
            document_id=entry.document_id,
            domain=entry.domain,
            namespace=entry.namespace,
            state="VERIFIED_PENDING_RETIRE",
            active_source_hash_sha256=entry.pending_source_hash_sha256,
            active_pre_config_digest=entry.pending_pre_config_digest,
            active_ingestion_fingerprint=entry.pending_ingestion_fingerprint,
            active_vector_ids=new_active_ids,
            pending_source_hash_sha256=None,
            pending_pre_config_digest=None,
            pending_ingestion_fingerprint=None,
            pending_vector_ids=(),
            pending_staging_filename=entry.pending_staging_filename,
            pending_staging_sha256=entry.pending_staging_sha256,
            previous_vector_ids_pending_retire=retire_ids,
            retire_delete_acknowledged=False,
            recovery_detail=None,
            recovery_attempts=entry.recovery_attempts,
            last_error_code=None,
            last_verified_at=content_ver.verified_at,
            last_retired_at=entry.last_retired_at,
            updated_at=datetime.now(UTC),
        )
        state = self._save_state_checked(
            self._registry.with_updated_entry(state, retire_entry),
            lock_handle=lock_handle,
        )
        return self._execute_retirement(
            state=state,
            entry=retire_entry,
            lock_handle=lock_handle,
            content_verification=content_ver,
            outcome_status=outcome_status,
            reproducibility_warnings=reproducibility_warnings,
            start_time=start_time,
        )

    def _execute_retirement(
        self,
        *,
        state: IngestionRegistryState,
        entry: IngestionRegistryEntry,
        lock_handle: IngestionLockHandle,
        content_verification: VerificationResult | None,
        outcome_status: Literal["ingested", "updated", "recovered"],
        reproducibility_warnings: tuple[str, ...],
        start_time: float,
    ) -> tuple[IngestionRegistryState, DocumentIngestionResult]:
        """Safely delete explicit obsolete vector IDs and require verified absence."""
        store = self._get_vector_store()
        retire_ids = entry.previous_vector_ids_pending_retire
        if not retire_ids:
            raise IngestionPipelineError(
                "Retirement requires non-empty previous_vector_ids_pending_retire"
            )
        protected_ids = set(entry.active_vector_ids) | set(entry.pending_vector_ids)
        if set(retire_ids) & protected_ids:
            raise IngestionPipelineError(
                "Safety guard blocked deletion touching active or pending vector IDs"
            )
        if any(not vid.startswith(f"{entry.document_id}__") for vid in retire_ids):
            raise IngestionPipelineError(
                "Safety guard blocked deletion of vector ID outside document ownership"
            )
        assert entry.pending_staging_filename is not None
        staging_filename = entry.pending_staging_filename

        was_already_acknowledged = entry.retire_delete_acknowledged
        if not entry.retire_delete_acknowledged:
            try:
                store.delete_vectors(
                    retire_ids,
                    namespace=entry.namespace,
                    revalidate_index=True,
                )
            except Exception as exc:
                err_code = _sanitize_error_code(exc)
                rec_detail = getattr(exc, "recovery", None)
                state = self._record_entry_error_state(
                    state,
                    entry,
                    lock_handle=lock_handle,
                    error_code=err_code,
                    recovery_detail=rec_detail,
                )
                if isinstance(exc, VectorStoreError):
                    raise
                raise IngestionPipelineError(
                    "Unexpected failure deleting obsolete vectors"
                ) from None

            ack_entry = entry.validated_update(
                retire_delete_acknowledged=True,
                recovery_detail=None,
                last_error_code=None,
                updated_at=datetime.now(UTC),
            )
            state = self._save_state_checked(
                self._registry.with_updated_entry(state, ack_entry),
                lock_handle=lock_handle,
            )
            entry = ack_entry

        # Correction 6: When retire_delete_acknowledged=True, attempt bounded
        # absence verification first; if records still visible, permit a bounded
        # ID-only deletion retry before another absence check.
        absence_ver: AbsenceVerificationResult | None = None
        for _attempt in range(2):
            try:
                absence_ver = store.verify_vectors_absent(
                    retire_ids,
                    namespace=entry.namespace,
                    document_id=entry.document_id,
                )
                if absence_ver.all_absent:
                    break
                remaining = absence_ver.remaining_ids
            except VectorStoreVerificationError as ver_exc:
                remaining = ver_exc.remaining_ids
                if (
                    not was_already_acknowledged
                    or not remaining
                    or _attempt > 0
                    or not (set(remaining) <= set(retire_ids))
                ):
                    state = self._record_entry_error_state(
                        state,
                        entry,
                        lock_handle=lock_handle,
                        error_code=_sanitize_error_code(ver_exc),
                    )
                    raise
            except Exception as exc:
                err_code = _sanitize_error_code(exc)
                state = self._record_entry_error_state(
                    state, entry, lock_handle=lock_handle, error_code=err_code
                )
                if isinstance(exc, VectorStoreError):
                    raise
                raise IngestionPipelineError(
                    "Unexpected failure verifying obsolete vector fetch absence"
                ) from None
            else:
                if (
                    not was_already_acknowledged
                    or not remaining
                    or _attempt > 0
                    or not (set(remaining) <= set(retire_ids))
                ):
                    state = self._record_entry_error_state(
                        state,
                        entry,
                        lock_handle=lock_handle,
                        error_code="fetch_absence_verification_failed",
                    )
                    raise VectorStoreVerificationError(
                        "Retired vector IDs still visible after bounded absence "
                        "verification",
                        missing_ids=(),
                        mismatched_ids=remaining,
                        remaining_ids=remaining,
                    )

            # Bounded retry deletion: validate no overlap with active/pending.
            if set(remaining) & protected_ids:
                raise IngestionPipelineError(
                    "Safety guard blocked retirement retry touching active/pending IDs"
                )
            if any(not vid.startswith(f"{entry.document_id}__") for vid in remaining):
                raise IngestionPipelineError(
                    "Safety guard blocked retirement retry outside document ownership"
                )
            try:
                store.delete_vectors(
                    remaining,
                    namespace=entry.namespace,
                    revalidate_index=True,
                )
            except Exception as exc:
                err_code = _sanitize_error_code(exc)
                rec_detail = getattr(exc, "recovery", None)
                state = self._record_entry_error_state(
                    state,
                    entry,
                    lock_handle=lock_handle,
                    error_code=err_code,
                    recovery_detail=rec_detail,
                )
                if isinstance(exc, VectorStoreError):
                    raise
                raise IngestionPipelineError(
                    "Unexpected failure during retirement retry deletion"
                ) from None

        assert absence_ver is not None
        completed_entry = IngestionRegistryEntry(
            document_id=entry.document_id,
            domain=entry.domain,
            namespace=entry.namespace,
            state="COMPLETED",
            active_source_hash_sha256=entry.active_source_hash_sha256,
            active_pre_config_digest=entry.active_pre_config_digest,
            active_ingestion_fingerprint=entry.active_ingestion_fingerprint,
            active_vector_ids=entry.active_vector_ids,
            pending_source_hash_sha256=None,
            pending_pre_config_digest=None,
            pending_ingestion_fingerprint=None,
            pending_vector_ids=(),
            pending_staging_filename=None,
            pending_staging_sha256=None,
            previous_vector_ids_pending_retire=(),
            retire_delete_acknowledged=False,
            recovery_detail=None,
            recovery_attempts=0,
            last_error_code=None,
            last_verified_at=entry.last_verified_at,
            last_retired_at=absence_ver.verified_at,
            updated_at=datetime.now(UTC),
        )
        state = self._save_state_checked(
            self._registry.with_updated_entry(state, completed_entry),
            lock_handle=lock_handle,
        )
        self._registry.remove_staging_file(staging_filename, lock_handle=lock_handle)
        duration_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
        return state, DocumentIngestionResult(
            document_id=completed_entry.document_id,
            domain=completed_entry.domain,
            namespace=completed_entry.namespace,
            status=outcome_status,
            state=completed_entry.state,
            source_hash_sha256=completed_entry.active_source_hash_sha256,
            pre_config_digest=completed_entry.active_pre_config_digest,
            ingestion_fingerprint=completed_entry.active_ingestion_fingerprint,
            active_vector_ids=completed_entry.active_vector_ids,
            retired_vector_ids=retire_ids,
            content_verification=content_verification,
            absence_verification=absence_ver,
            reproducibility_warnings=reproducibility_warnings,
            duration_ms=duration_ms,
        )

    def _recover_entry_with_state(
        self,
        *,
        state: IngestionRegistryState,
        entry: IngestionRegistryEntry,
        target_scope: RegistryTargetScope,
        lock_handle: IngestionLockHandle,
    ) -> tuple[IngestionRegistryState, DocumentIngestionResult]:
        """Execute bounded crash/interruption recovery for a single entry."""
        start_time = self._clock()
        if entry.state == "COMPLETED":
            duration_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
            return state, DocumentIngestionResult(
                document_id=entry.document_id,
                domain=entry.domain,
                namespace=entry.namespace,
                status="skipped_unchanged",
                state="COMPLETED",
                source_hash_sha256=entry.active_source_hash_sha256,
                pre_config_digest=entry.active_pre_config_digest,
                ingestion_fingerprint=entry.active_ingestion_fingerprint,
                active_vector_ids=entry.active_vector_ids,
                duration_ms=duration_ms,
            )

        if entry.recovery_attempts >= self._max_recovery_attempts:
            raise IngestionRecoveryError(
                "Recovery attempts exhausted for document; explicit operator "
                "inspection and reset_recovery_attempts required"
            )

        # Persist attempt increment BEFORE remote recovery mutations.
        incremented = entry.validated_update(
            recovery_attempts=entry.recovery_attempts + 1,
            updated_at=datetime.now(UTC),
        )
        state = self._save_state_checked(
            self._registry.with_updated_entry(state, incremented),
            lock_handle=lock_handle,
        )
        entry = incremented

        staged_prepared = self._registry.load_staged_vectors(
            entry, target_scope=target_scope
        )
        store = self._get_vector_store()
        store.revalidate_target_index()

        if entry.state == "VERIFIED_PENDING_RETIRE":
            # Mandatory: reload retained staging and reverify replacement records
            # strictly BEFORE resuming deletion of previous_vector_ids_pending_retire.
            try:
                content_ver = store.verify_vectors_present(
                    staged_prepared.records,
                    namespace=entry.namespace,
                    document_id=entry.document_id,
                )
            except Exception as exc:
                state = self._record_entry_error_state(
                    state,
                    entry,
                    lock_handle=lock_handle,
                    error_code=_sanitize_error_code(exc),
                )
                if isinstance(exc, (VectorStoreAuthError, IngestionPipelineError)):
                    raise
                raise IngestionRecoveryError(
                    "Replacement verification failed while resuming retirement; "
                    "obsolete vectors preserved"
                ) from None

            return self._execute_retirement(
                state=state,
                entry=entry,
                lock_handle=lock_handle,
                content_verification=content_ver,
                outcome_status="recovered",
                reproducibility_warnings=(),
                start_time=start_time,
            )

        # Correction 1: PENDING_UPSERT and UPSERTED_UNVERIFIED both use full bounded
        # EC polling before deciding whether to repeat the upsert.
        # Correction 5: Narrow the try/except to the probe only; call
        # _verify_and_promote_and_retire OUTSIDE the except block.
        need_upsert = False
        preverified: VerificationResult | None = None
        try:
            preverified = store.verify_vectors_present(
                staged_prepared.records,
                namespace=entry.namespace,
                document_id=entry.document_id,
            )
        except VectorStoreVerificationError as probe_exc:
            if probe_exc.mismatched_ids or not probe_exc.missing_ids:
                state = self._record_entry_error_state(
                    state,
                    entry,
                    lock_handle=lock_handle,
                    error_code=_sanitize_error_code(probe_exc),
                )
                raise IngestionRecoveryError(
                    "Remote probe detected contradictory or malformed vector state "
                    "during recovery"
                ) from None
            need_upsert = True
        except Exception as exc:
            state = self._record_entry_error_state(
                state,
                entry,
                lock_handle=lock_handle,
                error_code=_sanitize_error_code(exc),
            )
            if isinstance(exc, (VectorStoreAuthError, IngestionPipelineError)):
                raise
            raise IngestionRecoveryError(
                "Remote probe failed unexpectedly during ingestion recovery"
            ) from None

        # Remote replacement already strictly verified: skip repeat upsert!
        if preverified is not None and not need_upsert:
            return self._verify_and_promote_and_retire(
                state=state,
                entry=entry,
                prepared=staged_prepared,
                lock_handle=lock_handle,
                outcome_status="recovered",
                reproducibility_warnings=(),
                start_time=start_time,
                preverified_content=preverified,
            )

        if need_upsert:
            try:
                store.upsert_prepared_vectors(staged_prepared)
            except Exception as exc:
                rec_detail = getattr(exc, "recovery", None)
                next_state_val: IngestionLifecycleState = (
                    "UPSERTED_UNVERIFIED"
                    if rec_detail is not None
                    and (
                        rec_detail.confirmed_vector_ids
                        or rec_detail.uncertain_or_failed_vector_ids
                    )
                    else entry.state
                )
                updated = entry.validated_update(
                    state=next_state_val,
                    recovery_detail=rec_detail,
                    last_error_code=_sanitize_error_code(exc),
                    updated_at=datetime.now(UTC),
                )
                state = self._save_state_checked(
                    self._registry.with_updated_entry(state, updated),
                    lock_handle=lock_handle,
                )
                if isinstance(exc, VectorStoreError):
                    raise
                raise IngestionRecoveryError(
                    "Bounded recovery upsert failed unexpectedly"
                ) from None

            unverified = entry.validated_update(
                state="UPSERTED_UNVERIFIED",
                recovery_detail=None,
                last_error_code=None,
                updated_at=datetime.now(UTC),
            )
            state = self._save_state_checked(
                self._registry.with_updated_entry(state, unverified),
                lock_handle=lock_handle,
            )
            entry = unverified

        return self._verify_and_promote_and_retire(
            state=state,
            entry=entry,
            prepared=staged_prepared,
            lock_handle=lock_handle,
            outcome_status="recovered",
            reproducibility_warnings=(),
            start_time=start_time,
        )

    def _ingest_single_with_state(
        self,
        document: DiscoveredDocument,
        *,
        raw_root: Path,
        state: IngestionRegistryState,
        target_scope: RegistryTargetScope,
        lock_handle: IngestionLockHandle,
        force_reprocess: bool,
        verify_unchanged_remote: bool,
        strict_reproducibility: bool,
    ) -> tuple[IngestionRegistryState, DocumentIngestionResult]:
        start_time = self._clock()
        if not isinstance(document, DiscoveredDocument):
            raise TypeError("document must be a DiscoveredDocument instance")
        if document.file_size_bytes > self._settings.max_document_bytes:
            raise IngestionPipelineError(
                "Document exceeds configured settings.max_document_bytes"
            )

        doc_id = document.provenance.document_id
        existing_entry = state.entries.get(doc_id)
        if existing_entry is not None and existing_entry.state != "COMPLETED":
            raise IngestionPipelineError(
                "Document has an unresolved interrupted ingestion state; run "
                "recovery before initiating replacement"
            )

        namespace = resolve_namespace_for_domain(
            document.provenance.domain, settings=self._settings
        )
        tokenizer = self._get_tokenizer()
        embedder = self._get_embedder()
        tok_caps = tokenizer.inspect_capabilities()
        emb_caps = embedder.inspect_capabilities()
        if emb_caps.model_name != self._settings.embedding_model_name:
            raise TargetScopeMismatchError(
                "Embedder model_name disagrees with configured embedding_model_name"
            )
        if tok_caps.model_name != self._settings.embedding_model_name:
            raise TargetScopeMismatchError(
                "Tokenizer model_name disagrees with configured embedding_model_name"
            )
        prefix_tokens = (
            tokenizer.count_input_tokens(self._input_prefix, add_special_tokens=False)
            if self._input_prefix
            else 0
        )

        pdf_parser = self._pdf_parser
        if document.file_type == "pdf":
            pdf_parser = self._get_pdf_parser()

        pre_digest, repro_warnings = compute_preprocessing_config_digest(
            document,
            settings=self._settings,
            namespace=namespace,
            tokenizer_caps=tok_caps,
            embedding_caps=emb_caps,
            pdf_parser=pdf_parser,
            input_prefix=self._input_prefix,
            prefix_token_count=prefix_tokens,
        )

        can_skip = False
        skip_check_ver: IdPresenceVerificationResult | None = None
        if (
            not force_reprocess
            and existing_entry is not None
            and existing_entry.state == "COMPLETED"
            and existing_entry.active_source_hash_sha256 == document.content_hash_sha256
            and existing_entry.active_pre_config_digest == pre_digest
        ):
            if strict_reproducibility and repro_warnings:
                logger.info(
                    "strict_reproducibility_reprocessing_required",
                    document_id=doc_id,
                    warning_count=len(repro_warnings),
                )
            else:
                # Revalidate source integrity immediately prior to skip confirmation.
                read_verified_document_bytes(
                    document,
                    raw_root=raw_root,
                    max_bytes=self._settings.max_document_bytes,
                )
                can_skip = True
                if verify_unchanged_remote:
                    store = self._get_vector_store()
                    store.revalidate_target_index()
                    try:
                        skip_check_ver = store.verify_ids_present(
                            existing_entry.active_vector_ids,
                            namespace=existing_entry.namespace,
                            document_id=existing_entry.document_id,
                        )
                    except VectorStoreVerificationError as ver_exc:
                        if ver_exc.missing_ids and not ver_exc.mismatched_ids:
                            can_skip = False
                        else:
                            raise
                if can_skip:
                    duration_ms = round(
                        max(0.0, self._clock() - start_time) * 1000.0, 2
                    )
                    return state, DocumentIngestionResult(
                        document_id=doc_id,
                        domain=document.provenance.domain,
                        namespace=namespace,
                        status="skipped_unchanged",
                        state="COMPLETED",
                        source_hash_sha256=existing_entry.active_source_hash_sha256,
                        pre_config_digest=existing_entry.active_pre_config_digest,
                        ingestion_fingerprint=existing_entry.active_ingestion_fingerprint,
                        active_vector_ids=existing_entry.active_vector_ids,
                        id_presence_verification=skip_check_ver,
                        reproducibility_warnings=repro_warnings,
                        duration_ms=duration_ms,
                    )

        # Parse -> Chunk -> Embed -> Prepare deterministic VectorRecords
        local_parser = self._get_local_parser()
        effective_pdf_parser = (
            self._get_pdf_parser() if document.file_type == "pdf" else pdf_parser
        )
        parsed = parse_discovered_document(
            document,
            raw_root=raw_root,
            settings=self._settings,
            local_parser=local_parser,
            pdf_parser=effective_pdf_parser,
            allow_live_api=self._allow_live_api,
        )
        chunked = chunk_parsed_document(
            parsed,
            settings=self._settings,
            tokenizer=tokenizer,
            input_prefix=self._input_prefix,
            allow_download=self._allow_download,
        )
        embedded = embed_chunked_document(
            chunked,
            settings=self._settings,
            backend=embedder,
            allow_download=self._allow_download,
            reference_tokenizer=tokenizer,
        )
        prepared = prepare_vector_records(
            embedded,
            settings=self._settings,
            batch_size=DEFAULT_UPSERT_BATCH_SIZE,
            timeout_seconds=float(self._settings.vector_store_timeout_seconds),
            max_polls=self._settings.ingestion_verification_max_polls,
        )

        store = self._get_vector_store()
        resolved_host = store.revalidate_target_index()
        if resolved_host != target_scope.index_host:
            raise VectorStoreHostMismatchError(
                "Target Pinecone index host changed during ingestion"
            )

        staging_filename, staging_sha = self._registry.stage_prepared_vectors(
            prepared, target_scope=target_scope, lock_handle=lock_handle
        )
        pending_ids = tuple(rec.vector_id for rec in prepared.records)
        now = datetime.now(UTC)

        pending_entry = IngestionRegistryEntry(
            document_id=doc_id,
            domain=document.provenance.domain,
            namespace=namespace,
            state="PENDING_UPSERT",
            active_source_hash_sha256=(
                existing_entry.active_source_hash_sha256 if existing_entry else None
            ),
            active_pre_config_digest=(
                existing_entry.active_pre_config_digest if existing_entry else None
            ),
            active_ingestion_fingerprint=(
                existing_entry.active_ingestion_fingerprint if existing_entry else None
            ),
            active_vector_ids=(
                existing_entry.active_vector_ids if existing_entry else ()
            ),
            pending_source_hash_sha256=document.content_hash_sha256,
            pending_pre_config_digest=pre_digest,
            pending_ingestion_fingerprint=prepared.ingestion_fingerprint,
            pending_vector_ids=pending_ids,
            pending_staging_filename=staging_filename,
            pending_staging_sha256=staging_sha,
            previous_vector_ids_pending_retire=(),
            retire_delete_acknowledged=False,
            recovery_detail=None,
            recovery_attempts=0,
            last_error_code=None,
            last_verified_at=(
                existing_entry.last_verified_at if existing_entry else None
            ),
            last_retired_at=(
                existing_entry.last_retired_at if existing_entry else None
            ),
            updated_at=now,
        )
        state = self._save_state_checked(
            self._registry.with_updated_entry(state, pending_entry),
            lock_handle=lock_handle,
        )

        outcome_status: Literal["ingested", "updated"] = (
            "updated" if existing_entry is not None else "ingested"
        )

        try:
            store.upsert_prepared_vectors(prepared)
        except Exception as exc:
            rec_detail = getattr(exc, "recovery", None)
            next_state_val: IngestionLifecycleState = (
                "UPSERTED_UNVERIFIED"
                if rec_detail is not None
                and (
                    rec_detail.confirmed_vector_ids
                    or rec_detail.uncertain_or_failed_vector_ids
                )
                else "PENDING_UPSERT"
            )
            failed_entry = pending_entry.validated_update(
                state=next_state_val,
                recovery_detail=rec_detail,
                last_error_code=_sanitize_error_code(exc),
                updated_at=datetime.now(UTC),
            )
            state = self._save_state_checked(
                self._registry.with_updated_entry(state, failed_entry),
                lock_handle=lock_handle,
            )
            if isinstance(exc, VectorStoreError):
                raise
            raise IngestionPipelineError(
                "Unexpected failure during remote vector upsert"
            ) from None

        unverified_entry = pending_entry.validated_update(
            state="UPSERTED_UNVERIFIED",
            recovery_detail=None,
            last_error_code=None,
            updated_at=datetime.now(UTC),
        )
        state = self._save_state_checked(
            self._registry.with_updated_entry(state, unverified_entry),
            lock_handle=lock_handle,
        )

        return self._verify_and_promote_and_retire(
            state=state,
            entry=unverified_entry,
            prepared=prepared,
            lock_handle=lock_handle,
            outcome_status=outcome_status,
            reproducibility_warnings=repro_warnings,
            start_time=start_time,
        )

    def ingest_document(
        self,
        document: DiscoveredDocument,
        *,
        raw_root: Path,
        force_reprocess: bool = False,
        verify_unchanged_remote: bool = True,
        strict_reproducibility: bool = True,
    ) -> DocumentIngestionResult:
        """Ingest or safely update a single discovered document under writer lock."""
        if not isinstance(force_reprocess, bool):
            raise ValueError("force_reprocess must be a strict boolean")
        if not isinstance(verify_unchanged_remote, bool):
            raise ValueError("verify_unchanged_remote must be a strict boolean")
        if not isinstance(strict_reproducibility, bool):
            raise ValueError("strict_reproducibility must be a strict boolean")

        with self._registry.acquire_lock(operation="ingest_document") as lock_handle:
            target_scope = self._resolve_target_scope()
            state = self._registry.load_or_initialize_state(target_scope=target_scope)
            _, result = self._ingest_single_with_state(
                document,
                raw_root=raw_root,
                state=state,
                target_scope=target_scope,
                lock_handle=lock_handle,
                force_reprocess=force_reprocess,
                verify_unchanged_remote=verify_unchanged_remote,
                strict_reproducibility=strict_reproducibility,
            )
            return result

    def recover_document(self, document_id: str) -> DocumentIngestionResult:
        """Recover a single interrupted or pending-retirement document."""
        with self._registry.acquire_lock(operation="recover_document") as lock_handle:
            target_scope = self._resolve_target_scope()
            state = self._registry.load_or_initialize_state(target_scope=target_scope)
            entry = state.entries.get(document_id)
            if entry is None:
                raise IngestionRecoveryError(
                    "Document has no persisted registry entry to recover"
                )
            state, result = self._recover_entry_with_state(
                state=state,
                entry=entry,
                target_scope=target_scope,
                lock_handle=lock_handle,
            )
            self._registry.cleanup_orphaned_staging(lock_handle=lock_handle)
            return result

    def recover_interrupted(
        self,
        *,
        document_ids: Sequence[str] | None = None,
        on_error: Literal["fail_fast", "continue"] = "continue",
    ) -> CorpusRecoveryResult:
        """Recover interrupted registry entries cleanly under single-writer lock."""
        if on_error not in ("fail_fast", "continue"):
            raise ValueError("on_error must be 'fail_fast' or 'continue'")
        start_time = self._clock()
        with self._registry.acquire_lock(
            operation="recover_interrupted"
        ) as lock_handle:
            target_scope = self._resolve_target_scope()
            state = self._registry.load_or_initialize_state(target_scope=target_scope)

            if document_ids is not None:
                candidates = list(document_ids)
                for doc_id in candidates:
                    if doc_id not in state.entries:
                        raise IngestionRecoveryError(
                            "Requested document_id not found in registry"
                        )
                target_ids = [
                    doc_id
                    for doc_id in candidates
                    if state.entries[doc_id].state != "COMPLETED"
                ]
            else:
                target_ids = [
                    doc_id
                    for doc_id, entry in sorted(state.entries.items())
                    if entry.state != "COMPLETED"
                ]

            outcomes: list[DocumentIngestionResult] = []
            recovered_count = 0
            failed_count = 0

            for doc_id in target_ids:
                entry = state.entries[doc_id]
                doc_start = self._clock()
                try:
                    state, outcome = self._recover_entry_with_state(
                        state=state,
                        entry=entry,
                        target_scope=target_scope,
                        lock_handle=lock_handle,
                    )
                    outcomes.append(outcome)
                    if outcome.status == "recovered":
                        recovered_count += 1
                except (
                    RegistryCorruptionError,
                    RegistryPersistenceError,
                    IngestionLockError,
                    VectorStoreAuthError,
                    TargetScopeMismatchError,
                    GlobalConfigurationError,
                    VectorStoreHostMismatchError,
                ):
                    raise
                except Exception as exc:
                    if on_error == "fail_fast":
                        raise
                    failed_count += 1
                    doc_ms = round(max(0.0, self._clock() - doc_start) * 1000.0, 2)
                    latest_entry = state.entries[doc_id]
                    outcomes.append(
                        DocumentIngestionResult(
                            document_id=doc_id,
                            domain=latest_entry.domain,
                            namespace=latest_entry.namespace,
                            status="failed",
                            state=latest_entry.state,
                            error_type=type(exc).__name__,
                            error_message=_sanitize_public_error_message(exc),
                            duration_ms=doc_ms,
                        )
                    )

            cleaned = self._registry.cleanup_orphaned_staging(lock_handle=lock_handle)
            total_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
            return CorpusRecoveryResult(
                target_index_name=target_scope.index_name,
                target_index_host=target_scope.index_host,
                attempted_count=len(target_ids),
                recovered_count=recovered_count,
                failed_count=failed_count,
                orphaned_staging_cleaned=len(cleaned),
                outcomes=tuple(outcomes),
                duration_ms=total_ms,
            )

    def reset_recovery_attempts(
        self,
        document_id: str,
        *,
        confirm_operator_reset: bool = False,
        reason: str,
    ) -> IngestionRegistryEntry:
        """Explicit operator-controlled reset of exhausted recovery_attempts."""
        if confirm_operator_reset is not True:
            raise IngestionRecoveryError(
                "Resetting recovery_attempts requires explicit "
                "confirm_operator_reset=True"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty explanation string")

        with self._registry.acquire_lock(operation="reset_recovery") as lock_handle:
            target_scope = self._resolve_target_scope()
            state = self._registry.load_or_initialize_state(target_scope=target_scope)
            entry = state.entries.get(document_id)
            if entry is None:
                raise IngestionRecoveryError("Document has no persisted registry entry")
            if entry.state == "COMPLETED":
                raise IngestionRecoveryError(
                    "Cannot reset recovery_attempts for COMPLETED entry"
                )
            # Confirm retained staging artifact integrity before unlocking retries.
            self._registry.load_staged_vectors(entry, target_scope=target_scope)
            reset_entry = entry.validated_update(
                recovery_attempts=0,
                last_error_code=None,
                updated_at=datetime.now(UTC),
            )
            state = self._save_state_checked(
                self._registry.with_updated_entry(state, reset_entry),
                lock_handle=lock_handle,
            )
            logger.warning(
                "recovery_attempts_reset_by_operator",
                document_id=document_id,
                prior_attempts=entry.recovery_attempts,
                state=entry.state,
            )
            return reset_entry

    def ingest_corpus(
        self,
        manifest_path: Path,
        raw_root: Path,
        *,
        on_error: Literal["fail_fast", "continue"] = "fail_fast",
        recover_interrupted: bool = True,
        force_reprocess: bool = False,
        verify_unchanged_remote: bool = True,
        strict_reproducibility: bool = True,
    ) -> CorpusIngestionResult:
        """Discover and ingest/update/recover a corpus manifest deterministically."""
        if on_error not in ("fail_fast", "continue"):
            raise ValueError("on_error must be 'fail_fast' or 'continue'")
        for flag_name, flag_val in (
            ("recover_interrupted", recover_interrupted),
            ("force_reprocess", force_reprocess),
            ("verify_unchanged_remote", verify_unchanged_remote),
            ("strict_reproducibility", strict_reproducibility),
        ):
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a strict boolean")

        start_time = self._clock()
        with self._registry.acquire_lock(operation="ingest_corpus") as lock_handle:
            discovery = discover_documents(manifest_path, raw_root)
            target_scope = self._resolve_target_scope()
            state = self._registry.load_or_initialize_state(target_scope=target_scope)

            outcomes: list[DocumentIngestionResult] = []
            ingested_count = 0
            updated_count = 0
            skipped_count = 0
            recovered_count = 0
            failed_count = 0

            for doc in discovery.documents:
                doc_start = self._clock()
                doc_id = doc.provenance.document_id
                existing = state.entries.get(doc_id)
                try:
                    if existing is not None and existing.state != "COMPLETED":
                        if not recover_interrupted:
                            raise IngestionPipelineError(
                                "Document has unresolved interrupted ingestion state"
                            )
                        state, rec_outcome = self._recover_entry_with_state(
                            state=state,
                            entry=existing,
                            target_scope=target_scope,
                            lock_handle=lock_handle,
                        )
                        if rec_outcome.status == "recovered":
                            recovered_count += 1
                            outcomes.append(rec_outcome)
                            continue

                    state, doc_outcome = self._ingest_single_with_state(
                        doc,
                        raw_root=discovery.raw_root,
                        state=state,
                        target_scope=target_scope,
                        lock_handle=lock_handle,
                        force_reprocess=force_reprocess,
                        verify_unchanged_remote=verify_unchanged_remote,
                        strict_reproducibility=strict_reproducibility,
                    )
                    outcomes.append(doc_outcome)
                    if doc_outcome.status == "ingested":
                        ingested_count += 1
                    elif doc_outcome.status == "updated":
                        updated_count += 1
                    elif doc_outcome.status == "skipped_unchanged":
                        skipped_count += 1
                except (
                    RegistryCorruptionError,
                    RegistryPersistenceError,
                    IngestionLockError,
                    VectorStoreAuthError,
                    TargetScopeMismatchError,
                    GlobalConfigurationError,
                    VectorStoreHostMismatchError,
                ):
                    # Always abort corpus execution on global safety failures!
                    raise
                except Exception as exc:
                    if on_error == "fail_fast":
                        raise
                    # Sync in-memory state from persisted registry so failed
                    # entries' staging artifacts remain protected from cleanup.
                    reloaded_state = self._registry.load_state_if_exists(readonly=False)
                    if reloaded_state is not None:
                        state = reloaded_state
                    failed_count += 1
                    doc_ms = round(max(0.0, self._clock() - doc_start) * 1000.0, 2)
                    latest_entry = state.entries.get(doc_id)
                    ns = (
                        latest_entry.namespace
                        if latest_entry is not None
                        else resolve_namespace_for_domain(
                            doc.provenance.domain, settings=self._settings
                        )
                    )
                    outcomes.append(
                        DocumentIngestionResult(
                            document_id=doc_id,
                            domain=doc.provenance.domain,
                            namespace=ns,
                            status="failed",
                            state=latest_entry.state if latest_entry else None,
                            error_type=type(exc).__name__,
                            error_message=_sanitize_public_error_message(exc),
                            duration_ms=doc_ms,
                        )
                    )

            cleaned = self._registry.cleanup_orphaned_staging(lock_handle=lock_handle)
            total_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
            return CorpusIngestionResult(
                corpus_name=discovery.corpus_name,
                manifest_schema_version=discovery.manifest_schema_version,
                target_index_name=target_scope.index_name,
                target_index_host=target_scope.index_host,
                on_error=on_error,
                total_documents=len(discovery.documents),
                ingested_count=ingested_count,
                updated_count=updated_count,
                skipped_count=skipped_count,
                recovered_count=recovered_count,
                failed_count=failed_count,
                orphaned_staging_cleaned=len(cleaned),
                outcomes=tuple(outcomes),
                duration_ms=total_ms,
            )

    def inspect_status(self, *, document_id: str | None = None) -> RegistryStatusReport:
        """Read-only registry inspection (creates zero files/locks or network I/O)."""
        state = self._registry.load_state_if_exists(readonly=True)
        lock_meta = self._registry.inspect_lock_readonly()
        lock_present = lock_meta is not None and lock_meta.status == "active"
        orphans = self._registry.list_orphaned_staging_files(state=state)

        if state is None:
            return RegistryStatusReport(
                registry_exists=False,
                schema_version=None,
                target_scope=None,
                total_entries=0,
                counts_by_state={},
                incomplete_document_ids=(),
                entries=(),
                orphaned_staging_files=orphans,
                lock_present=lock_present,
            )

        selected = (
            (state.entries[document_id],)
            if document_id is not None and document_id in state.entries
            else (
                ()
                if document_id is not None
                else tuple(state.entries[k] for k in sorted(state.entries.keys()))
            )
        )
        counts: dict[str, int] = {}
        incomplete: list[str] = []
        for entry in selected:
            counts[entry.state] = counts.get(entry.state, 0) + 1
            if entry.state != "COMPLETED":
                incomplete.append(entry.document_id)

        return RegistryStatusReport(
            registry_exists=True,
            schema_version=state.schema_version,
            target_scope=state.target_scope,
            total_entries=len(selected),
            counts_by_state=counts,
            incomplete_document_ids=tuple(sorted(incomplete)),
            entries=selected,
            orphaned_staging_files=orphans,
            lock_present=lock_present,
        )
