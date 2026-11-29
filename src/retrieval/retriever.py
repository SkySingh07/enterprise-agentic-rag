"""Phase 3A query embedding and multi-namespace Pinecone dense retrieval."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from config.settings import Settings
from src.ingestion.embedder import (
    _DEFAULT_MIN_VECTOR_NORM,
    _DEFAULT_NORMALIZATION_TOLERANCE,
    EmbeddingBackend,
    SentenceTransformerEmbedder,
    _validate_runtime_versions_match,
)
from src.ingestion.tokenizer import HuggingFaceFastTokenizer, TokenizerAdapter
from src.ingestion.vector_store import PineconeVectorStore
from src.logging import get_logger
from src.retrieval.fusion import HybridFusionError, reciprocal_rank_fusion
from src.retrieval.lexical import (
    LexicalIndexError,
    LocalBM25Index,
    compute_chunking_fingerprint,
    compute_corpus_fingerprint_from_registry,
)
from src.retrieval.models import (
    QueryEmbeddingError,
    RetrievalFailureDiagnostic,
    RetrievalFailureStage,
    RetrievalResult,
    RetrievedChunk,
    VectorQueryError,
)

logger = get_logger(__name__)


def _coerce_metadata_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VectorQueryError(f"Retrieved metadata field {field_name!r} must be int")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise VectorQueryError(
                f"Retrieved metadata field {field_name!r} must be an integer"
            )
        return int(value)
    return value


def _l2_normalize_vector(
    raw_row: Sequence[float],
    *,
    expected_dimension: int,
    min_vector_norm: float = _DEFAULT_MIN_VECTOR_NORM,
    tolerance: float = _DEFAULT_NORMALIZATION_TOLERANCE,
) -> tuple[float, ...]:
    if len(raw_row) != expected_dimension:
        raise QueryEmbeddingError(
            f"Query embedding dimension {len(raw_row)} != {expected_dimension}"
        )
    values: list[float] = []
    for item in raw_row:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise QueryEmbeddingError("Query embedding contained non-numeric value")
        val = float(item)
        if not math.isfinite(val):
            raise QueryEmbeddingError("Query embedding contained non-finite value")
        values.append(val)

    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm < min_vector_norm:
        raise QueryEmbeddingError("Query embedding norm is below safe minimum")

    normalized = tuple(val / norm for val in values)
    final_norm = math.hypot(*normalized)
    if not math.isfinite(final_norm) or abs(final_norm - 1.0) > tolerance:
        raise QueryEmbeddingError("Normalized query embedding failed unit-norm check")
    return normalized


def embed_query(
    query: str,
    *,
    settings: Settings,
    tokenizer: TokenizerAdapter | None = None,
    embedder: EmbeddingBackend | None = None,
) -> tuple[float, ...]:
    """Embed a user query on CPU using the verified Phase 2E/2F MiniLM pipeline."""
    if not isinstance(query, str) or not query.strip():
        raise QueryEmbeddingError("Query must be a non-empty string")
    normalized_query = query.strip()

    tok = tokenizer or HuggingFaceFastTokenizer(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    emb = embedder or SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )

    try:
        tok_caps = tok.inspect_capabilities()
        emb_caps = emb.inspect_capabilities()
    except Exception as exc:
        raise QueryEmbeddingError(
            "Failed to verify local tokenizer/embedding model capabilities"
        ) from exc

    if tok_caps.model_name != settings.embedding_model_name:
        raise QueryEmbeddingError("Tokenizer model_name disagreed with Settings")
    if emb_caps.model_name != settings.embedding_model_name:
        raise QueryEmbeddingError("Embedder model_name disagreed with Settings")
    if emb_caps.embedding_dimension != settings.embedding_dimension:
        raise QueryEmbeddingError("Embedder dimension disagreed with Settings")
    if emb_caps.device != settings.embedding_device:
        raise QueryEmbeddingError("Embedder device disagreed with Settings")
    if (
        tok_caps.resolved_revision is not None
        and emb_caps.resolved_revision is not None
        and tok_caps.resolved_revision != emb_caps.resolved_revision
    ):
        raise QueryEmbeddingError("Tokenizer and embedder snapshot revisions disagreed")
    if tok_caps.effective_max_sequence_length != emb_caps.max_sequence_length:
        raise QueryEmbeddingError(
            "Tokenizer and embedder max_sequence_length disagreed"
        )

    _validate_runtime_versions_match(
        label_a="tokenizer",
        transformers_a=tok_caps.transformers_version,
        tokenizers_a=tok_caps.tokenizers_version,
        label_b="embedder",
        transformers_b=emb_caps.transformers_version,
        tokenizers_b=emb_caps.tokenizers_version,
    )

    try:
        encoded = tok.encode_with_offsets(normalized_query, add_special_tokens=True)
    except Exception as exc:
        raise QueryEmbeddingError("Query tokenization failed") from exc

    token_count = len(encoded.input_ids)
    if token_count > tok_caps.effective_max_sequence_length:
        raise QueryEmbeddingError(
            f"Query exceeds model max_sequence_length ({token_count} > "
            f"{tok_caps.effective_max_sequence_length})"
        )

    try:
        emb.verify_preprocessed_batch(
            [normalized_query],
            expected_input_counts=[token_count],
            reference_tokenizer=tok,
        )
        raw_rows = emb.embed_batch([normalized_query], batch_size=1)
    except Exception as exc:
        raise QueryEmbeddingError("Query CPU embedding inference failed") from exc

    if len(raw_rows) != 1:
        raise QueryEmbeddingError("Expected exactly one embedding vector for query")

    return _l2_normalize_vector(
        raw_rows[0],
        expected_dimension=settings.embedding_dimension,
    )


def _parse_scored_match(
    match: Any,
    *,
    expected_namespace: str,
    expected_model_name: str,
) -> RetrievedChunk:
    vector_id = getattr(match, "id", None)
    score = getattr(match, "score", None)
    metadata = getattr(match, "metadata", None)

    if not isinstance(vector_id, str) or not vector_id.strip():
        raise VectorQueryError("Pinecone match is missing a valid vector id")
    if not isinstance(metadata, Mapping):
        raise VectorQueryError(
            f"Pinecone match {vector_id!r} is missing metadata payload"
        )

    embed_model = metadata.get("embedding_model_name")
    if embed_model != expected_model_name:
        raise VectorQueryError(
            f"Pinecone match {vector_id!r} embedding_model_name mismatch"
        )

    page_raw = metadata.get("page_number")
    page_number = (
        _coerce_metadata_int(page_raw, field_name="page_number")
        if page_raw is not None
        else None
    )

    try:
        return RetrievedChunk(
            vector_id=vector_id.strip(),
            namespace=expected_namespace,
            score=score,
            text=metadata.get("text"),
            document_id=metadata.get("document_id"),
            domain=metadata.get("domain"),
            title=metadata.get("title"),
            source_url=metadata.get("source_url"),
            source_version=metadata.get("source_version"),
            page_number=page_number,
            chunk_index=_coerce_metadata_int(
                metadata.get("chunk_index"), field_name="chunk_index"
            ),
            segment_index=_coerce_metadata_int(
                metadata.get("segment_index"), field_name="segment_index"
            ),
            char_start=_coerce_metadata_int(
                metadata.get("char_start"), field_name="char_start"
            ),
            char_end=_coerce_metadata_int(
                metadata.get("char_end"), field_name="char_end"
            ),
            content_hash_sha256=metadata.get("content_hash_sha256"),
            ingestion_fingerprint=metadata.get("ingestion_fingerprint"),
        )
    except VectorQueryError:
        raise
    except Exception as exc:
        raise VectorQueryError(
            f"Pinecone match {vector_id!r} failed metadata validation"
        ) from exc


class PineconeRetriever:
    """Multi-namespace dense retriever over Pinecone using cached MiniLM."""

    def __init__(
        self,
        settings: Settings,
        *,
        vector_store: PineconeVectorStore | None = None,
        tokenizer: TokenizerAdapter | None = None,
        embedder: EmbeddingBackend | None = None,
        allow_live_api: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store or PineconeVectorStore(
            settings,
            allow_live_api=allow_live_api,
            clock=clock,
        )
        self._tokenizer = tokenizer
        self._embedder = embedder
        self._clock = clock

    def retrieve(
        self,
        query: str,
        *,
        namespaces: Sequence[str] | None = None,
        per_namespace_top_k: int | None = None,
        top_k: int | None = None,
        timeout_seconds: float | None = None,
        deadline: float | None = None,
    ) -> RetrievalResult:
        """Embed query and retrieve global top-k chunks across namespaces."""
        if not isinstance(query, str) or not query.strip():
            raise QueryEmbeddingError("Query must be a non-empty string")
        normalized_query = query.strip()

        target_namespaces = tuple(
            namespaces
            if namespaces is not None
            else (
                self._settings.pinecone_namespace_kubernetes,
                self._settings.pinecone_namespace_networking,
            )
        )
        if not target_namespaces:
            raise VectorQueryError("At least one namespace must be specified")

        effective_per_ns = (
            per_namespace_top_k
            if per_namespace_top_k is not None
            else self._settings.retrieval_per_namespace_top_k
        )
        effective_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        if effective_per_ns <= 0 or effective_top_k <= 0:
            raise VectorQueryError("top_k and per_namespace_top_k must be positive")
        if effective_per_ns < effective_top_k:
            raise VectorQueryError("per_namespace_top_k must be >= top_k")

        effective_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self._settings.vector_store_timeout_seconds)
        )
        if effective_timeout <= 0.0:
            raise VectorQueryError("timeout_seconds must be positive")

        start_time = self._clock()
        effective_deadline = (
            deadline if deadline is not None else start_time + effective_timeout
        )

        def _make_diag(
            *,
            stage: RetrievalFailureStage,
            exception_class: str,
            http_status: int | None = None,
            namespace: str | None = None,
        ) -> RetrievalFailureDiagnostic:
            now = self._clock()
            return RetrievalFailureDiagnostic(
                stage=stage,
                exception_class=exception_class,
                http_status=http_status,
                namespace=namespace,
                elapsed_ms=round(max(0.0, now - start_time) * 1000.0, 2),
                remaining_ms=round((effective_deadline - now) * 1000.0, 2),
            )

        if self._clock() > effective_deadline:
            raise VectorQueryError(
                "Retrieval deadline exceeded before query embedding",
                diagnostic=_make_diag(
                    stage="deadline",
                    exception_class="TimeoutError",
                ),
            )

        query_vector = embed_query(
            normalized_query,
            settings=self._settings,
            tokenizer=self._tokenizer,
            embedder=self._embedder,
        )
        if self._clock() > effective_deadline:
            raise VectorQueryError(
                "Retrieval deadline exceeded during query embedding",
                diagnostic=_make_diag(
                    stage="deadline",
                    exception_class="TimeoutError",
                ),
            )

        merged_by_id: dict[str, RetrievedChunk] = {}
        per_namespace_counts: dict[str, int] = {}

        for ns in target_namespaces:
            if self._clock() > effective_deadline:
                raise VectorQueryError(
                    f"Retrieval deadline exceeded before querying namespace {ns!r}",
                    diagnostic=_make_diag(
                        stage="deadline",
                        exception_class="TimeoutError",
                        namespace=ns,
                    ),
                )
            try:
                response = self._vector_store.query_namespace(
                    vector=query_vector,
                    namespace=ns,
                    top_k=effective_per_ns,
                    deadline=effective_deadline,
                )
            except Exception as exc:
                raw_stage = getattr(exc, "failure_stage", None)
                stage: RetrievalFailureStage = (
                    raw_stage
                    if raw_stage
                    in {
                        "embedding",
                        "index_initialization",
                        "describe",
                        "query",
                        "response_validation",
                        "deadline",
                    }
                    else "query"
                )
                exc_cls = getattr(exc, "cause_exception_class", None) or (
                    type(exc).__name__
                )
                raw_status = getattr(exc, "http_status", None)
                safe_status = (
                    raw_status
                    if not isinstance(raw_status, bool)
                    and isinstance(raw_status, int)
                    and 100 <= raw_status <= 599
                    else None
                )
                diag = _make_diag(
                    stage=stage,
                    exception_class=exc_cls,
                    http_status=safe_status,
                    namespace=ns,
                )
                logger.error(
                    "retrieval_query_failed",
                    stage=diag.stage,
                    exception_class=diag.exception_class,
                    http_status=diag.http_status,
                    namespace=diag.namespace,
                    elapsed_ms=diag.elapsed_ms,
                    remaining_ms=diag.remaining_ms,
                )
                raise VectorQueryError(
                    f"Vector query failed for namespace {ns!r}",
                    diagnostic=diag,
                ) from exc

            if response is None:
                raise VectorQueryError(
                    f"Pinecone returned empty response object for namespace {ns!r}",
                    diagnostic=_make_diag(
                        stage="response_validation",
                        exception_class="ValueError",
                        namespace=ns,
                    ),
                )

            resp_ns = getattr(response, "namespace", None)
            if isinstance(resp_ns, str) and resp_ns and resp_ns != ns:
                raise VectorQueryError(
                    f"Pinecone query namespace mismatch: "
                    f"expected {ns!r}, got {resp_ns!r}",
                    diagnostic=_make_diag(
                        stage="response_validation",
                        exception_class="ValueError",
                        namespace=ns,
                    ),
                )

            matches = getattr(response, "matches", None)
            if matches is None or isinstance(matches, (str, bytes, Mapping)):
                raise VectorQueryError(
                    f"Pinecone query returned malformed matches for namespace {ns!r}",
                    diagnostic=_make_diag(
                        stage="response_validation",
                        exception_class="ValueError",
                        namespace=ns,
                    ),
                )

            ns_count = 0
            for match in matches:
                try:
                    chunk = _parse_scored_match(
                        match,
                        expected_namespace=ns,
                        expected_model_name=self._settings.embedding_model_name,
                    )
                except VectorQueryError as exc:
                    exc.diagnostic = _make_diag(
                        stage="response_validation",
                        exception_class=type(exc).__name__,
                        namespace=ns,
                    )
                    raise
                ns_count += 1
                existing = merged_by_id.get(chunk.vector_id)
                if existing is None or chunk.score > existing.score:
                    merged_by_id[chunk.vector_id] = chunk

            per_namespace_counts[ns] = ns_count

        ranked = sorted(
            merged_by_id.values(),
            key=lambda c: (-c.score, c.vector_id),
        )[:effective_top_k]

        duration_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
        logger.info(
            "retrieval_completed",
            namespace_count=len(target_namespaces),
            per_namespace_top_k=effective_per_ns,
            top_k=effective_top_k,
            returned_count=len(ranked),
            duration_ms=duration_ms,
        )

        return RetrievalResult(
            query=normalized_query,
            namespaces_queried=target_namespaces,
            per_namespace_top_k=effective_per_ns,
            top_k=effective_top_k,
            chunks=tuple(ranked),
            per_namespace_counts=per_namespace_counts,
            duration_ms=duration_ms,
            configured_strategy="dense",
            executed_strategy="dense",
            score_type="cosine",
            dense_candidate_count=len(ranked),
            dense_latency_ms=duration_ms,
        )


def _sanitize_lexical_fallback_reason(exc: Exception) -> str:
    msg = str(exc).lower()
    if "not found" in msg:
        return "lexical_index_missing"
    if "stale" in msg:
        return "lexical_index_stale"
    if "fingerprint" in msg:
        return "lexical_index_fingerprint_mismatch"
    if "malformed" in msg or "invalid" in msg or "chunk_count" in msg:
        return "lexical_index_malformed"
    return f"lexical_error:{type(exc).__name__}"[:128]


def load_verified_lexical_index(settings: Settings) -> LocalBM25Index:
    """Load and fingerprint-verify the configured local BM25 lexical index."""
    reg_path = Path("data/processed/ingestion_registry.json")
    expected_corpus_fp = (
        compute_corpus_fingerprint_from_registry(reg_path)
        if reg_path.exists()
        else None
    )
    expected_chunking_fp = compute_chunking_fingerprint(settings)
    return LocalBM25Index.load_json(
        settings.lexical_index_path,
        base_dir=Path.cwd(),
        expected_corpus_fingerprint=expected_corpus_fp,
        expected_chunking_fingerprint=expected_chunking_fp,
        expected_bm25_k1=settings.bm25_k1,
        expected_bm25_b=settings.bm25_b,
    )


class HybridRetriever:
    """Combines dense Pinecone retrieval with local BM25 and 1-based RRF."""

    def __init__(
        self,
        settings: Settings,
        *,
        dense_retriever: PineconeRetriever | None = None,
        lexical_index: LocalBM25Index | None = None,
        lexical_index_error: str | None = None,
        lexical_index_loader: Callable[[], LocalBM25Index] | None = None,
        vector_store: PineconeVectorStore | None = None,
        tokenizer: TokenizerAdapter | None = None,
        embedder: EmbeddingBackend | None = None,
        allow_live_api: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._dense = dense_retriever or PineconeRetriever(
            settings,
            vector_store=vector_store,
            tokenizer=tokenizer,
            embedder=embedder,
            allow_live_api=allow_live_api,
            clock=clock,
        )
        self._lexical_index = lexical_index
        self._lexical_index_error = lexical_index_error
        self._lexical_loader = lexical_index_loader
        self._index_lock = threading.Lock()

    def _get_lexical_index(self, *, deadline: float | None = None) -> LocalBM25Index:
        if self._lexical_index_error is not None:
            raise LexicalIndexError(self._lexical_index_error)
        if self._lexical_index is not None:
            return self._lexical_index
        if deadline is not None:
            remaining = deadline - self._clock()
            if remaining <= 0.0 or not self._index_lock.acquire(timeout=remaining):
                raise TimeoutError("Lexical index lock wait exceeded request deadline")
        else:
            self._index_lock.acquire()
        try:
            if self._lexical_index is not None:
                return self._lexical_index
            if self._lexical_loader is not None:
                self._lexical_index = self._lexical_loader()
                return self._lexical_index
            self._lexical_index = load_verified_lexical_index(self._settings)
            return self._lexical_index
        finally:
            self._index_lock.release()

    def retrieve(
        self,
        query: str,
        *,
        namespaces: Sequence[str] | None = None,
        per_namespace_top_k: int | None = None,
        top_k: int | None = None,
        timeout_seconds: float | None = None,
        deadline: float | None = None,
    ) -> RetrievalResult:
        """Execute dense + lexical retrieval and fuse with deterministic RRF."""
        if not isinstance(query, str) or not query.strip():
            raise QueryEmbeddingError("Query must be a non-empty string")
        normalized_query = query.strip()

        effective_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self._settings.vector_store_timeout_seconds)
        )
        if effective_timeout <= 0.0:
            raise VectorQueryError("timeout_seconds must be positive")

        start_time = self._clock()
        effective_deadline = (
            deadline if deadline is not None else start_time + effective_timeout
        )
        effective_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        effective_per_ns = (
            per_namespace_top_k
            if per_namespace_top_k is not None
            else self._settings.retrieval_per_namespace_top_k
        )
        dense_pool_k = min(
            effective_per_ns,
            max(effective_top_k, self._settings.lexical_candidate_top_k),
        )

        dense_res = self._dense.retrieve(
            normalized_query,
            namespaces=namespaces,
            per_namespace_top_k=per_namespace_top_k,
            top_k=dense_pool_k,
            timeout_seconds=timeout_seconds,
            deadline=effective_deadline,
        )

        lex_start = self._clock()
        if lex_start > effective_deadline:
            raise VectorQueryError(
                "Retrieval deadline exceeded before lexical retrieval",
                diagnostic=RetrievalFailureDiagnostic(
                    stage="deadline",
                    exception_class="TimeoutError",
                    elapsed_ms=round(max(0.0, lex_start - start_time) * 1000.0, 2),
                    remaining_ms=round((effective_deadline - lex_start) * 1000.0, 2),
                ),
            )

        try:
            lex_index = self._get_lexical_index(deadline=effective_deadline)
            lexical_k = max(effective_top_k, self._settings.lexical_candidate_top_k)
            lexical_chunks = lex_index.search(
                normalized_query,
                namespaces=dense_res.namespaces_queried,
                top_k=lexical_k,
                deadline=effective_deadline,
                clock=self._clock,
            )
        except TimeoutError as exc:
            now = self._clock()
            raise VectorQueryError(
                "Retrieval deadline exceeded during lexical retrieval",
                diagnostic=RetrievalFailureDiagnostic(
                    stage="deadline",
                    exception_class="TimeoutError",
                    elapsed_ms=round(max(0.0, now - start_time) * 1000.0, 2),
                    remaining_ms=round((effective_deadline - now) * 1000.0, 2),
                ),
            ) from exc
        except LexicalIndexError as exc:
            lex_ms = round(max(0.0, self._clock() - lex_start) * 1000.0, 2)
            total_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)
            reason = _sanitize_lexical_fallback_reason(exc)
            logger.warning(
                "hybrid_lexical_fallback",
                reason=reason,
                dense_candidates=len(dense_res.chunks),
            )
            fallback_chunks = dense_res.chunks[:effective_top_k]
            return dense_res.model_copy(
                update={
                    "top_k": effective_top_k,
                    "chunks": fallback_chunks,
                    "duration_ms": total_ms,
                    "configured_strategy": "hybrid",
                    "executed_strategy": "dense_fallback",
                    "score_type": "cosine",
                    "dense_candidate_count": len(fallback_chunks),
                    "lexical_candidate_count": 0,
                    "fused_candidate_count": len(fallback_chunks),
                    "dense_latency_ms": dense_res.duration_ms,
                    "lexical_latency_ms": lex_ms,
                    "fusion_latency_ms": 0.0,
                    "fallback_reason": reason,
                    "lexical_index_fingerprint": None,
                }
            )

        lex_ms = round(max(0.0, self._clock() - lex_start) * 1000.0, 2)
        fusion_start = self._clock()
        try:
            fused = reciprocal_rank_fusion(
                dense_res.chunks,
                lexical_chunks,
                k=self._settings.rrf_k,
                top_k=effective_top_k,
            )
        except HybridFusionError as exc:
            now = self._clock()
            raise VectorQueryError(
                "Hybrid RRF fusion failed due to chunk metadata conflict",
                diagnostic=RetrievalFailureDiagnostic(
                    stage="response_validation",
                    exception_class=type(exc).__name__,
                    elapsed_ms=round(max(0.0, now - start_time) * 1000.0, 2),
                    remaining_ms=round((effective_deadline - now) * 1000.0, 2),
                ),
            ) from exc

        fusion_ms = round(max(0.0, self._clock() - fusion_start) * 1000.0, 2)
        total_ms = round(max(0.0, self._clock() - start_time) * 1000.0, 2)

        return RetrievalResult(
            query=normalized_query,
            namespaces_queried=dense_res.namespaces_queried,
            per_namespace_top_k=dense_res.per_namespace_top_k,
            top_k=effective_top_k,
            chunks=fused.chunks,
            per_namespace_counts=dense_res.per_namespace_counts,
            duration_ms=total_ms,
            configured_strategy="hybrid",
            executed_strategy="hybrid",
            score_type="rrf",
            dense_candidate_count=len(dense_res.chunks),
            lexical_candidate_count=len(lexical_chunks),
            fused_candidate_count=fused.unique_fused_count,
            dense_latency_ms=dense_res.duration_ms,
            lexical_latency_ms=lex_ms,
            fusion_latency_ms=fusion_ms,
            fallback_reason=None,
            lexical_index_fingerprint=lex_index.index_fingerprint,
        )


def build_retriever(
    settings: Settings,
    *,
    vector_store: PineconeVectorStore | None = None,
    tokenizer: TokenizerAdapter | None = None,
    embedder: EmbeddingBackend | None = None,
    lexical_index: LocalBM25Index | None = None,
    lexical_index_error: str | None = None,
    allow_live_api: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> PineconeRetriever | HybridRetriever:
    """Build the configured dense or hybrid retriever from Settings."""
    dense = PineconeRetriever(
        settings,
        vector_store=vector_store,
        tokenizer=tokenizer,
        embedder=embedder,
        allow_live_api=allow_live_api,
        clock=clock,
    )
    if settings.retrieval_strategy == "hybrid":
        return HybridRetriever(
            settings,
            dense_retriever=dense,
            lexical_index=lexical_index,
            lexical_index_error=lexical_index_error,
            allow_live_api=allow_live_api,
            clock=clock,
        )
    return dense
