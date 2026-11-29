"""Local Okapi BM25 lexical index, technical tokenization, and safe JSON persistence.

Tokenization Design & Limitations:
    - Extracts lowercase technical tokens matching ``[a-z0-9]+(?:[._:/-][a-z0-9]+)*``
      so Kubernetes resource names (``kube-proxy``), IPv4 addresses (``10.96.0.1``),
      CIDR blocks (``10.96.0.1/16``), hardware SKUs (``e810-xxvda4``), and snake_case
      identifiers (``bgp_hold_time``) are preserved intact.
    - For compound tokens containing ``/``, ``-``, ``_``, or ``:``, component sub-tokens
      are also emitted so partial queries (e.g., ``proxy`` or ``10.96.0.1``) match
      alongside exact-identifier matches. Dotted decimals (``10.96.0.1``) are not
      split on ``.`` to avoid polluting numeric IDF with octets.
    - Limitations: ASCII-centric regex matching without stemming, lemmatization, or
      synonym expansion; intended as a deterministic lexical complement to MiniLM
      dense embeddings rather than a standalone semantic search engine.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, ValidationError

from config.settings import Settings
from src.ingestion.chunker import chunk_parsed_document
from src.ingestion.discovery import discover_documents
from src.ingestion.models import Domain
from src.ingestion.parser import LocalTextParser, parse_discovered_document
from src.ingestion.tokenizer import HuggingFaceFastTokenizer, TokenizerAdapter
from src.ingestion.vector_store import resolve_namespace_for_domain
from src.logging import get_logger
from src.retrieval.models import RetrievalError, RetrievedChunk

logger = get_logger(__name__)

LEXICAL_INDEX_SCHEMA_VERSION: Literal["1.0"] = "1.0"
TOKENIZER_STRATEGY_VERSION: Literal["tech-bm25-v1"] = "tech-bm25-v1"
DEFAULT_MAX_INDEX_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap
DEFAULT_MAX_QUERY_TOKENS = 256

_TECH_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*")
_COMPOUND_SPLIT_RE = re.compile(r"[/_:-]+")


class LexicalIndexError(RetrievalError):
    """Raised when lexical index construction, validation, or loading fails."""


def tokenize_technical_text(
    text: str,
    *,
    max_tokens: int | None = None,
) -> list[str]:
    """Deterministically tokenize technical documentation and queries."""
    if not isinstance(text, str) or not text.strip():
        return []
    tokens: list[str] = []
    for match in _TECH_TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        tokens.append(tok)
        if any(sep in tok for sep in ("/", "-", "_", ":")):
            parts = [p for p in _COMPOUND_SPLIT_RE.split(tok) if p]
            if len(parts) > 1:
                tokens.extend(parts)
        if max_tokens is not None and len(tokens) >= max_tokens:
            return tokens[:max_tokens]
    return tokens


class LexicalChunkRecord(BaseModel):
    """Canonical chunk record stored in the local BM25 lexical index."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    vector_id: str = Field(min_length=1, max_length=512)
    namespace: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1)
    document_id: str = Field(min_length=3, max_length=64)
    domain: Domain
    title: str = Field(min_length=1, max_length=256)
    source_url: AnyHttpUrl
    source_version: str | None = Field(default=None, min_length=1, max_length=64)
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    segment_index: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    content_hash_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ingestion_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


class LexicalIndexArtifact(BaseModel):
    """Validated JSON persistence schema for the local BM25 lexical index."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal["1.0"] = LEXICAL_INDEX_SCHEMA_VERSION
    tokenizer_version: Literal["tech-bm25-v1"] = TOKENIZER_STRATEGY_VERSION
    bm25_k1: float = Field(ge=0.1, le=5.0)
    bm25_b: float = Field(ge=0.0, le=1.0)
    corpus_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunking_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    index_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunk_count: int = Field(ge=0)
    chunks: tuple[LexicalChunkRecord, ...]


def compute_chunking_fingerprint(settings: Settings) -> str:
    """Compute a deterministic fingerprint for chunking/embedding settings."""
    payload = {
        "embedding_model_name": settings.embedding_model_name,
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "max_document_bytes": settings.max_document_bytes,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_corpus_fingerprint_from_chunks(
    chunks: Sequence[LexicalChunkRecord],
) -> str:
    """Compute a deterministic corpus fingerprint over canonical chunk identities."""
    canonical = sorted(
        (
            ch.vector_id,
            ch.namespace,
            ch.document_id,
            ch.content_hash_sha256,
            ch.ingestion_fingerprint,
        )
        for ch in chunks
    )
    encoded = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_corpus_fingerprint_from_registry(registry_path: Path) -> str:
    """Compute corpus fingerprint from COMPLETED entries in ingestion_registry.json."""
    if not registry_path.exists() or not registry_path.is_file():
        raise LexicalIndexError(f"Ingestion registry not found at {registry_path}")
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise LexicalIndexError("Failed to parse ingestion_registry.json") from exc

    entries = raw.get("entries")
    if not isinstance(entries, dict):
        raise LexicalIndexError("Malformed ingestion_registry.json: missing 'entries'")

    canonical: list[tuple[str, str, str, str, str]] = []
    for doc_id in sorted(entries):
        entry = entries[doc_id]
        if not isinstance(entry, dict) or entry.get("state") != "COMPLETED":
            continue
        fp = entry.get("active_ingestion_fingerprint")
        src_hash = entry.get("active_source_hash_sha256")
        ns = entry.get("namespace")
        vec_ids = entry.get("active_vector_ids")
        if (
            not isinstance(fp, str)
            or not isinstance(src_hash, str)
            or not isinstance(ns, str)
            or not isinstance(vec_ids, list)
        ):
            raise LexicalIndexError(
                f"Malformed COMPLETED registry entry for {doc_id!r}"
            )
        canonical.append((doc_id, ns, fp, src_hash, ",".join(str(v) for v in vec_ids)))

    encoded = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_index_fingerprint(
    *,
    schema_version: str,
    tokenizer_version: str,
    corpus_fingerprint: str,
    chunking_fingerprint: str,
    bm25_k1: float,
    bm25_b: float,
    chunk_count: int,
) -> str:
    """Compute a deterministic fingerprint covering index schema, params, and corpus."""
    payload = {
        "schema_version": schema_version,
        "tokenizer_version": tokenizer_version,
        "corpus_fingerprint": corpus_fingerprint,
        "chunking_fingerprint": chunking_fingerprint,
        "bm25_k1": round(float(bm25_k1), 6),
        "bm25_b": round(float(bm25_b), 6),
        "chunk_count": int(chunk_count),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_safe_lexical_index_path(
    index_path: str | Path,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Resolve index path safely, enforcing base-directory containment when given."""
    raw_path = Path(index_path)
    if base_dir is not None:
        resolved_base = base_dir.resolve()
        candidate = (
            raw_path if raw_path.is_absolute() else (resolved_base / raw_path)
        ).resolve()
        try:
            candidate.relative_to(resolved_base)
        except ValueError as exc:
            raise LexicalIndexError(
                "Lexical index path escapes allowed base directory"
            ) from exc
        return candidate
    return raw_path.resolve()


class LocalBM25Index:
    """Thread-safe read-only local Okapi BM25 index over canonical chunks."""

    def __init__(
        self,
        chunks: Sequence[LexicalChunkRecord],
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        corpus_fingerprint: str | None = None,
        chunking_fingerprint: str | None = None,
    ) -> None:
        if bm25_k1 <= 0.0:
            raise LexicalIndexError("bm25_k1 must be positive")
        if not 0.0 <= bm25_b <= 1.0:
            raise LexicalIndexError("bm25_b must be between 0.0 and 1.0")

        seen_ids: set[str] = set()
        ordered_chunks: list[LexicalChunkRecord] = []
        for ch in chunks:
            if ch.vector_id in seen_ids:
                raise LexicalIndexError(
                    f"Duplicate chunk vector_id in lexical index: {ch.vector_id!r}"
                )
            seen_ids.add(ch.vector_id)
            ordered_chunks.append(ch)

        ordered_chunks.sort(key=lambda c: c.vector_id)
        self._chunks: tuple[LexicalChunkRecord, ...] = tuple(ordered_chunks)
        self._bm25_k1 = float(bm25_k1)
        self._bm25_b = float(bm25_b)
        self._corpus_fingerprint = (
            corpus_fingerprint or compute_corpus_fingerprint_from_chunks(self._chunks)
        )
        self._chunking_fingerprint = (
            chunking_fingerprint or hashlib.sha256(b"synthetic").hexdigest()
        )
        self._index_fingerprint = compute_index_fingerprint(
            schema_version=LEXICAL_INDEX_SCHEMA_VERSION,
            tokenizer_version=TOKENIZER_STRATEGY_VERSION,
            corpus_fingerprint=self._corpus_fingerprint,
            chunking_fingerprint=self._chunking_fingerprint,
            bm25_k1=self._bm25_k1,
            bm25_b=self._bm25_b,
            chunk_count=len(self._chunks),
        )

        # Build inverted postings once; search() only reads immutable structures.
        postings_mut: dict[str, list[tuple[int, int]]] = {}
        doc_lengths: list[int] = []
        for idx, ch in enumerate(self._chunks):
            toks = tokenize_technical_text(ch.text)
            doc_lengths.append(len(toks))
            tf_counts = Counter(toks)
            for term, tf in tf_counts.items():
                postings_mut.setdefault(term, []).append((idx, tf))

        n_docs = len(self._chunks)
        self._doc_lengths: tuple[int, ...] = tuple(doc_lengths)
        self._avgdl: float = (sum(doc_lengths) / n_docs) if n_docs > 0 else 0.0
        self._postings: dict[str, tuple[tuple[int, int], ...]] = {
            term: tuple(plist) for term, plist in postings_mut.items()
        }
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self._postings.items()
        }

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def bm25_k1(self) -> float:
        return self._bm25_k1

    @property
    def bm25_b(self) -> float:
        return self._bm25_b

    @property
    def corpus_fingerprint(self) -> str:
        return self._corpus_fingerprint

    @property
    def chunking_fingerprint(self) -> str:
        return self._chunking_fingerprint

    @property
    def index_fingerprint(self) -> str:
        return self._index_fingerprint

    def search(
        self,
        query: str,
        *,
        namespaces: Sequence[str] | None = None,
        top_k: int = 20,
        deadline: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> tuple[RetrievedChunk, ...]:
        """Score matching chunks using Okapi BM25 without mutating index state."""
        if top_k <= 0:
            raise LexicalIndexError("top_k must be positive")
        if deadline is not None and clock() > deadline:
            raise TimeoutError("Lexical BM25 search deadline exceeded")

        if not self._chunks:
            return ()

        q_tokens = tokenize_technical_text(query, max_tokens=DEFAULT_MAX_QUERY_TOKENS)
        if not q_tokens:
            return ()

        allowed_ns = set(namespaces) if namespaces is not None else None
        if allowed_ns is not None and not allowed_ns:
            return ()

        scores: dict[int, float] = {}
        k1 = self._bm25_k1
        b = self._bm25_b
        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0

        for term in q_tokens:
            if deadline is not None and clock() > deadline:
                raise TimeoutError("Lexical BM25 search deadline exceeded")
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf[term]
            if idf <= 0.0:
                continue
            for doc_idx, tf in plist:
                if allowed_ns is not None and (
                    self._chunks[doc_idx].namespace not in allowed_ns
                ):
                    continue
                dl = self._doc_lengths[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                term_score = idf * ((tf * (k1 + 1.0)) / denom)
                if term_score > 0.0:
                    scores[doc_idx] = scores.get(doc_idx, 0.0) + term_score

        if not scores:
            return ()

        ranked_indices = sorted(
            (idx for idx, sc in scores.items() if sc > 0.0),
            key=lambda idx: (-scores[idx], self._chunks[idx].vector_id),
        )[:top_k]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            ch = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    vector_id=ch.vector_id,
                    namespace=ch.namespace,
                    score=round(scores[idx], 6),
                    text=ch.text,
                    document_id=ch.document_id,
                    domain=ch.domain,
                    title=ch.title,
                    source_url=ch.source_url,
                    source_version=ch.source_version,
                    page_number=ch.page_number,
                    chunk_index=ch.chunk_index,
                    segment_index=ch.segment_index,
                    char_start=ch.char_start,
                    char_end=ch.char_end,
                    content_hash_sha256=ch.content_hash_sha256,
                    ingestion_fingerprint=ch.ingestion_fingerprint,
                )
            )
        return tuple(results)

    def to_artifact(self) -> LexicalIndexArtifact:
        """Serialize index into a validated Pydantic artifact."""
        return LexicalIndexArtifact(
            schema_version=LEXICAL_INDEX_SCHEMA_VERSION,
            tokenizer_version=TOKENIZER_STRATEGY_VERSION,
            bm25_k1=self._bm25_k1,
            bm25_b=self._bm25_b,
            corpus_fingerprint=self._corpus_fingerprint,
            chunking_fingerprint=self._chunking_fingerprint,
            index_fingerprint=self._index_fingerprint,
            chunk_count=len(self._chunks),
            chunks=self._chunks,
        )

    def save_json(
        self,
        path: str | Path,
        *,
        base_dir: Path | None = None,
    ) -> Path:
        """Atomically persist lexical index as JSON (never pickle)."""
        target = resolve_safe_lexical_index_path(path, base_dir=base_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        artifact = self.to_artifact()
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp_path.write_text(artifact.model_dump_json(), encoding="utf-8")
        os.replace(tmp_path, target)
        return target

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        *,
        base_dir: Path | None = None,
        max_bytes: int = DEFAULT_MAX_INDEX_BYTES,
        expected_corpus_fingerprint: str | None = None,
        expected_chunking_fingerprint: str | None = None,
        expected_bm25_k1: float | None = None,
        expected_bm25_b: float | None = None,
    ) -> LocalBM25Index:
        """Safely load and verify a persisted JSON lexical index artifact."""
        target = resolve_safe_lexical_index_path(path, base_dir=base_dir)
        if not target.exists() or not target.is_file():
            raise LexicalIndexError(f"Lexical index file not found: {target}")
        if target.stat().st_size > max_bytes:
            raise LexicalIndexError("Lexical index file exceeds maximum allowed size")

        try:
            raw_text = target.read_text(encoding="utf-8")
            raw_obj: Any = json.loads(raw_text)
            artifact = LexicalIndexArtifact.model_validate(raw_obj)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise LexicalIndexError(
                "Malformed or invalid lexical index artifact"
            ) from exc

        if artifact.chunk_count != len(artifact.chunks):
            raise LexicalIndexError("Lexical index chunk_count mismatch")

        expected_fp = compute_index_fingerprint(
            schema_version=artifact.schema_version,
            tokenizer_version=artifact.tokenizer_version,
            corpus_fingerprint=artifact.corpus_fingerprint,
            chunking_fingerprint=artifact.chunking_fingerprint,
            bm25_k1=artifact.bm25_k1,
            bm25_b=artifact.bm25_b,
            chunk_count=artifact.chunk_count,
        )
        if artifact.index_fingerprint != expected_fp:
            raise LexicalIndexError("Lexical index fingerprint verification failed")

        if (
            expected_corpus_fingerprint is not None
            and artifact.corpus_fingerprint != expected_corpus_fingerprint
        ):
            raise LexicalIndexError(
                "Stale lexical index: corpus_fingerprint does not match active corpus"
            )
        if (
            expected_chunking_fingerprint is not None
            and artifact.chunking_fingerprint != expected_chunking_fingerprint
        ):
            raise LexicalIndexError(
                "Stale lexical index: chunking_fingerprint does not match settings"
            )
        if expected_bm25_k1 is not None and round(artifact.bm25_k1, 6) != round(
            float(expected_bm25_k1), 6
        ):
            raise LexicalIndexError("Lexical index bm25_k1 differs from settings")
        if expected_bm25_b is not None and round(artifact.bm25_b, 6) != round(
            float(expected_bm25_b), 6
        ):
            raise LexicalIndexError("Lexical index bm25_b differs from settings")

        return cls(
            artifact.chunks,
            bm25_k1=artifact.bm25_k1,
            bm25_b=artifact.bm25_b,
            corpus_fingerprint=artifact.corpus_fingerprint,
            chunking_fingerprint=artifact.chunking_fingerprint,
        )


def build_lexical_index_from_local_corpus(
    settings: Settings,
    *,
    manifest_path: Path = Path("data/corpus_manifest.json"),
    raw_root: Path = Path("data/raw"),
    registry_path: Path = Path("data/processed/ingestion_registry.json"),
    tokenizer: TokenizerAdapter | None = None,
) -> LocalBM25Index:
    """Reconstruct canonical chunks from verified local raw files and registry.

    Reads ``ingestion_registry.json`` strictly read-only to verify that every
    ``COMPLETED`` document matches local raw source hashes and deterministic
    chunk vector IDs. Never modifies Pinecone or the registry.
    """
    if not registry_path.exists() or not registry_path.is_file():
        raise LexicalIndexError(f"Ingestion registry not found at {registry_path}")
    try:
        reg_raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise LexicalIndexError("Failed to parse ingestion_registry.json") from exc

    entries = reg_raw.get("entries")
    if not isinstance(entries, dict):
        raise LexicalIndexError("Malformed ingestion_registry.json: missing 'entries'")

    discovered = discover_documents(manifest_path, raw_root).documents
    by_doc_id = {d.provenance.document_id: d for d in discovered}

    tok = tokenizer or HuggingFaceFastTokenizer(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    parser = LocalTextParser()

    records: list[LexicalChunkRecord] = []
    for doc_id in sorted(entries):
        entry = entries[doc_id]
        if not isinstance(entry, dict) or entry.get("state") != "COMPLETED":
            continue
        disc = by_doc_id.get(doc_id)
        if disc is None:
            raise LexicalIndexError(
                f"Active registry document {doc_id!r} missing from local raw corpus"
            )
        if disc.content_hash_sha256 != entry.get("active_source_hash_sha256"):
            raise LexicalIndexError(
                f"Source hash mismatch for {doc_id!r}; "
                "local raw file differs from registry"
            )
        if disc.provenance.parser_hint != "local":
            raise LexicalIndexError(
                f"Active document {doc_id!r} requires non-local parser snapshot "
                f"({disc.provenance.parser_hint!r}) unavailable locally"
            )

        parsed = parse_discovered_document(
            disc,
            raw_root=raw_root,
            settings=settings,
            local_parser=parser,
        )
        chunked = chunk_parsed_document(parsed, tokenizer=tok, settings=settings)

        fp = entry.get("active_ingestion_fingerprint")
        exp_ids = entry.get("active_vector_ids")
        if not isinstance(fp, str) or not isinstance(exp_ids, list):
            raise LexicalIndexError(f"Malformed registry vector IDs for {doc_id!r}")
        if len(chunked.chunks) != len(exp_ids):
            raise LexicalIndexError(
                f"Chunk count mismatch for {doc_id!r}: "
                f"{len(chunked.chunks)} != {len(exp_ids)}"
            )

        namespace = resolve_namespace_for_domain(
            disc.provenance.domain, settings=settings
        )
        for idx, ch in enumerate(chunked.chunks):
            vec_id = f"{doc_id}__{fp}__{idx:05d}"
            if vec_id != exp_ids[idx]:
                raise LexicalIndexError(
                    f"Deterministic vector ID mismatch for {doc_id!r} at index {idx}"
                )
            records.append(
                LexicalChunkRecord(
                    vector_id=vec_id,
                    namespace=namespace,
                    text=ch.text,
                    document_id=doc_id,
                    domain=disc.provenance.domain,
                    title=disc.provenance.title,
                    source_url=disc.provenance.source_url,
                    source_version=disc.provenance.source_version,
                    page_number=ch.page_number,
                    chunk_index=ch.chunk_index,
                    segment_index=ch.segment_index,
                    char_start=ch.char_start,
                    char_end=ch.char_end,
                    content_hash_sha256=ch.content_hash_sha256,
                    ingestion_fingerprint=fp,
                )
            )

    corpus_fp = compute_corpus_fingerprint_from_registry(registry_path)
    chunking_fp = compute_chunking_fingerprint(settings)
    index = LocalBM25Index(
        records,
        bm25_k1=settings.bm25_k1,
        bm25_b=settings.bm25_b,
        corpus_fingerprint=corpus_fp,
        chunking_fingerprint=chunking_fp,
    )
    logger.info(
        "lexical_index_built",
        chunk_count=index.chunk_count,
        index_fingerprint=index.index_fingerprint[:12],
    )
    return index
