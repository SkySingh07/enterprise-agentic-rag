"""Deterministic Reciprocal Rank Fusion (RRF) for dense and lexical retrieval."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.retrieval.models import RetrievalError, RetrievedChunk


class HybridFusionError(RetrievalError):
    """Raised when RRF inputs are invalid or chunk metadata conflicts."""


class FusedChunkRankInfo(BaseModel):
    """Rank and score provenance for a single fused chunk."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    vector_id: str = Field(min_length=1)
    dense_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    lexical_rank: int | None = Field(default=None, ge=1)
    lexical_score: float | None = None
    rrf_score: float = Field(gt=0.0)


class FusionResult(BaseModel):
    """Structured output of Reciprocal Rank Fusion."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    rrf_k: int = Field(ge=1)
    chunks: tuple[RetrievedChunk, ...]
    rank_info: tuple[FusedChunkRankInfo, ...]
    unique_fused_count: int = Field(ge=0)


def _verify_chunk_metadata_consistent(
    existing: RetrievedChunk,
    incoming: RetrievedChunk,
) -> None:
    """Ensure two rankings for the same vector_id share identical provenance."""
    provenance_fields = (
        "namespace",
        "document_id",
        "domain",
        "content_hash_sha256",
        "ingestion_fingerprint",
        "chunk_index",
        "segment_index",
        "char_start",
        "char_end",
    )
    for field_name in provenance_fields:
        if getattr(existing, field_name) != getattr(incoming, field_name):
            raise HybridFusionError(
                f"Conflicting metadata for chunk {existing.vector_id!r} "
                f"in field {field_name!r}"
            )


def _dedupe_ranking(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deduplicate within a single ranking preserving first (highest-rank) entry."""
    seen: dict[str, RetrievedChunk] = {}
    ordered: list[RetrievedChunk] = []
    for ch in chunks:
        prev = seen.get(ch.vector_id)
        if prev is not None:
            _verify_chunk_metadata_consistent(prev, ch)
            continue
        seen[ch.vector_id] = ch
        ordered.append(ch)
    return ordered


def reciprocal_rank_fusion(
    dense_chunks: Sequence[RetrievedChunk],
    lexical_chunks: Sequence[RetrievedChunk],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> FusionResult:
    """Fuse dense and lexical rankings using 1-based Reciprocal Rank Fusion.

    Formula:
        ``RRF(d) = sum over rankings of 1.0 / (k + rank(d))``

    Tie-breaking order:
        1. Higher ``rrf_score``
        2. Better (smaller) minimum 1-based rank across available rankings
        3. Lexicographically smaller ``vector_id``
    """
    if k < 1:
        raise HybridFusionError("RRF smoothing constant k must be >= 1")
    if top_k is not None and top_k < 1:
        raise HybridFusionError("top_k must be >= 1 when specified")

    dense_list = _dedupe_ranking(dense_chunks)
    lexical_list = _dedupe_ranking(lexical_chunks)

    by_id: dict[str, RetrievedChunk] = {}
    dense_rank_map: dict[str, tuple[int, float]] = {}
    lexical_rank_map: dict[str, tuple[int, float]] = {}
    rrf_scores: dict[str, float] = {}

    for rank_idx, ch in enumerate(dense_list, start=1):
        by_id[ch.vector_id] = ch
        dense_rank_map[ch.vector_id] = (rank_idx, ch.score)
        rrf_scores[ch.vector_id] = rrf_scores.get(ch.vector_id, 0.0) + (
            1.0 / (k + rank_idx)
        )

    for rank_idx, ch in enumerate(lexical_list, start=1):
        prev = by_id.get(ch.vector_id)
        if prev is not None:
            _verify_chunk_metadata_consistent(prev, ch)
        else:
            by_id[ch.vector_id] = ch
        lexical_rank_map[ch.vector_id] = (rank_idx, ch.score)
        rrf_scores[ch.vector_id] = rrf_scores.get(ch.vector_id, 0.0) + (
            1.0 / (k + rank_idx)
        )

    def _sort_key(vid: str) -> tuple[float, int, str]:
        d_rank = dense_rank_map[vid][0] if vid in dense_rank_map else 10**9
        l_rank = lexical_rank_map[vid][0] if vid in lexical_rank_map else 10**9
        return (-rrf_scores[vid], min(d_rank, l_rank), vid)

    sorted_ids = sorted(by_id.keys(), key=_sort_key)
    total_unique = len(sorted_ids)
    if top_k is not None:
        sorted_ids = sorted_ids[:top_k]

    fused_chunks: list[RetrievedChunk] = []
    rank_infos: list[FusedChunkRankInfo] = []
    for vid in sorted_ids:
        base = by_id[vid]
        score = round(rrf_scores[vid], 8)
        fused_chunks.append(base.model_copy(update={"score": score}))
        d_info = dense_rank_map.get(vid)
        l_info = lexical_rank_map.get(vid)
        rank_infos.append(
            FusedChunkRankInfo(
                vector_id=vid,
                dense_rank=d_info[0] if d_info is not None else None,
                dense_score=d_info[1] if d_info is not None else None,
                lexical_rank=l_info[0] if l_info is not None else None,
                lexical_score=l_info[1] if l_info is not None else None,
                rrf_score=score,
            )
        )

    return FusionResult(
        rrf_k=k,
        chunks=tuple(fused_chunks),
        rank_info=tuple(rank_infos),
        unique_fused_count=total_unique,
    )
