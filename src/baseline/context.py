"""Bounded context construction, overlap-aware selection, and citation mapping."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.baseline.models import (
    CitationReference,
    ConstructedContext,
    ContextBudgetError,
)
from src.retrieval.models import RetrievalResult, RetrievedChunk

_CHUNK_SEPARATOR = "\n\n"
ContextSelectionStrategy = Literal["ranked", "overlap_aware"]


class ContextSelectionResult(BaseModel):
    """Structured output from ranked or overlap-aware context selection."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    strategy: ContextSelectionStrategy
    overlap_threshold: float | None = Field(default=None, ge=0.1, le=1.0)
    selected_chunks: tuple[RetrievedChunk, ...]
    excluded_redundant_chunk_ids: tuple[str, ...] = ()
    redundancy_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    selection_latency_ms: float = Field(default=0.0, ge=0.0)


def _format_chunk_block(citation_id: str, chunk: RetrievedChunk) -> str:
    header = (
        f"{citation_id} Title: {chunk.title} | Document: {chunk.document_id} | "
        f"Domain: {chunk.domain} | Source: {chunk.source_url}"
    )
    if chunk.source_version:
        header += f" | Version: {chunk.source_version}"
    if chunk.page_number is not None:
        header += f" | Page: {chunk.page_number}"
    return f"{header}\n{chunk.text}"


def _has_valid_span(chunk: RetrievedChunk) -> bool:
    return (
        bool(chunk.document_id)
        and bool(chunk.content_hash_sha256)
        and chunk.segment_index >= 0
        and chunk.char_start >= 0
        and chunk.char_end > chunk.char_start
    )


def _compat_key(chunk: RetrievedChunk) -> tuple[str, str, int]:
    return (chunk.document_id, chunk.content_hash_sha256, chunk.segment_index)


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _interval_overlap_ratio(
    start: int,
    end: int,
    selected_intervals: Sequence[tuple[int, int]],
) -> float:
    span_len = end - start
    if span_len <= 0 or not selected_intervals:
        return 0.0
    overlaps = [
        (max(start, s), min(end, e))
        for s, e in selected_intervals
        if min(end, e) > max(start, s)
    ]
    if not overlaps:
        return 0.0
    merged = _merge_intervals(overlaps)
    covered = sum(e - s for s, e in merged)
    return min(1.0, covered / span_len)


def compute_context_redundancy(chunks: Sequence[RetrievedChunk]) -> float:
    """Compute span-level redundancy across compatible source segments."""
    groups: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
    total_raw = 0
    for ch in chunks:
        if not _has_valid_span(ch):
            continue
        span_len = ch.char_end - ch.char_start
        total_raw += span_len
        groups.setdefault(_compat_key(ch), []).append((ch.char_start, ch.char_end))

    if total_raw <= 0:
        return 0.0
    total_unique = sum(
        e - s for intervals in groups.values() for s, e in _merge_intervals(intervals)
    )
    return round(max(0.0, (total_raw - total_unique) / total_raw), 6)


def select_context_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    strategy: ContextSelectionStrategy = "ranked",
    max_chunks: int | None = None,
    max_context_chars: int | None = None,
    overlap_threshold: float = 0.65,
) -> ContextSelectionResult:
    """Select ranked or overlap-aware chunks preserving provenance and budgets.

    Algorithm (``overlap_aware``):
        1. Deduplicate candidates by ``vector_id`` preserving ranked order.
        2. Always retain the #1 ranked chunk (if it fits ``max_context_chars``).
        3. For each subsequent candidate with valid provenance
           ``(document_id, content_hash_sha256, segment_index, char_start < char_end)``,
           compute the fraction of its character span already covered by previously
           selected chunks sharing the same compatibility key.
        4. Exclude candidates whose overlap ratio ``>= overlap_threshold`` so
           non-redundant lower-ranked approved chunks can backfill up to
           ``max_chunks`` and ``max_context_chars``.
        5. Candidates with missing or invalid offsets are never discarded as
           overlapping; offsets are never compared across different documents,
           source hashes/revisions, or segments.
    """
    t0 = time.perf_counter()
    if max_chunks is not None and (isinstance(max_chunks, bool) or max_chunks < 1):
        raise ValueError("max_chunks must be a positive integer")
    if max_context_chars is not None and (
        isinstance(max_context_chars, bool) or max_context_chars < 1
    ):
        raise ValueError("max_context_chars must be a positive integer")
    if not 0.1 <= overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold must be between 0.1 and 1.0")

    deduped: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for ch in chunks:
        if ch.vector_id in seen_ids:
            continue
        seen_ids.add(ch.vector_id)
        deduped.append(ch)

    if not deduped:
        return ContextSelectionResult(
            strategy=strategy,
            overlap_threshold=overlap_threshold
            if strategy == "overlap_aware"
            else None,
            selected_chunks=(),
            excluded_redundant_chunk_ids=(),
            redundancy_ratio=0.0,
            selection_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    selected: list[RetrievedChunk] = []
    excluded_redundant: list[str] = []
    selected_spans: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
    current_chars = 0

    for ch in deduped:
        if max_chunks is not None and len(selected) >= max_chunks:
            break

        if strategy == "overlap_aware" and selected and _has_valid_span(ch):
            key = _compat_key(ch)
            ratio = _interval_overlap_ratio(
                ch.char_start,
                ch.char_end,
                selected_spans.get(key, ()),
            )
            if ratio >= overlap_threshold:
                excluded_redundant.append(ch.vector_id)
                continue

        if max_context_chars is not None:
            cit_id = f"[S{len(selected) + 1}]"
            block_len = len(_format_chunk_block(cit_id, ch))
            added_chars = (
                block_len if not selected else len(_CHUNK_SEPARATOR) + block_len
            )
            if current_chars + added_chars > max_context_chars:
                if not selected:
                    # Preserve build_context() error semantics when #1 exceeds budget.
                    selected.append(ch)
                break
            current_chars += added_chars

        selected.append(ch)
        if _has_valid_span(ch):
            selected_spans.setdefault(_compat_key(ch), []).append(
                (ch.char_start, ch.char_end)
            )

    redundancy = compute_context_redundancy(selected)
    elapsed_ms = round(max(0.0, time.perf_counter() - t0) * 1000.0, 2)
    return ContextSelectionResult(
        strategy=strategy,
        overlap_threshold=overlap_threshold if strategy == "overlap_aware" else None,
        selected_chunks=tuple(selected),
        excluded_redundant_chunk_ids=tuple(excluded_redundant),
        redundancy_ratio=redundancy,
        selection_latency_ms=elapsed_ms,
    )


def build_context(
    retrieval_result: RetrievalResult,
    *,
    max_context_chars: int,
) -> ConstructedContext:
    """Build bounded context from retrieved chunks without silent truncation."""
    if isinstance(max_context_chars, bool) or max_context_chars < 1:
        raise ValueError("max_context_chars must be a positive integer")

    if not retrieval_result.chunks:
        return ConstructedContext(
            context_text="",
            citations=(),
            included_chunks=0,
            omitted_chunks=0,
            total_chars=0,
        )

    blocks: list[str] = []
    citations: list[CitationReference] = []
    current_chars = 0

    for idx, chunk in enumerate(retrieval_result.chunks, start=1):
        citation_id = f"[S{idx}]"
        block = _format_chunk_block(citation_id, chunk)
        added_chars = len(block) if not blocks else len(_CHUNK_SEPARATOR) + len(block)

        if current_chars + added_chars > max_context_chars:
            if not blocks:
                raise ContextBudgetError(
                    "First retrieved chunk block exceeds max_context_chars "
                    f"({added_chars} > {max_context_chars})"
                )
            break

        blocks.append(block)
        current_chars += added_chars
        citations.append(
            CitationReference(
                citation_id=citation_id,
                vector_id=chunk.vector_id,
                namespace=chunk.namespace,
                document_id=chunk.document_id,
                domain=chunk.domain,
                title=chunk.title,
                source_url=chunk.source_url,
                source_version=chunk.source_version,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
            )
        )

    context_text = _CHUNK_SEPARATOR.join(blocks)
    omitted_chunks = len(retrieval_result.chunks) - len(citations)
    return ConstructedContext(
        context_text=context_text,
        citations=tuple(citations),
        included_chunks=len(citations),
        omitted_chunks=omitted_chunks,
        total_chars=len(context_text),
    )
