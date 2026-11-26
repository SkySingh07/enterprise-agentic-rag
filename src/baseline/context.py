"""Bounded context construction and deterministic citation mapping."""

from __future__ import annotations

from src.baseline.models import (
    CitationReference,
    ConstructedContext,
    ContextBudgetError,
)
from src.retrieval.models import RetrievalResult, RetrievedChunk

_CHUNK_SEPARATOR = "\n\n"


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
