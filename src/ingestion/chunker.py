"""Phase 2E deterministic, segment-aware, tokenizer-verified document chunker.

Algorithm & Complexity Notes:
    - Each ``ParsedSegment`` is tokenized once without truncation to obtain token
      offset proposals ``[start, end)``. Chunk text is ALWAYS sliced from the
      original parsed segment string (never reconstructed by decoding token IDs).
    - Every candidate slice is independently re-tokenized both as raw payload
      (``add_special_tokens=False``) and as exact Phase 2F embedding input
      (``input_prefix + chunk.text``, ``add_special_tokens=True``) without
      truncation. Re-tokenization cost is proportional to candidate string length.
    - Configured ``chunk_overlap_tokens`` is nominal: candidate shrinking or
      non-monotonic fallback adjustment may alter effective overlap.
    - Candidate shrinking uses binary search over token/character boundaries as
      a fast heuristic, followed by a deterministic bounded non-monotonic fallback
      (capped at ``_MAX_NON_MONOTONIC_FALLBACK_CHECKS`` probes) if binary search
      does not locate a valid candidate (for example, when minimal slices give 0
      tokens or non-monotonic counts). If the fallback budget is exhausted on a
      large span, ``ChunkingError`` reports fallback exhaustion accurately.
    - Span cursor advancement is amortized $O(N)$ across $N$ segment tokens (even
      with overlapping or repeated spans); final interval coverage verification is
      $O(K \\log K)$ over $K$ emitted segment chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config.settings import Settings
from src.ingestion.models import (
    ChunkedDocument,
    ChunkingConfigSnapshot,
    ChunkingError,
    DocumentChunk,
    ParsedDocument,
    ParsedSegment,
)
from src.ingestion.tokenizer import (
    MINILM_MAX_SEQUENCE_LENGTH,
    MINILM_MODEL_NAME,
    HuggingFaceFastTokenizer,
    TokenizerAdapter,
    TokenizerCapabilities,
    TokenizerEncoding,
)
from src.logging import get_logger

logger = get_logger(__name__)

_ALGORITHM_NAME = "token_sliding_window"
_ALGORITHM_VERSION = "1.0"
_MAX_NON_MONOTONIC_FALLBACK_CHECKS = 64


@dataclass(frozen=True)
class _CandidateFit:
    char_start: int
    char_end: int
    end_tok_idx: int
    text: str
    payload_token_count: int
    input_token_count: int


def _first_non_whitespace(text: str, start: int) -> int:
    idx = start
    text_len = len(text)
    while idx < text_len and text[idx].isspace():
        idx += 1
    return idx


def _validate_and_normalize_spans(
    encoding: Any, *, segment_len: int
) -> list[tuple[int, int]]:
    """Validate tokenizer offsets strictly and filter benign zero-width artifacts."""
    try:
        validated = TokenizerEncoding(
            input_ids=encoding.input_ids,
            offsets=encoding.offsets,
        )
    except Exception:
        raise ChunkingError("Tokenizer returned invalid encoding structure") from None

    spans: list[tuple[int, int]] = []
    prev_start = -1
    for start, end in validated.offsets:
        if start < 0 or end > segment_len or start > end:
            raise ChunkingError(
                "Tokenizer returned out-of-bounds or inverted character offsets"
            )
        if start < prev_start:
            raise ChunkingError(
                "Tokenizer returned backwards-ordered token start offsets"
            )
        prev_start = start
        if end > start:
            spans.append((start, end))
    return spans


def _validate_capabilities(
    caps: Any, *, expected_model_name: str
) -> TokenizerCapabilities:
    try:
        validated = (
            caps
            if isinstance(caps, TokenizerCapabilities)
            else TokenizerCapabilities.model_validate(caps)
        )
    except Exception:
        raise ChunkingError("Tokenizer returned invalid capability metadata") from None

    if validated.model_name != expected_model_name:
        raise ChunkingError(
            "Loaded tokenizer model identity does not match configured embedding model"
        )
    if (
        validated.model_name == MINILM_MODEL_NAME
        and validated.effective_max_sequence_length > MINILM_MAX_SEQUENCE_LENGTH
    ):
        raise ChunkingError(
            "MiniLM tokenizer effective_max_sequence_length must not exceed 256"
        )
    return validated


def _count_tokens_strict(
    tokenizer: TokenizerAdapter,
    text: str,
    *,
    add_special_tokens: bool,
) -> int:
    try:
        count = tokenizer.count_input_tokens(
            text, add_special_tokens=add_special_tokens
        )
    except Exception:
        raise ChunkingError("Tokenizer token counting failed cleanly") from None

    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ChunkingError("Tokenizer returned an invalid token count")
    return count


def _measure_candidate(
    tokenizer: TokenizerAdapter,
    segment_text: str,
    *,
    char_start: int,
    char_end: int,
    end_tok_idx: int,
    input_prefix: str,
    chunk_size_tokens: int,
    max_sequence_length: int,
) -> tuple[_CandidateFit | None, int]:
    """Evaluate candidate slice against payload and input token budgets.

    Status:
        ``0`` = fits valid budget (payload in [1, chunk_size], input in [1, max_seq])
        ``1`` = overflows budget
        ``-1`` = empty/whitespace-only slice or zero payload tokens
    """
    if char_end <= char_start:
        return None, -1
    slice_text = segment_text[char_start:char_end]
    if not slice_text.strip():
        return None, -1

    payload_count = _count_tokens_strict(
        tokenizer, slice_text, add_special_tokens=False
    )
    if payload_count <= 0:
        return None, -1

    input_count = _count_tokens_strict(
        tokenizer, f"{input_prefix}{slice_text}", add_special_tokens=True
    )
    if input_count <= 0:
        return None, -1

    if payload_count <= chunk_size_tokens and input_count <= max_sequence_length:
        return (
            _CandidateFit(
                char_start=char_start,
                char_end=char_end,
                end_tok_idx=end_tok_idx,
                text=slice_text,
                payload_token_count=payload_count,
                input_token_count=input_count,
            ),
            0,
        )
    return None, 1


def _build_eligible_toks(
    spans: list[tuple[int, int]],
    *,
    start_tok_idx: int,
    proposed_end_tok: int,
    char_start: int,
    min_required_end: int,
    proposed_char_end: int,
) -> list[tuple[int, int]]:
    eligible_toks: list[tuple[int, int]] = []
    if not spans or start_tok_idx >= proposed_end_tok:
        return eligible_toks
    running_max_end = char_start
    for t_idx in range(start_tok_idx, proposed_end_tok):
        running_max_end = max(running_max_end, spans[t_idx][1])
        if min_required_end <= running_max_end < proposed_char_end:
            eligible_toks.append((t_idx + 1, running_max_end))
    return eligible_toks


def _non_monotonic_fallback_search(
    tokenizer: TokenizerAdapter,
    segment_text: str,
    *,
    char_start: int,
    min_required_end: int,
    proposed_char_end: int,
    base_end_tok: int,
    eligible_toks: list[tuple[int, int]],
    checked_ends: set[int],
    input_prefix: str,
    chunk_size_tokens: int,
    max_sequence_length: int,
) -> tuple[_CandidateFit | None, bool]:
    """Bounded deterministic search that makes no monotonicity assumptions.

    Returns ``(fit_or_none, budget_exhausted_flag)``.
    """
    budget = _MAX_NON_MONOTONIC_FALLBACK_CHECKS
    total_candidates = proposed_char_end - min_required_end + 1

    # Prioritize unchecked ends: dense small ends (handles zero-token minimal prefixes),
    # token boundaries downward, and evenly distributed points across larger spans.
    prioritized: list[tuple[int, int]] = []
    seen_planned: set[int] = set(checked_ends)

    if total_candidates <= budget:
        for cand_c in range(proposed_char_end - 1, min_required_end - 1, -1):
            if cand_c not in seen_planned:
                seen_planned.add(cand_c)
                prioritized.append((base_end_tok, cand_c))
    else:
        for cand_tok, cand_c in reversed(eligible_toks):
            if cand_c not in seen_planned:
                seen_planned.add(cand_c)
                prioritized.append((cand_tok, cand_c))

        dense_limit = min(proposed_char_end, min_required_end + 16)
        for cand_c in range(min_required_end, dense_limit):
            if cand_c not in seen_planned:
                seen_planned.add(cand_c)
                prioritized.append((base_end_tok, cand_c))

        remaining_slots = max(1, budget - len(prioritized))
        step = max(1, (proposed_char_end - min_required_end) // remaining_slots)
        for cand_c in range(proposed_char_end - 1, min_required_end - 1, -step):
            if cand_c not in seen_planned:
                seen_planned.add(cand_c)
                prioritized.append((base_end_tok, cand_c))

    for checks_used, (cand_tok, cand_c) in enumerate(prioritized):
        if checks_used >= budget:
            return None, True
        checked_ends.add(cand_c)
        cand_fit, cand_status = _measure_candidate(
            tokenizer,
            segment_text,
            char_start=char_start,
            char_end=cand_c,
            end_tok_idx=cand_tok,
            input_prefix=input_prefix,
            chunk_size_tokens=chunk_size_tokens,
            max_sequence_length=max_sequence_length,
        )
        if cand_status == 0 and cand_fit is not None:
            return cand_fit, False

    exhausted = (
        len(checked_ends.intersection(range(min_required_end, proposed_char_end + 1)))
        < total_candidates
    )
    return None, exhausted


def _find_fitting_end(
    tokenizer: TokenizerAdapter,
    segment_text: str,
    spans: list[tuple[int, int]],
    *,
    start_tok_idx: int,
    char_start: int,
    proposed_end_tok: int,
    proposed_char_end: int,
    min_required_end: int,
    input_prefix: str,
    chunk_size_tokens: int,
    max_sequence_length: int,
) -> tuple[_CandidateFit | None, bool]:
    """Find a fitting character end in [min_required_end, proposed_char_end].

    Uses binary search over token and character boundaries as a performance
    heuristic (not guaranteed largest under non-monotonic tokenization), backed
    by a bounded fallback scan that makes no monotonicity assumptions.
    """
    fit, status = _measure_candidate(
        tokenizer,
        segment_text,
        char_start=char_start,
        char_end=proposed_char_end,
        end_tok_idx=proposed_end_tok,
        input_prefix=input_prefix,
        chunk_size_tokens=chunk_size_tokens,
        max_sequence_length=max_sequence_length,
    )
    if status == 0 and fit is not None:
        return fit, False

    checked_ends: set[int] = {proposed_char_end}
    eligible_toks = _build_eligible_toks(
        spans,
        start_tok_idx=start_tok_idx,
        proposed_end_tok=proposed_end_tok,
        char_start=char_start,
        min_required_end=min_required_end,
        proposed_char_end=proposed_char_end,
    )

    best_fit: _CandidateFit | None = None
    best_tok_idx = start_tok_idx

    if eligible_toks:
        lo = 0
        hi = len(eligible_toks) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            cand_end_tok, cand_end_char = eligible_toks[mid]
            checked_ends.add(cand_end_char)
            cand_fit, cand_status = _measure_candidate(
                tokenizer,
                segment_text,
                char_start=char_start,
                char_end=cand_end_char,
                end_tok_idx=cand_end_tok,
                input_prefix=input_prefix,
                chunk_size_tokens=chunk_size_tokens,
                max_sequence_length=max_sequence_length,
            )
            if cand_status == 0 and cand_fit is not None:
                best_fit = cand_fit
                best_tok_idx = cand_end_tok
                lo = mid + 1
            elif cand_status == -1:
                lo = mid + 1
            else:
                hi = mid - 1

        if best_fit is not None:
            return best_fit, False

    if min_required_end not in checked_ends:
        checked_ends.add(min_required_end)
        min_fit, min_status = _measure_candidate(
            tokenizer,
            segment_text,
            char_start=char_start,
            char_end=min_required_end,
            end_tok_idx=best_tok_idx,
            input_prefix=input_prefix,
            chunk_size_tokens=chunk_size_tokens,
            max_sequence_length=max_sequence_length,
        )
        if min_status == 0 and min_fit is not None:
            best_fit = min_fit
            lo_c = min_required_end + 1
            hi_c = proposed_char_end - 1
            while lo_c <= hi_c:
                mid_c = (lo_c + hi_c) // 2
                checked_ends.add(mid_c)
                cand_fit, cand_status = _measure_candidate(
                    tokenizer,
                    segment_text,
                    char_start=char_start,
                    char_end=mid_c,
                    end_tok_idx=best_tok_idx,
                    input_prefix=input_prefix,
                    chunk_size_tokens=chunk_size_tokens,
                    max_sequence_length=max_sequence_length,
                )
                if cand_status == 0 and cand_fit is not None:
                    best_fit = cand_fit
                    lo_c = mid_c + 1
                elif cand_status == -1:
                    lo_c = mid_c + 1
                else:
                    hi_c = mid_c - 1
            return best_fit, False

    return _non_monotonic_fallback_search(
        tokenizer,
        segment_text,
        char_start=char_start,
        min_required_end=min_required_end,
        proposed_char_end=proposed_char_end,
        base_end_tok=best_tok_idx,
        eligible_toks=eligible_toks,
        checked_ends=checked_ends,
        input_prefix=input_prefix,
        chunk_size_tokens=chunk_size_tokens,
        max_sequence_length=max_sequence_length,
    )


def _verify_segment_coverage(
    segment_text: str,
    chunks: list[DocumentChunk],
) -> None:
    """Verify every non-whitespace character in segment_text is covered by chunks."""
    if not chunks:
        raise ChunkingError("Non-blank segment produced zero chunks")

    intervals = sorted((c.char_start, c.char_end) for c in chunks)
    merged: list[tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    cursor = 0
    for cov_start, cov_end in merged:
        if cov_start > cursor and segment_text[cursor:cov_start].strip():
            raise ChunkingError(
                "Runtime coverage verification detected uncovered non-whitespace text"
            )
        cursor = max(cursor, cov_end)

    if cursor < len(segment_text) and segment_text[cursor:].strip():
        raise ChunkingError(
            "Runtime coverage verification detected uncovered trailing content"
        )


def _chunk_single_segment(
    *,
    parsed: ParsedDocument,
    segment: ParsedSegment,
    tokenizer: TokenizerAdapter,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    max_sequence_length: int,
    input_prefix: str,
    starting_chunk_index: int,
) -> list[DocumentChunk]:
    seg_text = segment.text
    seg_len = len(seg_text)
    if not seg_text.strip():
        raise ChunkingError("ParsedSegment contains only whitespace")

    try:
        raw_encoding = tokenizer.encode_with_offsets(seg_text, add_special_tokens=False)
    except Exception:
        raise ChunkingError("Tokenizer encoding failed for document segment") from None

    spans = _validate_and_normalize_spans(raw_encoding, segment_len=seg_len)
    if not spans:
        payload_whole = _count_tokens_strict(
            tokenizer, seg_text, add_special_tokens=False
        )
        if payload_whole == 0:
            raise ChunkingError(
                "Non-whitespace document text produced zero payload tokens"
            )

    emitted: list[DocumentChunk] = []
    covered_until = 0
    prev_char_start = -1
    nominal_tok_idx = 0
    scan_cursor_tok = 0  # Monotonic $O(N)$ span cursor across all chunks in segment
    max_iterations = seg_len + len(spans) + 8
    iterations = 0

    while True:
        next_uncovered = _first_non_whitespace(seg_text, covered_until)
        if next_uncovered >= seg_len:
            break

        iterations += 1
        if iterations > max_iterations:
            raise ChunkingError("Chunking loop exceeded deterministic iteration bound")

        # Advance monotonic span cursor strictly once per token span across segment.
        while (
            scan_cursor_tok < len(spans) and spans[scan_cursor_tok][1] <= next_uncovered
        ):
            scan_cursor_tok += 1
        anchor_tok = scan_cursor_tok

        if not emitted:
            char_start = 0
            start_tok_idx = 0
        else:
            start_tok_idx = nominal_tok_idx
            while (
                start_tok_idx < len(spans)
                and spans[start_tok_idx][0] <= prev_char_start
            ):
                start_tok_idx += 1

            if (
                chunk_overlap_tokens > 0
                and start_tok_idx < len(spans)
                and spans[start_tok_idx][0] <= next_uncovered
            ):
                char_start = spans[start_tok_idx][0]
            else:
                char_start = covered_until
                start_tok_idx = anchor_tok

        if anchor_tok < len(spans):
            proposed_end_tok = min(len(spans), anchor_tok + chunk_size_tokens)
            proposed_char_end = max(e for _, e in spans[anchor_tok:proposed_end_tok])
            if proposed_end_tok == len(spans):
                proposed_char_end = seg_len
        else:
            proposed_end_tok = len(spans)
            proposed_char_end = seg_len

        fit, exhausted = _find_fitting_end(
            tokenizer,
            seg_text,
            spans,
            start_tok_idx=anchor_tok,
            char_start=char_start,
            proposed_end_tok=proposed_end_tok,
            proposed_char_end=proposed_char_end,
            min_required_end=max(char_start + 1, next_uncovered + 1),
            input_prefix=input_prefix,
            chunk_size_tokens=chunk_size_tokens,
            max_sequence_length=max_sequence_length,
        )
        any_exhausted = exhausted

        if fit is None and char_start < covered_until:
            char_start = covered_until
            fit, exhausted = _find_fitting_end(
                tokenizer,
                seg_text,
                spans,
                start_tok_idx=anchor_tok,
                char_start=char_start,
                proposed_end_tok=proposed_end_tok,
                proposed_char_end=proposed_char_end,
                min_required_end=max(char_start + 1, next_uncovered + 1),
                input_prefix=input_prefix,
                chunk_size_tokens=chunk_size_tokens,
                max_sequence_length=max_sequence_length,
            )
            any_exhausted = any_exhausted or exhausted

        if fit is None and char_start < next_uncovered:
            char_start = next_uncovered
            fit, exhausted = _find_fitting_end(
                tokenizer,
                seg_text,
                spans,
                start_tok_idx=anchor_tok,
                char_start=char_start,
                proposed_end_tok=proposed_end_tok,
                proposed_char_end=proposed_char_end,
                min_required_end=next_uncovered + 1,
                input_prefix=input_prefix,
                chunk_size_tokens=chunk_size_tokens,
                max_sequence_length=max_sequence_length,
            )
            any_exhausted = any_exhausted or exhausted

        if fit is None:
            if any_exhausted:
                raise ChunkingError(
                    "Bounded non-monotonic candidate fallback budget exhausted "
                    "without finding a fitting chunk"
                )
            raise ChunkingError(
                "Minimal meaningful text unit cannot fit within token budget or "
                "produces zero payload tokens"
            )

        if (
            fit.char_end <= covered_until
            or not seg_text[covered_until : fit.char_end].strip()
        ):
            if char_start < next_uncovered:
                fit, exhausted_snap = _find_fitting_end(
                    tokenizer,
                    seg_text,
                    spans,
                    start_tok_idx=anchor_tok,
                    char_start=next_uncovered,
                    proposed_end_tok=proposed_end_tok,
                    proposed_char_end=proposed_char_end,
                    min_required_end=next_uncovered + 1,
                    input_prefix=input_prefix,
                    chunk_size_tokens=chunk_size_tokens,
                    max_sequence_length=max_sequence_length,
                )
                any_exhausted = any_exhausted or exhausted_snap
            if (
                fit is None
                or fit.char_end <= covered_until
                or not seg_text[covered_until : fit.char_end].strip()
            ):
                if any_exhausted:
                    raise ChunkingError(
                        "Bounded non-monotonic candidate fallback budget exhausted "
                        "while advancing coverage"
                    )
                raise ChunkingError(
                    "Unable to extend meaningful coverage across document segment"
                )

        if fit.text != seg_text[fit.char_start : fit.char_end]:
            raise ChunkingError("Emitted chunk text failed exact slice invariant")

        try:
            chunk = DocumentChunk(
                document_id=parsed.document_id,
                provenance=parsed.provenance,
                content_hash_sha256=parsed.content_hash_sha256,
                chunk_index=starting_chunk_index + len(emitted),
                segment_index=segment.segment_index,
                page_number=segment.page_number,
                char_start=fit.char_start,
                char_end=fit.char_end,
                text=fit.text,
                payload_token_count=fit.payload_token_count,
                input_token_count=fit.input_token_count,
            )
        except Exception:
            raise ChunkingError("DocumentChunk failed invariant validation") from None

        emitted.append(chunk)
        prev_char_start = fit.char_start
        covered_until = fit.char_end

        if fit.end_tok_idx > start_tok_idx:
            nominal_tok_idx = max(
                start_tok_idx + 1, fit.end_tok_idx - chunk_overlap_tokens
            )
        else:
            nominal_tok_idx = start_tok_idx + 1

    _verify_segment_coverage(seg_text, emitted)
    return emitted


def chunk_parsed_document(
    parsed: ParsedDocument,
    *,
    settings: Settings,
    tokenizer: TokenizerAdapter | None = None,
    input_prefix: str = "",
    allow_download: bool = False,
) -> ChunkedDocument:
    """Split a verified ``ParsedDocument`` into token-budgeted immutable chunks."""
    if not isinstance(parsed, ParsedDocument):
        raise TypeError("parsed must be a ParsedDocument instance")
    if not isinstance(settings, Settings):
        raise TypeError("settings must be a Settings instance")
    if not isinstance(input_prefix, str):
        raise TypeError("input_prefix must be a string")

    selected_tokenizer: TokenizerAdapter = (
        tokenizer
        if tokenizer is not None
        else HuggingFaceFastTokenizer(
            model_name=settings.embedding_model_name,
            allow_download=allow_download,
        )
    )

    try:
        raw_caps = selected_tokenizer.inspect_capabilities()
    except Exception:
        raise ChunkingError("Tokenizer capability inspection failed") from None

    caps = _validate_capabilities(
        raw_caps, expected_model_name=settings.embedding_model_name
    )

    prefix_token_count = (
        _count_tokens_strict(selected_tokenizer, input_prefix, add_special_tokens=False)
        if input_prefix
        else 0
    )

    try:
        chunking_config = ChunkingConfigSnapshot(
            algorithm_name=_ALGORITHM_NAME,
            algorithm_version=_ALGORITHM_VERSION,
            tokenizer_model_name=caps.model_name,
            tokenizer_revision=caps.resolved_revision,
            transformers_version=caps.transformers_version,
            tokenizers_version=caps.tokenizers_version,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            max_sequence_length=caps.effective_max_sequence_length,
            special_token_count=caps.special_token_count,
            input_prefix=input_prefix,
            prefix_token_count=prefix_token_count,
        )
    except Exception:
        raise ChunkingError(
            "Configured chunk size, overlap, and prefix exceed tokenizer limits"
        ) from None

    all_chunks: list[DocumentChunk] = []
    for segment in parsed.segments:
        segment_chunks = _chunk_single_segment(
            parsed=parsed,
            segment=segment,
            tokenizer=selected_tokenizer,
            chunk_size_tokens=chunking_config.chunk_size_tokens,
            chunk_overlap_tokens=chunking_config.chunk_overlap_tokens,
            max_sequence_length=chunking_config.max_sequence_length,
            input_prefix=input_prefix,
            starting_chunk_index=len(all_chunks),
        )
        all_chunks.extend(segment_chunks)

    try:
        chunked = ChunkedDocument(
            document_id=parsed.document_id,
            provenance=parsed.provenance,
            file_type=parsed.file_type,
            content_hash_sha256=parsed.content_hash_sha256,
            file_size_bytes=parsed.file_size_bytes,
            parser_name=parsed.parser_name,
            sdk_version=parsed.sdk_version,
            requested_parser_version=parsed.requested_parser_version,
            actual_parser_version=parsed.actual_parser_version,
            parsing_config=parsed.parsing_config,
            chunking_config=chunking_config,
            chunks=tuple(all_chunks),
        )
    except Exception:
        raise ChunkingError("ChunkedDocument failed invariant validation") from None

    # Verify emitted chunks match original ParsedDocument slices and page metadata.
    for chunk in chunked.chunks:
        source_segment = parsed.segments[chunk.segment_index]
        if chunk.page_number != source_segment.page_number:
            raise ChunkingError(
                "Emitted chunk page metadata mismatched source ParsedSegment"
            )
        if chunk.text != source_segment.text[chunk.char_start : chunk.char_end]:
            raise ChunkingError(
                "Emitted chunk text mismatched original ParsedSegment slice"
            )

    payload_counts = [c.payload_token_count for c in chunked.chunks]
    input_counts = [c.input_token_count for c in chunked.chunks]
    logger.info(
        "document_chunked",
        document_id=chunked.document_id,
        chunk_count=len(chunked.chunks),
        segment_count=len(parsed.segments),
        min_payload_tokens=min(payload_counts),
        max_payload_tokens=max(payload_counts),
        max_input_tokens=max(input_counts),
        content_hash_prefix=chunked.content_hash_sha256[:12],
    )
    return chunked
