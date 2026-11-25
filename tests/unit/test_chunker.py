"""Offline unit tests for Phase 2E tokenizer adapter and document chunking."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import socket
import sys
import traceback
import types
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import src.ingestion.chunker as chunker_mod
from config.settings import Settings
from src.ingestion.chunker import _verify_segment_coverage, chunk_parsed_document
from src.ingestion.models import (
    ChunkedDocument,
    ChunkingConfigSnapshot,
    ChunkingError,
    DocumentChunk,
    ManifestEntry,
    ParsedDocument,
    ParsedSegment,
    ParsingConfigSnapshot,
)
from src.ingestion.tokenizer import (
    MINILM_MODEL_NAME,
    HuggingFaceFastTokenizer,
    TokenizerCacheMissError,
    TokenizerCapabilities,
    TokenizerEncoding,
)
from src.logging import configure_logging


class _FakeWordTokenizer:
    """Deterministic regex word tokenizer with configurable behaviors for testing."""

    def __init__(
        self,
        *,
        model_name: str = MINILM_MODEL_NAME,
        resolved_revision: str | None = None,
        max_sequence_length: int = 256,
        special_token_count: int = 2,
        token_counter: Callable[[str, bool], int] | None = None,
        custom_encode_fn: Callable[[str, bool], TokenizerEncoding] | None = None,
    ) -> None:
        self.model_name = model_name
        self._resolved_revision = resolved_revision
        self._max_sequence_length = max_sequence_length
        self._special_token_count = special_token_count
        self._token_counter = token_counter
        self._custom_encode_fn = custom_encode_fn
        self.inspect_calls = 0

    def inspect_capabilities(self) -> TokenizerCapabilities:
        self.inspect_calls += 1
        return TokenizerCapabilities(
            model_name=self.model_name,
            resolved_revision=self._resolved_revision,
            is_fast=True,
            reported_model_max_length=self._max_sequence_length,
            effective_max_sequence_length=self._max_sequence_length,
            special_token_count=self._special_token_count,
            supports_offset_mapping=True,
            transformers_version="5.24.1",
            tokenizers_version="0.23.3",
        )

    def encode_with_offsets(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
    ) -> TokenizerEncoding:
        if self._custom_encode_fn is not None:
            return self._custom_encode_fn(text, add_special_tokens)
        matches = list(re.finditer(r"\S+", text))
        input_ids = tuple(idx + 100 for idx in range(len(matches)))
        offsets = tuple((m.start(), m.end()) for m in matches)
        return TokenizerEncoding(input_ids=input_ids, offsets=offsets)

    def count_input_tokens(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
    ) -> int:
        if self._token_counter is not None:
            return self._token_counter(text, add_special_tokens)
        payload_count = len(self.encode_with_offsets(text).input_ids)
        return payload_count + (self._special_token_count if add_special_tokens else 0)


def _sample_manifest_entry(
    *,
    document_id: str = "k8s-services",
    domain: str = "kubernetes",
    relative_path: str = "kubernetes/services.md",
) -> ManifestEntry:
    return ManifestEntry(
        document_id=document_id,
        domain=domain,  # type: ignore[arg-type]
        title="Sample Technical Doc",
        source_url="https://kubernetes.io/docs/concepts/services-networking/service/",
        relative_path=relative_path,
    )


def _sample_parsed_doc(
    *,
    segments: tuple[ParsedSegment, ...],
    file_type: str = "md",
    parser_name: str = "local_text",
    document_id: str = "k8s-services",
) -> ParsedDocument:
    digest = hashlib.sha256(b"sample-doc-bytes").hexdigest()
    if parser_name == "local_text":
        entry = _sample_manifest_entry(
            document_id=document_id,
            domain="kubernetes",
            relative_path=f"kubernetes/services.{file_type}",
        )
        return ParsedDocument(
            document_id=document_id,
            provenance=entry,
            file_type=file_type,  # type: ignore[arg-type]
            content_hash_sha256=digest,
            file_size_bytes=512,
            parser_name="local_text",
            sdk_version=None,
            requested_parser_version=None,
            actual_parser_version="1.0",
            parsing_config=ParsingConfigSnapshot(
                parser_name="local_text", encoding="utf-8"
            ),
            segments=segments,
        )

    entry = _sample_manifest_entry(
        document_id=document_id,
        domain="intel",
        relative_path="intel/spec.pdf",
    )
    return ParsedDocument(
        document_id=document_id,
        provenance=entry,
        file_type="pdf",
        content_hash_sha256=digest,
        file_size_bytes=1024,
        parser_name="llamaparse",
        sdk_version="2.20.0",
        requested_parser_version="2026-11-19",
        actual_parser_version=None,
        parsing_config=ParsingConfigSnapshot(
            parser_name="llamaparse",
            llamaparse_tier="cost_effective",
            llamaparse_version="2026-11-19",
        ),
        segments=segments,
    )


def _default_settings(
    *,
    chunk_size_tokens: int = 220,
    chunk_overlap_tokens: int = 30,
    model_name: str = MINILM_MODEL_NAME,
) -> Settings:
    return Settings(
        embedding_model_name=model_name,
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
    )


def test_chunk_models_immutability_invariants_and_non_additive_counts() -> None:
    """Chunk models enforce frozen immutability, SHA-256, and config invariants."""
    entry = _sample_manifest_entry(relative_path="intel/spec.pdf", domain="intel")
    digest = hashlib.sha256(b"payload").hexdigest()
    p_cfg = ParsingConfigSnapshot(
        parser_name="llamaparse",
        llamaparse_tier="cost_effective",
        llamaparse_version="2026-11-19",
    )
    c_cfg = ChunkingConfigSnapshot(
        tokenizer_model_name=MINILM_MODEL_NAME,
        chunk_size_tokens=20,
        chunk_overlap_tokens=5,
        max_sequence_length=256,
        special_token_count=2,
        input_prefix="passage: ",
        prefix_token_count=2,
    )

    # Non-additive token count (input_token_count < payload_token_count) is permitted
    # when prefix concatenation merges boundary tokens.
    chunk0 = DocumentChunk(
        document_id="k8s-services",
        provenance=entry,
        content_hash_sha256=digest,
        chunk_index=0,
        segment_index=0,
        page_number=1,
        char_start=0,
        char_end=10,
        text="0123456789",
        payload_token_count=5,
        input_token_count=4,
    )
    plus_five = timezone(timedelta(hours=5, minutes=30))
    doc = ChunkedDocument(
        document_id="k8s-services",
        provenance=entry,
        file_type="pdf",
        content_hash_sha256=digest,
        file_size_bytes=200,
        parser_name="llamaparse",
        sdk_version="2.20.0",
        requested_parser_version="2026-11-19",
        actual_parser_version=None,
        parsing_config=p_cfg,
        chunking_config=c_cfg,
        chunks=(chunk0,),
        chunked_at=datetime(2026, 11, 25, 15, 30, 0, tzinfo=plus_five),
    )

    assert doc.chunked_at.tzinfo == UTC
    assert doc.chunked_at.hour == 10
    assert doc.sdk_version == "2.20.0"

    with pytest.raises(ValidationError):
        doc.chunks = ()  # type: ignore[misc]

    # Boolean rejected in integer fields.
    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id="k8s-services",
            provenance=entry,
            content_hash_sha256=digest,
            chunk_index=True,  # type: ignore[arg-type]
            segment_index=0,
            char_start=0,
            char_end=3,
            text="abc",
            payload_token_count=1,
            input_token_count=3,
        )

    # SHA-256 trailing newline rejected via fullmatch.
    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id="k8s-services",
            provenance=entry,
            content_hash_sha256=digest + "\n",
            chunk_index=0,
            segment_index=0,
            char_start=0,
            char_end=3,
            text="abc",
            payload_token_count=1,
            input_token_count=3,
        )

    # Config snapshot rejects overlap >= size and budget > max_sequence_length.
    with pytest.raises(ValidationError):
        ChunkingConfigSnapshot(
            tokenizer_model_name=MINILM_MODEL_NAME,
            chunk_size_tokens=10,
            chunk_overlap_tokens=10,
            max_sequence_length=256,
            special_token_count=2,
        )
    with pytest.raises(ValidationError):
        ChunkingConfigSnapshot(
            tokenizer_model_name=MINILM_MODEL_NAME,
            chunk_size_tokens=250,
            chunk_overlap_tokens=10,
            max_sequence_length=256,
            special_token_count=2,
            prefix_token_count=5,
        )

    # Rejects naive timestamp on ChunkedDocument.
    with pytest.raises(ValidationError):
        ChunkedDocument(
            document_id="k8s-services",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=200,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=p_cfg,
            chunking_config=c_cfg,
            chunks=(chunk0,),
            chunked_at=datetime(2026, 11, 25, 15, 0, 0),
        )


def test_short_document_markdown_formatting_and_determinism() -> None:
    """Short document produces 1 exact-slice chunk deterministically."""
    text = (
        "  # Service Routing  \n\n"
        "    iptables -t nat -L KUBE-SERVICES  \n"
        "Unicode: café — CIDR: 10.0.0.0/8, sysctl: net.ipv4.ip_forward\n\n"
    )
    parsed = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=text, page_number=None),)
    )
    settings = _default_settings(chunk_size_tokens=220, chunk_overlap_tokens=30)
    tok = _FakeWordTokenizer()

    chunked_a = chunk_parsed_document(parsed, settings=settings, tokenizer=tok)
    chunked_b = chunk_parsed_document(parsed, settings=settings, tokenizer=tok)

    assert len(chunked_a.chunks) == 1
    chunk = chunked_a.chunks[0]
    assert chunk.char_start == 0
    assert chunk.char_end == len(text)
    assert chunk.text == text
    assert chunk.page_number is None
    assert chunk.segment_index == 0
    assert chunk.payload_token_count == 15
    assert chunk.input_token_count == 17
    assert chunked_a.chunks == chunked_b.chunks
    assert chunked_a.chunking_config == chunked_b.chunking_config
    assert chunked_a.parsing_config == parsed.parsing_config
    assert chunked_a.actual_parser_version == "1.0"


def test_strict_numeric_bool_and_chunked_provenance_validation() -> None:
    """Reject str/float/bool coercions and malformed ChunkedDocument provenance."""
    entry = _sample_manifest_entry(relative_path="intel/spec.pdf", domain="intel")
    digest = hashlib.sha256(b"payload").hexdigest()
    p_cfg = ParsingConfigSnapshot(
        parser_name="llamaparse",
        llamaparse_tier="cost_effective",
        llamaparse_version="2026-11-19",
    )
    c_cfg = ChunkingConfigSnapshot(
        tokenizer_model_name=MINILM_MODEL_NAME,
        chunk_size_tokens=20,
        chunk_overlap_tokens=5,
        max_sequence_length=256,
        special_token_count=2,
    )

    # Strings and floats rejected on ChunkingConfigSnapshot integers.
    for bad_val in ("20", 20.0, True):
        with pytest.raises(ValidationError):
            ChunkingConfigSnapshot(
                tokenizer_model_name=MINILM_MODEL_NAME,
                chunk_size_tokens=bad_val,  # type: ignore[arg-type]
                chunk_overlap_tokens=5,
                max_sequence_length=256,
                special_token_count=2,
            )

    # Strings, floats, and bools rejected on DocumentChunk & TokenizerCapabilities.
    for bad_val in ("1", 1.0, False):
        with pytest.raises(ValidationError):
            DocumentChunk(
                document_id="k8s-services",
                provenance=entry,
                content_hash_sha256=digest,
                chunk_index=bad_val,  # type: ignore[arg-type]
                segment_index=0,
                page_number=1,
                char_start=0,
                char_end=3,
                text="abc",
                payload_token_count=1,
                input_token_count=3,
            )
    with pytest.raises(ValidationError):
        TokenizerCapabilities(
            model_name=MINILM_MODEL_NAME,
            is_fast="true",  # type: ignore[arg-type]
            effective_max_sequence_length=256,
            special_token_count=2,
            supports_offset_mapping=True,
        )
    with pytest.raises(ValidationError):
        TokenizerCapabilities(
            model_name=MINILM_MODEL_NAME,
            is_fast=True,
            effective_max_sequence_length="256",  # type: ignore[arg-type]
            special_token_count=2,
            supports_offset_mapping=True,
        )
    # Negative token IDs rejected cleanly.
    with pytest.raises(ValidationError):
        TokenizerEncoding(input_ids=(-1,), offsets=((0, 1),))

    # Strict file_size_bytes on ChunkedDocument & PDF chunks require page_number.
    pdf_chunk_ok = DocumentChunk(
        document_id="k8s-services",
        provenance=entry,
        content_hash_sha256=digest,
        chunk_index=0,
        segment_index=0,
        page_number=1,
        char_start=0,
        char_end=3,
        text="abc",
        payload_token_count=1,
        input_token_count=3,
    )
    with pytest.raises(ValidationError):
        ChunkedDocument(
            document_id="k8s-services",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes="200",  # type: ignore[arg-type]
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=p_cfg,
            chunking_config=c_cfg,
            chunks=(pdf_chunk_ok,),
        )

    pdf_chunk_no_page = DocumentChunk(
        document_id="k8s-services",
        provenance=entry,
        content_hash_sha256=digest,
        chunk_index=0,
        segment_index=0,
        page_number=None,
        char_start=0,
        char_end=3,
        text="abc",
        payload_token_count=1,
        input_token_count=3,
    )
    with pytest.raises(ValidationError, match="page_number"):
        ChunkedDocument(
            document_id="k8s-services",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=200,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=p_cfg,
            chunking_config=c_cfg,
            chunks=(pdf_chunk_no_page,),
        )

    # Non-contiguous segment indices (e.g., jumping 0 -> 2) rejected.
    seg2_chunk = DocumentChunk(
        document_id="k8s-services",
        provenance=entry,
        content_hash_sha256=digest,
        chunk_index=1,
        segment_index=2,
        page_number=2,
        char_start=0,
        char_end=3,
        text="xyz",
        payload_token_count=1,
        input_token_count=3,
    )
    with pytest.raises(ValidationError, match="contiguous"):
        ChunkedDocument(
            document_id="k8s-services",
            provenance=entry,
            file_type="pdf",
            content_hash_sha256=digest,
            file_size_bytes=200,
            parser_name="llamaparse",
            requested_parser_version="2026-11-19",
            parsing_config=p_cfg,
            chunking_config=c_cfg,
            chunks=(pdf_chunk_ok, seg2_chunk),
        )


def test_long_document_overlapping_zero_overlap_and_exact_budgets() -> None:
    """Sliding window handles exact budgets, multi-chunk overlap, and zero overlap."""
    words = [f"tok{i:03d}" for i in range(45)]
    text = " ".join(words)
    parsed = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=text, page_number=None),)
    )
    tok = _FakeWordTokenizer(max_sequence_length=256)

    # Overlapping configuration: size 20, overlap 5.
    overlap_settings = _default_settings(chunk_size_tokens=20, chunk_overlap_tokens=5)
    chunked = chunk_parsed_document(parsed, settings=overlap_settings, tokenizer=tok)
    assert len(chunked.chunks) == 3
    for chunk in chunked.chunks:
        assert chunk.text == text[chunk.char_start : chunk.char_end]
        assert chunk.payload_token_count <= 20
        assert chunk.input_token_count <= 256
    assert chunked.chunks[0].payload_token_count == 20
    assert chunked.chunks[-1].char_end == len(text)
    # Overlap confirmed: chunk 1 starts before chunk 0 ended.
    assert chunked.chunks[1].char_start < chunked.chunks[0].char_end

    # Zero overlap configuration: contiguous non-overlapping chunks.
    zero_settings = _default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0)
    zero_chunked = chunk_parsed_document(parsed, settings=zero_settings, tokenizer=tok)
    assert len(zero_chunked.chunks) == 3
    assert zero_chunked.chunks[1].char_start >= zero_chunked.chunks[0].char_end
    assert zero_chunked.chunks[2].char_start >= zero_chunked.chunks[1].char_end


def test_re_tokenization_shrink_inside_span_and_prefix_merging() -> None:
    """Overflow during re-tokenization shrinks safely without skipping text."""
    # Case A: Candidate overflows at word level when substring > 8 chars splits into
    # smaller pieces on standalone re-tokenization, shrinking inside a long token.
    text = "abcdefghij klmnopqrst"

    def _split_count(s: str, add_special: bool) -> int:
        # Count every 2 non-space chars as 1 sub-token when standalone re-tokenized.
        non_ws = len(s.replace(" ", ""))
        tokens = (non_ws + 1) // 2 if non_ws else 0
        return tokens + (2 if add_special else 0)

    def _coarse_encode(s: str, _add_special: bool) -> TokenizerEncoding:
        # Propose 2 coarse spans even though each re-tokenizes to multiple sub-tokens.
        return TokenizerEncoding(input_ids=(1, 2), offsets=((0, 10), (11, 21)))

    parsed = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=text, page_number=None),)
    )
    assert _coarse_encode(text, False) is not None
    # Construct a 50-char single token span with chunk_size_tokens=16.
    long_word = "a" * 50 + " " + "b" * 10
    parsed_long = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=long_word, page_number=None),)
    )
    tok = _FakeWordTokenizer(
        token_counter=_split_count,
        custom_encode_fn=lambda s, _a: TokenizerEncoding(
            input_ids=(1, 2), offsets=((0, 50), (51, 61))
        ),
    )
    settings = _default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0)
    chunked = chunk_parsed_document(parsed_long, settings=settings, tokenizer=tok)

    # First chunk shrunk inside token 0 [0, 32), second gets remaining [32, 61)!
    assert chunked.chunks[0].char_start == 0
    assert chunked.chunks[0].char_end == 32
    assert chunked.chunks[1].char_start == 32
    assert chunked.chunks[-1].char_end == len(long_word)
    assert "".join(c.text for c in chunked.chunks) == long_word

    # Case B: Input prefix merges boundary tokens making input_token_count non-additive.
    def _prefix_merge_counter(s: str, add_special: bool) -> int:
        if s.startswith("CTX:alpha") and add_special:
            # Merged token count smaller than payload + prefix + specials!
            return 10
        if s == "CTX:":
            return 1
        return len(re.findall(r"\S+", s)) + (2 if add_special else 0)

    alpha_text = "alpha " + " ".join(f"w{i}" for i in range(14))
    parsed_alpha = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=alpha_text, page_number=None),)
    )
    tok_prefix = _FakeWordTokenizer(
        token_counter=_prefix_merge_counter,
        custom_encode_fn=lambda s, _a: TokenizerEncoding(
            input_ids=tuple(range(len(re.findall(r"\S+", s)))),
            offsets=tuple((m.start(), m.end()) for m in re.finditer(r"\S+", s)),
        ),
    )
    chunked_pref = chunk_parsed_document(
        parsed_alpha,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
        tokenizer=tok_prefix,
        input_prefix="CTX:",
    )
    assert chunked_pref.chunks[0].payload_token_count == 15
    assert chunked_pref.chunks[0].input_token_count == 10
    assert parsed is not None


def test_subsumed_candidate_omitted_offsets_and_overlapping_spans() -> None:
    """Subsumed overlap windows advance cleanly and omitted chars remain covered."""
    # 1. Subsumed candidate followed by uncovered content:
    # Chunk 0 covers [0, 40). Overlap starts Chunk 1 at 10, which overflows at >40
    # and could shrink to <=40 (subsumed). Algorithm must drop overlap and continue!
    words = [f"word{i:02d}" for i in range(40)]  # each 6 chars + space = 279 chars
    text = " ".join(words)
    parsed = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=text, page_number=None),)
    )

    def _subsumed_counter(s: str, add_special: bool) -> int:
        # Any candidate starting at word05 (inside overlap) gets artificial inflation
        # so overlap + uncovered overflows > 16, whereas starting at covered_until fits!
        if s.startswith("word05") and len(s) > 25:
            return 500
        return len(re.findall(r"\S+", s)) + (2 if add_special else 0)

    tok_subsumed = _FakeWordTokenizer(token_counter=_subsumed_counter)
    chunked = chunk_parsed_document(
        parsed,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=11),
        tokenizer=tok_subsumed,
    )
    assert chunked.chunks[-1].char_end == len(text)
    _verify_segment_coverage(text, [c for c in chunked.chunks if c.segment_index == 0])


def test_non_monotonic_token_counts_zero_min_and_fallback_exhaustion() -> None:
    """Non-monotonic tokenizers, 0-token minimal slices, and exhaustion handled."""
    # 1. Zero-token minimal slice followed by valid longer slice (binary search misses
    # or min_required_end fails with 0 tokens, bounded fallback recovers).
    non_mono_text = "©" + "alpha " * 3 + "beta"
    parsed_nm = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=non_mono_text, page_number=None),)
    )

    def _zero_then_valid_count(s: str, add_special: bool) -> int:
        # Length <= 3 produces 0 payload tokens; length >= 20 overflows; middle fits!
        if len(s) <= 3:
            return 2 if add_special else 0
        if len(s) >= 20:
            return 99
        return len(s) // 3 + (2 if add_special else 0)

    tok_zero_min = _FakeWordTokenizer(
        token_counter=_zero_then_valid_count,
        custom_encode_fn=lambda s, _a: TokenizerEncoding(
            input_ids=(1,), offsets=((0, len(s)),)
        ),
    )
    chunked_nm = chunk_parsed_document(
        parsed_nm,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
        tokenizer=tok_zero_min,
    )
    assert "".join(c.text for c in chunked_nm.chunks) == non_mono_text
    assert all(1 <= c.payload_token_count <= 16 for c in chunked_nm.chunks)

    # 2. Truly non-monotonic single-range behavior: both [0, 1) and full [0, 20)
    # overflow (999), while intermediate [0, 10) fits via fallback/search.
    non_mono_peak = "abcdefghij1234567890"
    parsed_peak = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=non_mono_peak, page_number=None),)
    )

    def _peak_counter(s: str, add_special: bool) -> int:
        if len(s) == 10:
            return 10 + (2 if add_special else 0)
        return 999

    tok_peak = _FakeWordTokenizer(
        token_counter=_peak_counter,
        custom_encode_fn=lambda s, _a: TokenizerEncoding(
            input_ids=(1,), offsets=((0, len(s)),)
        ),
    )
    chunked_peak = chunk_parsed_document(
        parsed_peak,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
        tokenizer=tok_peak,
    )
    assert len(chunked_peak.chunks) == 2
    assert chunked_peak.chunks[0].text == "abcdefghij"
    assert chunked_peak.chunks[1].text == "1234567890"

    # 3. Bounded fallback budget exhausted on large span (> 64 chars) fails accurately.
    huge_text = "x" * 120
    parsed_huge = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=huge_text, page_number=None),)
    )
    tok_exhaust = _FakeWordTokenizer(
        token_counter=lambda _s, _a: 999,
        custom_encode_fn=lambda s, _a: TokenizerEncoding(
            input_ids=(1,), offsets=((0, len(s)),)
        ),
    )
    with pytest.raises(ChunkingError, match="fallback budget exhausted"):
        chunk_parsed_document(
            parsed_huge,
            settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
            tokenizer=tok_exhaust,
        )

    # 2. Meaningful characters omitted by tokenizer offsets (leading, middle, trailing).
    omitted_text = "LEAD mid GAP trail TAIL"

    def _omitting_encoder(s: str, _add_special: bool) -> TokenizerEncoding:
        # Deliberately omit "LEAD", "GAP", and "TAIL" from offset mappings!
        m_mid = re.search(r"mid", s)
        m_trail = re.search(r"trail", s)
        assert m_mid is not None and m_trail is not None
        return TokenizerEncoding(
            input_ids=(1, 2),
            offsets=((m_mid.start(), m_mid.end()), (m_trail.start(), m_trail.end())),
        )

    tok_omit = _FakeWordTokenizer(
        custom_encode_fn=_omitting_encoder,
        token_counter=lambda s, a: len(re.findall(r"\S+", s)) + (2 if a else 0),
    )
    parsed_omit = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=omitted_text, page_number=None),)
    )
    chunked_omit = chunk_parsed_document(
        parsed_omit,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
        tokenizer=tok_omit,
    )
    assert chunked_omit.chunks[0].text == omitted_text

    # 3. Repeated and overlapping offsets + zero-width artifacts across windows.
    overlap_text = "alpha_beta_gamma " + " ".join(f"x{i:02d}" for i in range(25))

    def _overlapping_offsets(s: str, _a: bool) -> TokenizerEncoding:
        # Overlapping initial token spans [0, 10), [5, 16) plus zero-width (16, 16)
        offsets = [(0, 0), (0, 10), (5, 16), (16, 16)]
        for m in re.finditer(r"x\d\d", s):
            offsets.append((m.start(), m.end()))
        return TokenizerEncoding(
            input_ids=tuple(range(len(offsets))),
            offsets=tuple(offsets),
        )

    tok_overlap_spans = _FakeWordTokenizer(
        custom_encode_fn=_overlapping_offsets,
        token_counter=lambda s, a: max(1, len(re.findall(r"\S+", s))) + (2 if a else 0),
    )
    parsed_ov = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text=overlap_text, page_number=None),)
    )
    chunked_ov = chunk_parsed_document(
        parsed_ov,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=2),
        tokenizer=tok_overlap_spans,
    )
    assert len(chunked_ov.chunks) >= 2
    assert chunked_ov.chunks[-1].char_end == len(overlap_text)


def test_pdf_page_provenance_gaps_and_runtime_coverage_failure() -> None:
    """PDF page provenance (with blank gaps) and runtime coverage failures hold."""
    p1 = " ".join(f"p1w{i}" for i in range(20))
    p3 = " ".join(f"p3w{i}" for i in range(20))
    parsed_pdf = _sample_parsed_doc(
        file_type="pdf",
        parser_name="llamaparse",
        document_id="intel-qat",
        segments=(
            ParsedSegment(segment_index=0, text=p1, page_number=1),
            ParsedSegment(segment_index=1, text=p3, page_number=3),
        ),
    )
    tok = _FakeWordTokenizer()
    chunked_pdf = chunk_parsed_document(
        parsed_pdf,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=2),
        tokenizer=tok,
    )
    seg0_pages = {c.page_number for c in chunked_pdf.chunks if c.segment_index == 0}
    seg1_pages = {c.page_number for c in chunked_pdf.chunks if c.segment_index == 1}
    assert seg0_pages == {1}
    assert seg1_pages == {3}
    assert [c.chunk_index for c in chunked_pdf.chunks] == list(
        range(len(chunked_pdf.chunks))
    )

    # Explicit unit test for _verify_segment_coverage rejecting uncovered chars.
    entry = _sample_manifest_entry()
    digest = hashlib.sha256(b"x").hexdigest()
    gapped_chunks = [
        DocumentChunk(
            document_id="k8s-services",
            provenance=entry,
            content_hash_sha256=digest,
            chunk_index=0,
            segment_index=0,
            char_start=0,
            char_end=5,
            text="hello",
            payload_token_count=1,
            input_token_count=3,
        ),
        DocumentChunk(
            document_id="k8s-services",
            provenance=entry,
            content_hash_sha256=digest,
            chunk_index=1,
            segment_index=0,
            char_start=9,
            char_end=14,
            text="world",
            payload_token_count=1,
            input_token_count=3,
        ),
    ]
    with pytest.raises(ChunkingError, match="uncovered"):
        _verify_segment_coverage("helloGAPworld?", gapped_chunks)


def test_zero_token_non_blank_pathological_offsets_and_bounded_failure() -> None:
    """Zero-token non-blank text, bad offsets, and oversized units fail cleanly."""
    parsed = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text="©©©©", page_number=None),)
    )
    tok_zero = _FakeWordTokenizer(
        custom_encode_fn=lambda _s, _a: TokenizerEncoding(input_ids=(), offsets=()),
        token_counter=lambda _s, a: 2 if a else 0,
    )
    with pytest.raises(ChunkingError, match="zero payload tokens"):
        chunk_parsed_document(
            parsed,
            settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
            tokenizer=tok_zero,
        )

    # Pathological offsets rejected.
    bad_cases = [
        TokenizerEncoding(input_ids=(1,), offsets=((-1, 2),)),
        TokenizerEncoding(input_ids=(1,), offsets=((0, 999),)),
        TokenizerEncoding(input_ids=(1,), offsets=((3, 1),)),
        TokenizerEncoding(input_ids=(1, 2), offsets=((3, 4), (1, 2))),
    ]
    parsed_abc = _sample_parsed_doc(
        segments=(ParsedSegment(segment_index=0, text="abcd", page_number=None),)
    )
    for bad_enc in bad_cases:
        tok_bad = _FakeWordTokenizer(custom_encode_fn=lambda _s, _a, e=bad_enc: e)
        with pytest.raises(ChunkingError):
            chunk_parsed_document(
                parsed_abc,
                settings=_default_settings(
                    chunk_size_tokens=16, chunk_overlap_tokens=0
                ),
                tokenizer=tok_bad,
            )

    # Unshrinkable single minimal unit exceeding budget raises ChunkingError cleanly
    # within bounded iterations.
    tok_unshrinkable = _FakeWordTokenizer(
        token_counter=lambda _s, _a: 999,
        custom_encode_fn=lambda _s, _a: TokenizerEncoding(
            input_ids=(1,), offsets=((0, 4),)
        ),
    )
    with pytest.raises(ChunkingError, match="Minimal meaningful text unit"):
        chunk_parsed_document(
            parsed_abc,
            settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
            tokenizer=tok_unshrinkable,
        )


def test_huggingface_tokenizer_security_cache_sentinels_and_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF fast tokenizer enforces offline-only, MiniLM 256 cap, and clean errors."""
    # Guard against sockets or importing sentence_transformers during Phase 2E.
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Unexpected network socket call")
        ),
    )
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)

    # 1. Lazy initialization does nothing on __init__.
    lazy_tok = HuggingFaceFastTokenizer(model_name=MINILM_MODEL_NAME)
    assert lazy_tok._tokenizer is None
    assert "sentence_transformers" not in sys.modules

    # 2. Construct a tiny synthetic WordLevel fast tokenizer locally (no download!).
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    synth_dir = tmp_path / "synth_tok"
    synth_dir.mkdir()
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4, "k8s": 5}
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    raw_tok.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=10**30,  # Unlimited HF sentinel!
    )
    fast_tok.save_pretrained(str(synth_dir))
    (synth_dir / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": 256}), encoding="utf-8"
    )

    # Synthetic local dir tokenizer + explicit verified limit tests fast offsets.
    local_adapter = HuggingFaceFastTokenizer(
        model_name=str(synth_dir),
        verified_max_sequence_length=256,
    )
    caps = local_adapter.inspect_capabilities()
    assert caps.is_fast is True
    assert caps.supports_offset_mapping is True
    assert caps.reported_model_max_length is None  # Unlimited sentinel normalized!
    assert caps.effective_max_sequence_length == 256
    assert caps.resolved_revision is None  # Local dir has no HF commit hash

    parsed_synth = _sample_parsed_doc(
        segments=(
            ParsedSegment(segment_index=0, text="hello world k8s", page_number=None),
        )
    )
    chunked_synth = chunk_parsed_document(
        parsed_synth,
        settings=Settings(
            embedding_model_name=str(synth_dir),
            chunk_size_tokens=16,
            chunk_overlap_tokens=0,
        ),
        tokenizer=local_adapter,
    )
    assert chunked_synth.chunks[0].text == "hello world k8s"
    assert chunked_synth.chunks[0].payload_token_count == 3
    assert "sentence_transformers" not in sys.modules

    # 3. Alternative model with unlimited sentinel WITHOUT verified limit must fail!
    with pytest.raises(ChunkingError, match="unlimited|verified"):
        # Write a second dir WITHOUT sentence_bert_config.json and unlimited max_len
        alt_dir = tmp_path / "alt_tok"
        alt_dir.mkdir()
        fast_tok.save_pretrained(str(alt_dir))
        HuggingFaceFastTokenizer(model_name=str(alt_dir)).inspect_capabilities()

    # 4. Malformed sentence_bert_config.json rejected cleanly.
    bad_sbert_dir = tmp_path / "bad_sbert"
    bad_sbert_dir.mkdir()
    fast_tok.save_pretrained(str(bad_sbert_dir))
    (bad_sbert_dir / "sentence_bert_config.json").write_text(
        "{not-valid-json", encoding="utf-8"
    )
    with pytest.raises(ChunkingError, match="sentence_bert_config.json"):
        HuggingFaceFastTokenizer(model_name=str(bad_sbert_dir)).inspect_capabilities()

    # 5. MiniLM enforces 256 ceiling even if base tokenizer reports 512!
    # Also test inconsistent cached snapshot revision detection.
    commit_a = "a" * 40
    commit_b = "b" * 40
    fake_tok_512 = types.SimpleNamespace(
        is_fast=True,
        model_max_length=512,
        init_kwargs={"tokenizer_file": f"/cache/snapshots/{commit_a}/tokenizer.json"},
        num_special_tokens_to_add=lambda pair=False: 2,
        __call__=lambda text, **_kw: {
            "input_ids": [1, 2],
            "offset_mapping": [(0, 2), (2, 5)],
        },
    )

    # Give fake_tok_512 a real callable class so `tok(...)` invokes `__call__`:
    class _StubFastTok:
        is_fast = True
        model_max_length = 512

        def __init__(self, file_path: str) -> None:
            self.init_kwargs = {"tokenizer_file": file_path}

        def num_special_tokens_to_add(self, pair: bool = False) -> int:
            return 2

        def __call__(self, text: str, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": [1, 2], "offset_mapping": [(0, 2), (2, 5)]}

    assert fake_tok_512 is not None
    import transformers
    import transformers.utils.hub as hub_mod

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            classmethod(
                lambda _cls, *_a, **_kw: _StubFastTok(
                    f"/hf/snapshots/{commit_a}/tokenizer.json"
                )
            ),
        )
        # Matching snapshot returns 256 limit even though base tokenizer reports 512!
        sbert_path_a = tmp_path / "snapshots" / commit_a / "sentence_bert_config.json"
        sbert_path_a.parent.mkdir(parents=True)
        sbert_path_a.write_text('{"max_seq_length": 256}', encoding="utf-8")
        mp.setattr(hub_mod, "cached_file", lambda *_a, **_kw: str(sbert_path_a))

        minilm_caps = HuggingFaceFastTokenizer(
            model_name=MINILM_MODEL_NAME
        ).inspect_capabilities()
        assert minilm_caps.reported_model_max_length == 512
        assert minilm_caps.effective_max_sequence_length == 256
        assert minilm_caps.resolved_revision == commit_a

        # Mismatched snapshot commit hash between tokenizer and config -> fail!
        sbert_path_b = tmp_path / "snapshots" / commit_b / "sentence_bert_config.json"
        sbert_path_b.parent.mkdir(parents=True)
        sbert_path_b.write_text('{"max_seq_length": 256}', encoding="utf-8")
        mp.setattr(hub_mod, "cached_file", lambda *_a, **_kw: str(sbert_path_b))
        with pytest.raises(ChunkingError, match="Inconsistent cached snapshot"):
            HuggingFaceFastTokenizer(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()

    # 6. Slow tokenizer (is_fast=False) rejected.
    class _SlowTok(_StubFastTok):
        is_fast = False

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            classmethod(lambda _cls, *_a, **_kw: _SlowTok("tok.json")),
        )
        with pytest.raises(ChunkingError, match="fast Rust"):
            HuggingFaceFastTokenizer(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()

    # 7. Identity mismatch between tokenizer and Settings raises ChunkingError.
    wrong_tok = _FakeWordTokenizer(model_name="other-org/wrong-model")
    with pytest.raises(ChunkingError, match="identity does not match"):
        chunk_parsed_document(
            parsed_synth,
            settings=_default_settings(model_name=MINILM_MODEL_NAME),
            tokenizer=wrong_tok,
        )

    # 8. Injected MiniLM tokenizer claiming limit > 256 is rejected at chunker boundary.
    bloated_minilm = _FakeWordTokenizer(
        model_name=MINILM_MODEL_NAME, max_sequence_length=512
    )
    with pytest.raises(ChunkingError, match="256"):
        chunk_parsed_document(
            parsed_synth,
            settings=_default_settings(model_name=MINILM_MODEL_NAME),
            tokenizer=bloated_minilm,
        )

    # 9. Alternative model with finite 512 tokenizer limit but NO sentence_bert_config
    # or explicit verified_max_sequence_length is rejected cleanly.
    alt_finite_dir = tmp_path / "alt_finite"
    alt_finite_dir.mkdir()
    PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=512,
    ).save_pretrained(str(alt_finite_dir))
    with pytest.raises(ChunkingError, match="Alternative tokenizer requires"):
        HuggingFaceFastTokenizer(model_name=str(alt_finite_dir)).inspect_capabilities()

    # 10. Branch name 'main' from resolve_revision is NOT used if snapshot commit is
    # resolved from tokenizer_file; cached_file must be queried with commit hash.
    recorded_cached_revs: list[str | None] = []
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: "main")
        mp.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            classmethod(
                lambda _cls, *_a, **_kw: _StubFastTok(
                    f"/hf/snapshots/{commit_a}/tokenizer.json"
                )
            ),
        )

        def _capture_cached_file(*_a: Any, **kwargs: Any) -> str:
            recorded_cached_revs.append(kwargs.get("revision"))
            return str(sbert_path_a)

        mp.setattr(hub_mod, "cached_file", _capture_cached_file)
        resolved_from_path = HuggingFaceFastTokenizer(
            model_name=MINILM_MODEL_NAME
        ).inspect_capabilities()
        assert recorded_cached_revs == [commit_a]
        assert resolved_from_path.resolved_revision == commit_a

    # 11. count_input_tokens validates non-negative integer sequence strictly.
    class _BadCountIdsTok(_StubFastTok):
        def __call__(self, text: str, **_kw: Any) -> dict[str, Any]:
            if text == "probe":
                return {"input_ids": [1, 2], "offset_mapping": [(0, 2), (2, 5)]}
            return {"input_ids": [-3, 1]}

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            classmethod(lambda _cls, *_a, **_kw: _BadCountIdsTok("tok.json")),
        )
        mp.setattr(hub_mod, "cached_file", lambda *_a, **_kw: None)
        adapter_bad_cnt = HuggingFaceFastTokenizer(model_name=MINILM_MODEL_NAME)
        with pytest.raises(ChunkingError, match="input_ids"):
            adapter_bad_cnt.count_input_tokens("hello")


def test_chunking_sanitized_tracebacks_and_privacy_safe_logging(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunking errors sanitize external ChunkingError/RuntimeError tracebacks."""
    parsed = _sample_parsed_doc(
        segments=(
            ParsedSegment(
                segment_index=0,
                text="Confidential networking payload 10.20.30.40/24",
                page_number=None,
            ),
        )
    )

    class _ExplodingCaps(_FakeWordTokenizer):
        def inspect_capabilities(self) -> TokenizerCapabilities:
            raise ChunkingError("hf_secret_token_999 C:\\Users\\leak\\cache")

    class _ExplodingEncode(_FakeWordTokenizer):
        def encode_with_offsets(
            self, text: str, *, add_special_tokens: bool = False
        ) -> TokenizerEncoding:
            raise ChunkingError("RAW_SECRET_TEXT hf_secret_token_999 C:\\secret")

    class _ExplodingCount(_FakeWordTokenizer):
        def count_input_tokens(
            self, text: str, *, add_special_tokens: bool = True
        ) -> int:
            raise ChunkingError("RAW_SECRET_TEXT hf_secret_token_999 C:\\secret")

    for tok_cls in (_ExplodingCaps, _ExplodingEncode, _ExplodingCount):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_parsed_document(
                parsed,
                settings=_default_settings(
                    chunk_size_tokens=16, chunk_overlap_tokens=0
                ),
                tokenizer=tok_cls(),
            )
        tb = "".join(traceback.format_exception(exc_info.value))
        assert "hf_secret_token_999" not in str(exc_info.value)
        assert "hf_secret_token_999" not in tb
        assert "RAW_SECRET_TEXT" not in tb
        assert "Users\\leak" not in tb
        assert "C:\\secret" not in tb
        assert exc_info.value.__cause__ is None

    # External HF loader failure traceback is also sanitized cleanly.
    import transformers
    import transformers.utils.hub as hub_mod

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: "a" * 40)

        def _boom_from_pretrained(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("hf_secret_token_999 C:\\secret\\cache_dir")

        mp.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            classmethod(lambda _cls, *a, **kw: _boom_from_pretrained(*a, **kw)),
        )
        with pytest.raises(ChunkingError) as hf_exc:
            HuggingFaceFastTokenizer(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()
        hf_tb = "".join(traceback.format_exception(hf_exc.value))
        assert "hf_secret_token_999" not in hf_tb
        assert "C:\\secret" not in hf_tb
        assert hf_exc.value.__cause__ is None

    # Normal logging omits text, input_prefix, URLs, and raw paths.
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)
    caplog.set_level(logging.INFO)
    chunk_parsed_document(
        parsed,
        settings=_default_settings(chunk_size_tokens=16, chunk_overlap_tokens=0),
        tokenizer=_FakeWordTokenizer(),
        input_prefix="SECRET_PREFIX_DO_NOT_LOG:",
    )
    joined_logs = (
        log_stream.getvalue() + "\n" + "\n".join(r.getMessage() for r in caplog.records)
    )
    assert "document_chunked" in joined_logs
    assert "10.20.30.40" not in joined_logs
    assert "Confidential" not in joined_logs
    assert "SECRET_PREFIX_DO_NOT_LOG" not in joined_logs
    assert "kubernetes.io" not in joined_logs
    assert chunker_mod is not None


@pytest.mark.local_model
def test_cached_minilm_fast_tokenizer_offline_opt_in() -> None:
    """Opt-in local_model test skips only when cache artifacts are missing."""
    tok = HuggingFaceFastTokenizer(
        model_name=MINILM_MODEL_NAME,
        allow_download=False,
    )
    try:
        caps = tok.inspect_capabilities()
    except TokenizerCacheMissError:
        pytest.skip("all-MiniLM-L6-v2 tokenizer is not present in local HF cache")
    assert caps.is_fast is True
    assert caps.supports_offset_mapping is True
    assert caps.effective_max_sequence_length == 256
