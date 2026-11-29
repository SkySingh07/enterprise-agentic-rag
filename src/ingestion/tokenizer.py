"""Phase 2E tokenizer abstraction and safe local HuggingFace fast-tokenizer loader.

Design Notes:
    - Lazy initialization: constructing ``HuggingFaceFastTokenizer`` performs zero
      filesystem reads, network calls, or model-weight initialization.
    - Default-deny network policy: ``allow_download`` defaults to ``False`` (enforcing
      ``local_files_only=True``, ``trust_remote_code=False``, and ``token=False`` so
      credentials are neither inspected nor transmitted unnecessarily).
    - Safe sequence-length verification: Hugging Face BERT tokenizers often report
      ``model_max_length=512`` (or the ``VERY_LARGE_INTEGER`` unlimited sentinel),
      while ``sentence-transformers/all-MiniLM-L6-v2`` enforces ``256`` tokens in
      ``sentence_bert_config.json``. This adapter inspects cached configuration using
      the same resolved snapshot hash when available, enforces the 256-token MiniLM
      ceiling, and requires ``sentence_bert_config.json`` or an explicit verified
      limit for alternative models.
    - Reproducibility limitation: ``resolved_revision`` records a verified 40-character
      snapshot commit hash when reliably available and remains ``None`` when commit
      identity cannot be established (for example, local directory tokenizers).
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from src.ingestion.models import ChunkingError, TokenizerCacheMissError
from src.logging import get_logger

logger = get_logger(__name__)

MINILM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_MAX_SEQUENCE_LENGTH = 256
_HF_UNLIMITED_SENTINEL_THRESHOLD = 1_000_000
_COMMIT_HASH_PATTERN = re.compile(r"\A[0-9a-f]{40}\Z")


def _get_dist_version(dist_name: str) -> str | None:
    try:
        raw = importlib.metadata.version(dist_name).strip()
    except importlib.metadata.PackageNotFoundError:
        return None
    return raw or None


def _extract_snapshot_hash_from_path(file_path: str | Path | None) -> str | None:
    """Return 40-char HF snapshot commit hash from path components if present."""
    if not file_path:
        return None
    parts = Path(file_path).parts
    for idx, part in enumerate(parts[:-1]):
        if part == "snapshots":
            candidate = parts[idx + 1]
            if _COMMIT_HASH_PATTERN.fullmatch(candidate):
                return candidate
    return None


def _is_cache_miss_exception(exc: Exception) -> bool:
    """Return True if an HF hub/loader error represents missing local cache files."""
    if isinstance(exc, FileNotFoundError) or type(exc).__name__ in {
        "LocalEntryNotFoundError",
        "OfflineModeIsEnabled",
    }:
        return True
    msg = str(exc).lower()
    return isinstance(exc, OSError) and any(
        token in msg
        for token in (
            "local_files_only",
            "cannot find the requested files",
            "not found in cache",
            "offline",
            "snapshot",
        )
    )


def _validate_non_negative_int_sequence(
    values: Any, *, field_name: str
) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{field_name} must be a sequence of integers")
    cleaned: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{field_name} entries must be non-negative integers")
        cleaned.append(item)
    return tuple(cleaned)


class TokenizerEncoding(BaseModel):
    """Immutable token IDs and half-open character offsets returned by a tokenizer."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    input_ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]

    @field_validator("input_ids", mode="before")
    @classmethod
    def _validate_input_ids(cls, value: Any) -> tuple[int, ...]:
        return _validate_non_negative_int_sequence(value, field_name="input_ids")

    @field_validator("offsets", mode="before")
    @classmethod
    def _validate_offsets_shape(cls, value: Any) -> tuple[tuple[int, int], ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ValueError("offsets must be a sequence of (start, end) integer pairs")
        cleaned: list[tuple[int, int]] = []
        for pair in value:
            if (
                not isinstance(pair, Sequence)
                or isinstance(pair, (str, bytes))
                or len(pair) != 2
            ):
                raise ValueError("each offset must be a 2-element sequence")
            start, end = pair[0], pair[1]
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
            ):
                raise ValueError("offset coordinates must be integers")
            cleaned.append((start, end))
        return tuple(cleaned)

    @model_validator(mode="after")
    def _validate_lengths_match(self) -> TokenizerEncoding:
        if len(self.input_ids) != len(self.offsets):
            raise ValueError("input_ids and offsets must have identical lengths")
        return self


class TokenizerCapabilities(BaseModel):
    """Verified tokenizer runtime properties and strict sequence limits."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    model_name: str = Field(min_length=1, max_length=200)
    resolved_revision: str | None = Field(default=None, min_length=1, max_length=128)
    is_fast: StrictBool
    reported_model_max_length: StrictInt | None = Field(default=None, ge=1)
    effective_max_sequence_length: StrictInt = Field(ge=3)
    special_token_count: StrictInt = Field(ge=0)
    supports_offset_mapping: StrictBool
    transformers_version: str | None = Field(default=None, min_length=1, max_length=64)
    tokenizers_version: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("model_name", mode="before")
    @classmethod
    def _strip_model_name(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("model_name must be a non-empty string")
        return value.strip()

    @model_validator(mode="after")
    def _require_fast_and_consistent_limits(self) -> TokenizerCapabilities:
        if not self.is_fast or not self.supports_offset_mapping:
            raise ValueError("Tokenizer must be fast and support offset mappings")
        if (
            self.reported_model_max_length is not None
            and self.effective_max_sequence_length > self.reported_model_max_length
        ):
            raise ValueError(
                "effective_max_sequence_length cannot exceed reported_model_max_length"
            )
        if self.special_token_count >= self.effective_max_sequence_length:
            raise ValueError(
                "special_token_count must leave room for payload tokens within "
                "effective_max_sequence_length"
            )
        return self


@runtime_checkable
class TokenizerAdapter(Protocol):
    """Protocol implemented by deterministic and HuggingFace tokenizers."""

    model_name: str

    def inspect_capabilities(self) -> TokenizerCapabilities:
        """Lazily initialize (if needed) and return verified tokenizer capabilities."""
        ...

    def encode_with_offsets(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
    ) -> TokenizerEncoding:
        """Tokenize text without truncation or padding and return offset mappings."""
        ...

    def count_input_tokens(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
    ) -> int:
        """Return exact untruncated token count for text as encoded here."""
        ...


class HuggingFaceFastTokenizer:
    """Lazy, offline-first HuggingFace fast tokenizer without weight initialization."""

    def __init__(
        self,
        model_name: str = MINILM_MODEL_NAME,
        *,
        allow_download: bool = False,
        revision: str | None = None,
        cache_dir: Path | None = None,
        verified_max_sequence_length: int | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(allow_download, bool):
            raise ValueError("allow_download must be a boolean")
        if verified_max_sequence_length is not None and (
            isinstance(verified_max_sequence_length, bool)
            or not isinstance(verified_max_sequence_length, int)
            or verified_max_sequence_length < 3
        ):
            raise ValueError(
                "verified_max_sequence_length must be an integer >= 3 when provided"
            )

        self.model_name = model_name.strip()
        self._allow_download = allow_download
        self._revision = revision.strip() if isinstance(revision, str) else revision
        if self._revision is not None and not self._revision:
            raise ValueError("revision must not be empty whitespace")
        self._cache_dir = cache_dir
        self._verified_max_sequence_length = verified_max_sequence_length
        self._tokenizer: Any | None = None
        self._capabilities: TokenizerCapabilities | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _parse_sentence_bert_max_seq_length(config_path: Path) -> int:
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            raise ChunkingError(
                "Cached sentence_bert_config.json could not be parsed"
            ) from None
        if not isinstance(payload, dict):
            raise ChunkingError(
                "Cached sentence_bert_config.json must be a JSON object"
            )
        raw_val = payload.get("max_seq_length")
        if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 3:
            raise ChunkingError(
                "Cached sentence_bert_config.json contained invalid max_seq_length"
            )
        return raw_val

    def _read_local_sentence_bert_limit(
        self,
        *,
        is_local_dir: bool,
        snapshot_revision: str | None,
        cached_file_fn: Any,
    ) -> tuple[int | None, str | None]:
        """Inspect sentence_bert_config.json from the resolved local snapshot."""
        if is_local_dir:
            candidate = Path(self.model_name) / "sentence_bert_config.json"
            if not candidate.is_file():
                return None, None
            return self._parse_sentence_bert_max_seq_length(candidate), None

        try:
            config_file = cached_file_fn(
                self.model_name,
                "sentence_bert_config.json",
                revision=snapshot_revision,
                local_files_only=True,
                cache_dir=str(self._cache_dir) if self._cache_dir else None,
                token=False,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
            )
        except Exception:
            raise ChunkingError(
                "Unable to inspect cached sentence_bert_config.json for tokenizer"
            ) from None

        if not config_file:
            return None, None

        config_path = Path(config_file)
        snapshot_hash = _extract_snapshot_hash_from_path(config_path)
        return self._parse_sentence_bert_max_seq_length(config_path), snapshot_hash

    def _ensure_loaded(self) -> tuple[Any, TokenizerCapabilities]:
        if self._tokenizer is not None and self._capabilities is not None:
            return self._tokenizer, self._capabilities

        local_files_only = not self._allow_download
        cache_dir_str = str(self._cache_dir) if self._cache_dir is not None else None
        is_local_dir = Path(self.model_name).is_dir()

        try:
            from transformers import AutoTokenizer
            from transformers.utils.hub import cached_file, resolve_revision
        except Exception:
            raise ChunkingError(
                "Failed to import required transformers fast-tokenizer runtime"
            ) from None

        resolved_commit: str | None = None
        if not is_local_dir:
            try:
                candidate_rev = resolve_revision(
                    self.model_name,
                    self._revision,
                    token=False,
                    local_files_only=local_files_only,
                    cache_dir=cache_dir_str,
                )
            except Exception as exc:
                if local_files_only and _is_cache_miss_exception(exc):
                    raise TokenizerCacheMissError(
                        "Required cached tokenizer is unavailable locally"
                    ) from None
                raise ChunkingError("Failed to resolve tokenizer revision") from None

            if isinstance(candidate_rev, str) and _COMMIT_HASH_PATTERN.fullmatch(
                candidate_rev.strip()
            ):
                resolved_commit = candidate_rev.strip()
            elif local_files_only and (
                not isinstance(candidate_rev, str) or not candidate_rev.strip()
            ):
                raise TokenizerCacheMissError(
                    "Required cached tokenizer snapshot could not be resolved locally"
                )

        from_pretrained_rev = resolved_commit or self._revision
        try:
            tok = AutoTokenizer.from_pretrained(
                self.model_name,
                revision=from_pretrained_rev,
                cache_dir=cache_dir_str,
                local_files_only=local_files_only,
                use_fast=True,
                trust_remote_code=False,
                token=False,
            )
        except Exception as exc:
            if local_files_only and _is_cache_miss_exception(exc):
                raise TokenizerCacheMissError(
                    "Failed to load cached fast tokenizer without downloading"
                ) from None
            raise ChunkingError("Failed to load fast tokenizer") from None

        if not bool(getattr(tok, "is_fast", False)):
            raise ChunkingError("Loaded tokenizer does not support fast Rust backend")

        # Verify offset-mapping capability directly without truncation/padding.
        try:
            probe = tok(
                "probe",
                add_special_tokens=False,
                truncation=False,
                padding=False,
                return_offsets_mapping=True,
            )
            probe_offsets = probe["offset_mapping"]
            probe_ids = probe["input_ids"]
        except Exception:
            raise ChunkingError(
                "Loaded tokenizer failed offset-mapping verification"
            ) from None

        try:
            TokenizerEncoding(input_ids=probe_ids, offsets=probe_offsets)
        except Exception:
            raise ChunkingError(
                "Loaded tokenizer probe returned malformed token IDs or offsets"
            ) from None

        # Verify resolved snapshot consistency across tokenizer files and config.
        tok_init_kwargs = getattr(tok, "init_kwargs", {})
        tok_file_snapshot = _extract_snapshot_hash_from_path(
            tok_init_kwargs.get("tokenizer_file")
            if isinstance(tok_init_kwargs, dict)
            else None
        )
        if (
            resolved_commit is not None
            and tok_file_snapshot is not None
            and tok_file_snapshot != resolved_commit
        ):
            raise ChunkingError(
                "Inconsistent cached snapshot revisions for tokenizer artifact"
            )

        effective_rev = resolved_commit or tok_file_snapshot
        # Always pass verified snapshot hash when available rather than branch names.
        sbert_rev_arg = (
            effective_rev if effective_rev is not None else from_pretrained_rev
        )
        sbert_limit, sbert_snapshot = self._read_local_sentence_bert_limit(
            is_local_dir=is_local_dir,
            snapshot_revision=sbert_rev_arg,
            cached_file_fn=cached_file,
        )
        if (
            effective_rev is not None
            and sbert_snapshot is not None
            and sbert_snapshot != effective_rev
        ):
            raise ChunkingError(
                "Inconsistent cached snapshot revisions between tokenizer and "
                "sentence_bert_config.json"
            )
        if effective_rev is None and sbert_snapshot is not None:
            effective_rev = sbert_snapshot

        raw_model_max = getattr(tok, "model_max_length", None)
        if (
            isinstance(raw_model_max, bool)
            or not isinstance(raw_model_max, int)
            or raw_model_max <= 0
        ):
            raise ChunkingError("Tokenizer reported invalid model_max_length")

        reported_finite_max = (
            None if raw_model_max >= _HF_UNLIMITED_SENTINEL_THRESHOLD else raw_model_max
        )

        special_tokens = getattr(tok, "num_special_tokens_to_add", None)
        if not callable(special_tokens):
            raise ChunkingError("Tokenizer does not expose num_special_tokens_to_add")
        try:
            special_count = special_tokens(pair=False)
        except Exception:
            raise ChunkingError(
                "Failed to inspect tokenizer special token count"
            ) from None
        if (
            isinstance(special_count, bool)
            or not isinstance(special_count, int)
            or special_count < 0
        ):
            raise ChunkingError("Tokenizer reported invalid special_token_count")

        effective_max = self._resolve_effective_max_sequence_length(
            reported_finite_max=reported_finite_max,
            sbert_limit=sbert_limit,
        )

        try:
            capabilities = TokenizerCapabilities(
                model_name=self.model_name,
                resolved_revision=effective_rev,
                is_fast=True,
                reported_model_max_length=reported_finite_max,
                effective_max_sequence_length=effective_max,
                special_token_count=special_count,
                supports_offset_mapping=True,
                transformers_version=_get_dist_version("transformers"),
                tokenizers_version=_get_dist_version("tokenizers"),
            )
        except Exception:
            raise ChunkingError("Loaded tokenizer capabilities are invalid") from None

        self._tokenizer = tok
        self._capabilities = capabilities
        logger.info(
            "fast_tokenizer_verified",
            model_name=capabilities.model_name,
            effective_max_sequence_length=capabilities.effective_max_sequence_length,
            special_token_count=capabilities.special_token_count,
            has_resolved_revision=capabilities.resolved_revision is not None,
        )
        return tok, capabilities

    def _resolve_effective_max_sequence_length(
        self,
        *,
        reported_finite_max: int | None,
        sbert_limit: int | None,
    ) -> int:
        if self.model_name == MINILM_MODEL_NAME:
            candidates = [MINILM_MAX_SEQUENCE_LENGTH]
            if reported_finite_max is not None:
                candidates.append(reported_finite_max)
            if sbert_limit is not None:
                candidates.append(sbert_limit)
            effective_cap = min(candidates)
            if self._verified_max_sequence_length is not None:
                if self._verified_max_sequence_length > effective_cap:
                    raise ChunkingError(
                        "Configured sequence limit exceeds MiniLM 256-token ceiling"
                    )
                effective_cap = min(effective_cap, self._verified_max_sequence_length)
            return effective_cap

        # Alternative (non-MiniLM) models must not rely solely on base tokenizer
        # model_max_length; require sentence_bert_config.json or verified limit.
        if sbert_limit is None and self._verified_max_sequence_length is None:
            raise ChunkingError(
                "Alternative tokenizer requires sentence_bert_config.json or explicit "
                "verified_max_sequence_length"
            )

        bound_candidates: list[int] = []
        if reported_finite_max is not None:
            bound_candidates.append(reported_finite_max)
        if sbert_limit is not None:
            bound_candidates.append(sbert_limit)

        if self._verified_max_sequence_length is not None:
            if bound_candidates and self._verified_max_sequence_length > min(
                bound_candidates
            ):
                raise ChunkingError(
                    "Requested sequence limit exceeds cached tokenizer configuration"
                )
            return self._verified_max_sequence_length

        return min(bound_candidates)

    def inspect_capabilities(self) -> TokenizerCapabilities:
        """Lazily verify local tokenizer artifacts and return immutable capabilities."""
        _, capabilities = self._ensure_loaded()
        return capabilities

    def encode_with_offsets(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
    ) -> TokenizerEncoding:
        """Encode text without truncation or padding and return half-open offsets."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tok, _ = self._ensure_loaded()
        try:
            with self._lock:
                encoded = tok(
                    text,
                    add_special_tokens=add_special_tokens,
                    truncation=False,
                    padding=False,
                    return_offsets_mapping=True,
                )
            input_ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
        except Exception:
            raise ChunkingError(
                "Tokenizer encoding with offset mapping failed"
            ) from None

        try:
            return TokenizerEncoding(input_ids=input_ids, offsets=offsets)
        except Exception:
            raise ChunkingError(
                "Tokenizer encoding returned invalid token IDs or offset mapping"
            ) from None

    def count_input_tokens(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
    ) -> int:
        """Count untruncated tokens after validating returned non-negative IDs."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tok, _ = self._ensure_loaded()
        try:
            encoded = tok(
                text,
                add_special_tokens=add_special_tokens,
                truncation=False,
                padding=False,
                return_offsets_mapping=False,
            )
            raw_ids = encoded["input_ids"]
        except Exception:
            raise ChunkingError("Tokenizer token counting failed") from None

        try:
            validated_ids = _validate_non_negative_int_sequence(
                raw_ids, field_name="input_ids"
            )
        except Exception:
            raise ChunkingError(
                "Tokenizer returned invalid input_ids structure"
            ) from None
        return len(validated_ids)
