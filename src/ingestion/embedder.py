"""Phase 2F embedding backend abstraction and validated CPU batch inference.

Design Notes:
    - CPU-only lazy initialization: ``SentenceTransformerEmbedder`` performs no
      filesystem reads, network calls, or model-weight loading at construction.
    - Offline-first & credential-safe: ``allow_download`` defaults to ``False``
      (``local_files_only=True``, ``trust_remote_code=False``, ``token=False``).
    - Strict snapshot verification: Hugging Face repository loading requires a
      resolved lowercase 40-character commit SHA whose snapshot directory commit
      hash matches identically, validates ``modules.json`` relative paths and
      built-in module architectures, validates artifact containment including
      legitimate Hub cache symlinks into the repository ``blobs`` directory,
      requires ``model.safetensors`` (explicitly enabling ``use_safetensors=True``
      to block pickle fallback), and loads exclusively from the validated
      snapshot directory. Snapshot commit verification identifies a repository
      revision on disk and does NOT perform cryptographic SHA-256 verification
      of every artifact file.
    - Real unpinned local directories require ``allow_unpinned_local_model=True``
      and record ``resolved_revision=None`` and ``revision_verified=False``.
    - Preprocessing consistency & residual limitation: both
      ``verify_preprocessed_batch`` and ``embed_batch`` share
      ``prompt=None`` and ``processing_kwargs={"text": {"truncation": False}}``.
      Because ``sentence-transformers==6.3.0`` ``.encode()`` does not accept
      pre-tokenized feature tensors directly, pre-flight verification and
      inference invoke ``preprocess()`` separately, and ``.encode()`` performs
      internal length-based sorting/batching before unsorting outputs back to
      input order. Cross-batch runtime precision cannot be assumed identical
      across hardware/library versions.
    - Runtime metadata accuracy: ``parameter_dtype`` reflects inspected model
      parameters (``None`` when indeterminable), distinct from
      ``requested_output_precision="float32"`` and ``observed_output_dtype``.
      Architectural ``Normalize`` presence requires agreement between
      ``modules.json`` and loaded runtime modules.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from config.settings import Settings
from src.ingestion.models import (
    ChunkedDocument,
    EmbeddedChunk,
    EmbeddedDocument,
    EmbeddingConfigSnapshot,
    EmbeddingError,
    EmbeddingModelCacheMissError,
)
from src.ingestion.tokenizer import (
    _COMMIT_HASH_PATTERN,
    MINILM_MAX_SEQUENCE_LENGTH,
    MINILM_MODEL_NAME,
    HuggingFaceFastTokenizer,
    TokenizerAdapter,
    TokenizerCapabilities,
    _extract_snapshot_hash_from_path,
    _is_cache_miss_exception,
)
from src.logging import get_logger

logger = get_logger(__name__)

_NORMALIZATION_ALGORITHM_VERSION = "l2-hypot-v1"
_MINILM_EMBEDDING_DIMENSION = 384
_DEFAULT_MIN_VECTOR_NORM = 1e-12
_DEFAULT_NORMALIZATION_TOLERANCE = 1e-4

_VERIFIED_PROCESSING_KWARGS: dict[str, dict[str, Any]] = {
    "text": {"truncation": False},
}

_SUPPORTED_TRANSFORMER_TYPES = frozenset(
    {
        "sentence_transformers.models.Transformer",
        "sentence_transformers.sentence_transformer.modules.Transformer",
    }
)
_SUPPORTED_POOLING_TYPES = frozenset(
    {
        "sentence_transformers.models.Pooling",
        "sentence_transformers.sentence_transformer.modules.Pooling",
    }
)
_SUPPORTED_NORMALIZE_TYPES = frozenset(
    {
        "sentence_transformers.models.Normalize",
        "sentence_transformers.sentence_transformer.modules.Normalize",
    }
)
_SUPPORTED_MODULE_TYPES = (
    _SUPPORTED_TRANSFORMER_TYPES | _SUPPORTED_POOLING_TYPES | _SUPPORTED_NORMALIZE_TYPES
)

_RESOLVE_CACHE_MISS_TYPE_NAMES = frozenset(
    {
        "LocalEntryNotFoundError",
        "OfflineModeIsEnabled",
        "RevisionResolutionError",
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
        "EntryNotFoundError",
    }
)


def _get_dist_version(dist_name: str) -> str | None:
    try:
        raw = importlib.metadata.version(dist_name).strip()
    except importlib.metadata.PackageNotFoundError:
        return None
    return raw or None


def _verified_processing_kwargs_copy() -> dict[str, dict[str, Any]]:
    return {k: dict(v) for k, v in _VERIFIED_PROCESSING_KWARGS.items()}


def _is_local_model_reference(model_name: str) -> bool:
    return (
        bool(PureWindowsPath(model_name).drive)
        or "\\" in model_name
        or model_name.startswith((".", "/", "~"))
        or Path(model_name).exists()
    )


def _safe_model_log_label(model_name: str, *, is_local_dir: bool) -> str:
    if is_local_dir or _is_local_model_reference(model_name):
        return "<local-directory>"
    return model_name


def _is_hf_resolve_cache_miss(exc: Exception) -> bool:
    if _is_cache_miss_exception(exc) or (
        type(exc).__name__ in _RESOLVE_CACHE_MISS_TYPE_NAMES
    ):
        return True
    msg = str(exc).lower()
    return isinstance(exc, OSError) and "snapshot" in msg


class EmbeddingCapabilities(BaseModel):
    """Verified runtime metadata and sequence/dimension limits of a backend."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    model_name: str = Field(min_length=1, max_length=200)
    resolved_revision: str | None = Field(default=None, min_length=1, max_length=128)
    revision_verified: StrictBool = False
    embedding_dimension: StrictInt = Field(ge=1)
    max_sequence_length: StrictInt = Field(ge=3)
    device: Literal["cpu"] = "cpu"
    tokenizer_is_fast: StrictBool
    pad_token_id: StrictInt | None = Field(default=None, ge=0)
    default_prompt_name: str | None = None
    do_lower_case: StrictBool | None = None
    has_architectural_normalize: StrictBool = False
    parameter_dtype: str | None = Field(default=None, min_length=1, max_length=64)
    sentence_transformers_version: str | None = Field(
        default=None, min_length=1, max_length=64
    )
    torch_version: str | None = Field(default=None, min_length=1, max_length=64)
    transformers_version: str | None = Field(default=None, min_length=1, max_length=64)
    tokenizers_version: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator(
        "resolved_revision",
        "parameter_dtype",
        "sentence_transformers_version",
        "torch_version",
        "transformers_version",
        "tokenizers_version",
        mode="before",
    )
    @classmethod
    def _strip_optional_cap_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Capability metadata field must be a string when set")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Capability metadata field must not be blank")
        return stripped

    @model_validator(mode="after")
    def _validate_verified_revision(self) -> EmbeddingCapabilities:
        if self.revision_verified and (
            self.resolved_revision is None
            or not _COMMIT_HASH_PATTERN.fullmatch(self.resolved_revision)
        ):
            raise ValueError(
                "revision_verified requires resolved_revision to be a lowercase "
                "40-character hexadecimal commit SHA"
            )
        return self


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol implemented by CPU embedding backends and deterministic test fakes."""

    model_name: str

    def inspect_capabilities(self) -> EmbeddingCapabilities:
        """Lazily initialize (if needed) and inspect runtime capabilities."""
        ...

    def verify_preprocessed_batch(
        self,
        texts: Sequence[str],
        *,
        expected_input_counts: Sequence[int],
        reference_tokenizer: TokenizerAdapter | None = None,
    ) -> None:
        """Verify unpadded preprocessing, masks, token counts, and truncation."""
        ...

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        """Encode texts in deterministic order with ``normalize_embeddings=False``."""
        ...


def _normalize_dtype_label(raw_dtype: Any) -> str | None:
    if raw_dtype is None:
        return None
    dtype_str = str(raw_dtype).strip()
    if not dtype_str:
        return None
    return dtype_str.removeprefix("torch.") or None


def _extract_model_parameter_dtype(model: Any) -> str | None:
    """Return parameter dtype across model parameters, or None if indeterminable."""
    try:
        params = list(model.parameters())
    except Exception:
        return None
    if not params:
        return None
    dtypes: set[str] = set()
    for param in params:
        dtype_label = _normalize_dtype_label(getattr(param, "dtype", None))
        if dtype_label is None:
            return None
        dtypes.add(dtype_label)
    if len(dtypes) == 1:
        return next(iter(dtypes))
    return "mixed:" + ",".join(sorted(dtypes))


def _extract_raw_output_dtype(raw: Any) -> str | None:
    """Inspect raw output dtype before converting rows to Python floats."""
    raw_dtype = _normalize_dtype_label(getattr(raw, "dtype", None))
    if raw_dtype is not None:
        return raw_dtype
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or not raw:
        return None
    first_row = raw[0]
    row_dtype = _normalize_dtype_label(getattr(first_row, "dtype", None))
    if row_dtype is not None:
        return row_dtype
    if (
        isinstance(first_row, Sequence)
        and not isinstance(first_row, (str, bytes))
        and first_row
    ):
        return type(first_row[0]).__name__
    return None


def _has_normalize_module(model: Any, normalize_cls: Any) -> bool:
    try:
        modules_iter = model.modules()
    except Exception:
        return False
    return any(isinstance(mod, normalize_cls) for mod in modules_iter)


def _validate_runtime_modules(
    model: Any,
    *,
    declared_has_normalize: bool,
    transformer_cls: Any,
    pooling_cls: Any,
    normalize_cls: Any,
) -> bool:
    """Inspect runtime modules cleanly without trusting modules.json blindly."""
    runtime_norm = _has_normalize_module(model, normalize_cls)
    if runtime_norm != declared_has_normalize:
        raise EmbeddingError(
            "Loaded SentenceTransformer Normalize module presence disagreed with "
            "modules.json declaration"
        )

    children_fn = getattr(model, "children", None)
    if callable(children_fn):
        try:
            children = list(children_fn())
        except Exception:
            raise EmbeddingError(
                "Failed to inspect loaded SentenceTransformer runtime modules"
            ) from None
        if children:
            expected_len = 3 if declared_has_normalize else 2
            if len(children) != expected_len:
                raise EmbeddingError(
                    "Loaded SentenceTransformer runtime module count disagreed with "
                    "expected architecture"
                )
            if not isinstance(children[0], transformer_cls) or not isinstance(
                children[1], pooling_cls
            ):
                raise EmbeddingError(
                    "Loaded SentenceTransformer runtime modules did not match "
                    "expected Transformer -> Pooling pipeline"
                )
            if declared_has_normalize and not isinstance(children[2], normalize_cls):
                raise EmbeddingError(
                    "Loaded SentenceTransformer third runtime module was not Normalize"
                )
    return runtime_norm


def _validate_contiguous_attention_mask(mask_row: Sequence[int]) -> int:
    """Validate mask starts with >=1 active tokens followed optionally by 0-padding."""
    if not mask_row:
        raise EmbeddingError("Preprocessed attention_mask row is empty")
    seen_zero = False
    active_count = 0
    for val in mask_row:
        if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
            raise EmbeddingError("Preprocessed attention_mask contains invalid value")
        if val == 1:
            if seen_zero:
                raise EmbeddingError(
                    "Preprocessed attention_mask contains active tokens after padding"
                )
            active_count += 1
        else:
            seen_zero = True
    if active_count <= 0:
        raise EmbeddingError("Preprocessed attention_mask contains zero active tokens")
    return active_count


def _validate_module_relative_path(
    mod_path: Any,
    *,
    snapshot_dir: Path,
    snapshot_resolved: Path,
    allow_empty: bool,
    allow_missing_dir: bool = False,
) -> Path:
    """Validate modules.json subfolder path against traversal and symlink escapes."""
    if not isinstance(mod_path, str):
        raise EmbeddingError("Cached modules.json module path must be a string")
    if "\0" in mod_path or mod_path != mod_path.strip():
        raise EmbeddingError("Cached modules.json contains invalid module path")
    if mod_path == "":
        if not allow_empty:
            raise EmbeddingError(
                "Cached modules.json non-root module requires a subfolder path"
            )
        return snapshot_dir
    if not allow_empty and mod_path == ".":
        raise EmbeddingError(
            "Cached modules.json contains invalid module directory '.'"
        )
    if (
        "\\" in mod_path
        or ":" in mod_path
        or mod_path.startswith("/")
        or mod_path.endswith("/")
        or "//" in mod_path
        or PureWindowsPath(mod_path).anchor
        or PurePosixPath(mod_path).is_absolute()
    ):
        raise EmbeddingError("Cached modules.json contains unsafe non-relative path")

    parts = PurePosixPath(mod_path).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise EmbeddingError(
            "Cached modules.json contains unsafe directory traversal segment"
        )

    cur = snapshot_dir
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise EmbeddingError(
                "Cached modules.json module directory must not escape via symlink"
            )
    if not cur.exists():
        if allow_missing_dir:
            return cur
        raise EmbeddingError("Model snapshot is missing declared module directory")
    if not cur.is_dir():
        raise EmbeddingError("Declared module path exists but is not a directory")

    try:
        resolved_sub = cur.resolve(strict=True)
    except OSError:
        raise EmbeddingError(
            "Declared module directory could not be resolved cleanly"
        ) from None
    if not resolved_sub.is_relative_to(snapshot_resolved) or (
        resolved_sub == snapshot_resolved
    ):
        raise EmbeddingError(
            "Declared module directory resolved outside model snapshot directory"
        )
    return cur


def _validate_snapshot_artifact_path(
    file_path: Path,
    *,
    snapshot_dir: Path,
    snapshot_resolved: Path,
    allowed_blobs_dir: Path | None,
    label: str,
) -> Path:
    """Ensure snapshot file exists and stays inside snapshot_dir or repo blobs/."""
    try:
        rel_parts = file_path.relative_to(snapshot_dir).parts[:-1]
    except ValueError:
        raise EmbeddingError(f"Snapshot {label} path is outside snapshot") from None

    parent_cur = snapshot_dir
    for part in rel_parts:
        parent_cur = parent_cur / part
        if parent_cur.is_symlink():
            raise EmbeddingError(
                f"Snapshot {label} parent directory cannot be an external symlink"
            )

    if not file_path.is_file():
        raise EmbeddingError(f"Acquired model snapshot is missing {label}")

    try:
        resolved_target = file_path.resolve(strict=True)
    except OSError:
        raise EmbeddingError(f"Snapshot {label} target could not be resolved") from None

    if not resolved_target.is_file():
        raise EmbeddingError(f"Snapshot {label} target is not a regular file")

    if resolved_target.is_relative_to(snapshot_resolved):
        return resolved_target

    if (
        file_path.is_symlink()
        and allowed_blobs_dir is not None
        and resolved_target.is_relative_to(allowed_blobs_dir)
    ):
        return resolved_target

    raise EmbeddingError(
        f"Snapshot {label} escapes allowed snapshot or Hugging Face blob directory"
    )


def _validate_snapshot_json(
    path: Path,
    *,
    snapshot_dir: Path,
    snapshot_resolved: Path,
    allowed_blobs_dir: Path | None,
    label: str,
) -> dict[str, Any]:
    _validate_snapshot_artifact_path(
        path,
        snapshot_dir=snapshot_dir,
        snapshot_resolved=snapshot_resolved,
        allowed_blobs_dir=allowed_blobs_dir,
        label=label,
    )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        raise EmbeddingError(f"Cached {label} is malformed JSON") from None
    if not isinstance(data, dict):
        raise EmbeddingError(f"Cached {label} must be a JSON object")
    return data


def _snapshot_exists_on_disk(
    *,
    model_name: str,
    resolved_commit: str,
    cache_dir_str: str | None,
    cached_file_fn: Any,
) -> bool:
    """Return True if a snapshot directory or cached file already exists for commit."""
    candidate_roots: list[Path] = []
    if cache_dir_str:
        candidate_roots.append(Path(cache_dir_str))
    else:
        env_hub = os.environ.get("HF_HUB_CACHE")
        if env_hub:
            candidate_roots.append(Path(env_hub))
        else:
            try:
                from huggingface_hub import constants as hub_constants

                candidate_roots.append(Path(hub_constants.HF_HUB_CACHE))
            except Exception:
                pass

    repo_folder = "models--" + model_name.replace("/", "--")
    for root in candidate_roots:
        snap_candidate = root / repo_folder / "snapshots" / resolved_commit
        try:
            if snap_candidate.is_dir():
                return True
        except OSError:
            continue

    try:
        probe = cached_file_fn(
            model_name,
            "config.json",
            revision=resolved_commit,
            local_files_only=True,
            cache_dir=cache_dir_str,
            token=False,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        if probe and _extract_snapshot_hash_from_path(probe) == resolved_commit:
            return True
    except Exception:
        pass
    return False


class SentenceTransformerEmbedder:
    """Lazy, offline-first CPU SentenceTransformer embedder without truncation."""

    def __init__(
        self,
        model_name: str = MINILM_MODEL_NAME,
        *,
        allow_download: bool = False,
        allow_unpinned_local_model: bool = False,
        revision: str | None = None,
        cache_dir: Path | None = None,
        verified_max_sequence_length: int | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(allow_download, bool):
            raise ValueError("allow_download must be a boolean")
        if not isinstance(allow_unpinned_local_model, bool):
            raise ValueError("allow_unpinned_local_model must be a boolean")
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
        self._allow_unpinned_local_model = allow_unpinned_local_model
        self._revision = revision.strip() if isinstance(revision, str) else revision
        if self._revision is not None and not self._revision:
            raise ValueError("revision must not be empty whitespace")
        self._cache_dir = cache_dir
        self._verified_max_sequence_length = verified_max_sequence_length
        self._model: Any | None = None
        self._capabilities: EmbeddingCapabilities | None = None
        self._snapshot_dir: Path | None = None
        self._lock = threading.Lock()
        self._default_reference_tokenizer: HuggingFaceFastTokenizer | None = None
        self.last_observed_output_dtype: str | None = None

    def _validate_snapshot_directory(
        self,
        snapshot_dir: Path,
        *,
        expected_dim: int | None,
        allowed_blobs_dir: Path | None,
    ) -> dict[str, Any]:
        """Verify artifacts, paths, safe weight format, and module architecture."""
        try:
            snapshot_resolved = snapshot_dir.resolve(strict=True)
        except OSError:
            raise EmbeddingError("Snapshot directory could not be resolved") from None
        if not snapshot_resolved.is_dir():
            raise EmbeddingError("Model snapshot directory does not exist")

        modules_file = snapshot_dir / "modules.json"
        _validate_snapshot_artifact_path(
            modules_file,
            snapshot_dir=snapshot_dir,
            snapshot_resolved=snapshot_resolved,
            allowed_blobs_dir=allowed_blobs_dir,
            label="modules.json",
        )
        try:
            modules_payload = json.loads(modules_file.read_text(encoding="utf-8"))
        except Exception:
            raise EmbeddingError("Cached modules.json is malformed JSON") from None
        if not isinstance(modules_payload, list) or not modules_payload:
            raise EmbeddingError("Cached modules.json must be a non-empty JSON list")
        if len(modules_payload) not in (2, 3):
            raise EmbeddingError(
                "Cached modules.json must declare 2 (Transformer, Pooling) or "
                "3 (Transformer, Pooling, Normalize) modules"
            )

        for expected_idx, entry in enumerate(modules_payload):
            if not isinstance(entry, dict):
                raise EmbeddingError(
                    "Cached modules.json contains invalid module entry"
                )
            raw_idx = entry.get("idx")
            if raw_idx is not None and (
                isinstance(raw_idx, bool)
                or not isinstance(raw_idx, int)
                or raw_idx != expected_idx
            ):
                raise EmbeddingError(
                    "Cached modules.json entries must have sequential 0-based idx"
                )
            mod_type = entry.get("type")
            if not isinstance(mod_type, str) or mod_type not in _SUPPORTED_MODULE_TYPES:
                raise EmbeddingError(
                    "Cached modules.json declares an unsupported or custom module type"
                )

            mod_path = entry.get("path", "")
            if expected_idx == 0:
                if mod_type not in _SUPPORTED_TRANSFORMER_TYPES or mod_path != "":
                    raise EmbeddingError(
                        "Cached modules.json module 0 must be Transformer at root path"
                    )
                _validate_module_relative_path(
                    mod_path,
                    snapshot_dir=snapshot_dir,
                    snapshot_resolved=snapshot_resolved,
                    allow_empty=True,
                )
            elif expected_idx == 1:
                if mod_type not in _SUPPORTED_POOLING_TYPES:
                    raise EmbeddingError(
                        "Cached modules.json module 1 must be a Pooling module"
                    )
                sub_dir = _validate_module_relative_path(
                    mod_path,
                    snapshot_dir=snapshot_dir,
                    snapshot_resolved=snapshot_resolved,
                    allow_empty=False,
                )
                _validate_snapshot_json(
                    sub_dir / "config.json",
                    snapshot_dir=snapshot_dir,
                    snapshot_resolved=snapshot_resolved,
                    allowed_blobs_dir=allowed_blobs_dir,
                    label="pooling config.json",
                )
            else:
                if mod_type not in _SUPPORTED_NORMALIZE_TYPES:
                    raise EmbeddingError(
                        "Cached modules.json module 2 must be a Normalize module"
                    )
                norm_dir = _validate_module_relative_path(
                    mod_path,
                    snapshot_dir=snapshot_dir,
                    snapshot_resolved=snapshot_resolved,
                    allow_empty=False,
                    allow_missing_dir=True,
                )
                if norm_dir.is_dir() and (norm_dir / "config.json").exists():
                    _validate_snapshot_json(
                        norm_dir / "config.json",
                        snapshot_dir=snapshot_dir,
                        snapshot_resolved=snapshot_resolved,
                        allowed_blobs_dir=allowed_blobs_dir,
                        label="normalize config.json",
                    )

        has_norm_module = len(modules_payload) == 3

        config_json = _validate_snapshot_json(
            snapshot_dir / "config.json",
            snapshot_dir=snapshot_dir,
            snapshot_resolved=snapshot_resolved,
            allowed_blobs_dir=allowed_blobs_dir,
            label="config.json",
        )
        hidden_size = config_json.get("hidden_size")
        if (
            expected_dim is not None
            and hidden_size is not None
            and (
                isinstance(hidden_size, bool)
                or not isinstance(hidden_size, int)
                or hidden_size != expected_dim
            )
        ):
            raise EmbeddingError(
                "Model config.json hidden_size disagrees with expected dimension"
            )

        sbert_cfg = _validate_snapshot_json(
            snapshot_dir / "sentence_bert_config.json",
            snapshot_dir=snapshot_dir,
            snapshot_resolved=snapshot_resolved,
            allowed_blobs_dir=allowed_blobs_dir,
            label="sentence_bert_config.json",
        )
        sbert_max = sbert_cfg.get("max_seq_length")
        if (
            isinstance(sbert_max, bool)
            or not isinstance(sbert_max, int)
            or sbert_max < 3
        ):
            raise EmbeddingError(
                "Cached sentence_bert_config.json contained invalid max_seq_length"
            )

        tok_cfg = _validate_snapshot_json(
            snapshot_dir / "tokenizer_config.json",
            snapshot_dir=snapshot_dir,
            snapshot_resolved=snapshot_resolved,
            allowed_blobs_dir=allowed_blobs_dir,
            label="tokenizer_config.json",
        )
        _validate_snapshot_artifact_path(
            snapshot_dir / "tokenizer.json",
            snapshot_dir=snapshot_dir,
            snapshot_resolved=snapshot_resolved,
            allowed_blobs_dir=allowed_blobs_dir,
            label="tokenizer.json",
        )
        # Enforce SafeTensors format and reject pickle-only pytorch_model.bin snapshots.
        _validate_snapshot_artifact_path(
            snapshot_dir / "model.safetensors",
            snapshot_dir=snapshot_dir,
            snapshot_resolved=snapshot_resolved,
            allowed_blobs_dir=allowed_blobs_dir,
            label="model.safetensors",
        )

        do_lower = tok_cfg.get("do_lower_case")
        return {
            "sbert_max_seq_length": sbert_max,
            "do_lower_case": do_lower if isinstance(do_lower, bool) else None,
            "has_norm_module": has_norm_module,
        }

    def _ensure_loaded(self) -> tuple[Any, EmbeddingCapabilities]:
        if self._model is not None and self._capabilities is not None:
            return self._model, self._capabilities

        local_files_only = not self._allow_download
        cache_dir_str = str(self._cache_dir) if self._cache_dir is not None else None
        is_local_dir = Path(self.model_name).is_dir()

        try:
            import torch
            from sentence_transformers import SentenceTransformer
            from sentence_transformers.sentence_transformer.modules import (
                Normalize,
                Pooling,
                Transformer,
            )
            from transformers.utils.hub import cached_file, resolve_revision
        except Exception:
            raise EmbeddingError(
                "Failed to import required PyTorch / SentenceTransformer runtime"
            ) from None

        resolved_commit: str | None = None
        revision_verified = False
        allowed_blobs_dir: Path | None = None

        if is_local_dir:
            if not self._allow_unpinned_local_model:
                raise EmbeddingError(
                    "Unpinned local model directory requires "
                    "allow_unpinned_local_model=True"
                )
            snapshot_dir = Path(self.model_name).resolve()
        else:
            try:
                candidate_rev = resolve_revision(
                    self.model_name,
                    self._revision,
                    token=False,
                    local_files_only=local_files_only,
                    cache_dir=cache_dir_str,
                )
            except Exception as exc:
                if local_files_only and _is_hf_resolve_cache_miss(exc):
                    raise EmbeddingModelCacheMissError(
                        "Required cached embedding model is unavailable locally"
                    ) from None
                raise EmbeddingError(
                    "Failed to resolve cached embedding model revision"
                ) from None

            resolved_attr = getattr(candidate_rev, "resolved", None)
            candidate_sha = (
                resolved_attr if isinstance(resolved_attr, str) else candidate_rev
            )
            if not isinstance(candidate_sha, str) or not candidate_sha.strip():
                if local_files_only:
                    raise EmbeddingModelCacheMissError(
                        "Required cached embedding model snapshot commit could not "
                        "be resolved"
                    )
                raise EmbeddingError(
                    "Embedding model revision did not resolve to a valid string"
                )
            if not _COMMIT_HASH_PATTERN.fullmatch(candidate_sha.strip()):
                raise EmbeddingError(
                    "Embedding model revision must resolve to a lowercase "
                    "40-character hexadecimal commit SHA"
                )
            resolved_commit = candidate_sha.strip()

            try:
                modules_path = cached_file(
                    self.model_name,
                    "modules.json",
                    revision=resolved_commit,
                    local_files_only=local_files_only,
                    cache_dir=cache_dir_str,
                    token=False,
                )
            except Exception as exc:
                if local_files_only and _is_hf_resolve_cache_miss(exc):
                    if _snapshot_exists_on_disk(
                        model_name=self.model_name,
                        resolved_commit=resolved_commit,
                        cache_dir_str=cache_dir_str,
                        cached_file_fn=cached_file,
                    ):
                        raise EmbeddingError(
                            "Acquired model snapshot is incomplete (missing "
                            "modules.json)"
                        ) from None
                    raise EmbeddingModelCacheMissError(
                        "Cached embedding model files are unavailable locally"
                    ) from None
                raise EmbeddingError(
                    "Failed to locate cached embedding model snapshot directory"
                ) from None

            if not modules_path:
                if _snapshot_exists_on_disk(
                    model_name=self.model_name,
                    resolved_commit=resolved_commit,
                    cache_dir_str=cache_dir_str,
                    cached_file_fn=cached_file,
                ):
                    raise EmbeddingError(
                        "Acquired model snapshot is incomplete (missing modules.json)"
                    )
                raise EmbeddingModelCacheMissError(
                    "Cached embedding model modules.json was not found"
                )

            modules_file_path = Path(modules_path)
            snapshot_dir = modules_file_path.parent
            path_commit = _extract_snapshot_hash_from_path(modules_file_path)
            if (
                path_commit is None
                or snapshot_dir.parent.name != "snapshots"
                or snapshot_dir.name != resolved_commit
                or path_commit != resolved_commit
            ):
                raise EmbeddingError(
                    "Snapshot directory commit hash could not be verified against "
                    "resolved model commit"
                )
            revision_verified = True
            blobs_candidate = snapshot_dir.parent.parent / "blobs"
            if blobs_candidate.is_dir():
                allowed_blobs_dir = blobs_candidate.resolve()

        expected_minilm_dim = (
            _MINILM_EMBEDDING_DIMENSION
            if self.model_name == MINILM_MODEL_NAME
            else None
        )
        snapshot_meta = self._validate_snapshot_directory(
            snapshot_dir,
            expected_dim=expected_minilm_dim,
            allowed_blobs_dir=allowed_blobs_dir,
        )

        # Once a snapshot directory has been located, initialization failures must
        # raise EmbeddingError rather than masquerading as cache misses.
        try:
            model = SentenceTransformer(
                str(snapshot_dir),
                device="cpu",
                local_files_only=True,
                trust_remote_code=False,
                token=False,
                backend="torch",
                model_kwargs={"use_safetensors": True},
            )
            model.eval()
        except Exception:
            raise EmbeddingError(
                "Failed to initialize SentenceTransformer on CPU from validated "
                "snapshot"
            ) from None

        arch_norm = _validate_runtime_modules(
            model,
            declared_has_normalize=snapshot_meta["has_norm_module"],
            transformer_cls=Transformer,
            pooling_cls=Pooling,
            normalize_cls=Normalize,
        )

        try:
            dim = model.get_embedding_dimension()
            max_seq = model.max_seq_length
            tok = model.tokenizer
            default_prompt_name = getattr(model, "default_prompt_name", None)
        except Exception:
            raise EmbeddingError(
                "Loaded SentenceTransformer exposed invalid introspection attributes"
            ) from None

        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise EmbeddingError("Loaded model reported invalid embedding dimension")
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < 3:
            raise EmbeddingError("Loaded model reported invalid max_seq_length")

        if max_seq > snapshot_meta["sbert_max_seq_length"]:
            raise EmbeddingError(
                "Loaded model max_seq_length exceeds sentence_bert_config.json"
            )
        if self.model_name == MINILM_MODEL_NAME:
            if dim != _MINILM_EMBEDDING_DIMENSION:
                raise EmbeddingError(
                    "MiniLM model must report 384-dimensional embeddings"
                )
            if max_seq > MINILM_MAX_SEQUENCE_LENGTH:
                raise EmbeddingError(
                    "MiniLM model max_seq_length must not exceed 256 tokens"
                )
        elif (
            self._verified_max_sequence_length is not None
            and max_seq > self._verified_max_sequence_length
        ):
            raise EmbeddingError(
                "Loaded model max_seq_length exceeds verified_max_sequence_length"
            )

        if default_prompt_name is not None:
            raise EmbeddingError(
                "Embedding model declares an unexpected default_prompt_name"
            )

        if tok is None or not bool(getattr(tok, "is_fast", False)):
            raise EmbeddingError(
                "Embedding model tokenizer is missing or not a fast Rust tokenizer"
            )

        tok_kwargs = getattr(tok, "init_kwargs", {})
        tok_file = (
            tok_kwargs.get("tokenizer_file") if isinstance(tok_kwargs, dict) else None
        )
        if isinstance(tok_file, str) and tok_file:
            tok_file_commit = _extract_snapshot_hash_from_path(tok_file)
            if (
                resolved_commit is not None
                and tok_file_commit is not None
                and tok_file_commit != resolved_commit
            ):
                raise EmbeddingError(
                    "Loaded model tokenizer snapshot mismatched model revision"
                )

        raw_pad_id = getattr(tok, "pad_token_id", None)
        pad_token_id: int | None = (
            raw_pad_id
            if not isinstance(raw_pad_id, bool)
            and isinstance(raw_pad_id, int)
            and raw_pad_id >= 0
            else None
        )

        do_lower = (
            tok_kwargs.get("do_lower_case")
            if isinstance(tok_kwargs, dict)
            and isinstance(tok_kwargs.get("do_lower_case"), bool)
            else snapshot_meta["do_lower_case"]
        )

        capabilities = EmbeddingCapabilities(
            model_name=self.model_name,
            resolved_revision=resolved_commit,
            revision_verified=revision_verified,
            embedding_dimension=dim,
            max_sequence_length=max_seq,
            device="cpu",
            tokenizer_is_fast=True,
            pad_token_id=pad_token_id,
            default_prompt_name=None,
            do_lower_case=do_lower,
            has_architectural_normalize=arch_norm,
            parameter_dtype=_extract_model_parameter_dtype(model),
            sentence_transformers_version=_get_dist_version("sentence-transformers"),
            torch_version=getattr(torch, "__version__", _get_dist_version("torch")),
            transformers_version=_get_dist_version("transformers"),
            tokenizers_version=_get_dist_version("tokenizers"),
        )

        self._model = model
        self._capabilities = capabilities
        self._snapshot_dir = snapshot_dir
        self._default_reference_tokenizer = None
        logger.info(
            "embedding_model_verified",
            model_name=_safe_model_log_label(
                capabilities.model_name, is_local_dir=is_local_dir
            ),
            is_local_model_dir=is_local_dir,
            embedding_dimension=capabilities.embedding_dimension,
            max_sequence_length=capabilities.max_sequence_length,
            revision_verified=capabilities.revision_verified,
            has_architectural_normalize=capabilities.has_architectural_normalize,
            parameter_dtype=capabilities.parameter_dtype,
        )
        return model, capabilities

    def _get_default_reference_tokenizer(
        self, caps: EmbeddingCapabilities
    ) -> TokenizerAdapter | None:
        if self._snapshot_dir is None:
            return None
        if self._default_reference_tokenizer is None:
            self._default_reference_tokenizer = HuggingFaceFastTokenizer(
                model_name=str(self._snapshot_dir),
                allow_download=False,
                verified_max_sequence_length=caps.max_sequence_length,
            )
        return self._default_reference_tokenizer

    def inspect_capabilities(self) -> EmbeddingCapabilities:
        """Lazily load (if needed) and return verified embedding capabilities."""
        _, caps = self._ensure_loaded()
        return caps

    def verify_preprocessed_batch(
        self,
        texts: Sequence[str],
        *,
        expected_input_counts: Sequence[int],
        reference_tokenizer: TokenizerAdapter | None = None,
    ) -> None:
        """Verify padded matrix dimensions, pad IDs, masks, counts, and token IDs."""
        if len(texts) != len(expected_input_counts):
            raise ValueError("texts and expected_input_counts must match in length")
        if not texts:
            return

        model, caps = self._ensure_loaded()
        tok = model.tokenizer
        ref_tok = (
            reference_tokenizer
            if reference_tokenizer is not None
            else self._get_default_reference_tokenizer(caps)
        )
        if reference_tokenizer is not None:
            _validate_reference_tokenizer_compatibility(
                reference_tokenizer,
                caps=caps,
                expected_model_name=caps.model_name,
                expected_max_seq=caps.max_sequence_length,
            )

        if getattr(model, "default_prompt_name", None) is not None or (
            getattr(model, "prompts", None) and caps.default_prompt_name is not None
        ):
            raise EmbeddingError("Unexpected automatic prompt configured on model")

        try:
            first_mod = model[0]
        except Exception:
            first_mod = None
        if (
            first_mod is not None
            and getattr(first_mod, "query_expansion", None) is not None
        ):
            raise EmbeddingError(
                "Unexpected query_expansion configuration detected on model"
            )

        try:
            features = model.preprocess(
                list(texts),
                prompt=None,
                processing_kwargs=_verified_processing_kwargs_copy(),
            )
            input_ids_tensor = features["input_ids"]
            attention_tensor = features["attention_mask"]
            if (
                getattr(input_ids_tensor, "ndim", 2) != 2
                or getattr(attention_tensor, "ndim", 2) != 2
            ):
                raise EmbeddingError("Preprocessed batch tensors must be 2D matrices")
            batch_ids = input_ids_tensor.tolist()
            batch_masks = attention_tensor.tolist()
        except EmbeddingError:
            raise
        except Exception:
            raise EmbeddingError(
                "SentenceTransformer preprocessing failed before inference"
            ) from None

        if len(batch_ids) != len(texts) or len(batch_masks) != len(texts):
            raise EmbeddingError(
                "Preprocessed batch row count mismatched input chunk count"
            )

        seq_width = len(batch_ids[0]) if batch_ids else 0
        if seq_width <= 0:
            raise EmbeddingError("Preprocessed batch sequence width must be positive")
        if seq_width > caps.max_sequence_length:
            raise EmbeddingError(
                "Preprocessed padded sequence width exceeds model max_sequence_length"
            )

        token_type_tensor = features.get("token_type_ids")
        if token_type_tensor is not None:
            try:
                tt_rows = token_type_tensor.tolist()
                if len(tt_rows) != len(texts) or any(
                    len(r) != seq_width for r in tt_rows
                ):
                    raise EmbeddingError(
                        "Preprocessed token_type_ids matrix dimensions mismatched "
                        "input_ids"
                    )
            except EmbeddingError:
                raise
            except Exception:
                raise EmbeddingError(
                    "Preprocessed token_type_ids exposed invalid matrix structure"
                ) from None

        for text, expected_count, ids_row, mask_row in zip(
            texts, expected_input_counts, batch_ids, batch_masks, strict=True
        ):
            if len(ids_row) != seq_width or len(mask_row) != seq_width:
                raise EmbeddingError(
                    "Preprocessed input_ids and attention_mask widths were not uniform"
                )
            active_len = _validate_contiguous_attention_mask(mask_row)
            unpadded_ids = ids_row[:active_len]
            padded_ids = ids_row[active_len:]

            if any(
                isinstance(tid, bool) or not isinstance(tid, int) or tid < 0
                for tid in unpadded_ids
            ):
                raise EmbeddingError(
                    "Preprocessed input_ids contained invalid token identifier"
                )

            if padded_ids:
                expected_pad_id = caps.pad_token_id
                if expected_pad_id is None:
                    raise EmbeddingError(
                        "Padded batch requires a valid non-negative tokenizer "
                        "pad_token_id"
                    )
                if any(
                    isinstance(pid, bool)
                    or not isinstance(pid, int)
                    or pid != expected_pad_id
                    for pid in padded_ids
                ):
                    raise EmbeddingError(
                        "Preprocessed padding positions contained mismatched or "
                        "invalid pad_token_id"
                    )

            if active_len > caps.max_sequence_length:
                raise EmbeddingError(
                    "Preprocessed input sequence exceeds model max_sequence_length"
                )
            if active_len != expected_count:
                raise EmbeddingError(
                    "Live model token count disagreed with Phase 2E recorded "
                    "input_token_count"
                )

            try:
                direct = tok(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                    padding=False,
                )
                direct_ids = list(direct["input_ids"])
            except Exception:
                raise EmbeddingError(
                    "Direct untruncated tokenizer verification failed"
                ) from None

            if unpadded_ids != direct_ids:
                raise EmbeddingError(
                    "SentenceTransformer preprocess token IDs drifted from direct "
                    "untruncated tokenization"
                )

            if ref_tok is not None:
                try:
                    ref_enc = ref_tok.encode_with_offsets(text, add_special_tokens=True)
                except Exception:
                    raise EmbeddingError(
                        "Compatible Phase 2E reference tokenizer check failed"
                    ) from None
                if tuple(unpadded_ids) != ref_enc.input_ids:
                    raise EmbeddingError(
                        "Model preprocessing token IDs mismatched compatible Phase 2E "
                        "tokenizer sequence"
                    )

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        """Encode inputs on CPU using the verified preprocessing configuration."""
        if not texts:
            return ()
        model, _ = self._ensure_loaded()
        try:
            import torch
        except Exception:
            raise EmbeddingError(
                "PyTorch runtime unavailable during embedding"
            ) from None

        try:
            with self._lock:
                model.eval()
                with torch.inference_mode():
                    raw = model.encode(
                        list(texts),
                        prompt=None,
                        prompt_name=None,
                        batch_size=batch_size,
                        show_progress_bar=False,
                        output_value="sentence_embedding",
                        precision="float32",
                        convert_to_numpy=True,
                        convert_to_tensor=False,
                        device="cpu",
                        normalize_embeddings=False,
                        processing_kwargs=_verified_processing_kwargs_copy(),
                    )
        except Exception:
            raise EmbeddingError("SentenceTransformer batch inference failed") from None

        self.last_observed_output_dtype = _extract_raw_output_dtype(raw)
        try:
            raw_rows = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        except Exception:
            raise EmbeddingError(
                "Embedding output could not be converted cleanly"
            ) from None
        return raw_rows


def _validate_runtime_versions_match(
    *,
    label_a: str,
    transformers_a: str | None,
    tokenizers_a: str | None,
    label_b: str,
    transformers_b: str | None,
    tokenizers_b: str | None,
) -> None:
    if (
        transformers_a is not None
        and transformers_b is not None
        and transformers_a != transformers_b
    ):
        raise EmbeddingError(
            f"{label_a} and {label_b} transformers runtime versions mismatched"
        )
    if (
        tokenizers_a is not None
        and tokenizers_b is not None
        and tokenizers_a != tokenizers_b
    ):
        raise EmbeddingError(
            f"{label_a} and {label_b} tokenizers runtime versions mismatched"
        )


def _validate_reference_tokenizer_compatibility(
    reference_tokenizer: TokenizerAdapter,
    *,
    caps: EmbeddingCapabilities,
    expected_model_name: str,
    expected_max_seq: int,
    expected_special_count: int | None = None,
    expected_chunk_rev: str | None = None,
    chunk_transformers_ver: str | None = None,
    chunk_tokenizers_ver: str | None = None,
) -> TokenizerCapabilities:
    try:
        raw_ref_caps = reference_tokenizer.inspect_capabilities()
        ref_caps = (
            raw_ref_caps
            if isinstance(raw_ref_caps, TokenizerCapabilities)
            else TokenizerCapabilities.model_validate(raw_ref_caps)
        )
    except Exception:
        raise EmbeddingError(
            "Supplied reference_tokenizer failed capability inspection"
        ) from None

    if ref_caps.model_name != expected_model_name:
        raise EmbeddingError(
            "Reference tokenizer model_name mismatched embedding backend"
        )
    if ref_caps.effective_max_sequence_length != expected_max_seq:
        raise EmbeddingError(
            "Reference tokenizer max_sequence_length mismatched embedding backend"
        )
    if (
        expected_special_count is not None
        and ref_caps.special_token_count != expected_special_count
    ):
        raise EmbeddingError(
            "Reference tokenizer special_token_count mismatched Phase 2E configuration"
        )

    revs = [
        rev
        for rev in (
            expected_chunk_rev,
            caps.resolved_revision,
            ref_caps.resolved_revision,
        )
        if rev is not None
    ]
    if revs and (
        caps.resolved_revision != ref_caps.resolved_revision
        or (
            expected_chunk_rev is not None
            and expected_chunk_rev != ref_caps.resolved_revision
        )
        or ref_caps.resolved_revision is None
    ):
        raise EmbeddingError(
            "Reference tokenizer revision mismatched Phase 2E/2F model revision"
        )

    _validate_runtime_versions_match(
        label_a="Reference tokenizer",
        transformers_a=ref_caps.transformers_version,
        tokenizers_a=ref_caps.tokenizers_version,
        label_b="Embedding backend",
        transformers_b=caps.transformers_version,
        tokenizers_b=caps.tokenizers_version,
    )
    if chunk_transformers_ver is not None or chunk_tokenizers_ver is not None:
        _validate_runtime_versions_match(
            label_a="Phase 2E chunking",
            transformers_a=chunk_transformers_ver,
            tokenizers_a=chunk_tokenizers_ver,
            label_b="Reference tokenizer",
            transformers_b=ref_caps.transformers_version,
            tokenizers_b=ref_caps.tokenizers_version,
        )
    return ref_caps


def _validate_backend_capabilities(
    raw_caps: Any,
    *,
    chunked: ChunkedDocument,
    settings: Settings,
) -> EmbeddingCapabilities:
    try:
        caps = (
            raw_caps
            if isinstance(raw_caps, EmbeddingCapabilities)
            else EmbeddingCapabilities.model_validate(raw_caps)
        )
    except Exception:
        raise EmbeddingError(
            "Embedding backend returned invalid capability metadata"
        ) from None

    if caps.model_name != settings.embedding_model_name:
        raise EmbeddingError(
            "Embedding backend model identity mismatched Settings.embedding_model_name"
        )
    if caps.model_name != chunked.chunking_config.tokenizer_model_name:
        raise EmbeddingError(
            "Embedding backend model identity mismatched Phase 2E tokenizer identity"
        )
    if caps.device != settings.embedding_device or caps.device != "cpu":
        raise EmbeddingError("Embedding backend must execute on CPU only")
    if caps.embedding_dimension != settings.embedding_dimension:
        raise EmbeddingError(
            "Embedding backend dimension mismatched configured embedding_dimension"
        )
    if caps.model_name == MINILM_MODEL_NAME:
        if caps.embedding_dimension != _MINILM_EMBEDDING_DIMENSION:
            raise EmbeddingError("MiniLM backend must produce 384-dimensional vectors")
        if caps.max_sequence_length > MINILM_MAX_SEQUENCE_LENGTH:
            raise EmbeddingError(
                "MiniLM backend max_sequence_length must not exceed 256 tokens"
            )
    if caps.max_sequence_length != chunked.chunking_config.max_sequence_length:
        raise EmbeddingError(
            "Embedding backend max_sequence_length mismatched Phase 2E "
            "chunking_config.max_sequence_length"
        )
    if not caps.tokenizer_is_fast:
        raise EmbeddingError("Embedding backend must use a fast Rust tokenizer")
    if caps.default_prompt_name is not None:
        raise EmbeddingError(
            "Embedding backend defines an unexpected automatic default_prompt_name"
        )

    tok_rev = chunked.chunking_config.tokenizer_revision
    emb_rev = caps.resolved_revision
    if (tok_rev is not None or emb_rev is not None) and (
        tok_rev is None or emb_rev is None or tok_rev != emb_rev
    ):
        raise EmbeddingError(
            "Phase 2E tokenizer revision and Phase 2F model revision must match "
            "when either is known"
        )

    _validate_runtime_versions_match(
        label_a="Phase 2E chunking",
        transformers_a=chunked.chunking_config.transformers_version,
        tokenizers_a=chunked.chunking_config.tokenizers_version,
        label_b="Phase 2F embedding backend",
        transformers_b=caps.transformers_version,
        tokenizers_b=caps.tokenizers_version,
    )

    return caps


def _normalize_and_validate_vector(
    raw_vec: Any,
    *,
    expected_dim: int,
    min_norm: float,
    tolerance: float,
) -> tuple[float, ...]:
    if isinstance(raw_vec, (str, bytes)) or not isinstance(raw_vec, Sequence):
        raise EmbeddingError("Embedding backend returned non-sequence vector row")
    if len(raw_vec) != expected_dim:
        raise EmbeddingError(
            "Embedding vector dimension did not match configured embedding_dimension"
        )

    coords: list[float] = []
    for item in raw_vec:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise EmbeddingError(
                "Embedding vector contains invalid non-numeric coordinate"
            )
        as_float = float(item)
        if not math.isfinite(as_float):
            raise EmbeddingError("Embedding vector contains NaN or infinite coordinate")
        coords.append(as_float)

    pre_norm = math.hypot(*coords)
    if not math.isfinite(pre_norm) or pre_norm < min_norm:
        raise EmbeddingError(
            "Embedding vector has zero, sub-minimum, or non-finite L2 norm"
        )

    normalized = tuple(c / pre_norm for c in coords)
    if not all(math.isfinite(c) for c in normalized):
        raise EmbeddingError("Normalized embedding vector contains non-finite value")

    post_norm = math.hypot(*normalized)
    if not math.isfinite(post_norm) or abs(post_norm - 1.0) > tolerance:
        raise EmbeddingError(
            "Normalized embedding vector failed unit-norm tolerance check"
        )

    return normalized


def embed_chunked_document(
    chunked: ChunkedDocument,
    *,
    settings: Settings,
    backend: EmbeddingBackend | None = None,
    allow_download: bool = False,
    reference_tokenizer: TokenizerAdapter | None = None,
) -> EmbeddedDocument:
    """Validate compatibility and generate L2-normalized CPU embeddings in batches."""
    if not isinstance(chunked, ChunkedDocument):
        raise TypeError("chunked must be a ChunkedDocument instance")
    if not isinstance(settings, Settings):
        raise TypeError("settings must be a Settings instance")

    start_time = time.monotonic()
    selected_backend: EmbeddingBackend = (
        backend
        if backend is not None
        else SentenceTransformerEmbedder(
            model_name=settings.embedding_model_name,
            allow_download=allow_download,
        )
    )

    try:
        raw_caps = selected_backend.inspect_capabilities()
    except EmbeddingModelCacheMissError:
        raise
    except Exception:
        raise EmbeddingError("Embedding backend capability inspection failed") from None

    caps = _validate_backend_capabilities(raw_caps, chunked=chunked, settings=settings)

    if reference_tokenizer is not None:
        _validate_reference_tokenizer_compatibility(
            reference_tokenizer,
            caps=caps,
            expected_model_name=chunked.chunking_config.tokenizer_model_name,
            expected_max_seq=chunked.chunking_config.max_sequence_length,
            expected_special_count=chunked.chunking_config.special_token_count,
            expected_chunk_rev=chunked.chunking_config.tokenizer_revision,
            chunk_transformers_ver=chunked.chunking_config.transformers_version,
            chunk_tokenizers_ver=chunked.chunking_config.tokenizers_version,
        )

    # Construct exact Phase 2E embedding inputs without unintended additional prompts.
    prefix = chunked.chunking_config.input_prefix
    exact_inputs = [f"{prefix}{chunk.text}" for chunk in chunked.chunks]
    expected_counts = [chunk.input_token_count for chunk in chunked.chunks]
    batch_size = settings.embedding_batch_size

    # Pre-flight batched verification BEFORE invoking any inference call.
    for start_idx in range(0, len(exact_inputs), batch_size):
        batch_texts = exact_inputs[start_idx : start_idx + batch_size]
        batch_counts = expected_counts[start_idx : start_idx + batch_size]
        try:
            selected_backend.verify_preprocessed_batch(
                batch_texts,
                expected_input_counts=batch_counts,
                reference_tokenizer=reference_tokenizer,
            )
        except Exception:
            raise EmbeddingError(
                "Pre-flight embedding preprocessing verification failed before "
                "inference"
            ) from None

    min_norm = _DEFAULT_MIN_VECTOR_NORM
    tolerance = _DEFAULT_NORMALIZATION_TOLERANCE
    all_vectors: list[tuple[float, ...]] = []
    observed_dtypes: set[str] = set()

    for start_idx in range(0, len(exact_inputs), batch_size):
        batch_texts = exact_inputs[start_idx : start_idx + batch_size]
        try:
            raw_batch = selected_backend.embed_batch(
                batch_texts,
                batch_size=len(batch_texts),
            )
        except Exception:
            raise EmbeddingError("Embedding backend batch execution failed") from None

        if isinstance(raw_batch, (str, bytes)) or not isinstance(raw_batch, Sequence):
            raise EmbeddingError("Embedding backend returned invalid batch container")
        if len(raw_batch) != len(batch_texts):
            raise EmbeddingError(
                "Embedding backend batch output length mismatched input batch size"
            )

        backend_dtype = getattr(selected_backend, "last_observed_output_dtype", None)
        batch_dtype = (
            backend_dtype
            if isinstance(backend_dtype, str) and backend_dtype.strip()
            else _extract_raw_output_dtype(raw_batch)
        )
        if batch_dtype is not None:
            observed_dtypes.add(batch_dtype)

        for raw_vec in raw_batch:
            normalized_vec = _normalize_and_validate_vector(
                raw_vec,
                expected_dim=caps.embedding_dimension,
                min_norm=min_norm,
                tolerance=tolerance,
            )
            all_vectors.append(normalized_vec)

    if len(all_vectors) != len(chunked.chunks):
        raise EmbeddingError("Total embedded vector count mismatched document chunks")

    if len(observed_dtypes) == 1:
        observed_output_dtype: str | None = next(iter(observed_dtypes))
    elif len(observed_dtypes) > 1:
        observed_output_dtype = "mixed:" + ",".join(sorted(observed_dtypes))
    else:
        observed_output_dtype = None

    try:
        embedding_config = EmbeddingConfigSnapshot(
            model_name=caps.model_name,
            model_revision=caps.resolved_revision,
            revision_verified=caps.revision_verified,
            embedding_dimension=caps.embedding_dimension,
            max_sequence_length=caps.max_sequence_length,
            device=caps.device,
            batch_size=batch_size,
            normalization="l2",
            normalization_algorithm_version=_NORMALIZATION_ALGORITHM_VERSION,
            normalization_tolerance=tolerance,
            min_vector_norm=min_norm,
            has_architectural_normalize=caps.has_architectural_normalize,
            parameter_dtype=caps.parameter_dtype,
            requested_output_precision="float32",
            observed_output_dtype=observed_output_dtype,
            sentence_transformers_version=caps.sentence_transformers_version,
            torch_version=caps.torch_version,
            transformers_version=caps.transformers_version,
            tokenizers_version=caps.tokenizers_version,
        )
        embedded_chunks = tuple(
            EmbeddedChunk(chunk=chunk, embedding=vec)
            for chunk, vec in zip(chunked.chunks, all_vectors, strict=True)
        )
        embedded_doc = EmbeddedDocument(
            document_id=chunked.document_id,
            provenance=chunked.provenance,
            file_type=chunked.file_type,
            content_hash_sha256=chunked.content_hash_sha256,
            file_size_bytes=chunked.file_size_bytes,
            parser_name=chunked.parser_name,
            sdk_version=chunked.sdk_version,
            requested_parser_version=chunked.requested_parser_version,
            actual_parser_version=chunked.actual_parser_version,
            parsing_config=chunked.parsing_config,
            chunking_config=chunked.chunking_config,
            embedding_config=embedding_config,
            chunks=embedded_chunks,
        )
    except Exception:
        raise EmbeddingError(
            "EmbeddedDocument construction failed invariant validation"
        ) from None

    duration_ms = round((time.monotonic() - start_time) * 1000.0, 2)
    logger.info(
        "document_embedded",
        document_id=embedded_doc.document_id,
        chunk_count=len(embedded_doc.chunks),
        batch_size=batch_size,
        embedding_dimension=embedding_config.embedding_dimension,
        duration_ms=duration_ms,
        content_hash_prefix=embedded_doc.content_hash_sha256[:12],
    )
    return embedded_doc
