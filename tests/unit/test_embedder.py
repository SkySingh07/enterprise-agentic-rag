"""Offline unit tests for Phase 2F embedding contracts, verification, and inference."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import socket
import traceback
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from config.settings import Settings
from src.ingestion.embedder import (
    EmbeddingCapabilities,
    SentenceTransformerEmbedder,
    embed_chunked_document,
)
from src.ingestion.models import (
    ChunkedDocument,
    ChunkingConfigSnapshot,
    DocumentChunk,
    EmbeddedChunk,
    EmbeddedDocument,
    EmbeddingConfigSnapshot,
    EmbeddingError,
    EmbeddingModelCacheMissError,
    ManifestEntry,
    ParsingConfigSnapshot,
)
from src.ingestion.tokenizer import (
    MINILM_MODEL_NAME,
    TokenizerAdapter,
    TokenizerCapabilities,
    TokenizerEncoding,
)
from src.logging import configure_logging


def _unit_vec(
    dim: int = 384, hot_idx: int = 0, scale: float = 1.0
) -> tuple[float, ...]:
    vals = [0.0] * dim
    vals[hot_idx % dim] = scale
    return tuple(vals)


def _sample_chunked_doc(
    *,
    num_chunks: int = 1,
    file_type: str = "md",
    parser_name: str = "local_text",
    model_name: str = MINILM_MODEL_NAME,
    tokenizer_revision: str | None = None,
    max_sequence_length: int = 256,
    input_prefix: str = "",
) -> ChunkedDocument:
    digest = hashlib.sha256(b"chunked-doc-bytes").hexdigest()
    is_pdf = parser_name == "llamaparse"
    entry = ManifestEntry(
        document_id="intel-spec" if is_pdf else "k8s-services",
        domain="intel" if is_pdf else "kubernetes",
        title="Sample Specification",
        source_url="https://kubernetes.io/docs/concepts/services-networking/service/",
        relative_path="intel/spec.pdf" if is_pdf else f"kubernetes/svc.{file_type}",
    )
    parsing_cfg = (
        ParsingConfigSnapshot(
            parser_name="llamaparse",
            llamaparse_tier="cost_effective",
            llamaparse_version="2026-11-19",
        )
        if is_pdf
        else ParsingConfigSnapshot(parser_name="local_text", encoding="utf-8")
    )
    chunking_cfg = ChunkingConfigSnapshot(
        tokenizer_model_name=model_name,
        tokenizer_revision=tokenizer_revision,
        transformers_version="5.24.1",
        tokenizers_version="0.23.3",
        chunk_size_tokens=220,
        chunk_overlap_tokens=30,
        max_sequence_length=max_sequence_length,
        special_token_count=2,
        input_prefix=input_prefix,
        prefix_token_count=1 if input_prefix else 0,
    )
    chunks: list[DocumentChunk] = []
    for i in range(num_chunks):
        text = f"chunk payload text {i:03d}"
        # Keep page numbers strictly advancing with a blank-page gap (1, 3) on PDFs.
        page_num = (i * 2 + 1) if is_pdf else None
        chunks.append(
            DocumentChunk(
                document_id=entry.document_id,
                provenance=entry,
                content_hash_sha256=digest,
                chunk_index=i,
                segment_index=i,
                page_number=page_num,
                char_start=0,
                char_end=len(text),
                text=text,
                payload_token_count=4,
                input_token_count=6 + (1 if input_prefix else 0),
            )
        )
    return ChunkedDocument(
        document_id=entry.document_id,
        provenance=entry,
        file_type="pdf" if is_pdf else file_type,  # type: ignore[arg-type]
        content_hash_sha256=digest,
        file_size_bytes=512,
        parser_name=parser_name,  # type: ignore[arg-type]
        sdk_version="2.20.0" if is_pdf else None,
        requested_parser_version="2026-11-19" if is_pdf else None,
        actual_parser_version=None if is_pdf else "1.0",
        parsing_config=parsing_cfg,
        chunking_config=chunking_cfg,
        chunks=tuple(chunks),
    )


class _FakeEmbeddingBackend:
    """Deterministic fake EmbeddingBackend for offline batch and error testing."""

    def __init__(
        self,
        *,
        model_name: str = MINILM_MODEL_NAME,
        resolved_revision: str | None = None,
        revision_verified: bool = False,
        embedding_dimension: int = 384,
        max_sequence_length: int = 256,
        device: str = "cpu",
        tokenizer_is_fast: bool = True,
        pad_token_id: int | None = 0,
        default_prompt_name: str | None = None,
        has_architectural_normalize: bool = False,
        parameter_dtype: str | None = "float32",
        transformers_version: str | None = "5.24.1",
        tokenizers_version: str | None = "0.23.3",
        last_observed_output_dtype: str | None = "float32",
        verify_fn: Callable[..., None] | None = None,
        embed_fn: Callable[[Sequence[str], int], Sequence[Sequence[float]]]
        | None = None,
    ) -> None:
        self.model_name = model_name
        self._resolved_revision = resolved_revision
        self._revision_verified = revision_verified
        self._embedding_dimension = embedding_dimension
        self._max_sequence_length = max_sequence_length
        self._device = device
        self._tokenizer_is_fast = tokenizer_is_fast
        self._pad_token_id = pad_token_id
        self._default_prompt_name = default_prompt_name
        self._has_architectural_normalize = has_architectural_normalize
        self._parameter_dtype = parameter_dtype
        self._transformers_version = transformers_version
        self._tokenizers_version = tokenizers_version
        self.last_observed_output_dtype = last_observed_output_dtype
        self._verify_fn = verify_fn
        self._embed_fn = embed_fn
        self.inspect_calls = 0
        self.verify_calls: list[list[str]] = []
        self.embed_calls: list[tuple[list[str], int]] = []

    def inspect_capabilities(self) -> EmbeddingCapabilities:
        self.inspect_calls += 1
        return EmbeddingCapabilities(
            model_name=self.model_name,
            resolved_revision=self._resolved_revision,
            revision_verified=self._revision_verified,
            embedding_dimension=self._embedding_dimension,
            max_sequence_length=self._max_sequence_length,
            device=self._device,  # type: ignore[arg-type]
            tokenizer_is_fast=self._tokenizer_is_fast,
            pad_token_id=self._pad_token_id,
            default_prompt_name=self._default_prompt_name,
            do_lower_case=True,
            has_architectural_normalize=self._has_architectural_normalize,
            parameter_dtype=self._parameter_dtype,
            sentence_transformers_version="6.3.0",
            torch_version="2.15.0+cpu",
            transformers_version=self._transformers_version,
            tokenizers_version=self._tokenizers_version,
        )

    def verify_preprocessed_batch(
        self,
        texts: Sequence[str],
        *,
        expected_input_counts: Sequence[int],
        reference_tokenizer: TokenizerAdapter | None = None,
    ) -> None:
        self.verify_calls.append(list(texts))
        if self._verify_fn is not None:
            self._verify_fn(
                texts,
                expected_input_counts=expected_input_counts,
                reference_tokenizer=reference_tokenizer,
            )

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> Sequence[Sequence[float]]:
        self.embed_calls.append((list(texts), batch_size))
        if self._embed_fn is not None:
            return self._embed_fn(texts, batch_size)
        return [
            _unit_vec(self._embedding_dimension, hot_idx=idx, scale=3.0)
            for idx, _ in enumerate(texts)
        ]


def _build_snapshot_dir(
    root: Path,
    *,
    hidden_size: int = 384,
    max_seq_length: int = 256,
    include_normalize_module: bool = True,
    missing_file: str | None = None,
    malformed_file: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    modules = [
        {
            "idx": 0,
            "name": "0",
            "path": "",
            "type": "sentence_transformers.models.Transformer",
        },
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        },
    ]
    if include_normalize_module:
        modules.append(
            {
                "idx": 2,
                "name": "2",
                "path": "2_Normalize",
                "type": "sentence_transformers.models.Normalize",
            }
        )
    files: dict[str, Any] = {
        "modules.json": modules,
        "config.json": {"model_type": "bert", "hidden_size": hidden_size},
        "sentence_bert_config.json": {
            "max_seq_length": max_seq_length,
            "do_lower_case": True,
        },
        "tokenizer_config.json": {"do_lower_case": True},
        "tokenizer.json": {"version": "1.0"},
        "1_Pooling/config.json": {"word_embedding_dimension": hidden_size},
    }
    if include_normalize_module:
        (root / "2_Normalize").mkdir(parents=True, exist_ok=True)

    for rel, content in files.items():
        if rel == missing_file:
            continue
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel == malformed_file:
            target.write_text("{corrupt-json", encoding="utf-8")
        else:
            target.write_text(json.dumps(content), encoding="utf-8")

    if missing_file != "weights":
        (root / "model.safetensors").write_bytes(b"stub-weights")
    return root


def test_embedding_models_immutability_strict_types_and_provenance() -> None:
    """Embedded models enforce immutability, strict types, tolerances, and UTC."""
    chunked = _sample_chunked_doc(
        num_chunks=2,
        file_type="pdf",
        parser_name="llamaparse",
        tokenizer_revision="a" * 40,
    )
    e_cfg = EmbeddingConfigSnapshot(
        model_name=MINILM_MODEL_NAME,
        model_revision="a" * 40,
        revision_verified=True,
        embedding_dimension=384,
        max_sequence_length=256,
        batch_size=32,
        has_architectural_normalize=True,
    )
    ec0 = EmbeddedChunk(chunk=chunked.chunks[0], embedding=_unit_vec(384, 0, 1.0))
    ec1 = EmbeddedChunk(chunk=chunked.chunks[1], embedding=_unit_vec(384, 1, 1.0))

    plus_five = timezone(timedelta(hours=5, minutes=30))
    embedded = EmbeddedDocument(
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
        embedding_config=e_cfg,
        chunks=(ec0, ec1),
        embedded_at=datetime(2026, 11, 25, 17, 30, 0, tzinfo=plus_five),
    )
    assert embedded.embedded_at.tzinfo == UTC
    assert embedded.embedded_at.hour == 12
    assert embedded.chunks[0].chunk.page_number == 1
    assert embedded.chunks[1].chunk.page_number == 3

    with pytest.raises(ValidationError):
        embedded.chunks = ()  # type: ignore[misc]

    # Reject invalid numeric/bool/NaN/Inf types in snapshot and EmbeddedChunk.
    for bad_tol in (True, "0.0001", math.nan, math.inf, -1e-5, 0.0, 0.5):
        with pytest.raises(ValidationError):
            EmbeddingConfigSnapshot(
                model_name=MINILM_MODEL_NAME,
                embedding_dimension=384,
                max_sequence_length=256,
                batch_size=32,
                normalization_tolerance=bad_tol,  # type: ignore[arg-type]
            )

    for bad_dim in ("384", 384.0, True):
        with pytest.raises(ValidationError):
            EmbeddingConfigSnapshot(
                model_name=MINILM_MODEL_NAME,
                embedding_dimension=bad_dim,  # type: ignore[arg-type]
                max_sequence_length=256,
                batch_size=32,
            )

    for bad_coord in ("0.5", True, math.nan, math.inf, -math.inf):
        bad_vec = [bad_coord] + [0.0] * 383
        with pytest.raises(ValidationError):
            EmbeddedChunk(chunk=chunked.chunks[0], embedding=bad_vec)  # type: ignore[arg-type]

    # Reject invalid verified revision hashes on both capabilities and config.
    for bad_rev in (None, "main", "A" * 40, "abc123", "g" * 40):
        with pytest.raises(ValidationError):
            EmbeddingConfigSnapshot(
                model_name=MINILM_MODEL_NAME,
                model_revision=bad_rev,
                revision_verified=True,
                embedding_dimension=384,
                max_sequence_length=256,
                batch_size=32,
            )
        with pytest.raises(ValidationError):
            EmbeddingCapabilities(
                model_name=MINILM_MODEL_NAME,
                resolved_revision=bad_rev,
                revision_verified=True,
                embedding_dimension=384,
                max_sequence_length=256,
                tokenizer_is_fast=True,
            )

    # Zero vector rejected in EmbeddedChunk.
    with pytest.raises(ValidationError):
        EmbeddedChunk(chunk=chunked.chunks[0], embedding=[0.0] * 384)

    # Unnormalized vector rejected by EmbeddedDocument tolerance check.
    unnorm = EmbeddedChunk(chunk=chunked.chunks[0], embedding=_unit_vec(384, 0, 2.0))
    with pytest.raises(ValidationError, match="tolerance"):
        EmbeddedDocument(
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
            embedding_config=e_cfg,
            chunks=(unnorm,),
        )

    # Rejects naive timestamp.
    with pytest.raises(ValidationError):
        EmbeddedDocument(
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
            embedding_config=e_cfg,
            chunks=(ec0, ec1),
            embedded_at=datetime(2026, 11, 25, 17, 0, 0),
        )


def test_embed_chunked_document_batching_order_and_extreme_normalization() -> None:
    """embed_chunked_document batches cleanly, preserves order, and uses hypot."""
    chunked = _sample_chunked_doc(num_chunks=5, input_prefix="passage: ")
    settings = Settings(embedding_batch_size=2)

    # First two batches return unnormalized vectors; batch 3 uses 1e200 scale
    # (which would overflow naive sum-of-squares yet normalizes stably via math.hypot).
    batch_counter = 0

    def _custom_embed(texts: Sequence[str], _bs: int) -> list[tuple[float, ...]]:
        nonlocal batch_counter
        batch_counter += 1
        out: list[tuple[float, ...]] = []
        for idx, _t in enumerate(texts):
            if batch_counter == 3:
                out.append(_unit_vec(384, hot_idx=idx, scale=1e200))
            else:
                # 3, 4 -> norm 5.0
                vec = [0.0] * 384
                vec[idx] = 3.0
                vec[idx + 10] = 4.0
                out.append(tuple(vec))
        return out

    backend = _FakeEmbeddingBackend(
        embed_fn=_custom_embed,
        has_architectural_normalize=True,
    )
    embedded = embed_chunked_document(chunked, settings=settings, backend=backend)

    assert backend.inspect_calls == 1
    assert len(backend.verify_calls) == 3
    assert [len(b) for b in backend.verify_calls] == [2, 2, 1]
    assert [len(b[0]) for b in backend.embed_calls] == [2, 2, 1]
    # Exact input construction input_prefix + chunk.text verified.
    assert backend.embed_calls[0][0][0] == "passage: chunk payload text 000"
    assert embedded.embedding_config.has_architectural_normalize is True
    assert embedded.embedding_config.normalization == "l2"
    assert embedded.embedding_config.normalization_algorithm_version == "l2-hypot-v1"
    assert len(embedded.chunks) == 5

    for idx, ec in enumerate(embedded.chunks):
        assert ec.chunk == chunked.chunks[idx]
        assert ec.chunk.chunk_index == idx
        assert len(ec.embedding) == 384
        norm = math.hypot(*ec.embedding)
        assert abs(norm - 1.0) <= 1e-4

    # Small valid finite scale (1e-6) succeeds, while sub-minimum 1e-20 raises.
    chunked_1 = _sample_chunked_doc(num_chunks=1)
    ok_small = _FakeEmbeddingBackend(
        embed_fn=lambda _t, _b: [_unit_vec(384, hot_idx=0, scale=1e-6)]
    )
    res_small = embed_chunked_document(chunked_1, settings=settings, backend=ok_small)
    assert math.isclose(res_small.chunks[0].embedding[0], 1.0, abs_tol=1e-6)

    too_small = _FakeEmbeddingBackend(
        embed_fn=lambda _t, _b: [_unit_vec(384, hot_idx=0, scale=1e-20)]
    )
    with pytest.raises(EmbeddingError, match="norm"):
        embed_chunked_document(chunked_1, settings=settings, backend=too_small)


@pytest.mark.parametrize(
    "bad_vector_fn",
    [
        lambda _t, _b: [(0.1,) * 383],  # wrong dim 383
        lambda _t, _b: [(0.1,) * 385],  # wrong dim 385
        lambda _t, _b: [(math.nan,) + (0.0,) * 383],  # NaN
        lambda _t, _b: [(math.inf,) + (0.0,) * 383],  # inf
        lambda _t, _b: [(0.0,) * 384],  # zero vector
        lambda _t, _b: [(True,) + (0.0,) * 383],  # bool coordinate
        lambda _t, _b: [("0.5",) + (0.0,) * 383],  # str coordinate
        lambda _t, _b: "not-a-sequence-of-vectors",  # malformed container
        lambda _t, _b: [_unit_vec(), _unit_vec()],  # wrong batch length for 1 input
    ],
)
def test_embed_chunked_document_rejects_malformed_or_invalid_vectors(
    bad_vector_fn: Callable[..., Any],
) -> None:
    """Malformed containers, wrong dims, NaN/Inf, bool/str, and zeros fail cleanly."""
    chunked = _sample_chunked_doc(num_chunks=1)
    settings = Settings(embedding_batch_size=32)
    backend = _FakeEmbeddingBackend(embed_fn=bad_vector_fn)
    with pytest.raises(EmbeddingError):
        embed_chunked_document(chunked, settings=settings, backend=backend)


def test_embed_chunked_document_partial_batch_and_compatibility_guards() -> None:
    """Partial batch failures return nothing; compatibility checks run pre-inference."""
    chunked = _sample_chunked_doc(num_chunks=5, tokenizer_revision="a" * 40)
    settings = Settings(embedding_batch_size=2)

    # Partial batch failure on batch 2 raises cleanly.
    call_num = 0

    def _fail_batch_two(texts: Sequence[str], _bs: int) -> list[tuple[float, ...]]:
        nonlocal call_num
        call_num += 1
        if call_num == 2:
            raise RuntimeError("cuda oom / unexpected batch 2 crash")
        return [_unit_vec() for _ in texts]

    backend_fail = _FakeEmbeddingBackend(
        resolved_revision="a" * 40,
        revision_verified=True,
        embed_fn=_fail_batch_two,
    )
    with pytest.raises(EmbeddingError):
        embed_chunked_document(chunked, settings=settings, backend=backend_fail)

    # Pre-flight compatibility guards run BEFORE any embed_batch invocation.
    incompat_backends = [
        _FakeEmbeddingBackend(
            model_name="other/model",
            resolved_revision="a" * 40,
            revision_verified=True,
        ),
        _FakeEmbeddingBackend(
            resolved_revision="b" * 40,  # revision mismatch
            revision_verified=True,
        ),
        _FakeEmbeddingBackend(
            resolved_revision=None,  # one-sided unknown revision rejected!
            revision_verified=False,
        ),
        _FakeEmbeddingBackend(
            resolved_revision="a" * 40,
            revision_verified=True,
            embedding_dimension=768,
        ),
        _FakeEmbeddingBackend(
            resolved_revision="a" * 40,
            revision_verified=True,
            max_sequence_length=512,  # MiniLM > 256 rejected!
        ),
        _FakeEmbeddingBackend(
            resolved_revision="a" * 40,
            revision_verified=True,
            default_prompt_name="query",  # unexpected default prompt!
        ),
        _FakeEmbeddingBackend(
            resolved_revision="a" * 40,
            revision_verified=True,
            tokenizer_is_fast=False,
        ),
    ]
    for bad_backend in incompat_backends:
        with pytest.raises(EmbeddingError):
            embed_chunked_document(chunked, settings=settings, backend=bad_backend)
        assert bad_backend.embed_calls == []

    # Pre-flight verification failure occurs BEFORE first embed_batch call.
    def _preflight_fail(*_a: Any, **_kw: Any) -> None:
        raise EmbeddingError("pre-flight truncation detected")

    preflight_bad = _FakeEmbeddingBackend(
        resolved_revision="a" * 40,
        revision_verified=True,
        verify_fn=_preflight_fail,
    )
    with pytest.raises(EmbeddingError):
        embed_chunked_document(chunked, settings=settings, backend=preflight_bad)
    assert preflight_bad.embed_calls == []


def test_sentence_transformer_embedder_loading_snapshots_and_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Embedder verifies snapshot integrity, preprocess, and CPU mode."""
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Unexpected network socket call")
        ),
    )

    # 1. Lazy initialization performs zero imports or weight loading on construction.
    lazy = SentenceTransformerEmbedder(model_name=MINILM_MODEL_NAME)
    assert lazy._model is None

    # 2. Missing local HF cache raises EmbeddingModelCacheMissError cleanly.
    import sentence_transformers
    import transformers.utils.hub as hub_mod
    from sentence_transformers.sentence_transformer.modules import Normalize

    commit_a = "a" * 40
    commit_b = "b" * 40

    with monkeypatch.context() as mp:
        mp.setattr(
            hub_mod,
            "resolve_revision",
            lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("not cached")),
        )
        with pytest.raises(EmbeddingModelCacheMissError):
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()

    # 3. Acquired snapshot missing required file / malformed JSON raises EmbeddingError
    # (distinct from EmbeddingModelCacheMissError).
    incomplete_dir = _build_snapshot_dir(
        tmp_path / "inc_hub" / "snapshots" / commit_a,
        missing_file="1_Pooling/config.json",
    )
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: str(incomplete_dir / "modules.json"),
        )
        with pytest.raises(EmbeddingError) as inc_exc:
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()
        assert not isinstance(inc_exc.value, EmbeddingModelCacheMissError)

    malformed_dir = _build_snapshot_dir(
        tmp_path / "mal_hub" / "snapshots" / commit_a, malformed_file="config.json"
    )
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: str(malformed_dir / "modules.json"),
        )
        with pytest.raises(EmbeddingError, match="malformed JSON"):
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()

    # 4. Real unpinned local directory rejected without flag, allowed with opt-in.
    local_snap = _build_snapshot_dir(tmp_path / "local_unpinned")
    with pytest.raises(EmbeddingError, match="allow_unpinned_local_model=True"):
        SentenceTransformerEmbedder(model_name=str(local_snap)).inspect_capabilities()

    # 5. Stubbed SentenceTransformer exercising real preprocess, inference_mode, eval,
    # single-instance reuse across batches, and Normalize module detection.
    snap_a = _build_snapshot_dir(
        tmp_path / "hub" / "models--minilm" / "snapshots" / commit_a,
        include_normalize_module=True,
    )

    class _FakeTok:
        is_fast = True
        pad_token_id = 0

        def __init__(self, tok_file: str) -> None:
            self.init_kwargs = {"tokenizer_file": tok_file, "do_lower_case": True}

        def __call__(self, text: str, **_kw: Any) -> dict[str, Any]:
            # Map text predictably: [CLS]=101, words=200+i, [SEP]=102
            words = text.split()
            ids = [101] + [200 + i for i in range(len(words))] + [102]
            return {"input_ids": ids}

    class _FakeNormalize(Normalize):
        pass

    class _FakeSTModel:
        init_calls: list[dict[str, Any]] = []
        encode_calls: list[dict[str, Any]] = []
        preprocess_calls: list[dict[str, Any]] = []

        def __init__(self, path: str, **kwargs: Any) -> None:
            type(self).init_calls.append({"path": path, **kwargs})
            self.default_prompt_name = None
            self.prompts: dict[str, str] = {}
            self.max_seq_length = 256
            self.tokenizer = _FakeTok(f"{path}/tokenizer.json")
            self._eval_called = False
            self._norm_mod = _FakeNormalize()
            self._next_ids_override: list[list[int]] | None = None
            self._next_mask_override: list[list[int]] | None = None

        def eval(self) -> None:
            self._eval_called = True

        def parameters(self) -> Any:
            return iter([torch.zeros(1, dtype=torch.float32)])

        def modules(self) -> Any:
            return iter([self._norm_mod])

        def get_embedding_dimension(self) -> int:
            return 384

        def preprocess(
            self,
            inputs: list[str],
            *,
            prompt: str | None = None,
            processing_kwargs: dict[str, Any] | None = None,
        ) -> dict[str, torch.Tensor]:
            type(self).preprocess_calls.append(
                {
                    "inputs": list(inputs),
                    "prompt": prompt,
                    "processing_kwargs": processing_kwargs,
                }
            )
            if (
                self._next_ids_override is not None
                and self._next_mask_override is not None
            ):
                return {
                    "input_ids": torch.tensor(
                        self._next_ids_override, dtype=torch.long
                    ),
                    "attention_mask": torch.tensor(
                        self._next_mask_override, dtype=torch.long
                    ),
                }
            rows = []
            for text in inputs:
                rows.append(self.tokenizer(text)["input_ids"])
            max_len = max(len(r) for r in rows)
            padded_ids = [r + [0] * (max_len - len(r)) for r in rows]
            masks = [[1] * len(r) + [0] * (max_len - len(r)) for r in rows]
            return {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

        def encode(self, inputs: list[str], **kwargs: Any) -> Any:
            assert self._eval_called is True
            assert torch.is_inference_mode_enabled() is True
            assert kwargs["normalize_embeddings"] is False
            assert kwargs["device"] == "cpu"
            assert kwargs["prompt"] is None
            assert kwargs["prompt_name"] is None
            assert kwargs["processing_kwargs"] == {"text": {"truncation": False}}
            type(self).encode_calls.append({"inputs": list(inputs), **kwargs})
            import numpy as np

            return np.tile(
                np.array(_unit_vec(384, 0, 2.0), dtype=np.float32), (len(inputs), 1)
            )

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: str(snap_a / "modules.json"),
        )
        mp.setattr(sentence_transformers, "SentenceTransformer", _FakeSTModel)

        # Build matching reference Phase 2E tokenizer stub.
        class _RefTok:
            model_name = MINILM_MODEL_NAME

            def inspect_capabilities(self) -> TokenizerCapabilities:
                return TokenizerCapabilities(
                    model_name=MINILM_MODEL_NAME,
                    resolved_revision=commit_a,
                    is_fast=True,
                    reported_model_max_length=512,
                    effective_max_sequence_length=256,
                    special_token_count=2,
                    supports_offset_mapping=True,
                )

            def encode_with_offsets(
                self, text: str, *, add_special_tokens: bool = False
            ) -> TokenizerEncoding:
                words = text.split()
                ids = (
                    tuple([101] + [200 + i for i in range(len(words))] + [102])
                    if add_special_tokens
                    else tuple(200 + i for i in range(len(words)))
                )
                return TokenizerEncoding(
                    input_ids=ids, offsets=tuple((0, 1) for _ in ids)
                )

            def count_input_tokens(
                self, text: str, *, add_special_tokens: bool = True
            ) -> int:
                return len(
                    self.encode_with_offsets(
                        text, add_special_tokens=add_special_tokens
                    ).input_ids
                )

        embedder = SentenceTransformerEmbedder(model_name=MINILM_MODEL_NAME)
        chunked_3 = _sample_chunked_doc(num_chunks=3, tokenizer_revision=commit_a)
        settings_bs2 = Settings(embedding_batch_size=2)
        embedded_st = embed_chunked_document(
            chunked_3,
            settings=settings_bs2,
            backend=embedder,
            reference_tokenizer=_RefTok(),
        )

        # Model loaded ONCE from snapshot dir snap_a, reused across 2 batches!
        assert len(_FakeSTModel.init_calls) == 1
        assert _FakeSTModel.init_calls[0]["path"] == str(snap_a)
        assert _FakeSTModel.init_calls[0]["device"] == "cpu"
        assert _FakeSTModel.init_calls[0]["local_files_only"] is True
        assert _FakeSTModel.init_calls[0]["trust_remote_code"] is False
        assert _FakeSTModel.init_calls[0]["token"] is False
        assert _FakeSTModel.init_calls[0]["backend"] == "torch"
        assert _FakeSTModel.init_calls[0]["model_kwargs"] == {"use_safetensors": True}
        assert len(_FakeSTModel.encode_calls) == 2
        assert _FakeSTModel.preprocess_calls[0]["processing_kwargs"] == {
            "text": {"truncation": False}
        }
        assert embedded_st.embedding_config.has_architectural_normalize is True
        assert embedded_st.embedding_config.revision_verified is True
        assert embedded_st.embedding_config.parameter_dtype == "float32"
        assert embedded_st.embedding_config.requested_output_precision == "float32"
        assert embedded_st.embedding_config.observed_output_dtype == "float32"

        # Equal token counts (len=6) with DIFFERENT token IDs (e.g. vocab drift).
        model_inst = embedder._model
        assert model_inst is not None
        model_inst._next_ids_override = [
            [101, 999, 201, 202, 203, 102],
            [101, 200, 201, 202, 203, 102],
        ]
        model_inst._next_mask_override = [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]
        with pytest.raises(EmbeddingError):
            embedder.verify_preprocessed_batch(
                ["chunk payload text 000", "chunk payload text 001"],
                expected_input_counts=[6, 6],
                reference_tokenizer=_RefTok(),
            )

        # Detect attention_mask active token after padding (interspersed 0).
        model_inst._next_ids_override = [[101, 200, 201, 202, 203, 102]]
        model_inst._next_mask_override = [[1, 0, 1, 1, 1, 1]]
        with pytest.raises(EmbeddingError, match="attention_mask"):
            embedder.verify_preprocessed_batch(
                ["chunk payload text 000"],
                expected_input_counts=[6],
                reference_tokenizer=_RefTok(),
            )

        # Detect actual truncation (active_len=5 != expected_count=6).
        model_inst._next_ids_override = [[101, 200, 201, 202, 102, 0]]
        model_inst._next_mask_override = [[1, 1, 1, 1, 1, 0]]
        with pytest.raises(EmbeddingError, match="disagreed"):
            embedder.verify_preprocessed_batch(
                ["chunk payload text 000"],
                expected_input_counts=[6],
                reference_tokenizer=_RefTok(),
            )

    # 6. Mixed model/tokenizer snapshot revisions rejected cleanly.
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: str(snap_a / "modules.json"),
        )

        class _MixedTokSTModel(_FakeSTModel):
            def __init__(self, path: str, **kwargs: Any) -> None:
                super().__init__(path, **kwargs)
                self.tokenizer = _FakeTok(f"/hf/snapshots/{commit_b}/tokenizer.json")

        mp.setattr(sentence_transformers, "SentenceTransformer", _MixedTokSTModel)
        with pytest.raises(EmbeddingError, match="mismatched model revision"):
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()


def test_embedder_sanitized_tracebacks_and_privacy_safe_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """External EmbeddingError tracebacks and logs redact sensitive payloads."""
    chunked = _sample_chunked_doc(
        num_chunks=1, input_prefix="SECRET_PREFIX_DO_NOT_LOG:"
    )

    class _ExplodingBackend(_FakeEmbeddingBackend):
        def inspect_capabilities(self) -> EmbeddingCapabilities:
            raise EmbeddingError("RAW_TEXT hf_secret_token_999 C:\\Users\\leak\\model")

    class _ExplodingVerify(_FakeEmbeddingBackend):
        def verify_preprocessed_batch(
            self,
            texts: Sequence[str],
            *,
            expected_input_counts: Sequence[int],
            reference_tokenizer: TokenizerAdapter | None = None,
        ) -> None:
            raise EmbeddingError("RAW_TEXT hf_secret_token_999 C:\\secret\\dir")

    class _ExplodingEmbed(_FakeEmbeddingBackend):
        def embed_batch(
            self, texts: Sequence[str], *, batch_size: int
        ) -> Sequence[Sequence[float]]:
            raise EmbeddingError("RAW_TEXT hf_secret_token_999 C:\\secret\\dir")

    settings = Settings()
    for bad in (_ExplodingBackend(), _ExplodingVerify(), _ExplodingEmbed()):
        with pytest.raises(EmbeddingError) as exc_info:
            embed_chunked_document(chunked, settings=settings, backend=bad)
        tb = "".join(traceback.format_exception(exc_info.value))
        assert "hf_secret_token_999" not in str(exc_info.value)
        assert "hf_secret_token_999" not in tb
        assert "RAW_TEXT" not in tb
        assert "Users\\leak" not in tb
        assert "C:\\secret" not in tb
        assert exc_info.value.__cause__ is None

    # Normal execution logs only safe operational metadata.
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)
    caplog.set_level(logging.INFO)
    embed_chunked_document(chunked, settings=settings, backend=_FakeEmbeddingBackend())

    joined = (
        log_stream.getvalue() + "\n" + "\n".join(r.getMessage() for r in caplog.records)
    )
    assert "document_embedded" in joined
    assert "chunk payload text" not in joined
    assert "SECRET_PREFIX_DO_NOT_LOG" not in joined
    assert "kubernetes.io" not in joined


def test_snapshot_verification_commit_paths_modules_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject missing commit dirs, unsafe modules.json paths/types, and escapes."""
    import sentence_transformers
    import transformers.utils.hub as hub_mod

    commit_a = "a" * 40
    # 1. Missing snapshot commit identity in cached_file path raises EmbeddingError.
    flat_dir = _build_snapshot_dir(tmp_path / "flat_unhashed_dir")
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: str(flat_dir / "modules.json"),
        )
        with pytest.raises(EmbeddingError, match="commit hash"):
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()

    # 2. Invalid/non-SHA resolved revision rejected cleanly.
    for bad_rev in ("main", "A" * 40, "deadbeef"):
        with monkeypatch.context() as mp:
            mp.setattr(hub_mod, "resolve_revision", lambda *_a, _r=bad_rev, **_kw: _r)
            with pytest.raises(EmbeddingError, match="commit SHA"):
                SentenceTransformerEmbedder(
                    model_name=MINILM_MODEL_NAME
                ).inspect_capabilities()

    # 3. Unsafe modules.json paths rejected.
    unsafe_paths = [
        "/etc/passwd",
        "C:sub",
        "C:\\sub",
        "..\\escape",
        "../escape",
        "1_Pooling/../escape",
        ".",
        "bad\x00path",
        "1_Pooling/",
    ]
    for idx, bad_path in enumerate(unsafe_paths):
        bad_snap = _build_snapshot_dir(tmp_path / f"unsafe_path_{idx}")
        (bad_snap / "modules.json").write_text(
            json.dumps(
                [
                    {
                        "idx": 0,
                        "name": "0",
                        "path": "",
                        "type": "sentence_transformers.models.Transformer",
                    },
                    {
                        "idx": 1,
                        "name": "1",
                        "path": bad_path,
                        "type": "sentence_transformers.models.Pooling",
                    },
                ]
            ),
            encoding="utf-8",
        )
        with pytest.raises(EmbeddingError):
            SentenceTransformerEmbedder(
                model_name=str(bad_snap), allow_unpinned_local_model=True
            ).inspect_capabilities()

    # 4. Unexpected custom module types and unexpected extra modules rejected.
    bad_type_configs: list[list[dict[str, Any]]] = [
        [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "custom_pkg.MaliciousTransformer",
            },
            {
                "idx": 1,
                "name": "1",
                "path": "1_Pooling",
                "type": "sentence_transformers.models.Pooling",
            },
        ],
        [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "sentence_transformers.models.Transformer",
            },
            {
                "idx": 1,
                "name": "1",
                "path": "1_Pooling",
                "type": "sentence_transformers.models.Pooling",
            },
            {
                "idx": 2,
                "name": "2",
                "path": "2_Normalize",
                "type": "sentence_transformers.models.Normalize",
            },
            {
                "idx": 3,
                "name": "3",
                "path": "2_Normalize",
                "type": "sentence_transformers.models.Dense",
            },
        ],
    ]
    for idx, mod_list in enumerate(bad_type_configs):
        snap_mod = _build_snapshot_dir(tmp_path / f"bad_mods_{idx}")
        (snap_mod / "modules.json").write_text(json.dumps(mod_list), encoding="utf-8")
        with pytest.raises(EmbeddingError):
            SentenceTransformerEmbedder(
                model_name=str(snap_mod), allow_unpinned_local_model=True
            ).inspect_capabilities()

    # 5. Legitimate HF cache symlink into blobs/ accepted, escaping symlink rejected.
    from src.ingestion.embedder import _validate_snapshot_artifact_path

    hub_repo = tmp_path / "hf_hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
    blobs_dir = hub_repo / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    snap_ok = _build_snapshot_dir(hub_repo / "snapshots" / commit_a)
    blob_target = blobs_dir / ("1" * 64)
    blob_target.write_text('{"model_type":"bert","hidden_size":384}', encoding="utf-8")
    outside_target = tmp_path / "outside_secret.json"
    outside_target.write_text(
        '{"model_type":"bert","hidden_size":384}', encoding="utf-8"
    )

    # Test containment check deterministically even if OS denies symlink privilege.
    cfg_link = snap_ok / "config.json"
    cfg_link.unlink()
    try:
        cfg_link.symlink_to(blob_target)
        _validate_snapshot_artifact_path(
            cfg_link,
            snapshot_dir=snap_ok,
            snapshot_resolved=snap_ok.resolve(strict=True),
            allowed_blobs_dir=blobs_dir.resolve(),
            label="config.json",
        )
        cfg_link.unlink()
        cfg_link.symlink_to(outside_target)
        with pytest.raises(EmbeddingError, match="escapes"):
            _validate_snapshot_artifact_path(
                cfg_link,
                snapshot_dir=snap_ok,
                snapshot_resolved=snap_ok.resolve(strict=True),
                allowed_blobs_dir=blobs_dir.resolve(),
                label="config.json",
            )
    except OSError:
        # Windows without Developer Mode: validate escape logic via Path simulation.
        with monkeypatch.context() as mp:
            mp.setattr(Path, "is_file", lambda _s: True)
            mp.setattr(Path, "is_symlink", lambda _s: True)
            mp.setattr(
                Path,
                "resolve",
                lambda self, strict=False: (
                    snap_ok
                    if self == snap_ok
                    else (blob_target if self == cfg_link else Path(str(self)))
                ),
            )
            assert (
                _validate_snapshot_artifact_path(
                    cfg_link,
                    snapshot_dir=snap_ok,
                    snapshot_resolved=snap_ok,
                    allowed_blobs_dir=blobs_dir,
                    label="config.json",
                )
                == blob_target
            )
            mp.setattr(
                Path,
                "resolve",
                lambda self, strict=False: (
                    snap_ok
                    if self == snap_ok
                    else (outside_target if self == cfg_link else Path(str(self)))
                ),
            )
            with pytest.raises(EmbeddingError, match="escapes"):
                _validate_snapshot_artifact_path(
                    cfg_link,
                    snapshot_dir=snap_ok,
                    snapshot_resolved=snap_ok,
                    allowed_blobs_dir=blobs_dir,
                    label="config.json",
                )

    # 6. Modern sentence_transformers.sentence_transformer.modules.* names accepted.
    snap_v6 = _build_snapshot_dir(
        tmp_path / "hf_v6" / "models--minilm" / "snapshots" / commit_a,
        include_normalize_module=False,
    )
    st_v6 = "sentence_transformers.sentence_transformer.modules"
    (snap_v6 / "modules.json").write_text(
        json.dumps(
            [
                {
                    "idx": 0,
                    "name": "0",
                    "path": "",
                    "type": f"{st_v6}.Transformer",
                },
                {
                    "idx": 1,
                    "name": "1",
                    "path": "1_Pooling",
                    "type": f"{st_v6}.Pooling",
                },
            ]
        ),
        encoding="utf-8",
    )

    class _NoNormModel:
        def __init__(self, _path: str, **_kw: Any) -> None:
            self.default_prompt_name = None
            self.max_seq_length = 256
            self.tokenizer = type(
                "_Tok", (), {"is_fast": True, "pad_token_id": 0, "init_kwargs": {}}
            )()

        def eval(self) -> None:
            pass

        def parameters(self) -> Any:
            return iter([torch.zeros(1, dtype=torch.float32)])

        def modules(self) -> Any:
            return iter([])

        def get_embedding_dimension(self) -> int:
            return 384

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod, "cached_file", lambda *_a, **_kw: str(snap_v6 / "modules.json")
        )
        mp.setattr(sentence_transformers, "SentenceTransformer", _NoNormModel)
        caps = SentenceTransformerEmbedder(
            model_name=MINILM_MODEL_NAME
        ).inspect_capabilities()
        assert caps.has_architectural_normalize is False
        assert caps.revision_verified is True

    # 7. Parameterless Normalize module may omit an empty 2_Normalize/ directory.
    import shutil

    snap_paramless_norm = _build_snapshot_dir(
        tmp_path / "paramless_norm", include_normalize_module=True
    )
    shutil.rmtree(snap_paramless_norm / "2_Normalize")
    meta_norm = SentenceTransformerEmbedder(
        model_name=str(snap_paramless_norm), allow_unpinned_local_model=True
    )._validate_snapshot_directory(
        snap_paramless_norm, expected_dim=384, allowed_blobs_dir=None
    )
    assert meta_norm["has_norm_module"] is True
    # Traversal on Normalize path still fails even when directory need not exist.
    (snap_paramless_norm / "modules.json").write_text(
        json.dumps(
            [
                {
                    "idx": 0,
                    "name": "0",
                    "path": "",
                    "type": "sentence_transformers.models.Transformer",
                },
                {
                    "idx": 1,
                    "name": "1",
                    "path": "1_Pooling",
                    "type": "sentence_transformers.models.Pooling",
                },
                {
                    "idx": 2,
                    "name": "2",
                    "path": "../escape_norm",
                    "type": "sentence_transformers.models.Normalize",
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(EmbeddingError, match="traversal"):
        SentenceTransformerEmbedder(
            model_name=str(snap_paramless_norm), allow_unpinned_local_model=True
        )._validate_snapshot_directory(
            snap_paramless_norm, expected_dim=384, allowed_blobs_dir=None
        )

    # 8. huggingface_hub.ResolvedRevision (str='main', .resolved=<sha>) unwraps cleanly.
    from huggingface_hub._revision import ResolvedRevision

    snap_rr = _build_snapshot_dir(
        tmp_path / "hub_rr" / "models--minilm" / "snapshots" / commit_a,
        include_normalize_module=False,
    )
    resolved_obj = ResolvedRevision(initial=None, resolved=commit_a)
    assert str(resolved_obj) == "main"
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: resolved_obj)
        mp.setattr(
            hub_mod, "cached_file", lambda *_a, **_kw: str(snap_rr / "modules.json")
        )
        mp.setattr(sentence_transformers, "SentenceTransformer", _NoNormModel)
        caps_rr = SentenceTransformerEmbedder(
            model_name=MINILM_MODEL_NAME
        ).inspect_capabilities()
        assert caps_rr.resolved_revision == commit_a
        assert caps_rr.revision_verified is True


def test_cache_miss_vs_incomplete_snapshot_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing snapshot raises EmbeddingModelCacheMissError; incomplete raises Error."""
    import sentence_transformers
    import transformers.utils.hub as hub_mod

    commit_a = "a" * 40
    empty_cache = tmp_path / "empty_hf_cache"
    empty_cache.mkdir(parents=True)

    # 1. Truly missing snapshot (even when commit SHA passed explicitly) -> CacheMiss.
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("not in cache")),
        )
        with pytest.raises(EmbeddingModelCacheMissError):
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME,
                revision=commit_a,
                cache_dir=empty_cache,
            ).inspect_capabilities()

    # 2. Snapshot directory exists on disk WITHOUT modules.json -> EmbeddingError!
    partial_snap = (
        tmp_path
        / "partial_cache"
        / "models--sentence-transformers--all-MiniLM-L6-v2"
        / "snapshots"
        / commit_a
    )
    partial_snap.mkdir(parents=True)
    (partial_snap / "config.json").write_text('{"hidden_size":384}', encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("no modules")),
        )
        with pytest.raises(EmbeddingError) as inc_exc:
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME,
                cache_dir=tmp_path / "partial_cache",
            ).inspect_capabilities()
        assert not isinstance(inc_exc.value, EmbeddingModelCacheMissError)

    # 3. Acquired snapshot where SentenceTransformer raises OSError naming "snapshot"
    # MUST raise EmbeddingError (never swallowed as cache miss!).
    located_snap = _build_snapshot_dir(
        tmp_path / "hub2" / "models--minilm" / "snapshots" / commit_a
    )
    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod,
            "cached_file",
            lambda *_a, **_kw: str(located_snap / "modules.json"),
        )
        mp.setattr(
            sentence_transformers,
            "SentenceTransformer",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                OSError(f"Error no weights in snapshot directory {located_snap}")
            ),
        )
        with pytest.raises(EmbeddingError) as init_exc:
            SentenceTransformerEmbedder(
                model_name=MINILM_MODEL_NAME
            ).inspect_capabilities()
        assert not isinstance(init_exc.value, EmbeddingModelCacheMissError)


def test_safetensors_only_loading_and_rejects_pickle_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject pytorch_model.bin fallback both before and during SDK model loading."""
    from sentence_transformers import SentenceTransformer

    # 1. Pre-load snapshot validation rejects .bin-only directory cleanly.
    bin_only = _build_snapshot_dir(tmp_path / "bin_only", missing_file="weights")
    (bin_only / "pytorch_model.bin").write_bytes(b"pickle-weights-not-allowed")
    with pytest.raises(EmbeddingError, match="model.safetensors"):
        SentenceTransformerEmbedder(
            model_name=str(bin_only), allow_unpinned_local_model=True
        ).inspect_capabilities()

    # 2. Even if pre-load snapshot validation is bypassed, live SentenceTransformer
    # with model_kwargs={"use_safetensors": True} rejects .bin fallback cleanly!
    with pytest.raises(OSError, match="model.safetensors"):
        SentenceTransformer(
            str(bin_only),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            token=False,
            backend="torch",
            model_kwargs={"use_safetensors": True},
        )

    # Same directory via embedder (bypassing pre-check) converts init failure safely.
    embedder = SentenceTransformerEmbedder(
        model_name=str(bin_only), allow_unpinned_local_model=True
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            embedder,
            "_validate_snapshot_directory",
            lambda *_a, **_kw: {
                "sbert_max_seq_length": 256,
                "do_lower_case": True,
                "has_norm_module": True,
            },
        )
        with pytest.raises(EmbeddingError, match="initialize SentenceTransformer"):
            embedder.inspect_capabilities()


def test_runtime_metadata_accuracy_normalize_mismatch_and_local_path_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Check None parameter_dtype, Normalize mismatches, custom children, and logs."""
    import sentence_transformers
    from sentence_transformers.sentence_transformer.modules import (
        Normalize,
        Pooling,
        Transformer,
    )

    local_snap = _build_snapshot_dir(
        tmp_path / "secret_local_model_dir", include_normalize_module=True
    )

    class _DummyChildMod(torch.nn.Module):
        pass

    class _FakeChildTransformer(Transformer):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    class _FakeChildPooling(Pooling):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    class _FakeChildNorm(Normalize):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    class _InspectableModel:
        children_override: list[Any] = []
        params_override: list[Any] = []

        def __init__(self, _path: str, **_kw: Any) -> None:
            self.default_prompt_name = None
            self.max_seq_length = 256
            self.tokenizer = type(
                "_Tok", (), {"is_fast": True, "pad_token_id": 0, "init_kwargs": {}}
            )()

        def eval(self) -> None:
            pass

        def parameters(self) -> Any:
            return iter(type(self).params_override)

        def children(self) -> Any:
            return iter(type(self).children_override)

        def modules(self) -> Any:
            return iter(type(self).children_override)

        def get_embedding_dimension(self) -> int:
            return 384

    # 1. Empty parameters() -> parameter_dtype is None (never defaulted to "float32").
    # Local directory path is omitted from logs.
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)
    caplog.set_level(logging.INFO)

    _InspectableModel.params_override = []
    _InspectableModel.children_override = [
        _FakeChildTransformer(),
        _FakeChildPooling(),
        _FakeChildNorm(),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(sentence_transformers, "SentenceTransformer", _InspectableModel)
        emb = SentenceTransformerEmbedder(
            model_name=str(local_snap), allow_unpinned_local_model=True
        )
        caps = emb.inspect_capabilities()
        assert caps.parameter_dtype is None
        assert caps.resolved_revision is None
        assert caps.revision_verified is False
        assert caps.has_architectural_normalize is True

    logged = (
        log_stream.getvalue() + "\n" + "\n".join(r.getMessage() for r in caplog.records)
    )
    assert "embedding_model_verified" in logged
    assert "secret_local_model_dir" not in logged
    assert "<local-directory>" in logged

    # 2. modules.json declares Normalize, runtime lacks Normalize -> EmbeddingError.
    _InspectableModel.children_override = [
        _FakeChildTransformer(),
        _FakeChildPooling(),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(sentence_transformers, "SentenceTransformer", _InspectableModel)
        with pytest.raises(EmbeddingError, match="Normalize"):
            SentenceTransformerEmbedder(
                model_name=str(local_snap), allow_unpinned_local_model=True
            ).inspect_capabilities()

    # 3. modules.json omits Normalize, runtime includes Normalize -> EmbeddingError.
    no_norm_snap = _build_snapshot_dir(
        tmp_path / "local_no_norm", include_normalize_module=False
    )
    _InspectableModel.children_override = [
        _FakeChildTransformer(),
        _FakeChildPooling(),
        _FakeChildNorm(),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(sentence_transformers, "SentenceTransformer", _InspectableModel)
        with pytest.raises(EmbeddingError, match="Normalize"):
            SentenceTransformerEmbedder(
                model_name=str(no_norm_snap), allow_unpinned_local_model=True
            ).inspect_capabilities()

    # 4. Unexpected runtime module class -> EmbeddingError.
    _InspectableModel.children_override = [
        _DummyChildMod(),
        _FakeChildPooling(),
    ]
    with monkeypatch.context() as mp:
        mp.setattr(sentence_transformers, "SentenceTransformer", _InspectableModel)
        with pytest.raises(EmbeddingError, match="Transformer -> Pooling"):
            SentenceTransformerEmbedder(
                model_name=str(no_norm_snap), allow_unpinned_local_model=True
            ).inspect_capabilities()


def test_preprocessing_padding_widths_pad_ids_ref_tokenizer_and_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate padding tokens/widths, ref tokenizer compatibility, versions, reuse."""
    import sentence_transformers
    import transformers
    import transformers.utils.hub as hub_mod
    from sentence_transformers.sentence_transformer.modules import Normalize

    commit_a = "a" * 40
    commit_b = "b" * 40
    snap_a = _build_snapshot_dir(
        tmp_path / "hub_pad" / "models--minilm" / "snapshots" / commit_a,
        include_normalize_module=True,
    )

    class _PadTok:
        is_fast = True
        pad_token_id: int | None = 0

        def __init__(self, tok_file: str) -> None:
            self.init_kwargs = {"tokenizer_file": tok_file, "do_lower_case": True}

        def __call__(self, text: str, **_kw: Any) -> dict[str, Any]:
            words = text.split()
            return {"input_ids": [101] + [200 + i for i in range(len(words))] + [102]}

    class _PadNorm(Normalize):
        pass

    class _PadModel:
        next_ids: list[list[int]] = []
        next_masks: list[list[int]] = []

        def __init__(self, path: str, **_kw: Any) -> None:
            self.default_prompt_name = None
            self.max_seq_length = 256
            self.tokenizer = _PadTok(f"{path}/tokenizer.json")

        def eval(self) -> None:
            pass

        def parameters(self) -> Any:
            return iter([torch.zeros(1, dtype=torch.float32)])

        def modules(self) -> Any:
            return iter([_PadNorm()])

        def get_embedding_dimension(self) -> int:
            return 384

        def preprocess(self, *_a: Any, **_kw: Any) -> dict[str, torch.Tensor]:
            return {
                "input_ids": torch.tensor(self.next_ids, dtype=torch.long),
                "attention_mask": torch.tensor(self.next_masks, dtype=torch.long),
            }

        def encode(self, inputs: list[str], **_kw: Any) -> Any:
            import numpy as np

            return np.tile(
                np.array(_unit_vec(384, 0, 1.0), dtype=np.float32), (len(inputs), 1)
            )

    class _CustomRefTok:
        def __init__(
            self,
            *,
            model_name: str = MINILM_MODEL_NAME,
            rev: str | None = commit_a,
            max_len: int = 256,
            special: int = 2,
            tf_ver: str | None = "5.24.1",
            tk_ver: str | None = "0.23.3",
        ) -> None:
            self.model_name = model_name
            self._rev = rev
            self._max_len = max_len
            self._special = special
            self._tf_ver = tf_ver
            self._tk_ver = tk_ver

        def inspect_capabilities(self) -> TokenizerCapabilities:
            return TokenizerCapabilities(
                model_name=self.model_name,
                resolved_revision=self._rev,
                is_fast=True,
                reported_model_max_length=512,
                effective_max_sequence_length=self._max_len,
                special_token_count=self._special,
                supports_offset_mapping=True,
                transformers_version=self._tf_ver,
                tokenizers_version=self._tk_ver,
            )

        def encode_with_offsets(
            self, text: str, *, add_special_tokens: bool = False
        ) -> TokenizerEncoding:
            words = text.split()
            ids = (
                tuple([101] + [200 + i for i in range(len(words))] + [102])
                if add_special_tokens
                else tuple(200 + i for i in range(len(words)))
            )
            return TokenizerEncoding(input_ids=ids, offsets=tuple((0, 1) for _ in ids))

        def count_input_tokens(
            self, text: str, *, add_special_tokens: bool = True
        ) -> int:
            return len(
                self.encode_with_offsets(
                    text, add_special_tokens=add_special_tokens
                ).input_ids
            )

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod, "cached_file", lambda *_a, **_kw: str(snap_a / "modules.json")
        )
        mp.setattr(sentence_transformers, "SentenceTransformer", _PadModel)

        emb = SentenceTransformerEmbedder(model_name=MINILM_MODEL_NAME)
        emb.inspect_capabilities()
        model_inst = emb._model
        assert model_inst is not None

        # 1. Invalid padding token ID in padded tail rejected.
        model_inst.next_ids = [[101, 200, 201, 202, 203, 102, 999]]
        model_inst.next_masks = [[1, 1, 1, 1, 1, 1, 0]]
        with pytest.raises(EmbeddingError, match="pad_token_id"):
            emb.verify_preprocessed_batch(
                ["chunk payload text 000"],
                expected_input_counts=[6],
                reference_tokenizer=_CustomRefTok(),
            )

        # 2. Padded width > max_sequence_length (257 > 256) rejected.
        model_inst.next_ids = [[101, 200, 201, 202, 203, 102] + [0] * 251]
        model_inst.next_masks = [[1, 1, 1, 1, 1, 1] + [0] * 251]
        with pytest.raises(EmbeddingError, match="max_sequence_length"):
            emb.verify_preprocessed_batch(
                ["chunk payload text 000"],
                expected_input_counts=[6],
                reference_tokenizer=_CustomRefTok(),
            )

    # 3. Reference tokenizer identity, revision, and version mismatches fail early.
    chunked = _sample_chunked_doc(num_chunks=2, tokenizer_revision=commit_a)
    settings = Settings(embedding_batch_size=2)
    backend = _FakeEmbeddingBackend(resolved_revision=commit_a, revision_verified=True)

    bad_refs = [
        _CustomRefTok(model_name="other/model"),
        _CustomRefTok(max_len=128),
        _CustomRefTok(special=1),
        _CustomRefTok(rev=commit_b),
        _CustomRefTok(rev=None),
        _CustomRefTok(tf_ver="4.99.0"),
        _CustomRefTok(tk_ver="0.99.0"),
    ]
    for bad_ref in bad_refs:
        backend.embed_calls.clear()
        with pytest.raises(EmbeddingError):
            embed_chunked_document(
                chunked,
                settings=settings,
                backend=backend,
                reference_tokenizer=bad_ref,
            )
        assert backend.embed_calls == []

    # 4. Tokenizer runtime version mismatch between 2E and 2F backend fails.
    for ver_bad in (
        _FakeEmbeddingBackend(
            resolved_revision=commit_a,
            revision_verified=True,
            transformers_version="4.99.0",
        ),
        _FakeEmbeddingBackend(
            resolved_revision=commit_a,
            revision_verified=True,
            tokenizers_version="0.99.0",
        ),
    ):
        with pytest.raises(EmbeddingError, match="versions mismatched"):
            embed_chunked_document(chunked, settings=settings, backend=ver_bad)
        assert ver_bad.embed_calls == []

    # 5. Default reference tokenizer is constructed once and reused across batches.
    load_calls = 0

    class _FakeHFAutoTok:
        is_fast = True
        model_max_length = 512
        init_kwargs = {"tokenizer_file": str(snap_a / "tokenizer.json")}

        @staticmethod
        def num_special_tokens_to_add(pair: bool = False) -> int:
            _ = pair
            return 2

        def __call__(
            self, text: str, *, add_special_tokens: bool = True, **_kw: Any
        ) -> dict[str, Any]:
            words = text.split()
            ids = (
                [101] + [200 + i for i in range(len(words))] + [102]
                if add_special_tokens
                else [200 + i for i in range(len(words))]
            )
            return {"input_ids": ids, "offset_mapping": [(0, 1) for _ in ids]}

    def _from_pretrained(*_a: Any, **_kw: Any) -> _FakeHFAutoTok:
        nonlocal load_calls
        load_calls += 1
        return _FakeHFAutoTok()

    # Align Model to return realistic dynamic padding widths per batch.
    class _DynPadModel(_PadModel):
        def preprocess(self, inputs: list[str], **_kw: Any) -> dict[str, torch.Tensor]:
            rows = [self.tokenizer(t)["input_ids"] for t in inputs]
            max_w = max(len(r) for r in rows)
            return {
                "input_ids": torch.tensor(
                    [r + [0] * (max_w - len(r)) for r in rows], dtype=torch.long
                ),
                "attention_mask": torch.tensor(
                    [[1] * len(r) + [0] * (max_w - len(r)) for r in rows],
                    dtype=torch.long,
                ),
            }

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod, "cached_file", lambda *_a, **_kw: str(snap_a / "modules.json")
        )
        mp.setattr(sentence_transformers, "SentenceTransformer", _DynPadModel)
        mp.setattr(transformers.AutoTokenizer, "from_pretrained", _from_pretrained)

        chunked_5 = _sample_chunked_doc(num_chunks=5, tokenizer_revision=commit_a)
        # 5 chunks with batch_size=2 -> 3 batches; default ref tokenizer loads once!
        embed_chunked_document(
            chunked_5,
            settings=Settings(embedding_batch_size=2),
            backend=SentenceTransformerEmbedder(model_name=MINILM_MODEL_NAME),
        )
        assert load_calls == 1


def test_sentence_transformer_encode_length_sorting_padding_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real SentenceTransformer._inference sorts by length, pads, and restores order."""
    import sentence_transformers
    import transformers.utils.hub as hub_mod
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import (
        Normalize,
        Pooling,
        Transformer,
    )

    commit_a = "a" * 40
    snap_a = _build_snapshot_dir(
        tmp_path / "hub_sort" / "models--minilm" / "snapshots" / commit_a,
        include_normalize_module=True,
    )

    class _MiniFastTok:
        is_fast = True
        pad_token_id = 0
        model_max_length = 256

        def __init__(self, tok_file: str) -> None:
            self.init_kwargs = {"tokenizer_file": tok_file, "do_lower_case": True}

        @staticmethod
        def num_special_tokens_to_add(pair: bool = False) -> int:
            _ = pair
            return 2

        def __call__(self, text: str, **_kw: Any) -> dict[str, Any]:
            words = text.split()
            ids = [101] + [1000 + len(w) + i for i, w in enumerate(words)] + [102]
            return {"input_ids": ids, "offset_mapping": [(0, 1) for _ in ids]}

    class _InMemTransformer(Transformer):
        def __init__(self, tok: _MiniFastTok) -> None:
            torch.nn.Module.__init__(self)
            self._tok = tok
            self.model = type(
                "_DummyBackbone",
                (),
                {
                    "config": type(
                        "_Cfg", (), {"model_type": "bert", "hidden_size": 384}
                    )()
                },
            )()
            self.modality_config = {
                "text": {"method": "forward", "method_output_name": "last_hidden_state"}
            }
            self.module_output_name = "token_embeddings"
            self.can_flatten_inputs = False
            self.query_expansion = None
            self.forward_kwargs: set[str] = set()
            self.preprocess_batches: list[list[str]] = []
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        @property
        def tokenizer(self) -> Any:
            return self._tok

        @property
        def max_seq_length(self) -> int:
            return 256

        def preprocess(
            self,
            inputs: Sequence[str],
            prompt: str | None = None,
            processing_kwargs: dict[str, Any] | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert prompt is None
            assert processing_kwargs == {"text": {"truncation": False}}
            self.preprocess_batches.append(list(inputs))
            rows = [self._tok(t)["input_ids"] for t in inputs]
            max_len = max(len(r) for r in rows)
            padded = [r + [0] * (max_len - len(r)) for r in rows]
            masks = [[1] * len(r) + [0] * (max_len - len(r)) for r in rows]
            return {
                "modality": "text",
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

        def forward(self, features: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            # Encode deterministic signal identifying length & first non-CLS token ID.
            ids = features["input_ids"]
            masks = features["attention_mask"]
            bsz, seq = ids.shape
            emb = torch.zeros((bsz, seq, 384), dtype=torch.float32)
            for b in range(bsz):
                active = int(masks[b].sum().item())
                sig = float(ids[b, 1].item())
                emb[b, :active, 0] = sig
                emb[b, :active, 1] = float(active)
            features["token_embeddings"] = emb
            return features

        def get_embedding_dimension(self) -> int:
            return 384

    class _InMemPooling(Pooling):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.forward_kwargs: set[str] = set()

        def forward(self, features: dict[str, Any]) -> dict[str, Any]:
            tok_emb = features["token_embeddings"]
            mask = features["attention_mask"].unsqueeze(-1).float()
            features["sentence_embedding"] = (tok_emb * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp(min=1.0)
            return features

        def get_embedding_dimension(self) -> int:
            return 384

    class _InMemNormalize(Normalize):
        pass

    tok_inst = _MiniFastTok(str(snap_a / "tokenizer.json"))
    t_mod = _InMemTransformer(tok_inst)
    real_st = SentenceTransformer(
        modules=[t_mod, _InMemPooling(), _InMemNormalize()],
        device="cpu",
    )

    digest = hashlib.sha256(b"sorting-doc").hexdigest()
    entry = ManifestEntry(
        document_id="k8s-sort",
        domain="kubernetes",
        title="Sorting Check",
        source_url="https://kubernetes.io/docs/concepts/services-networking/service/",
        relative_path="kubernetes/sort.md",
    )
    texts = [
        "tiny",  # idx 0 (3 tokens)
        "this is a deliberately long sentence with many tokens here",  # idx 1
        "medium length text sample",  # idx 2 (6 tokens)
    ]
    chunks = tuple(
        DocumentChunk(
            document_id="k8s-sort",
            provenance=entry,
            content_hash_sha256=digest,
            chunk_index=i,
            segment_index=i,
            page_number=None,
            char_start=0,
            char_end=len(txt),
            text=txt,
            payload_token_count=len(txt.split()),
            input_token_count=len(txt.split()) + 2,
        )
        for i, txt in enumerate(texts)
    )
    chunked = ChunkedDocument(
        document_id="k8s-sort",
        provenance=entry,
        file_type="md",
        content_hash_sha256=digest,
        file_size_bytes=256,
        parser_name="local_text",
        actual_parser_version="1.0",
        parsing_config=ParsingConfigSnapshot(
            parser_name="local_text", encoding="utf-8"
        ),
        chunking_config=ChunkingConfigSnapshot(
            tokenizer_model_name=MINILM_MODEL_NAME,
            tokenizer_revision=commit_a,
            chunk_size_tokens=220,
            chunk_overlap_tokens=30,
            max_sequence_length=256,
            special_token_count=2,
            transformers_version=None,
            tokenizers_version=None,
        ),
        chunks=chunks,
    )

    class _RefFromMini:
        model_name = MINILM_MODEL_NAME

        def inspect_capabilities(self) -> TokenizerCapabilities:
            return TokenizerCapabilities(
                model_name=MINILM_MODEL_NAME,
                resolved_revision=commit_a,
                is_fast=True,
                reported_model_max_length=512,
                effective_max_sequence_length=256,
                special_token_count=2,
                supports_offset_mapping=True,
            )

        def encode_with_offsets(
            self, text: str, *, add_special_tokens: bool = False
        ) -> TokenizerEncoding:
            _ = add_special_tokens
            ids = tuple(tok_inst(text)["input_ids"])
            return TokenizerEncoding(input_ids=ids, offsets=((0, 1),) * len(ids))

        def count_input_tokens(
            self, text: str, *, add_special_tokens: bool = True
        ) -> int:
            _ = add_special_tokens
            return len(tok_inst(text)["input_ids"])

    with monkeypatch.context() as mp:
        mp.setattr(hub_mod, "resolve_revision", lambda *_a, **_kw: commit_a)
        mp.setattr(
            hub_mod, "cached_file", lambda *_a, **_kw: str(snap_a / "modules.json")
        )
        mp.setattr(
            sentence_transformers, "SentenceTransformer", lambda *_a, **_kw: real_st
        )

        # All 3 chunks fit in one embed_chunked_document batch (batch_size=3).
        embedder = SentenceTransformerEmbedder(model_name=MINILM_MODEL_NAME)
        embedded = embed_chunked_document(
            chunked,
            settings=Settings(embedding_batch_size=3),
            backend=embedder,
            reference_tokenizer=_RefFromMini(),
        )
        assert [c.chunk.text for c in embedded.chunks] == texts
        assert embedded.embedding_config.observed_output_dtype == "float32"

        # Verify SentenceTransformer._inference sorts [long, med] then [tiny] for
        # batch_size=2 and unsorts back to [tiny, long, med].
        t_mod.preprocess_batches.clear()
        unsorted_vecs = embedder.embed_batch(texts, batch_size=2)
        assert len(t_mod.preprocess_batches) == 2
        assert t_mod.preprocess_batches[0] == [texts[1], texts[2]]
        assert t_mod.preprocess_batches[1] == [texts[0]]
        ratios = [v[1] / v[0] for v in unsorted_vecs]
        tok_0_id = tok_inst(texts[0])["input_ids"][1]
        tok_1_id = tok_inst(texts[1])["input_ids"][1]
        tok_2_id = tok_inst(texts[2])["input_ids"][1]
        assert math.isclose(ratios[0], 3.0 / tok_0_id, rel_tol=1e-5)
        assert math.isclose(ratios[1], 12.0 / tok_1_id, rel_tol=1e-5)
        assert math.isclose(ratios[2], 6.0 / tok_2_id, rel_tol=1e-5)


@pytest.mark.local_model
def test_cached_minilm_embedder_offline_opt_in() -> None:
    """Opt-in test verifies cached MiniLM weights, revisions, batches, and semantics."""
    from src.ingestion.chunker import chunk_parsed_document
    from src.ingestion.models import ParsedDocument, ParsedSegment
    from src.ingestion.tokenizer import (
        HuggingFaceFastTokenizer,
        TokenizerCacheMissError,
    )

    tok = HuggingFaceFastTokenizer(model_name=MINILM_MODEL_NAME, allow_download=False)
    embedder = SentenceTransformerEmbedder(
        model_name=MINILM_MODEL_NAME, allow_download=False
    )
    try:
        tok_caps = tok.inspect_capabilities()
        emb_caps = embedder.inspect_capabilities()
    except (TokenizerCacheMissError, EmbeddingModelCacheMissError):
        pytest.skip("all-MiniLM-L6-v2 artifacts are not present in local HF cache")

    assert tok_caps.resolved_revision is not None
    assert emb_caps.resolved_revision is not None
    assert tok_caps.resolved_revision == emb_caps.resolved_revision
    assert emb_caps.revision_verified is True
    assert emb_caps.device == "cpu"
    assert emb_caps.embedding_dimension == 384
    assert emb_caps.max_sequence_length == 256
    assert emb_caps.has_architectural_normalize is True
    assert emb_caps.parameter_dtype == "float32"

    digest = hashlib.sha256(b"k8s services doc multi").hexdigest()
    entry = ManifestEntry(
        document_id="k8s-services",
        domain="kubernetes",
        title="Kubernetes Services",
        source_url="https://kubernetes.io/docs/concepts/services-networking/service/",
        relative_path="kubernetes/services.md",
    )
    parsed = ParsedDocument(
        document_id="k8s-services",
        provenance=entry,
        file_type="md",
        content_hash_sha256=digest,
        file_size_bytes=512,
        parser_name="local_text",
        actual_parser_version="1.0",
        parsing_config=ParsingConfigSnapshot(
            parser_name="local_text", encoding="utf-8"
        ),
        segments=(
            ParsedSegment(
                segment_index=0,
                text=(
                    "Kubernetes Service routes virtual ClusterIP traffic across "
                    "matching backend Pod endpoints using kube-proxy."
                ),
                page_number=None,
            ),
            ParsedSegment(
                segment_index=1,
                text="ClusterIP Services balance Pod packets via kube-proxy rules.",
                page_number=None,
            ),
            ParsedSegment(
                segment_index=2,
                text=(
                    "EndpointSlices track healthy Pod IP addresses for Kubernetes "
                    "Services."
                ),
                page_number=None,
            ),
            ParsedSegment(
                segment_index=3,
                text=(
                    "Sourdough bread fermentation relies on wild yeast cultures, "
                    "warm ambient kitchen temperatures, and hydration ratios."
                ),
                page_number=None,
            ),
        ),
    )
    settings = Settings(embedding_batch_size=2)
    chunked = chunk_parsed_document(parsed, settings=settings, tokenizer=tok)
    assert len(chunked.chunks) == 4
    embedded = embed_chunked_document(
        chunked, settings=settings, backend=embedder, reference_tokenizer=tok
    )

    assert embedded.embedding_config.batch_size == 2
    assert embedded.embedding_config.model_revision == tok_caps.resolved_revision
    assert embedded.embedding_config.revision_verified is True
    assert embedded.embedding_config.device == "cpu"
    assert embedded.embedding_config.requested_output_precision == "float32"
    assert embedded.embedding_config.observed_output_dtype == "float32"
    assert [c.chunk.text for c in embedded.chunks] == [c.text for c in chunked.chunks]

    vecs = [c.embedding for c in embedded.chunks]
    for vec in vecs:
        assert len(vec) == 384
        assert all(math.isfinite(x) for x in vec)
        assert abs(math.hypot(*vec) - 1.0) <= 1e-4

    def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    sim_related = _cosine(vecs[0], vecs[1])
    sim_unrelated_0 = _cosine(vecs[0], vecs[3])
    sim_unrelated_1 = _cosine(vecs[1], vecs[3])
    assert sim_related > sim_unrelated_0
    assert sim_related > sim_unrelated_1
