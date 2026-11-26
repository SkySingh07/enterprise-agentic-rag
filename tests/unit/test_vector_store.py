"""Offline unit & regression tests for Phase 2G Pinecone vector storage."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import socket
import sys
import traceback
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta, timezone
from types import ModuleType
from typing import Any

import pytest
from pydantic import ValidationError

from config.settings import Settings
from src.ingestion.models import (
    AbsenceVerificationResult,
    ChunkingConfigSnapshot,
    DeleteResult,
    DocumentChunk,
    EmbeddedChunk,
    EmbeddedDocument,
    EmbeddingConfigSnapshot,
    IdPresenceVerificationResult,
    ManifestEntry,
    ParsingConfigSnapshot,
    UpsertResult,
    VectorOperationRecoveryDetail,
    VectorRecord,
    VectorStoreAmbiguousWriteError,
    VectorStoreAuthError,
    VectorStoreConfigSnapshot,
    VectorStoreError,
    VectorStorePartialWriteError,
    VectorStoreVerificationError,
)
from src.ingestion.tokenizer import MINILM_MODEL_NAME
from src.ingestion.vector_store import (
    PineconeVectorStore,
    compute_ingestion_fingerprint,
    estimate_fetch_uri_bytes,
    estimate_upsert_request_bytes,
    format_vector_id,
    prepare_vector_records,
    resolve_namespace_for_domain,
)
from src.logging import configure_logging


def _unit_vec(
    dim: int = 384,
    hot_idx: int = 0,
    scale: float = 1.0,
    extra_idx: int = 1,
    eps: float = 0.0,
) -> tuple[float, ...]:
    vals = [0.0] * dim
    vals[hot_idx % dim] = scale
    if eps != 0.0:
        vals[extra_idx % dim] = eps
        norm = math.hypot(*vals)
        vals = [v / norm for v in vals]
    return tuple(vals)


def _sample_embedded_doc(
    *,
    num_chunks: int = 2,
    domain: str = "kubernetes",
    doc_id: str = "k8s-services",
    file_type: str = "md",
    parser_name: str = "local_text",
    source_version: str | None = "1.31",
    page_numbers: tuple[int | None, ...] | None = None,
    chunk_texts: Sequence[str] | None = None,
    vec_eps: float = 0.0,
    batch_size: int = 32,
    embedded_at: datetime | None = None,
    tokenizer_versions: tuple[str | None, str | None] = ("5.24.1", "0.23.3"),
) -> EmbeddedDocument:
    content_sha = hashlib.sha256(b"phase2g-source-bytes").hexdigest()
    commit_sha = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    is_pdf = parser_name == "llamaparse"
    ext = "pdf" if is_pdf else file_type
    entry = ManifestEntry(
        document_id=doc_id,
        domain=domain,  # type: ignore[arg-type]
        title="Kubernetes Services & Networking",
        source_url="https://kubernetes.io/docs/concepts/services-networking/service/",
        relative_path=f"{domain}/doc.{ext}",
        source_version=source_version,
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
        tokenizer_model_name=MINILM_MODEL_NAME,
        tokenizer_revision=commit_sha,
        transformers_version=tokenizer_versions[0],
        tokenizers_version=tokenizer_versions[1],
        chunk_size_tokens=220,
        chunk_overlap_tokens=30,
        max_sequence_length=256,
        special_token_count=2,
        input_prefix="",
        prefix_token_count=0,
    )
    embedding_cfg = EmbeddingConfigSnapshot(
        model_name=MINILM_MODEL_NAME,
        model_revision=commit_sha,
        revision_verified=True,
        embedding_dimension=384,
        max_sequence_length=256,
        device="cpu",
        batch_size=batch_size,
        has_architectural_normalize=True,
        parameter_dtype="float32",
        requested_output_precision="float32",
        observed_output_dtype="float32",
        sentence_transformers_version="6.3.0",
        torch_version="2.15.0+cpu",
        transformers_version=tokenizer_versions[0],
        tokenizers_version=tokenizer_versions[1],
    )
    embedded_chunks: list[EmbeddedChunk] = []
    for idx in range(num_chunks):
        txt = (
            chunk_texts[idx]
            if chunk_texts is not None
            else f"Technical Kubernetes chunk payload number {idx:03d}"
        )
        page = (
            page_numbers[idx]
            if page_numbers is not None
            else ((idx * 2 + 1) if is_pdf else None)
        )
        chunk = DocumentChunk(
            document_id=doc_id,
            provenance=entry,
            content_hash_sha256=content_sha,
            chunk_index=idx,
            segment_index=idx,
            page_number=page,
            char_start=0,
            char_end=len(txt),
            text=txt,
            payload_token_count=7,
            input_token_count=9,
        )
        embedded_chunks.append(
            EmbeddedChunk(
                chunk=chunk,
                embedding=_unit_vec(384, hot_idx=idx, scale=1.0, eps=vec_eps),
            )
        )
    kwargs: dict[str, Any] = {}
    if embedded_at is not None:
        kwargs["embedded_at"] = embedded_at
    return EmbeddedDocument(
        document_id=doc_id,
        provenance=entry,
        file_type=ext,  # type: ignore[arg-type]
        content_hash_sha256=content_sha,
        file_size_bytes=2048,
        parser_name=parser_name,  # type: ignore[arg-type]
        sdk_version="2.20.0" if is_pdf else None,
        requested_parser_version="2026-11-19" if is_pdf else None,
        actual_parser_version=None if is_pdf else "1.0",
        parsing_config=parsing_cfg,
        chunking_config=chunking_cfg,
        embedding_config=embedding_cfg,
        chunks=tuple(embedded_chunks),
        **kwargs,
    )


class _FakeDenseField:
    def __init__(self, dimension: int = 384, metric: str = "cosine") -> None:
        self.type = "dense_vector"
        self.dimension = dimension
        self.metric = metric


class _FakeSchema:
    def __init__(self, fields: dict[str, Any]) -> None:
        self.fields = fields


class _FakeStatus:
    def __init__(self, ready: bool = True, state: str = "Ready") -> None:
        self.ready = ready
        self.state = state


class _FakeIndexDescription:
    def __init__(
        self,
        *,
        name: str = "enterprise-agentic-rag",
        host: str | None = "https://enterprise-agentic-rag-abc.svc.pinecone.io",
        ready: bool = True,
        fields: dict[str, Any] | None = None,
        dimension: int = 384,
        metric: str = "cosine",
    ) -> None:
        self.name = name
        self.host = host
        self.status = _FakeStatus(ready=ready)
        self.schema = (
            _FakeSchema(fields)
            if fields is not None
            else _FakeSchema(
                {"vector": _FakeDenseField(dimension=dimension, metric=metric)}
            )
        )


class _FakeRespInfo:
    def __init__(self, lsn_committed: int | None = 42) -> None:
        self.lsn_committed = lsn_committed


class _FakeUpsertResponse:
    def __init__(self, upserted_count: int, lsn_committed: int | None = 42) -> None:
        self.upserted_count = upserted_count
        self.response_info = _FakeRespInfo(lsn_committed=lsn_committed)


class _FakeFetchedVector:
    def __init__(self, vid: str, values: list[float], metadata: dict[str, Any]) -> None:
        self.id = vid
        self.values = values
        self.metadata = metadata


class _FakeFetchResponse:
    def __init__(
        self, vectors: dict[str, Any], namespace: str = "ns-kubernetes"
    ) -> None:
        self.vectors = vectors
        self.namespace = namespace


class _FakeIndexClient:
    def __init__(self) -> None:
        self.stored: dict[str, dict[str, dict[str, Any]]] = {}
        self.upsert_calls: list[dict[str, Any]] = []
        self.fetch_calls: list[dict[str, Any]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self.upsert_hook: Any = None
        self.fetch_hook: Any = None
        self.delete_hook: Any = None

    def upsert(
        self,
        *,
        vectors: Sequence[Mapping[str, Any]],
        namespace: str = "",
        batch_size: int | None = None,
        show_progress: bool = False,
        timeout: float | None = None,
    ) -> Any:
        self.upsert_calls.append(
            {
                "vectors": [dict(v) for v in vectors],
                "namespace": namespace,
                "batch_size": batch_size,
                "show_progress": show_progress,
                "timeout": timeout,
            }
        )
        if self.upsert_hook is not None:
            return self.upsert_hook(len(self.upsert_calls), vectors, namespace, timeout)
        ns_store = self.stored.setdefault(namespace, {})
        for vec in vectors:
            ns_store[str(vec["id"])] = {
                "id": vec["id"],
                "values": list(vec["values"]),
                "metadata": dict(vec["metadata"]),
            }
        return _FakeUpsertResponse(
            upserted_count=len(vectors), lsn_committed=100 + len(self.upsert_calls)
        )

    def fetch(
        self,
        *,
        ids: Sequence[str],
        namespace: str = "",
        timeout: float | None = None,
    ) -> Any:
        self.fetch_calls.append(
            {"ids": list(ids), "namespace": namespace, "timeout": timeout}
        )
        if self.fetch_hook is not None:
            return self.fetch_hook(len(self.fetch_calls), ids, namespace, timeout)
        ns_store = self.stored.get(namespace, {})
        found = {
            vid: _FakeFetchedVector(
                vid, list(ns_store[vid]["values"]), dict(ns_store[vid]["metadata"])
            )
            for vid in ids
            if vid in ns_store
        }
        return _FakeFetchResponse(vectors=found, namespace=namespace)

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        delete_all: bool = False,
        filter: Mapping[str, Any] | None = None,
        namespace: str = "",
        timeout: float | None = None,
    ) -> None:
        self.delete_calls.append(
            {
                "ids": list(ids) if ids is not None else None,
                "delete_all": delete_all,
                "filter": filter,
                "namespace": namespace,
                "timeout": timeout,
            }
        )
        if self.delete_hook is not None:
            self.delete_hook(
                len(self.delete_calls), ids, delete_all, filter, namespace, timeout
            )
            return
        ns_store = self.stored.get(namespace, {})
        for vid in ids or ():
            ns_store.pop(vid, None)


class _FakeIndexesControl:
    def __init__(self, desc: Any) -> None:
        self._desc = desc
        self.describe_calls: list[str] = []

    def describe(self, name: str) -> Any:
        self.describe_calls.append(name)
        if callable(self._desc):
            return self._desc(name)
        return self._desc


class _FakePineconeClient:
    def __init__(
        self,
        *,
        desc: Any | None = None,
        index_client: _FakeIndexClient | None = None,
    ) -> None:
        self.indexes = _FakeIndexesControl(
            desc if desc is not None else _FakeIndexDescription()
        )
        self.index_client = index_client or _FakeIndexClient()
        self.index_calls: list[dict[str, str]] = []

    def index(self, name: str = "", *, host: str = "") -> _FakeIndexClient:
        self.index_calls.append({"name": name, "host": host})
        return self.index_client


class _StepClock:
    def __init__(self, times: Sequence[float]) -> None:
        self._times = list(times)
        self._idx = 0

    def __call__(self) -> float:
        if self._idx < len(self._times):
            val = self._times[self._idx]
            self._idx += 1
            return val
        return self._times[-1]


def test_models_deep_immutability_strict_types_and_utc_normalization() -> None:
    """Phase 2G contracts enforce deep immutability, strict types, and UTC."""
    embedded = _sample_embedded_doc(num_chunks=1)
    settings = Settings()
    prepared = prepare_vector_records(embedded, settings=settings)
    rec = prepared.records[0]

    # Deep immutability: top-level frozen, mappingproxy metadata cannot mutate,
    # and mutating SDK payload copy does not mutate stored record.
    with pytest.raises(ValidationError):
        rec.vector_id = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        rec.metadata["title"] = "tampered"  # type: ignore[index]
    sdk_payload = rec.to_sdk_payload()
    sdk_payload["metadata"]["title"] = "mutated-copy"
    sdk_payload["values"][0] = 999.0
    assert rec.metadata["title"] == "Kubernetes Services & Networking"
    assert math.isclose(rec.values[0], 1.0, abs_tol=1e-9)

    # Rejects bool/NaN/Inf in config, values, and integer bounds (> 2**53-1).
    for bad in (True, math.nan, math.inf, -1.0, 0.0):
        with pytest.raises(ValidationError):
            VectorStoreConfigSnapshot(
                index_name="enterprise-agentic-rag",
                namespace="ns-kubernetes",
                timeout_seconds=bad,  # type: ignore[arg-type]
            )
    for bad_bs in (True, 0, 1001, 50.5):
        with pytest.raises(ValidationError):
            VectorStoreConfigSnapshot(
                index_name="enterprise-agentic-rag",
                namespace="ns-kubernetes",
                timeout_seconds=30.0,
                batch_size=bad_bs,  # type: ignore[arg-type]
            )

    with pytest.raises(ValidationError):
        VectorRecord(
            vector_id=rec.vector_id,
            values=(math.nan,) + (0.0,) * 383,
            metadata=dict(rec.metadata),
        )
    with pytest.raises(ValidationError):
        VectorRecord(
            vector_id=rec.vector_id,
            values=_unit_vec(384, scale=2.0),
            metadata=dict(rec.metadata),
        )
    bad_meta_null = dict(rec.metadata)
    bad_meta_null["source_version"] = None
    with pytest.raises(ValidationError):
        VectorRecord(vector_id=rec.vector_id, values=rec.values, metadata=bad_meta_null)

    bad_meta_nested = dict(rec.metadata)
    bad_meta_nested["source_version"] = {"nested": "bad"}
    with pytest.raises(ValidationError):
        VectorRecord(
            vector_id=rec.vector_id, values=rec.values, metadata=bad_meta_nested
        )

    bad_meta_big_int = dict(rec.metadata)
    bad_meta_big_int["chunk_index"] = 2**55
    with pytest.raises(ValidationError):
        VectorRecord(
            vector_id=rec.vector_id, values=rec.values, metadata=bad_meta_big_int
        )

    # Naive timestamp rejected; aware normalized to UTC.
    plus_five = timezone(timedelta(hours=5, minutes=30))
    res = UpsertResult(
        document_id=embedded.document_id,
        content_hash_sha256=embedded.content_hash_sha256,
        ingestion_fingerprint=prepared.ingestion_fingerprint,
        index_name="enterprise-agentic-rag",
        index_host="https://enterprise-agentic-rag-abc.svc.pinecone.io",
        namespace="ns-kubernetes",
        attempted_count=1,
        upserted_count=1,
        batch_count=1,
        vector_ids=(rec.vector_id,),
        duration_ms=12.5,
        upserted_at=datetime(2026, 11, 25, 18, 30, 0, tzinfo=plus_five),
    )
    assert res.upserted_at.tzinfo == UTC
    assert res.upserted_at.hour == 13
    with pytest.raises(ValidationError):
        UpsertResult(
            document_id=embedded.document_id,
            content_hash_sha256=embedded.content_hash_sha256,
            ingestion_fingerprint=prepared.ingestion_fingerprint,
            index_name="enterprise-agentic-rag",
            index_host="https://enterprise-agentic-rag-abc.svc.pinecone.io",
            namespace="ns-kubernetes",
            attempted_count=1,
            upserted_count=1,
            batch_count=1,
            vector_ids=(rec.vector_id,),
            duration_ms=12.5,
            upserted_at=datetime(2026, 11, 25, 18, 30, 0),
        )


def test_deterministic_fingerprint_sensitivity_and_full_vector_ids() -> None:
    """Fingerprint captures semantic/config changes cleanly and ignores timestamps."""
    ts1 = datetime(2026, 11, 25, 10, 0, 0, tzinfo=UTC)
    ts2 = datetime(2026, 11, 25, 22, 0, 0, tzinfo=UTC)

    doc_a = _sample_embedded_doc(num_chunks=2, embedded_at=ts1, batch_size=32)
    doc_b = _sample_embedded_doc(num_chunks=2, embedded_at=ts2, batch_size=64)

    fp_a = compute_ingestion_fingerprint(doc_a)
    fp_b = compute_ingestion_fingerprint(doc_b)
    assert len(fp_a) == 64
    assert fp_a == fp_b  # Timestamps and operational batch_size ignored.

    prep = prepare_vector_records(doc_a, settings=Settings())
    for idx, rec in enumerate(prep.records):
        expected_id = format_vector_id(
            document_id=doc_a.document_id,
            ingestion_fingerprint=fp_a,
            chunk_index=idx,
        )
        assert rec.vector_id == expected_id
        assert expected_id == f"{doc_a.document_id}__{fp_a}__{idx:05d}"
        assert len(expected_id) <= 512
        assert expected_id.isascii()

    # Changes to parser output, chunk text, vectors, or runtime versions change FP.
    doc_diff_parser = _sample_embedded_doc(
        num_chunks=2, parser_name="llamaparse", page_numbers=(1, 3)
    )
    doc_diff_text = _sample_embedded_doc(
        num_chunks=2,
        chunk_texts=(
            "Different chunk payload text A00",
            "Technical Kubernetes chunk payload number 001",
        ),
    )
    doc_diff_vec = _sample_embedded_doc(num_chunks=2, vec_eps=0.01)
    doc_diff_rt = _sample_embedded_doc(
        num_chunks=2, tokenizer_versions=("5.25.0", "0.23.3")
    )

    assert compute_ingestion_fingerprint(doc_diff_parser) != fp_a
    assert compute_ingestion_fingerprint(doc_diff_text) != fp_a
    assert compute_ingestion_fingerprint(doc_diff_vec) != fp_a
    assert compute_ingestion_fingerprint(doc_diff_rt) != fp_a


def test_lazy_init_default_deny_credentials_and_retry_config_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy init rejects default-deny, missing keys, and configures max_retries=0."""
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Unexpected network socket call")
        ),
    )

    # 1. Construction touches neither secrets nor SDK.
    s_no_key = Settings(pinecone_api_key=None)
    store_default = PineconeVectorStore(s_no_key)
    assert store_default._client is None

    with pytest.raises(ValueError, match="strict boolean"):
        PineconeVectorStore(s_no_key, allow_live_api="true")  # type: ignore[arg-type]

    # 2. Default allow_live_api=False refuses live initialization.
    embedded = _sample_embedded_doc(num_chunks=1)
    with pytest.raises(VectorStoreAuthError, match="allow_live_api=True"):
        store_default.upsert_embedded_document(embedded)

    # 3. allow_live_api=True with missing API key raises VectorStoreAuthError.
    with pytest.raises(VectorStoreAuthError, match="PINECONE_API_KEY"):
        PineconeVectorStore(s_no_key, allow_live_api=True).upsert_embedded_document(
            embedded
        )

    # 4. Live client passes RetryConfig(max_retries=0) and clamps timeout.
    captured_pc_calls: list[dict[str, Any]] = []
    fake_idx = _FakeIndexClient()
    fake_pc_inner = _FakePineconeClient(index_client=fake_idx)

    class _StubRetryConfig:
        def __init__(self, *, max_retries: int = 3) -> None:
            self.max_retries = max_retries

    class _StubPinecone:
        def __init__(
            self,
            *,
            api_key: str,
            timeout: float,
            retry_config: Any,
        ) -> None:
            captured_pc_calls.append(
                {
                    "api_key": api_key,
                    "timeout": timeout,
                    "max_retries": retry_config.max_retries,
                }
            )
            self.indexes = fake_pc_inner.indexes

        def index(self, name: str = "", *, host: str = "") -> _FakeIndexClient:
            return fake_pc_inner.index(name=name, host=host)

    fake_pinecone_mod = ModuleType("pinecone")
    fake_pinecone_mod.Pinecone = _StubPinecone  # type: ignore[attr-defined]
    fake_pinecone_mod.RetryConfig = _StubRetryConfig  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pinecone", fake_pinecone_mod)

    s_key = Settings(
        pinecone_api_key="pcsk_live_test_key_000", vector_store_timeout_seconds=12
    )
    live_store = PineconeVectorStore(s_key, allow_live_api=True)
    res = live_store.upsert_embedded_document(embedded)
    assert res.upserted_count == 1
    assert len(captured_pc_calls) == 1
    assert captured_pc_calls[0]["max_retries"] == 0
    assert captured_pc_calls[0]["timeout"] <= 12.0


def test_index_schema_host_namespace_and_metadata_size_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject wrong dim/metric/multi-vector schemas, unsafe hosts, and >40KB meta."""
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("No network")),
    )
    settings = Settings()
    embedded = _sample_embedded_doc(num_chunks=1)

    bad_descs = [
        _FakeIndexDescription(ready=False),
        _FakeIndexDescription(name="wrong-index"),
        _FakeIndexDescription(dimension=768),
        _FakeIndexDescription(metric="dotproduct"),
        _FakeIndexDescription(
            fields={
                "d1": _FakeDenseField(384, "cosine"),
                "d2": _FakeDenseField(384, "cosine"),
            }
        ),
        _FakeIndexDescription(
            fields={
                "d1": _FakeDenseField(384, "cosine"),
                "sp": type("_Sparse", (), {"type": "sparse_vector"})(),
            }
        ),
        _FakeIndexDescription(host=None),
        _FakeIndexDescription(host="http://insecure-host.pinecone.io"),
        _FakeIndexDescription(host="https://user:pass@host.pinecone.io"),
        _FakeIndexDescription(host="https://host.pinecone.io/extra/path"),
        _FakeIndexDescription(host="https://host.pinecone.io?token=1"),
    ]
    for desc in bad_descs:
        fake_client = _FakePineconeClient(desc=desc)
        store = PineconeVectorStore(settings, client=fake_client)
        with pytest.raises(VectorStoreError):
            store.upsert_embedded_document(embedded)
        assert fake_client.index_client.upsert_calls == []

    # Reject unauthorized/wrong namespace on verify/delete cleanly before network.
    store_ok = PineconeVectorStore(settings, client=_FakePineconeClient())
    prep = prepare_vector_records(embedded, settings=settings)
    with pytest.raises(VectorStoreError, match="namespace"):
        store_ok.verify_vectors_present(prep.records, namespace="ns-unapproved")
    with pytest.raises(VectorStoreError, match="namespace"):
        store_ok.delete_vectors([prep.records[0].vector_id], namespace="ns-unapproved")

    # Metadata > 40,960 bytes rejected cleanly without truncation pre-write.
    huge_text = "x" * 42_000
    huge_doc = _sample_embedded_doc(num_chunks=1, chunk_texts=(huge_text,))
    fake_client_huge = _FakePineconeClient()
    with pytest.raises(VectorStoreError, match="validation"):
        PineconeVectorStore(settings, client=fake_client_huge).upsert_embedded_document(
            huge_doc
        )
    assert fake_client_huge.index_client.upsert_calls == []


def test_index_schema_accepts_reserved_sparse_values_with_dense_values() -> None:
    """Permit Pinecone 10.3.0 default _sparse_values alongside valid _values field."""
    from pinecone.models.indexes.schema import (
        DenseVectorField,
        SemanticTextField,
        SparseVectorField,
    )

    settings = Settings()
    embedded = _sample_embedded_doc(num_chunks=1)

    valid_desc = _FakeIndexDescription(
        fields={
            "_sparse_values": SparseVectorField(description=None),
            "_values": DenseVectorField(
                dimension=384, metric="cosine", description=None
            ),
        }
    )
    fake_client = _FakePineconeClient(desc=valid_desc)
    res = PineconeVectorStore(settings, client=fake_client).upsert_embedded_document(
        embedded
    )
    assert res.upserted_count == 1

    rejected_descs = [
        _FakeIndexDescription(
            fields={
                "_sparse_values": SparseVectorField(description=None),
                "d1": DenseVectorField(dimension=384, metric="cosine"),
            }
        ),
        _FakeIndexDescription(
            fields={
                "_sparse_values": SparseVectorField(description=None),
            }
        ),
        _FakeIndexDescription(
            fields={
                "_sparse_values": SemanticTextField(model="llama-text-embed-v2"),
                "_values": DenseVectorField(dimension=384, metric="cosine"),
            }
        ),
        _FakeIndexDescription(
            fields={
                "_sparse_values": SparseVectorField(description=None),
                "_values": DenseVectorField(dimension=768, metric="cosine"),
            }
        ),
        _FakeIndexDescription(
            fields={
                "_sparse_values": SparseVectorField(description=None),
                "_values": DenseVectorField(dimension=384, metric="dotproduct"),
            }
        ),
    ]
    for bad_desc in rejected_descs:
        bad_client = _FakePineconeClient(desc=bad_desc)
        with pytest.raises(VectorStoreError):
            PineconeVectorStore(settings, client=bad_client).upsert_embedded_document(
                embedded
            )
        assert bad_client.index_client.upsert_calls == []


def test_request_envelope_size_accounting_and_oversized_single_record() -> None:
    """Verify request envelope size budgeting splits batches and stops oversized."""
    settings = Settings()
    # 37 KB ASCII texts fit <40 KB metadata alone, while 50 records exceed 1.8 MB.
    # alone, yet 50 chunks (>1.9MB) must split cleanly under 1,800,000 byte limit!
    texts = [f"B{i:03d} " + ("z" * 37_000) for i in range(50)]
    doc = _sample_embedded_doc(num_chunks=50, chunk_texts=texts)
    fake_client = _FakePineconeClient()
    store = PineconeVectorStore(settings, client=fake_client)
    res = store.upsert_embedded_document(doc, batch_size=50)
    assert res.upserted_count == 50
    assert res.batch_count >= 2
    for call in fake_client.index_client.upsert_calls:
        assert call["batch_size"] is None
        assert call["show_progress"] is False
        # Confirm serialized wire body respects 1,800,000 byte safety ceiling.
        body_bytes = len(
            json.dumps(
                {"vectors": call["vectors"], "namespace": call["namespace"]},
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        )
        assert body_bytes <= 1_800_000

    # Verify estimate_upsert_request_bytes counts namespace + envelope accurately.
    prep = prepare_vector_records(_sample_embedded_doc(num_chunks=2), settings=settings)
    est = estimate_upsert_request_bytes(prep.records, namespace="ns-kubernetes")
    exact_wire = len(
        json.dumps(
            {
                "vectors": [r.to_sdk_payload() for r in prep.records],
                "namespace": "ns-kubernetes",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    assert est == exact_wire

    # Single record whose envelope exceeds configured ceiling fails cleanly pre-write.
    from src.ingestion.vector_store import _split_upsert_batches

    with pytest.raises(VectorStoreError, match="Single vector record"):
        _split_upsert_batches(
            prep.records,
            namespace="ns-kubernetes",
            batch_size=50,
            max_request_bytes=1024,
        )


def test_partial_ambiguous_and_late_write_recovery_semantics() -> None:
    """Preserve recovery evidence across partial, ambiguous, and late writes."""
    settings = Settings(vector_store_timeout_seconds=10)
    doc = _sample_embedded_doc(num_chunks=5)
    prep = prepare_vector_records(doc, settings=settings, batch_size=2)
    all_ids = [r.vector_id for r in prep.records]

    # 1. Batch 1 succeeds (2 IDs), Batch 2 rejected with confirmed 400 error ->
    # VectorStorePartialWriteError carrying confirmed/failed/unattempted IDs.
    class _ConfirmedBadRequestError(Exception):
        status = 400

    fake_idx_partial = _FakeIndexClient()
    fake_idx_partial.upsert_hook = lambda call_n, vecs, ns, t: (
        _FakeUpsertResponse(len(vecs))
        if call_n == 1
        else (_ for _ in ()).throw(_ConfirmedBadRequestError("raw bad detail"))
    )
    store_partial = PineconeVectorStore(
        settings, client=_FakePineconeClient(index_client=fake_idx_partial)
    )
    with pytest.raises(VectorStorePartialWriteError) as p_exc:
        store_partial.upsert_embedded_document(doc, batch_size=2)
    recov = p_exc.value.recovery
    assert isinstance(recov, VectorOperationRecoveryDetail)
    assert recov.operation == "upsert"
    assert recov.index_name == "enterprise-agentic-rag"
    assert recov.index_host == "https://enterprise-agentic-rag-abc.svc.pinecone.io"
    assert recov.namespace == "ns-kubernetes"
    assert recov.failed_batch_index == 1
    assert recov.classification == "confirmed_rejection"
    assert recov.confirmed_vector_ids == tuple(all_ids[:2])
    assert recov.uncertain_or_failed_vector_ids == tuple(all_ids[2:4])
    assert recov.unattempted_vector_ids == tuple(all_ids[4:])

    # 2. Ambiguous response-count mismatch on batch 2 -> VectorStoreAmbiguousWriteError.
    fake_idx_mismatch = _FakeIndexClient()
    fake_idx_mismatch.upsert_hook = lambda call_n, vecs, ns, t: _FakeUpsertResponse(
        len(vecs) if call_n == 1 else len(vecs) - 1
    )
    store_mm = PineconeVectorStore(
        settings, client=_FakePineconeClient(index_client=fake_idx_mismatch)
    )
    with pytest.raises(VectorStoreAmbiguousWriteError) as mm_exc:
        store_mm.upsert_embedded_document(doc, batch_size=2)
    assert mm_exc.value.recovery is not None
    assert mm_exc.value.recovery.classification == "ambiguous_response"
    assert mm_exc.value.recovery.confirmed_vector_ids == tuple(all_ids[:2])
    assert mm_exc.value.recovery.uncertain_or_failed_vector_ids == tuple(all_ids[2:4])

    # 3. Transport timeout -> VectorStoreAmbiguousWriteError.
    fake_idx_timeout = _FakeIndexClient()
    fake_idx_timeout.upsert_hook = lambda *_a: (_ for _ in ()).throw(
        TimeoutError("socket read timeout against private host")
    )
    store_to = PineconeVectorStore(
        settings, client=_FakePineconeClient(index_client=fake_idx_timeout)
    )
    with pytest.raises(VectorStoreAmbiguousWriteError) as to_exc:
        store_to.upsert_embedded_document(doc, batch_size=2)
    assert to_exc.value.recovery is not None
    assert to_exc.value.recovery.classification == "ambiguous_transport"
    assert to_exc.value.recovery.confirmed_vector_ids == ()
    assert to_exc.value.recovery.uncertain_or_failed_vector_ids == tuple(all_ids[:2])

    # 4. Late successful partial write preserves confirmed + unattempted IDs cleanly
    # and raises VectorStorePartialWriteError with late_confirmed_deadline.
    # Clock ticks: t=0 (start), t=1 (pre-cached-idx check / after prep),
    # t=2 (pre-loop check), t=3 (pre-desc), t=4 (post-desc),
    # t=5 (after validation), t=6 (after index), t=7 (post-ensure check),
    # t=8 (pre-batch0 submit), t=15 (after batch0 > deadline=10!).
    late_clock = _StepClock([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 15.0])
    fake_idx_late = _FakeIndexClient()
    store_late = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_late),
        clock=late_clock,
    )
    with pytest.raises(VectorStorePartialWriteError) as late_exc:
        store_late.upsert_embedded_document(doc, batch_size=2, timeout_seconds=10.0)
    assert late_exc.value.recovery is not None
    assert late_exc.value.recovery.classification == "late_confirmed_deadline"
    assert late_exc.value.recovery.confirmed_vector_ids == tuple(all_ids[:2])
    assert late_exc.value.recovery.uncertain_or_failed_vector_ids == ()
    assert late_exc.value.recovery.unattempted_vector_ids == tuple(all_ids[2:])


def test_deadline_before_submit_late_confirmed_and_post_submit_errors() -> None:
    """Distinguish pre-submit deadlines, late commits, and post-submit errors."""
    settings = Settings(vector_store_timeout_seconds=10)
    doc = _sample_embedded_doc(num_chunks=4)
    prep = prepare_vector_records(doc, settings=settings, batch_size=2)
    all_ids = [r.vector_id for r in prep.records]

    # 1. Upsert expires right before batch 0 submission -> deadline_before_submit,
    # zero remote upsert calls, all IDs unattempted, VectorStoreError (not Ambiguous).
    # Ticks: 0(start), 1(post-prep), 2(ensure pre), 3(build_client), 4(pre-desc),
    # 5(post-desc), 6(post-val), 7(post-index), 8(pre-loop), 12(pre-batch0 > 10).
    pre_b0_clock = _StepClock([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 12.0])
    fake_idx_pre0 = _FakeIndexClient()
    store_pre0 = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_pre0),
        clock=pre_b0_clock,
    )
    with pytest.raises(VectorStoreError) as pre0_exc:
        store_pre0.upsert_embedded_document(doc, batch_size=2, timeout_seconds=10.0)
    assert not isinstance(pre0_exc.value, VectorStoreAmbiguousWriteError)
    assert not isinstance(pre0_exc.value, VectorStorePartialWriteError)
    assert fake_idx_pre0.upsert_calls == []
    assert pre0_exc.value.recovery is not None
    assert pre0_exc.value.recovery.classification == "deadline_before_submit"
    assert pre0_exc.value.recovery.failed_batch_index == 0
    assert pre0_exc.value.recovery.confirmed_vector_ids == ()
    assert pre0_exc.value.recovery.uncertain_or_failed_vector_ids == ()
    assert pre0_exc.value.recovery.unattempted_vector_ids == tuple(all_ids)

    # 2. Upsert succeeds batch 0, expires before submitting batch 1 ->
    # VectorStorePartialWriteError with deadline_before_submit, batch 1 unattempted.
    between_clock = _StepClock(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5, 11.0]
    )
    fake_idx_between = _FakeIndexClient()
    store_between = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_between),
        clock=between_clock,
    )
    with pytest.raises(VectorStorePartialWriteError) as btw_exc:
        store_between.upsert_embedded_document(doc, batch_size=2, timeout_seconds=10.0)
    assert len(fake_idx_between.upsert_calls) == 1
    assert btw_exc.value.recovery is not None
    assert btw_exc.value.recovery.classification == "deadline_before_submit"
    assert btw_exc.value.recovery.failed_batch_index == 1
    assert btw_exc.value.recovery.confirmed_vector_ids == tuple(all_ids[:2])
    assert btw_exc.value.recovery.uncertain_or_failed_vector_ids == ()
    assert btw_exc.value.recovery.unattempted_vector_ids == tuple(all_ids[2:])

    # 3. Single-batch late confirmed upsert (no unattempted batches left) ->
    # VectorStoreError with late_confirmed_deadline preserving all confirmed IDs.
    single_late_clock = _StepClock(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 12.0]
    )
    fake_idx_single = _FakeIndexClient()
    store_single_late = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_single),
        clock=single_late_clock,
    )
    with pytest.raises(VectorStoreError) as sl_exc:
        store_single_late.upsert_embedded_document(
            doc, batch_size=10, timeout_seconds=10.0
        )
    assert not isinstance(sl_exc.value, VectorStoreAmbiguousWriteError)
    assert not isinstance(sl_exc.value, VectorStorePartialWriteError)
    assert sl_exc.value.recovery is not None
    assert sl_exc.value.recovery.classification == "late_confirmed_deadline"
    assert sl_exc.value.recovery.confirmed_vector_ids == tuple(all_ids)
    assert sl_exc.value.recovery.uncertain_or_failed_vector_ids == ()
    assert sl_exc.value.recovery.unattempted_vector_ids == ()

    # 4. Delete expires before batch 0 & between batches -> deadline_before_submit.
    del_pre0_clock = _StepClock([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 12.0])
    fake_idx_del0 = _FakeIndexClient()
    store_del0 = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_del0),
        clock=del_pre0_clock,
    )
    with pytest.raises(VectorStoreError) as d0_exc:
        store_del0.delete_vectors(
            all_ids, namespace="ns-kubernetes", batch_size=2, timeout_seconds=10.0
        )
    assert fake_idx_del0.delete_calls == []
    assert d0_exc.value.recovery is not None
    assert d0_exc.value.recovery.operation == "delete"
    assert d0_exc.value.recovery.classification == "deadline_before_submit"
    assert d0_exc.value.recovery.uncertain_or_failed_vector_ids == ()
    assert d0_exc.value.recovery.unattempted_vector_ids == tuple(all_ids)

    del_btw_clock = _StepClock(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5, 11.0]
    )
    fake_idx_del_btw = _FakeIndexClient()
    store_del_btw = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_del_btw),
        clock=del_btw_clock,
    )
    with pytest.raises(VectorStorePartialWriteError) as db_exc:
        store_del_btw.delete_vectors(
            all_ids, namespace="ns-kubernetes", batch_size=2, timeout_seconds=10.0
        )
    assert len(fake_idx_del_btw.delete_calls) == 1
    assert db_exc.value.recovery is not None
    assert db_exc.value.recovery.operation == "delete"
    assert db_exc.value.recovery.classification == "deadline_before_submit"
    assert db_exc.value.recovery.confirmed_vector_ids == tuple(all_ids[:2])
    assert db_exc.value.recovery.uncertain_or_failed_vector_ids == ()
    assert db_exc.value.recovery.unattempted_vector_ids == tuple(all_ids[2:])

    # 5. Unexpected error inspecting upsert response (e.g. response_info getter raises)
    # and clock failure after commit preserve VectorOperationRecoveryDetail cleanly!
    class _ExplodingRespInfoResponse:
        upserted_count = 2

        @property
        def response_info(self) -> Any:
            raise RuntimeError("pcsk_secret_token_leak inside response_info")

    fake_idx_resp_err = _FakeIndexClient()
    fake_idx_resp_err.upsert_hook = lambda call_n, vecs, _ns, _t: (
        _FakeUpsertResponse(len(vecs)) if call_n == 1 else _ExplodingRespInfoResponse()
    )
    store_resp_err = PineconeVectorStore(
        settings, client=_FakePineconeClient(index_client=fake_idx_resp_err)
    )
    with pytest.raises(VectorStoreAmbiguousWriteError) as resp_exc:
        store_resp_err.upsert_embedded_document(doc, batch_size=2)
    assert "pcsk_secret_token_leak" not in str(resp_exc.value)
    assert resp_exc.value.__cause__ is None
    assert resp_exc.value.recovery is not None
    assert resp_exc.value.recovery.classification == "ambiguous_response"
    assert resp_exc.value.recovery.confirmed_vector_ids == tuple(all_ids[:2])
    assert resp_exc.value.recovery.uncertain_or_failed_vector_ids == tuple(all_ids[2:])

    # Post-commit clock failure after batch 0 (while batch 1 remains unattempted).
    calls = 0

    def _exploding_after_submit_clock() -> float:
        nonlocal calls
        calls += 1
        if calls >= 11:  # fails right after batch 0 response check
            raise RuntimeError("RAW_CLOCK_SECRET")
        return float(calls) * 0.1

    fake_idx_clk = _FakeIndexClient()
    store_clk = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_clk),
        clock=_exploding_after_submit_clock,
    )
    with pytest.raises(VectorStorePartialWriteError) as clk_exc:
        store_clk.upsert_embedded_document(doc, batch_size=2, timeout_seconds=10.0)
    assert "RAW_CLOCK_SECRET" not in str(clk_exc.value)
    assert clk_exc.value.recovery is not None
    assert clk_exc.value.recovery.classification == "post_confirmation_error"
    assert clk_exc.value.recovery.confirmed_vector_ids == tuple(all_ids[:2])
    assert clk_exc.value.recovery.uncertain_or_failed_vector_ids == ()
    assert clk_exc.value.recovery.unattempted_vector_ids == tuple(all_ids[2:])


def test_fetch_verification_uri_batching_polling_and_mismatch_detection() -> None:
    """Verify URI batch splitting, EC polling, float tolerance, and mismatches."""
    settings = Settings(ingestion_verification_max_polls=4)
    # 30 chunks with full 64-char SHA-256 IDs exceed 2,048 URI bytes in 1 request,
    # forcing URI-safe splitting across multiple fetch calls!
    doc_30 = _sample_embedded_doc(num_chunks=30)
    fake_idx = _FakeIndexClient()
    fake_pc = _FakePineconeClient(index_client=fake_idx)
    sleeps: list[float] = []
    store = PineconeVectorStore(
        settings, client=fake_pc, sleep_fn=lambda sec: sleeps.append(sec)
    )
    upsert_res = store.upsert_embedded_document(doc_30, batch_size=50)
    assert upsert_res.upserted_count == 30
    prep_30 = prepare_vector_records(doc_30, settings=settings)

    # Eventual consistency: polls 1 and 2 return empty, poll 3 returns stored records
    # (including JSON float-encoded ints like 0.0 and tiny float32 rounding delta).
    poll_batches = 0

    def _ec_fetch(
        _call_n: int, ids: Sequence[str], ns: str, _t: float | None
    ) -> _FakeFetchResponse:
        nonlocal poll_batches
        assert estimate_fetch_uri_bytes(ids, namespace=ns) <= 2048
        poll_batches += 1
        # Suppose 2 fetch batches per full poll -> batches 1..4 (polls 1 & 2) empty!
        if poll_batches <= 4:
            return _FakeFetchResponse(vectors={}, namespace=ns)
        out: dict[str, Any] = {}
        for vid in ids:
            rec = fake_idx.stored[ns][vid]
            meta = dict(rec["metadata"])
            meta["chunk_index"] = float(meta["chunk_index"])  # simulate JSON float int
            vals = list(rec["values"])
            vals[0] = float(vals[0]) + 1e-6  # small float32 difference inside 1e-4
            out[vid] = _FakeFetchedVector(vid, vals, meta)
        return _FakeFetchResponse(vectors=out, namespace=ns)

    fake_idx.fetch_hook = _ec_fetch
    ver_res = store.verify_vectors_present(
        prep_30.records,
        namespace="ns-kubernetes",
        document_id=doc_30.document_id,
        max_polls=4,
        poll_interval_seconds=0.25,
    )
    assert ver_res.verified is True
    assert ver_res.polls_used == 3
    assert len(ver_res.verified_ids) == 30
    assert sleeps == [0.25, 0.25]  # Exactly 2 sleeps between 3 polls, none after final.

    # Exhausted polls preserve missing_ids and never sleep after the final poll.
    sleeps.clear()
    fake_idx.fetch_hook = lambda _c, _ids, ns, _t: _FakeFetchResponse(
        vectors={}, namespace=ns
    )
    with pytest.raises(VectorStoreVerificationError) as miss_exc:
        store.verify_vectors_present(
            prep_30.records[:2],
            namespace="ns-kubernetes",
            max_polls=2,
            poll_interval_seconds=0.25,
        )
    assert miss_exc.value.missing_ids == tuple(r.vector_id for r in prep_30.records[:2])
    assert sleeps == [0.25]  # 2 polls -> 1 sleep only!

    # Contradictory namespace, metadata, or corrupted vector values fail IMMEDIATELY!
    doc_2 = _sample_embedded_doc(num_chunks=2)
    prep_2 = prepare_vector_records(doc_2, settings=settings)
    r0, r1 = prep_2.records
    bad_fetch_responses = [
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    r0.vector_id, list(r0.values), dict(r0.metadata)
                )
            },
            namespace="ns-intel",  # wrong namespace
        ),
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    r0.vector_id,
                    list(r0.values),
                    {**dict(r0.metadata), "text": "tampered"},
                ),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="ns-kubernetes",
        ),
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    r0.vector_id,
                    [0.0] * 384,
                    dict(r0.metadata),  # invalid vector
                ),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="ns-kubernetes",
        ),
    ]
    for bad_resp in bad_fetch_responses:
        sleeps.clear()
        fake_idx.fetch_hook = lambda _c, _ids, _ns, _t, _r=bad_resp: _r
        with pytest.raises(VectorStoreVerificationError):
            store.verify_vectors_present(
                prep_2.records, namespace="ns-kubernetes", max_polls=5
            )
        assert sleeps == []  # Immediate failure without sleeping/re-polling!


def test_explicit_safe_deletion_and_failure_contracts() -> None:
    """Explicit deletion chunks safely, blocks delete_all, and preserves recovery."""
    settings = Settings()
    doc = _sample_embedded_doc(num_chunks=5)
    prep = prepare_vector_records(doc, settings=settings)
    ids = [r.vector_id for r in prep.records]

    fake_idx = _FakeIndexClient()
    store = PineconeVectorStore(
        settings, client=_FakePineconeClient(index_client=fake_idx)
    )
    store.upsert_embedded_document(doc)

    # Reject empty/duplicate IDs before client calls.
    with pytest.raises(ValueError, match="non-empty"):
        store.delete_vectors([], namespace="ns-kubernetes")
    with pytest.raises(ValueError, match="Duplicate"):
        store.delete_vectors([ids[0], ids[0]], namespace="ns-kubernetes")

    del_res = store.delete_vectors(ids, namespace="ns-kubernetes", batch_size=2)
    assert isinstance(del_res, DeleteResult)
    assert del_res.deleted_ids == tuple(ids)
    assert del_res.batch_count == 3
    for call in fake_idx.delete_calls:
        assert call["delete_all"] is False
        assert call["filter"] is None

    # Partial confirmed deletion rejection preserves recovery detail.
    class _DeleteFailureError(Exception):
        status = 404

    fake_idx.delete_calls.clear()
    fake_idx.delete_hook = lambda call_n, *_a: (
        None
        if call_n == 1
        else (_ for _ in ()).throw(_DeleteFailureError("raw 404 detail"))
    )
    with pytest.raises(VectorStorePartialWriteError) as del_exc:
        store.delete_vectors(ids, namespace="ns-kubernetes", batch_size=2)
    assert del_exc.value.recovery is not None
    assert del_exc.value.recovery.operation == "delete"
    assert del_exc.value.recovery.confirmed_vector_ids == tuple(ids[:2])
    assert del_exc.value.recovery.uncertain_or_failed_vector_ids == tuple(ids[2:4])
    assert del_exc.value.recovery.unattempted_vector_ids == tuple(ids[4:])

    # Ambiguous deletion timeout.
    fake_idx.delete_hook = lambda *_a: (_ for _ in ()).throw(
        TimeoutError("timed out calling internal endpoint")
    )
    with pytest.raises(VectorStoreAmbiguousWriteError) as amb_del:
        store.delete_vectors(ids, namespace="ns-kubernetes", batch_size=2)
    assert amb_del.value.recovery is not None
    assert amb_del.value.recovery.classification == "ambiguous_transport"


def test_exception_sanitization_tracebacks_and_privacy_safe_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Exceptions, tracebacks, and structured logs redact secrets, text, and hosts."""
    settings = Settings(pinecone_api_key="pcsk_super_secret_999")
    doc = _sample_embedded_doc(
        num_chunks=1,
        chunk_texts=("CONFIDENTIAL_RAW_CHUNK_TEXT_DO_NOT_LOG",),
    )

    fake_idx = _FakeIndexClient()
    fake_idx.upsert_hook = lambda *_a: (_ for _ in ()).throw(
        RuntimeError("pcsk_super_secret_999 https://secret-host.internal/path RAW_LEAK")
    )
    fake_pc = _FakePineconeClient(index_client=fake_idx)
    store = PineconeVectorStore(settings, client=fake_pc)

    with pytest.raises(VectorStoreError) as exc_info:
        store.upsert_embedded_document(doc)
    tb = "".join(traceback.format_exception(exc_info.value))
    assert "pcsk_super_secret_999" not in str(exc_info.value)
    assert "pcsk_super_secret_999" not in tb
    assert "RAW_LEAK" not in tb
    assert "secret-host" not in tb
    assert "CONFIDENTIAL_RAW_CHUNK_TEXT_DO_NOT_LOG" not in tb
    assert exc_info.value.__cause__ is None

    # Normal execution emits structured metadata without raw text, URLs, or vectors.
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)
    caplog.set_level(logging.INFO)

    ok_idx = _FakeIndexClient()
    ok_store = PineconeVectorStore(
        settings, client=_FakePineconeClient(index_client=ok_idx)
    )
    prep = prepare_vector_records(doc, settings=settings)
    ok_store.upsert_embedded_document(doc)
    ok_store.verify_vectors_present(
        prep.records, namespace="ns-kubernetes", document_id=doc.document_id
    )
    ok_store.delete_vectors([prep.records[0].vector_id], namespace="ns-kubernetes")

    joined = (
        log_stream.getvalue() + "\n" + "\n".join(r.getMessage() for r in caplog.records)
    )
    assert "vectors_upserted" in joined
    assert "vectors_verified" in joined
    assert "vectors_delete_requested" in joined
    assert "pcsk_super_secret_999" not in joined
    assert "CONFIDENTIAL_RAW_CHUNK_TEXT_DO_NOT_LOG" not in joined
    assert "kubernetes.io" not in joined
    assert "enterprise-agentic-rag-abc" not in joined


def test_resolve_namespace_matches_settings() -> None:
    """Domain namespace helper maps strictly to configured production namespaces."""
    settings = Settings(
        pinecone_namespace_kubernetes="custom-k8s",
        pinecone_namespace_intel="custom-intel",
        pinecone_namespace_networking="custom-net",
    )
    assert resolve_namespace_for_domain("kubernetes", settings=settings) == "custom-k8s"
    assert resolve_namespace_for_domain("intel", settings=settings) == "custom-intel"
    assert resolve_namespace_for_domain("networking", settings=settings) == "custom-net"


def test_strict_fetch_identity_metadata_and_late_response_rejection() -> None:
    """Reject missing IDs, bad namespaces, extra metadata keys, and late fetches."""
    settings = Settings(ingestion_verification_max_polls=3)
    doc = _sample_embedded_doc(
        num_chunks=2,
        file_type="md",
        parser_name="local_text",
        source_version=None,
        page_numbers=(None, None),
    )
    prep = prepare_vector_records(doc, settings=settings)
    r0, r1 = prep.records

    fake_idx = _FakeIndexClient()
    store = PineconeVectorStore(
        settings, client=_FakePineconeClient(index_client=fake_idx)
    )

    class _NoIdVec:
        def __init__(self, values: list[float], metadata: dict[str, Any]) -> None:
            self.values = values
            self.metadata = metadata

    bad_fetch_cases = [
        # Missing namespace (None) and empty string namespace must both fail.
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    r0.vector_id, list(r0.values), dict(r0.metadata)
                ),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="",
        ),
        # vec_obj missing `.id` attribute must not default to expected vid.
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _NoIdVec(list(r0.values), dict(r0.metadata)),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="ns-kubernetes",
        ),
        # vec_obj `.id` set to None or mismatched ID.
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    None,
                    list(r0.values),
                    dict(r0.metadata),  # type: ignore[arg-type]
                ),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="ns-kubernetes",
        ),
        # Unexpected optional metadata field (`page_number` when chunk had None).
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    r0.vector_id,
                    list(r0.values),
                    {**dict(r0.metadata), "page_number": 1},
                ),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="ns-kubernetes",
        ),
        # Unexpected extra `source_version` or arbitrary unknown metadata key.
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    r0.vector_id,
                    list(r0.values),
                    {**dict(r0.metadata), "source_version": "v99"},
                ),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="ns-kubernetes",
        ),
        _FakeFetchResponse(
            vectors={
                r0.vector_id: _FakeFetchedVector(
                    r0.vector_id,
                    list(r0.values),
                    {**dict(r0.metadata), "extra_injected_key": "tamper"},
                ),
                r1.vector_id: _FakeFetchedVector(
                    r1.vector_id, list(r1.values), dict(r1.metadata)
                ),
            },
            namespace="ns-kubernetes",
        ),
    ]
    for bad_resp in bad_fetch_cases:
        fake_idx.fetch_hook = lambda _c, _ids, _ns, _t, _r=bad_resp: _r
        with pytest.raises(VectorStoreVerificationError):
            store.verify_vectors_present(
                prep.records, namespace="ns-kubernetes", max_polls=3
            )

    # Foreign/unsolicited server key is rejected cleanly without echoing foreign ID.
    foreign_resp = _FakeFetchResponse(
        vectors={
            "SECRET_FOREIGN_ID_NOT_REQUESTED": _FakeFetchedVector(
                r0.vector_id, list(r0.values), dict(r0.metadata)
            )
        },
        namespace="ns-kubernetes",
    )
    fake_idx.fetch_hook = lambda _c, _ids, _ns, _t: foreign_resp
    with pytest.raises(VectorStoreVerificationError) as foreign_exc:
        store.verify_vectors_present(prep.records, namespace="ns-kubernetes")
    assert "SECRET_FOREIGN_ID_NOT_REQUESTED" not in str(foreign_exc.value)
    assert foreign_exc.value.mismatched_ids == ()

    # Cross-batch leak: 30 chunks split into 2 URI batches; batch 1 returns a vector
    # belonging to batch 2 -> must reject immediately as out-of-batch!
    doc_30 = _sample_embedded_doc(num_chunks=30)
    prep_30 = prepare_vector_records(doc_30, settings=settings)
    other_batch_rec = prep_30.records[-1]
    fake_idx.fetch_hook = lambda call_n, ids, ns, _t: _FakeFetchResponse(
        vectors={
            other_batch_rec.vector_id: _FakeFetchedVector(
                other_batch_rec.vector_id,
                list(other_batch_rec.values),
                dict(other_batch_rec.metadata),
            )
        }
        if other_batch_rec.vector_id not in ids
        else {},
        namespace=ns,
    )
    with pytest.raises(
        VectorStoreVerificationError, match="unexpected or out-of-batch"
    ):
        store.verify_vectors_present(
            prep_30.records, namespace="ns-kubernetes", max_polls=2
        )

    # Late valid fetch response returned after deadline must fail verification!
    # Clock ticks: 0(start), 1(post-batch-split), 2(ensure pre), 3(build_client),
    # 4(pre-desc), 5(post-desc), 6(post-val), 7(post-index), 8(post-ensure),
    # 9(poll1 rem), 9.5(batch rem), 12.0(after fetch > 10!).
    late_fetch_clock = _StepClock(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5, 12.0]
    )
    fake_idx_lf = _FakeIndexClient()
    valid_fetch = _FakeFetchResponse(
        vectors={
            r.vector_id: _FakeFetchedVector(
                r.vector_id, list(r.values), dict(r.metadata)
            )
            for r in prep.records
        },
        namespace="ns-kubernetes",
    )
    fake_idx_lf.fetch_hook = lambda *_a: valid_fetch
    store_lf = PineconeVectorStore(
        settings,
        client=_FakePineconeClient(index_client=fake_idx_lf),
        clock=late_fetch_clock,
    )
    with pytest.raises(VectorStoreVerificationError, match="after operation deadline"):
        store_lf.verify_vectors_present(
            prep.records, namespace="ns-kubernetes", timeout_seconds=10.0
        )


def test_format_vector_id_model_compatibility_and_host_revalidation() -> None:
    """Enforce component ID validation, model compatibility, and host checks."""
    valid_fp = "a" * 64
    vid = format_vector_id(
        document_id="k8s-services-01",
        ingestion_fingerprint=valid_fp,
        chunk_index=7,
    )
    assert vid == f"k8s-services-01__{valid_fp}__00007"

    for bad_doc in ("ab", "UppercaseDoc", "bad_underscore", "k8s..doc", "-leading"):
        with pytest.raises(ValueError, match="document_id"):
            format_vector_id(
                document_id=bad_doc,
                ingestion_fingerprint=valid_fp,
                chunk_index=0,
            )
    for bad_fp in ("a" * 63, "a" * 65, "A" * 64, "g" * 64):
        with pytest.raises(ValueError, match="ingestion_fingerprint"):
            format_vector_id(
                document_id="k8s-doc",
                ingestion_fingerprint=bad_fp,
                chunk_index=0,
            )
    for bad_idx in (-1, True, 1.5):
        with pytest.raises(ValueError, match="chunk_index"):
            format_vector_id(
                document_id="k8s-doc",
                ingestion_fingerprint=valid_fp,
                chunk_index=bad_idx,  # type: ignore[arg-type]
            )
    # Huge chunk index making vector ID > 512 chars must fail, not truncate.
    with pytest.raises(ValueError, match="vector_id"):
        format_vector_id(
            document_id="a" * 64,
            ingestion_fingerprint=valid_fp,
            chunk_index=10**450,
        )

    # Identical 384d cosine vector with a different embedding model MUST be rejected!
    settings = Settings()
    base_doc = _sample_embedded_doc(num_chunks=1)
    other_emb_cfg = base_doc.embedding_config.model_copy(
        update={"model_name": "BAAI/bge-small-en-v1.5"}
    )
    other_model_doc = base_doc.model_copy(update={"embedding_config": other_emb_cfg})
    with pytest.raises(VectorStoreError, match="embedding model_name"):
        prepare_vector_records(other_model_doc, settings=settings)

    other_tok_cfg = base_doc.chunking_config.model_copy(
        update={"tokenizer_model_name": "BAAI/bge-small-en-v1.5"}
    )
    other_tok_doc = base_doc.model_copy(update={"chunking_config": other_tok_cfg})
    with pytest.raises(VectorStoreError, match="tokenizer_model_name"):
        prepare_vector_records(other_tok_doc, settings=settings)

    # Host revalidation succeeds on unchanged host, refuses silent host switches!
    fake_idx = _FakeIndexClient()
    fake_pc = _FakePineconeClient(
        desc=_FakeIndexDescription(
            host="https://enterprise-agentic-rag-abc.svc.pinecone.io"
        ),
        index_client=fake_idx,
    )
    store = PineconeVectorStore(settings, client=fake_pc)
    prep = prepare_vector_records(base_doc, settings=settings)
    store.upsert_embedded_document(base_doc)
    assert store.revalidate_target_index() == (
        "https://enterprise-agentic-rag-abc.svc.pinecone.io"
    )

    fake_pc.indexes._desc = _FakeIndexDescription(
        host="https://different-unexpected-host.svc.pinecone.io"
    )
    with pytest.raises(VectorStoreError, match="resolved host changed unexpectedly"):
        store.revalidate_target_index()
    with pytest.raises(VectorStoreError, match="resolved host changed unexpectedly"):
        store.delete_vectors(
            [prep.records[0].vector_id],
            namespace="ns-kubernetes",
            revalidate_index=True,
        )


def test_prepared_upsert_id_presence_and_absence_verification() -> None:
    """Test prepared-record upsert, ID-presence checks, and bounded absence polls."""
    settings = Settings(ingestion_verification_max_polls=3)
    doc = _sample_embedded_doc(num_chunks=3)
    prep = prepare_vector_records(doc, settings=settings, batch_size=2)
    ids = [r.vector_id for r in prep.records]

    fake_idx = _FakeIndexClient()
    fake_pc = _FakePineconeClient(index_client=fake_idx)
    sleeps: list[float] = []
    store = PineconeVectorStore(
        settings, client=fake_pc, sleep_fn=lambda s: sleeps.append(s)
    )

    up_res = store.upsert_prepared_vectors(prep)
    assert isinstance(up_res, UpsertResult)
    assert up_res.upserted_count == 3
    assert up_res.vector_ids == tuple(ids)
    assert len(fake_idx.upsert_calls) == 2

    # Incompatible PreparedDocumentVectors index_name rejected cleanly.
    bad_cfg = prep.config_snapshot.model_copy(update={"index_name": "other-index"})
    bad_prep = type(prep)(
        document_id=prep.document_id,
        content_hash_sha256=prep.content_hash_sha256,
        ingestion_fingerprint=prep.ingestion_fingerprint,
        namespace=prep.namespace,
        records=prep.records,
        config_snapshot=bad_cfg,
    )
    with pytest.raises(VectorStoreError, match="index_name"):
        store.upsert_prepared_vectors(bad_prep)

    # verify_ids_present succeeds when all IDs exist, checks namespace & vec.id.
    id_res = store.verify_ids_present(
        ids, namespace="ns-kubernetes", document_id=doc.document_id
    )
    assert isinstance(id_res, IdPresenceVerificationResult)
    assert id_res.verification_mode == "id_presence_only"
    assert id_res.all_present is True
    assert id_res.present_ids == tuple(ids)

    # Delete one vector externally -> verify_ids_present fails with missing_ids.
    fake_idx.stored["ns-kubernetes"].pop(ids[1])
    with pytest.raises(VectorStoreVerificationError) as miss_id_exc:
        store.verify_ids_present(
            ids,
            namespace="ns-kubernetes",
            max_polls=2,
            poll_interval_seconds=0.1,
        )
    assert miss_id_exc.value.missing_ids == (ids[1],)
    assert sleeps == [0.1]

    # Unexpected foreign vector ID in fetch response rejected immediately.
    sleeps.clear()
    fake_idx.fetch_hook = lambda _c, _ids, ns, _t: _FakeFetchResponse(
        vectors={
            "unexpected-foreign-id": _FakeFetchedVector(
                "unexpected-foreign-id", [1.0] + [0.0] * 383, {}
            )
        },
        namespace=ns,
    )
    with pytest.raises(VectorStoreVerificationError, match="unexpected"):
        store.verify_ids_present(ids, namespace="ns-kubernetes", max_polls=3)
    assert sleeps == []

    # Bounded EC absence check: poll 1 sees remaining record, poll 2 sees empty.
    fake_idx.fetch_hook = None
    poll_count = 0

    def _ec_absent(
        _call_n: int, q_ids: Sequence[str], ns: str, _t: float | None
    ) -> _FakeFetchResponse:
        nonlocal poll_count
        poll_count += 1
        if poll_count == 1:
            return _FakeFetchResponse(
                vectors={
                    q_ids[0]: _FakeFetchedVector(q_ids[0], [1.0] + [0.0] * 383, {})
                },
                namespace=ns,
            )
        return _FakeFetchResponse(vectors={}, namespace=ns)

    fake_idx.fetch_hook = _ec_absent
    abs_res = store.verify_vectors_absent(
        ids,
        namespace="ns-kubernetes",
        document_id=doc.document_id,
        max_polls=3,
        poll_interval_seconds=0.25,
    )
    assert isinstance(abs_res, AbsenceVerificationResult)
    assert abs_res.verification_mode == "fetch_absence_only"
    assert abs_res.all_absent is True
    assert abs_res.absent_ids == tuple(ids)
    assert abs_res.polls_used == 2
    assert sleeps == [0.25]

    # Exhausted absence verification raises with remaining IDs in mismatched_ids.
    sleeps.clear()
    fake_idx.fetch_hook = lambda _c, q_ids, ns, _t: _FakeFetchResponse(
        vectors={q_ids[-1]: _FakeFetchedVector(q_ids[-1], [1.0] + [0.0] * 383, {})},
        namespace=ns,
    )
    with pytest.raises(VectorStoreVerificationError) as abs_exc:
        store.verify_vectors_absent(
            ids,
            namespace="ns-kubernetes",
            max_polls=2,
            poll_interval_seconds=0.1,
        )
    assert abs_exc.value.mismatched_ids == (ids[-1],)
    assert sleeps == [0.1]
