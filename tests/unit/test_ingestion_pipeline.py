"""Offline unit & crash-recovery tests for Phase 2H IngestionPipeline."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from src.ingestion.discovery import discover_documents
from src.ingestion.embedder import EmbeddingCapabilities
from src.ingestion.models import (
    CorpusIngestionResult,
    DiscoveryError,
    IngestionRecoveryError,
    ParsedDocument,
    ParsedSegment,
    ParsingConfigSnapshot,
    RegistryCorruptionError,
    RegistryPersistenceError,
    RegistryStatusReport,
    TargetScopeMismatchError,
    VectorStoreAuthError,
    VectorStoreError,
    VectorStoreHostMismatchError,
    VectorStoreVerificationError,
)
from src.ingestion.parser import LocalTextParser
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.registry import STAGING_SUBDIR, IngestionRegistry
from src.ingestion.tokenizer import (
    MINILM_MODEL_NAME,
    TokenizerCapabilities,
    TokenizerEncoding,
)
from src.ingestion.vector_store import PineconeVectorStore

_COMMIT_SHA = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class _FakeTokenizer:
    """Deterministic fast word-span tokenizer implementing TokenizerAdapter."""

    def __init__(
        self,
        *,
        model_name: str = MINILM_MODEL_NAME,
        resolved_revision: str | None = _COMMIT_SHA,
    ) -> None:
        self._caps = TokenizerCapabilities(
            model_name=model_name,
            resolved_revision=resolved_revision,
            is_fast=True,
            reported_model_max_length=256,
            effective_max_sequence_length=256,
            special_token_count=2,
            supports_offset_mapping=True,
            transformers_version="5.24.1",
            tokenizers_version="0.23.3",
        )

    def inspect_capabilities(self) -> TokenizerCapabilities:
        return self._caps

    def encode_with_offsets(
        self, text: str, *, add_special_tokens: bool = False
    ) -> TokenizerEncoding:
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        ids = tuple(100 + idx for idx in range(len(spans)))
        if add_special_tokens:
            ids = (101, *ids, 102)
            offsets = ((0, 0), *spans, (0, 0))
            return TokenizerEncoding(input_ids=ids, offsets=offsets)
        return TokenizerEncoding(input_ids=ids, offsets=tuple(spans))

    def count_input_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
        enc = self.encode_with_offsets(text, add_special_tokens=add_special_tokens)
        return len(enc.input_ids)


class _FakeEmbedder:
    """Deterministic CPU unit-vector embedder implementing EmbeddingBackend."""

    def __init__(
        self,
        *,
        model_name: str = MINILM_MODEL_NAME,
        resolved_revision: str | None = _COMMIT_SHA,
        revision_verified: bool = True,
    ) -> None:
        self.model_name = model_name
        self.calls: list[list[str]] = []
        self._caps = EmbeddingCapabilities(
            model_name=model_name,
            resolved_revision=resolved_revision,
            revision_verified=revision_verified,
            embedding_dimension=384,
            max_sequence_length=256,
            device="cpu",
            tokenizer_is_fast=True,
            pad_token_id=0,
            has_architectural_normalize=True,
            parameter_dtype="float32",
            sentence_transformers_version="6.3.0",
            torch_version="2.15.0+cpu",
            transformers_version="5.24.1",
            tokenizers_version="0.23.3",
        )

    def inspect_capabilities(self) -> EmbeddingCapabilities:
        return self._caps

    def verify_preprocessed_batch(
        self,
        texts: Sequence[str],
        *,
        expected_input_counts: Sequence[int],
        reference_tokenizer: Any = None,
    ) -> None:
        assert len(texts) == len(expected_input_counts)
        for count in expected_input_counts:
            assert 1 <= count <= 256

    def embed_batch(
        self, texts: Sequence[str], *, batch_size: int
    ) -> Sequence[Sequence[float]]:
        self.calls.append(list(texts))
        out: list[list[float]] = []
        for idx, text in enumerate(texts):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [0.0] * 384
            hot = digest[0] % 380
            vec[hot] = 0.8
            vec[(hot + idx + 1) % 384] = 0.6
            out.append(vec)
        return out


class _CountingLocalParser(LocalTextParser):
    def __init__(self, *, max_document_bytes: int = 26_214_400) -> None:
        super().__init__(max_document_bytes=max_document_bytes)
        self.parse_count = 0

    def parse(self, document: Any, *, raw_root: Path) -> ParsedDocument:
        self.parse_count += 1
        return super().parse(document, raw_root=raw_root)


class _FakePdfParser:
    def __init__(
        self,
        *,
        tier: str = "cost_effective",
        version: str = "2026-11-19",
        sdk_version: str = "2.6.0",
    ) -> None:
        self.tier = tier
        self.version = version
        self.sdk_version = sdk_version
        self.parse_count = 0

    def parse(self, document: Any, *, raw_root: Path) -> ParsedDocument:
        self.parse_count += 1
        return ParsedDocument(
            document_id=document.provenance.document_id,
            provenance=document.provenance,
            file_type="pdf",
            content_hash_sha256=document.content_hash_sha256,
            file_size_bytes=document.file_size_bytes,
            parser_name="llamaparse",
            sdk_version=self.sdk_version,
            requested_parser_version=self.version,
            actual_parser_version=None,
            parsing_config=ParsingConfigSnapshot(
                parser_name="llamaparse",
                llamaparse_tier=self.tier,  # type: ignore[arg-type]
                llamaparse_version=self.version,
            ),
            segments=(
                ParsedSegment(
                    segment_index=0,
                    page_number=1,
                    text="Intel Ethernet 800 Series DPDK PMD guide overview.",
                ),
            ),
        )


class _FakeFetchedVec:
    def __init__(self, vid: str, values: list[float], metadata: dict[str, Any]) -> None:
        self.id = vid
        self.values = values
        self.metadata = metadata


class _FakeFetchResp:
    def __init__(self, vectors: dict[str, Any], namespace: str) -> None:
        self.vectors = vectors
        self.namespace = namespace


class _FakeUpsertResp:
    def __init__(self, count: int) -> None:
        self.upserted_count = count
        self.response_info = None


class _FakeIndexClient:
    def __init__(self) -> None:
        self.stored: dict[str, dict[str, dict[str, Any]]] = {}
        self.upsert_calls: list[list[str]] = []
        self.fetch_calls: list[tuple[list[str], str]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self.upsert_hook: Any = None
        self.fetch_hook: Any = None
        self.delete_hook: Any = None

    def upsert(
        self,
        *,
        vectors: Sequence[dict[str, Any]],
        namespace: str = "",
        batch_size: int | None = None,
        show_progress: bool = False,
        timeout: float | None = None,
    ) -> Any:
        ids = [str(v["id"]) for v in vectors]
        self.upsert_calls.append(ids)
        if self.upsert_hook is not None:
            return self.upsert_hook(len(self.upsert_calls), vectors, namespace, timeout)
        ns_map = self.stored.setdefault(namespace, {})
        for vec in vectors:
            ns_map[str(vec["id"])] = {
                "id": vec["id"],
                "values": list(vec["values"]),
                "metadata": dict(vec["metadata"]),
            }
        return _FakeUpsertResp(len(vectors))

    def fetch(
        self,
        *,
        ids: Sequence[str],
        namespace: str = "",
        timeout: float | None = None,
    ) -> Any:
        self.fetch_calls.append((list(ids), namespace))
        if self.fetch_hook is not None:
            return self.fetch_hook(len(self.fetch_calls), ids, namespace, timeout)
        ns_map = self.stored.get(namespace, {})
        found = {
            vid: _FakeFetchedVec(
                vid, list(ns_map[vid]["values"]), dict(ns_map[vid]["metadata"])
            )
            for vid in ids
            if vid in ns_map
        }
        return _FakeFetchResp(vectors=found, namespace=namespace)

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        delete_all: bool = False,
        filter: dict[str, Any] | None = None,
        namespace: str = "",
        timeout: float | None = None,
    ) -> None:
        self.delete_calls.append(
            {
                "ids": list(ids) if ids is not None else None,
                "delete_all": delete_all,
                "filter": filter,
                "namespace": namespace,
            }
        )
        if self.delete_hook is not None:
            self.delete_hook(
                len(self.delete_calls), ids, delete_all, filter, namespace, timeout
            )
            return
        ns_map = self.stored.get(namespace, {})
        for vid in ids or ():
            ns_map.pop(vid, None)


class _FakePineconeClient:
    def __init__(
        self,
        *,
        host: str = "https://enterprise-agentic-rag-abc.svc.pinecone.io",
        index_client: _FakeIndexClient | None = None,
    ) -> None:
        class _Schema:
            fields = {
                "chunk_vector": {
                    "type": "dense_vector",
                    "dimension": 384,
                    "metric": "cosine",
                }
            }

        class _Status:
            ready = True
            state = "Ready"

        class _Desc:
            def __init__(self, target_host: str) -> None:
                self.name = "enterprise-agentic-rag"
                self.host = target_host
                self.dimension = 384
                self.metric = "cosine"
                self.vector_type = "dense"
                self.status = _Status()
                self.schema = _Schema()

        class _Indexes:
            def __init__(self, desc_obj: Any) -> None:
                self._desc = desc_obj

            def describe(self, _name: str) -> Any:
                return self._desc

        self.indexes = _Indexes(_Desc(host))
        self.index_client = index_client or _FakeIndexClient()

    def index(self, name: str = "", *, host: str = "") -> _FakeIndexClient:
        return self.index_client


def _build_corpus(
    tmp_path: Path,
    entries: Sequence[dict[str, Any]],
    files: dict[str, str | bytes],
) -> tuple[Path, Path]:
    raw_root = tmp_path / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fpath = raw_root / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            fpath.write_bytes(content)
        else:
            fpath.write_text(content, encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "corpus_name": "phase2h-test-corpus",
                "documents": list(entries),
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, raw_root


def _make_pipeline(
    tmp_path: Path,
    *,
    settings: Settings | None = None,
    fake_idx: _FakeIndexClient | None = None,
    fake_pc: _FakePineconeClient | None = None,
    local_parser: _CountingLocalParser | None = None,
    pdf_parser: _FakePdfParser | None = None,
    tokenizer: _FakeTokenizer | None = None,
    embedder: _FakeEmbedder | None = None,
    max_recovery_attempts: int = 3,
) -> tuple[
    IngestionPipeline,
    _FakeIndexClient,
    _FakePineconeClient,
    _CountingLocalParser,
    _FakeEmbedder,
]:
    cfg = settings or Settings(ingestion_verification_max_polls=3)
    idx = fake_idx or _FakeIndexClient()
    pc = fake_pc or _FakePineconeClient(index_client=idx)
    store = PineconeVectorStore(cfg, client=pc, sleep_fn=lambda _s: None)
    lp = local_parser or _CountingLocalParser()
    tok = tokenizer or _FakeTokenizer()
    emb = embedder or _FakeEmbedder()
    pipe = IngestionPipeline(
        cfg,
        registry_dir=tmp_path / "processed",
        vector_store=store,
        local_parser=lp,
        pdf_parser=pdf_parser,
        tokenizer=tok,
        embedder=emb,
        max_recovery_attempts=max_recovery_attempts,
    )
    return pipe, idx, pc, lp, emb


def test_default_deny_lazy_init_and_zero_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default construction & read-only status make zero files, locks, or sockets."""

    def _deny_socket(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Unintended network socket attempt")

    monkeypatch.setattr(socket, "socket", _deny_socket)

    settings = Settings(pinecone_api_key="pcsk_secret_unused")
    default_pipe = IngestionPipeline(settings, registry_dir=tmp_path / "processed")
    assert not (tmp_path / "processed").exists()

    # Read-only inspect_status leaves directory & lock untouched.
    report = default_pipe.inspect_status()
    assert isinstance(report, RegistryStatusReport)
    assert report.registry_exists is False
    assert report.lock_present is False
    assert not (tmp_path / "processed").exists()

    # Default allow_live_api=False refuses remote calls cleanly.
    reg_dir = tmp_path / "processed"
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-services",
                "domain": "kubernetes",
                "title": "Services",
                "source_url": "https://kubernetes.io/docs/concepts/services/",
                "relative_path": "kubernetes/services.md",
            }
        ],
        {"kubernetes/services.md": "Kubernetes Service routes Pod traffic cleanly."},
    )
    disc = discover_documents(manifest, raw_root)
    with pytest.raises(VectorStoreAuthError, match="allow_live_api"):
        default_pipe.ingest_document(disc.documents[0], raw_root=raw_root)
    assert not (reg_dir / "ingestion_registry.json").exists()

    # Injected fake pipeline ALSO operates 100% with socket blocked!
    pipe, _, _, _, _ = _make_pipeline(tmp_path)
    res = pipe.ingest_corpus(manifest, raw_root)
    assert isinstance(res, CorpusIngestionResult)
    assert res.ingested_count == 1


def test_first_time_skip_provenance_config_and_force_reprocess(
    tmp_path: Path,
) -> None:
    """Cover first ingest, unchanged ID-only skip, source/config updates, & force."""
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-services",
                "domain": "kubernetes",
                "title": "Services v1",
                "source_url": "https://kubernetes.io/docs/concepts/services/",
                "relative_path": "kubernetes/services.md",
                "source_version": "1.31",
            }
        ],
        {"kubernetes/services.md": "Kubernetes Service abstracts Pod networking."},
    )
    pipe, idx, _, lp, emb = _make_pipeline(tmp_path)

    # 1. First-time ingestion -> PENDING_UPSERT -> UPSERTED_UNVERIFIED -> COMPLETED.
    res1 = pipe.ingest_corpus(manifest, raw_root)
    assert res1.ingested_count == 1
    assert idx.delete_calls == []
    active_ids_v1 = res1.outcomes[0].active_vector_ids
    assert len(active_ids_v1) == 1
    assert list((tmp_path / "processed" / STAGING_SUBDIR).iterdir()) == []

    # 2. Second run unchanged -> skipped_unchanged without calling parser or embedder!
    lp.parse_count = 0
    emb.calls.clear()
    res2 = pipe.ingest_corpus(manifest, raw_root)
    assert res2.skipped_count == 1
    assert res2.outcomes[0].status == "skipped_unchanged"
    assert res2.outcomes[0].id_presence_verification is not None
    assert (
        res2.outcomes[0].id_presence_verification.verification_mode
        == "id_presence_only"
    )
    assert res2.outcomes[0].content_verification is None
    assert lp.parse_count == 0
    assert emb.calls == []

    # 3. Mutated file between discovery and skip is caught before skip!
    disc = discover_documents(manifest, raw_root)
    (raw_root / "kubernetes/services.md").write_text(
        "MUTATED AFTER DISCOVERY!", encoding="utf-8"
    )
    with pytest.raises(DiscoveryError):
        pipe.ingest_document(disc.documents[0], raw_root=raw_root)
    # Restore original bytes; remove remote vector -> unchanged check detects missing!
    (raw_root / "kubernetes/services.md").write_text(
        "Kubernetes Service abstracts Pod networking.", encoding="utf-8"
    )
    idx.stored["ns-kubernetes"].pop(active_ids_v1[0])
    res_restore = pipe.ingest_corpus(manifest, raw_root)
    assert res_restore.updated_count == 1
    assert res_restore.outcomes[0].active_vector_ids == active_ids_v1

    # 4. Force reprocess with identical content & config must NOT delete active IDs!
    res_force = pipe.ingest_corpus(manifest, raw_root, force_reprocess=True)
    assert res_force.updated_count == 1
    assert res_force.outcomes[0].retired_vector_ids == ()
    assert idx.delete_calls == []
    assert active_ids_v1[0] in idx.stored["ns-kubernetes"]

    # 5. Provenance metadata change triggers update & safe retirement of v1!
    manifest_v2, raw_root2 = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-services",
                "domain": "kubernetes",
                "title": "Services v2 Revised",
                "source_url": "https://kubernetes.io/docs/concepts/services/",
                "relative_path": "kubernetes/services.md",
                "source_version": "1.32",
            }
        ],
        {"kubernetes/services.md": "Kubernetes Service abstracts Pod networking."},
    )
    res_prov = pipe.ingest_corpus(manifest_v2, raw_root2)
    assert res_prov.updated_count == 1
    active_ids_v2 = res_prov.outcomes[0].active_vector_ids
    assert active_ids_v2 != active_ids_v1
    assert res_prov.outcomes[0].retired_vector_ids == active_ids_v1
    assert active_ids_v1[0] not in idx.stored["ns-kubernetes"]
    assert active_ids_v2[0] in idx.stored["ns-kubernetes"]

    # 6. Chunk size config change triggers replacement & retires v2!
    cfg_chunk = Settings(chunk_size_tokens=180, chunk_overlap_tokens=20)
    pipe_chunk, _, _, _, _ = _make_pipeline(tmp_path, settings=cfg_chunk, fake_idx=idx)
    res_cfg = pipe_chunk.ingest_corpus(manifest_v2, raw_root2)
    assert res_cfg.updated_count == 1
    assert res_cfg.outcomes[0].retired_vector_ids == active_ids_v2
    assert active_ids_v2[0] not in idx.stored["ns-kubernetes"]


def test_unknown_revision_strict_reproducibility_prevention(tmp_path: Path) -> None:
    """Unknown LlamaParse backend version or unpinned model blocks silent skips."""
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "intel-dpdk",
                "domain": "intel",
                "title": "Intel DPDK Guide",
                "source_url": "https://intel.com/docs/dpdk",
                "relative_path": "intel/dpdk.pdf",
            }
        ],
        {"intel/dpdk.pdf": b"%PDF-1.4 dummy header"},
    )
    pdf_parser = _FakePdfParser()
    pipe, _, _, _, _ = _make_pipeline(tmp_path, pdf_parser=pdf_parser)

    r1 = pipe.ingest_corpus(manifest, raw_root)
    assert r1.ingested_count == 1
    assert pdf_parser.parse_count == 1

    # Strict default (strict_reproducibility=True) refuses silent skip on PDF because
    # LlamaParse actual_parser_version is None -> reprocesses conservatively!
    r2 = pipe.ingest_corpus(manifest, raw_root)
    assert r2.updated_count == 1
    assert pdf_parser.parse_count == 2
    assert (
        "llamaparse_actual_backend_version_unknown"
        in r2.outcomes[0].reproducibility_warnings
    )

    # Explicit strict_reproducibility=False permits skip with explicit warning!
    r3 = pipe.ingest_corpus(manifest, raw_root, strict_reproducibility=False)
    assert r3.skipped_count == 1
    assert pdf_parser.parse_count == 2
    assert r3.outcomes[0].reproducibility_warnings

    # Unpinned model revision ALSO prevents silent skip under strict mode.
    unpinned_tmp = tmp_path / "unpinned"
    m_md, r_md = _build_corpus(
        unpinned_tmp,
        [
            {
                "document_id": "k8s-unpinned",
                "domain": "kubernetes",
                "title": "Unpinned",
                "source_url": "https://kubernetes.io/docs/test",
                "relative_path": "kubernetes/doc.md",
            }
        ],
        {"kubernetes/doc.md": "Kubernetes doc body."},
    )
    emb_unpinned = _FakeEmbedder(resolved_revision=None, revision_verified=False)
    tok_unpinned = _FakeTokenizer(resolved_revision=None)
    pipe_unpinned, _, _, lp_unp, _ = _make_pipeline(
        unpinned_tmp, tokenizer=tok_unpinned, embedder=emb_unpinned
    )
    u1 = pipe_unpinned.ingest_corpus(m_md, r_md)
    assert u1.ingested_count == 1
    u2 = pipe_unpinned.ingest_corpus(m_md, r_md)
    assert u2.updated_count == 1
    assert lp_unp.parse_count == 2


def test_verification_failure_preserves_active_version_and_crash_recovery_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inject faults across persistence & remote boundaries and verify recovery."""
    manifest1, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-svc",
                "domain": "kubernetes",
                "title": "Services v1",
                "source_url": "https://kubernetes.io/docs/services",
                "relative_path": "kubernetes/services.md",
            }
        ],
        {"kubernetes/services.md": "Version one text."},
    )
    pipe, idx, pc, _, _ = _make_pipeline(tmp_path)
    res_v1 = pipe.ingest_corpus(manifest1, raw_root)
    v1_ids = res_v1.outcomes[0].active_vector_ids
    assert len(v1_ids) == 1

    # Update document content to v2.
    (raw_root / "kubernetes/services.md").write_text(
        "Version two replacement text.", encoding="utf-8"
    )
    reg = IngestionRegistry(tmp_path / "processed")

    # Fault A: Fail verification on replacement -> UPSERTED_UNVERIFIED preserved,
    # NEVER deletes v1_ids, NEVER auto-deletes replacement vectors!
    idx.fetch_hook = lambda *_a: _FakeFetchResp(vectors={}, namespace="ns-kubernetes")
    with pytest.raises(VectorStoreVerificationError):
        pipe.ingest_corpus(manifest1, raw_root)
    assert v1_ids[0] in idx.stored["ns-kubernetes"]
    assert idx.delete_calls == []
    st_after_ver_fail = reg.load_state_if_exists(readonly=True)
    assert st_after_ver_fail is not None
    entry_vf = st_after_ver_fail.entries["k8s-svc"]
    assert entry_vf.state == "UPSERTED_UNVERIFIED"
    assert entry_vf.active_vector_ids == v1_ids

    # Fault B: Recover when ambiguous upsert actually already wrote remote vectors ->
    # verify_vectors_present succeeds WITHOUT repeating upsert!
    idx.fetch_hook = None
    idx.upsert_calls.clear()
    rec_res = pipe.recover_document("k8s-svc")
    assert rec_res.status == "recovered"
    assert rec_res.state == "COMPLETED"
    assert idx.upsert_calls == []  # zero redundant upserts!
    v2_ids = rec_res.active_vector_ids
    assert v1_ids[0] not in idx.stored["ns-kubernetes"]
    assert v2_ids[0] in idx.stored["ns-kubernetes"]

    # Update again to v3 and test crash boundaries inside save_state & delete!
    (raw_root / "kubernetes/services.md").write_text(
        "Version three text with crash tests.", encoding="utf-8"
    )
    saved_v2_rec = dict(idx.stored["ns-kubernetes"][v2_ids[0]])

    # Fault C: Simulate crash AFTER VERIFIED_PENDING_RETIRE save and delete,
    # BEFORE retire_delete_acknowledged=True is persisted!
    orig_save = reg.save_state

    def _crash_before_retire_ack_save(state: Any, **kwargs: Any) -> Any:
        entry = state.entries.get("k8s-svc")
        if entry is not None and entry.retire_delete_acknowledged:
            raise RuntimeError("Simulated crash right after delete before save")
        return orig_save(state, **kwargs)

    monkeypatch.setattr(reg, "save_state", _crash_before_retire_ack_save)
    pipe_c = IngestionPipeline(
        Settings(ingestion_verification_max_polls=3),
        registry=reg,
        vector_store=PineconeVectorStore(
            Settings(ingestion_verification_max_polls=3),
            client=pc,
            sleep_fn=lambda _s: None,
        ),
        local_parser=_CountingLocalParser(),
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )
    with pytest.raises(RuntimeError, match="Simulated crash"):
        pipe_c.ingest_corpus(manifest1, raw_root)
    monkeypatch.undo()

    st_retire = reg.load_state_if_exists(readonly=True)
    assert st_retire is not None
    entry_r = st_retire.entries["k8s-svc"]
    assert entry_r.state == "VERIFIED_PENDING_RETIRE"
    assert entry_r.retire_delete_acknowledged is False
    assert entry_r.previous_vector_ids_pending_retire == v2_ids
    assert entry_r.pending_staging_filename is not None  # retained through retire!

    # Resuming VERIFIED_PENDING_RETIRE MUST strictly reverify replacement records
    # from retained staging first, and STOP retirement if replacement check fails!
    v3_ids = entry_r.active_vector_ids
    saved_v3_rec = idx.stored["ns-kubernetes"].pop(v3_ids[0])
    idx.delete_calls.clear()
    with pytest.raises(IngestionRecoveryError, match="Replacement verification"):
        pipe.recover_document("k8s-svc")
    assert idx.delete_calls == []  # retirement STOPPED!

    # Restore v3 remotely and partial-delete fault: batch fail leaves ALL retire IDs!
    idx.stored["ns-kubernetes"][v3_ids[0]] = saved_v3_rec
    idx.stored["ns-kubernetes"][v2_ids[0]] = saved_v2_rec  # still present to retire
    idx.delete_hook = lambda *_a: (_ for _ in ()).throw(
        TimeoutError("transient delete timeout")
    )
    pipe.reset_recovery_attempts(
        "k8s-svc", confirm_operator_reset=True, reason="restored vector"
    )
    with pytest.raises(VectorStoreError):
        pipe.recover_document("k8s-svc")
    st_partial_del = reg.load_state_if_exists(readonly=True)
    assert st_partial_del is not None
    assert (
        st_partial_del.entries["k8s-svc"].previous_vector_ids_pending_retire == v2_ids
    )

    # Fault D: Crash AFTER retire_delete_acknowledged=True save before COMPLETED ->
    # recovery finishes absence check without repeating delete!
    idx.delete_hook = None

    def _crash_before_completed_save(state: Any, **kwargs: Any) -> Any:
        entry = state.entries.get("k8s-svc")
        if entry is not None and entry.state == "COMPLETED":
            raise RuntimeError("Simulated crash before COMPLETED save")
        return orig_save(state, **kwargs)

    monkeypatch.setattr(reg, "save_state", _crash_before_completed_save)
    pipe_d = IngestionPipeline(
        Settings(ingestion_verification_max_polls=3),
        registry=reg,
        vector_store=PineconeVectorStore(
            Settings(ingestion_verification_max_polls=3),
            client=pc,
            sleep_fn=lambda _s: None,
        ),
        local_parser=_CountingLocalParser(),
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )
    with pytest.raises(RuntimeError, match="Simulated crash before COMPLETED"):
        pipe_d.recover_document("k8s-svc")
    monkeypatch.undo()
    st_ack = reg.load_state_if_exists(readonly=True)
    assert st_ack is not None
    assert st_ack.entries["k8s-svc"].state == "VERIFIED_PENDING_RETIRE"
    assert st_ack.entries["k8s-svc"].retire_delete_acknowledged is True

    idx.delete_calls.clear()
    rec_final = pipe.recover_document("k8s-svc")
    assert idx.delete_calls == []  # delete already acknowledged; ran absence check!
    assert rec_final.state == "COMPLETED"
    assert rec_final.absence_verification is not None
    assert rec_final.absence_verification.all_absent is True
    assert list((tmp_path / "processed" / STAGING_SUBDIR).iterdir()) == []


def test_recovery_exhaustion_operator_reset_and_pre_upsert_probe(
    tmp_path: Path,
) -> None:
    """Enforce bounded recovery attempts, explicit operator reset, & PENDING_UPSERT."""
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-retry",
                "domain": "kubernetes",
                "title": "Retry",
                "source_url": "https://kubernetes.io/docs/retry",
                "relative_path": "kubernetes/retry.md",
            }
        ],
        {"kubernetes/retry.md": "Kubernetes retry test document."},
    )
    idx = _FakeIndexClient()
    idx.upsert_hook = lambda *_a: (_ for _ in ()).throw(TimeoutError("remote down"))
    pipe, _, _, _, _ = _make_pipeline(tmp_path, fake_idx=idx, max_recovery_attempts=2)

    with pytest.raises(VectorStoreError):
        pipe.ingest_corpus(manifest, raw_root)

    reg = IngestionRegistry(tmp_path / "processed")
    st = reg.load_state_if_exists(readonly=True)
    assert st is not None
    assert st.entries["k8s-retry"].state == "UPSERTED_UNVERIFIED"

    # Attempt 1 & 2 fail -> 3rd blocks without touching remote!
    idx.fetch_hook = lambda *_a: _FakeFetchResp({}, "ns-kubernetes")
    with pytest.raises(VectorStoreError):
        pipe.recover_document("k8s-retry")
    with pytest.raises(VectorStoreError):
        pipe.recover_document("k8s-retry")
    with pytest.raises(IngestionRecoveryError, match="exhausted"):
        pipe.recover_document("k8s-retry")

    # Cannot auto-reset without confirm_operator_reset=True!
    with pytest.raises(IngestionRecoveryError, match="confirm_operator_reset"):
        pipe.reset_recovery_attempts("k8s-retry", reason="trying without flag")

    pipe.reset_recovery_attempts(
        "k8s-retry", confirm_operator_reset=True, reason="pinecone outage resolved"
    )
    idx.upsert_hook = None
    idx.fetch_hook = None
    done = pipe.recover_document("k8s-retry")
    assert done.state == "COMPLETED"


def test_corpus_error_modes_global_abort_and_traceback_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify continue vs fail_fast, abort on ambiguous persistence, & sanitization."""
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "doc-one",
                "domain": "kubernetes",
                "title": "Doc One",
                "source_url": "https://kubernetes.io/docs/one",
                "relative_path": "kubernetes/one.md",
            },
            {
                "document_id": "doc-two",
                "domain": "networking",
                "title": "Doc Two",
                "source_url": "https://rfc-editor.org/rfc/rfc9293",
                "relative_path": "networking/two.txt",
            },
        ],
        {
            "kubernetes/one.md": "CONFIDENTIAL_DOC_ONE_TEXT",
            "networking/two.txt": "RFC 9293 TCP specification body.",
        },
    )
    settings = Settings(
        pinecone_api_key="pcsk_super_secret_key_777",
        ingestion_verification_max_polls=2,
    )
    idx = _FakeIndexClient()
    call_n = 0

    def _fail_first_doc_only(_c: int, vecs: Sequence[dict[str, Any]], ns: str, _t: Any):
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            raise RuntimeError("pcsk_super_secret_key_777 CONFIDENTIAL_DOC_ONE_TEXT")
        ns_map = idx.stored.setdefault(ns, {})
        for v in vecs:
            ns_map[str(v["id"])] = {
                "id": v["id"],
                "values": list(v["values"]),
                "metadata": dict(v["metadata"]),
            }
        return _FakeUpsertResp(len(vecs))

    idx.upsert_hook = _fail_first_doc_only
    pipe, _, pc, _, _ = _make_pipeline(tmp_path, settings=settings, fake_idx=idx)

    # 1. fail_fast aborts on doc-one with sanitized traceback/no secret leakage.
    with pytest.raises(VectorStoreError) as ff_exc:
        pipe.ingest_corpus(manifest, raw_root, on_error="fail_fast")
    tb = "".join(traceback.format_exception(ff_exc.value))
    assert "pcsk_super_secret_key_777" not in tb
    assert "CONFIDENTIAL_DOC_ONE_TEXT" not in tb
    assert ff_exc.value.__cause__ is None

    # Clear lock state cleanly isn't needed because fail_fast released cleanly;
    # run continue mode on fresh subdir so doc-one fails and doc-two succeeds!
    cont_dir = tmp_path / "cont_run"
    manifest_c, raw_root_c = _build_corpus(
        cont_dir,
        [
            {
                "document_id": "doc-one",
                "domain": "kubernetes",
                "title": "Doc One",
                "source_url": "https://kubernetes.io/docs/one",
                "relative_path": "kubernetes/one.md",
            },
            {
                "document_id": "doc-two",
                "domain": "networking",
                "title": "Doc Two",
                "source_url": "https://rfc-editor.org/rfc/rfc9293",
                "relative_path": "networking/two.txt",
            },
        ],
        {
            "kubernetes/one.md": "CONFIDENTIAL_DOC_ONE_TEXT",
            "networking/two.txt": "RFC 9293 TCP specification body.",
        },
    )
    idx_c = _FakeIndexClient()
    idx_c.upsert_hook = lambda c, v, ns, t: (
        (_ for _ in ()).throw(
            RuntimeError("pcsk_super_secret_key_777 CONFIDENTIAL_DOC_ONE_TEXT")
        )
        if ns == "ns-kubernetes"
        else idx_c.stored.setdefault(ns, {}).update(
            {
                str(x["id"]): {
                    "id": x["id"],
                    "values": list(x["values"]),
                    "metadata": dict(x["metadata"]),
                }
                for x in v
            }
        )
        or _FakeUpsertResp(len(v))
    )
    pipe_c, _, _, _, _ = _make_pipeline(cont_dir, settings=settings, fake_idx=idx_c)
    cont_res = pipe_c.ingest_corpus(manifest_c, raw_root_c, on_error="continue")
    assert cont_res.failed_count == 1
    assert cont_res.ingested_count == 1
    assert cont_res.outcomes[0].status == "failed"
    assert "pcsk_super_secret_key_777" not in (cont_res.outcomes[0].error_message or "")
    assert cont_res.outcomes[1].status == "ingested"

    # 2. Ambiguous registry persistence (replaced_target=True) MUST abort corpus
    # execution immediately EVEN in on_error="continue" mode!
    reg_abort = IngestionRegistry(tmp_path / "abort_run" / "processed")
    manifest_a, raw_root_a = _build_corpus(
        tmp_path / "abort_run",
        [
            {
                "document_id": "doc-one",
                "domain": "kubernetes",
                "title": "Doc One",
                "source_url": "https://kubernetes.io/docs/one",
                "relative_path": "kubernetes/one.md",
            },
            {
                "document_id": "doc-two",
                "domain": "networking",
                "title": "Doc Two",
                "source_url": "https://rfc-editor.org/rfc/rfc9293",
                "relative_path": "networking/two.txt",
            },
        ],
        {
            "kubernetes/one.md": "Doc one body.",
            "networking/two.txt": "Doc two body.",
        },
    )
    idx_a = _FakeIndexClient()
    monkeypatch.setattr(
        reg_abort,
        "save_state",
        lambda _s, **_kw: (_ for _ in ()).throw(
            RegistryPersistenceError("ambiguous fsync", replaced_target=True)
        ),
    )
    pipe_abort = IngestionPipeline(
        settings,
        registry=reg_abort,
        vector_store=PineconeVectorStore(
            settings,
            client=_FakePineconeClient(index_client=idx_a),
            sleep_fn=lambda _s: None,
        ),
        local_parser=_CountingLocalParser(),
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )
    with pytest.raises(RegistryPersistenceError) as p_err:
        pipe_abort.ingest_corpus(manifest_a, raw_root_a, on_error="continue")
    assert p_err.value.replaced_target is True
    assert idx_a.upsert_calls == []  # aborted before any remote write!
    monkeypatch.undo()

    # Corrupted registry also aborts immediately in continue mode.
    (tmp_path / "abort_run" / "processed" / "ingestion_registry.json").write_text(
        "{corrupt", encoding="utf-8"
    )
    with pytest.raises(RegistryCorruptionError):
        pipe_abort.ingest_corpus(manifest_a, raw_root_a, on_error="continue")


def test_pending_upsert_recovery_uses_bounded_eventual_consistency_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PENDING_UPSERT polls for EC visibility before repeating remote upserts."""
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-ec",
                "domain": "kubernetes",
                "title": "EC Probe",
                "source_url": "https://kubernetes.io/docs/ec",
                "relative_path": "kubernetes/ec.md",
            }
        ],
        {"kubernetes/ec.md": "Kubernetes eventual consistency recovery check."},
    )
    pipe, idx, pc, _, _ = _make_pipeline(tmp_path)
    reg = IngestionRegistry(tmp_path / "processed")

    # Simulate a crash after remote upsert but before leaving PENDING_UPSERT.
    orig_save = reg.save_state

    def _crash_after_pending_save(state: Any, **kwargs: Any) -> Any:
        entry = state.entries.get("k8s-ec")
        if entry is not None and entry.state == "UPSERTED_UNVERIFIED":
            raise RuntimeError("Simulated crash before UPSERTED_UNVERIFIED save")
        return orig_save(state, **kwargs)

    monkeypatch.setattr(reg, "save_state", _crash_after_pending_save)
    pipe_crash = IngestionPipeline(
        Settings(ingestion_verification_max_polls=3),
        registry=reg,
        vector_store=PineconeVectorStore(
            Settings(ingestion_verification_max_polls=3),
            client=pc,
            sleep_fn=lambda _s: None,
        ),
        local_parser=_CountingLocalParser(),
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )
    with pytest.raises(RuntimeError, match="Simulated crash"):
        pipe_crash.ingest_corpus(manifest, raw_root)
    monkeypatch.undo()

    st = reg.load_state_if_exists(readonly=True)
    assert st is not None
    assert st.entries["k8s-ec"].state == "PENDING_UPSERT"

    # Poll 1 sees missing vectors; poll 2 sees all records -> must NOT repeat upsert!
    idx.upsert_calls.clear()
    fetch_attempt = 0

    def _ec_fetch(
        _call_n: int, ids: Sequence[str], namespace: str, _timeout: Any
    ) -> _FakeFetchResp:
        nonlocal fetch_attempt
        fetch_attempt += 1
        if fetch_attempt == 1:
            return _FakeFetchResp(vectors={}, namespace=namespace)
        ns_map = idx.stored.get(namespace, {})
        found = {
            vid: _FakeFetchedVec(
                vid, list(ns_map[vid]["values"]), dict(ns_map[vid]["metadata"])
            )
            for vid in ids
            if vid in ns_map
        }
        return _FakeFetchResp(vectors=found, namespace=namespace)

    idx.fetch_hook = _ec_fetch
    rec = pipe.recover_document("k8s-ec")
    assert rec.status == "recovered"
    assert rec.state == "COMPLETED"
    assert idx.upsert_calls == []
    assert rec.content_verification is not None
    assert rec.content_verification.polls_used == 2


def test_typed_global_safety_failures_abort_continue_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host mismatch & target scope mismatch abort even in on_error='continue' mode."""
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "doc-one",
                "domain": "kubernetes",
                "title": "Doc One",
                "source_url": "https://kubernetes.io/docs/one",
                "relative_path": "kubernetes/one.md",
            },
            {
                "document_id": "doc-two",
                "domain": "networking",
                "title": "Doc Two",
                "source_url": "https://rfc-editor.org/rfc/rfc9293",
                "relative_path": "networking/two.txt",
            },
        ],
        {
            "kubernetes/one.md": "Kubernetes body one.",
            "networking/two.txt": "Networking body two.",
        },
    )
    pipe, _, pc, _, emb = _make_pipeline(tmp_path)

    # 1. Host mismatch during doc ingestion aborts continue mode.
    orig_reval = pipe._get_vector_store().revalidate_target_index
    calls = 0

    def _host_flip(*_a: Any, **_kw: Any) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return orig_reval()
        raise VectorStoreHostMismatchError("host switched mid-run")

    monkeypatch.setattr(pipe._get_vector_store(), "revalidate_target_index", _host_flip)
    with pytest.raises(VectorStoreHostMismatchError):
        pipe.ingest_corpus(manifest, raw_root, on_error="continue")
    monkeypatch.undo()

    # 2. TargetScopeMismatchError inside per-doc loop aborts continue mode.
    pipe2, _, _, _, emb2 = _make_pipeline(tmp_path / "scope_run")
    orig_caps = emb2.inspect_capabilities
    cap_calls = 0

    def _bad_model_midrun() -> EmbeddingCapabilities:
        nonlocal cap_calls
        cap_calls += 1
        caps = orig_caps()
        if cap_calls >= 2:
            return caps.model_copy(update={"model_name": "BAAI/other-model"})
        return caps

    monkeypatch.setattr(emb2, "inspect_capabilities", _bad_model_midrun)
    with pytest.raises(TargetScopeMismatchError):
        pipe2.ingest_corpus(manifest, raw_root, on_error="continue")


def test_recovery_probe_exception_boundary_does_not_repeat_upsert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promotion or retirement failure must not trigger another upsert."""
    manifest, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-bound",
                "domain": "kubernetes",
                "title": "Boundary Test",
                "source_url": "https://kubernetes.io/docs/bound",
                "relative_path": "kubernetes/bound.md",
            }
        ],
        {"kubernetes/bound.md": "Kubernetes boundary isolation text."},
    )
    pipe, idx, _, _, _ = _make_pipeline(tmp_path)
    idx.fetch_hook = lambda *_a: _FakeFetchResp(vectors={}, namespace="ns-kubernetes")
    with pytest.raises(VectorStoreVerificationError):
        pipe.ingest_corpus(manifest, raw_root)

    # Now remote vectors ARE present, but promotion fails after probe succeeds!
    idx.fetch_hook = None
    idx.upsert_calls.clear()

    def _boom_promote(**_kw: Any) -> Any:
        raise VectorStoreError("Simulated post-probe promotion failure")

    monkeypatch.setattr(pipe, "_verify_and_promote_and_retire", _boom_promote)
    with pytest.raises(VectorStoreError, match="post-probe promotion"):
        pipe.recover_document("k8s-bound")
    assert idx.upsert_calls == []


def test_acknowledged_retirement_recovery_handles_ec_retry_and_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test acknowledged retirement: delayed absence, retry, and malformed data."""
    manifest1, raw_root = _build_corpus(
        tmp_path,
        [
            {
                "document_id": "k8s-retire",
                "domain": "kubernetes",
                "title": "Retire v1",
                "source_url": "https://kubernetes.io/docs/retire",
                "relative_path": "kubernetes/retire.md",
            }
        ],
        {"kubernetes/retire.md": "Version one text for retirement."},
    )
    pipe, idx, pc, _, _ = _make_pipeline(tmp_path)
    res_v1 = pipe.ingest_corpus(manifest1, raw_root)
    v1_id = res_v1.outcomes[0].active_vector_ids[0]

    # Update to v2, crashing AFTER retire_delete_acknowledged=True is saved.
    (raw_root / "kubernetes/retire.md").write_text(
        "Version two text for retirement.", encoding="utf-8"
    )
    reg = IngestionRegistry(tmp_path / "processed")
    orig_save = reg.save_state

    def _crash_before_completed(state: Any, **kwargs: Any) -> Any:
        entry = state.entries.get("k8s-retire")
        if entry is not None and entry.state == "COMPLETED":
            raise RuntimeError("Simulated crash after ack before COMPLETED")
        return orig_save(state, **kwargs)

    monkeypatch.setattr(reg, "save_state", _crash_before_completed)
    pipe_c = IngestionPipeline(
        Settings(ingestion_verification_max_polls=2),
        registry=reg,
        vector_store=PineconeVectorStore(
            Settings(ingestion_verification_max_polls=2),
            client=pc,
            sleep_fn=lambda _s: None,
        ),
        local_parser=_CountingLocalParser(),
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )
    with pytest.raises(RuntimeError, match="Simulated crash after ack"):
        pipe_c.ingest_corpus(manifest1, raw_root)
    monkeypatch.undo()

    # Case A: Put v1 back temporarily so first absence poll sees it, second sees absent!
    # Wait: v1 is still absent after first delete; put a dummy copy for 1 poll only.
    st_ack = reg.load_state_if_exists(readonly=True)
    assert st_ack is not None
    v2_id = st_ack.entries["k8s-retire"].active_vector_ids[0]
    v2_rec = dict(idx.stored["ns-kubernetes"][v2_id])
    idx.delete_calls.clear()

    poll_n = 0

    def _delayed_absence_fetch(
        _call_n: int, ids: Sequence[str], namespace: str, _t: Any
    ) -> _FakeFetchResp:
        nonlocal poll_n
        if v1_id in ids:
            poll_n += 1
            if poll_n == 1:
                return _FakeFetchResp(
                    vectors={
                        v1_id: _FakeFetchedVec(
                            v1_id, list(v2_rec["values"]), dict(v2_rec["metadata"])
                        )
                    },
                    namespace=namespace,
                )
            return _FakeFetchResp(vectors={}, namespace=namespace)
        return _FakeFetchResp(
            vectors={
                v2_id: _FakeFetchedVec(
                    v2_id, list(v2_rec["values"]), dict(v2_rec["metadata"])
                )
            },
            namespace=namespace,
        )

    idx.fetch_hook = _delayed_absence_fetch
    res_ec = pipe.recover_document("k8s-retire")
    assert res_ec.state == "COMPLETED"
    assert idx.delete_calls == []  # Completed via EC polling without repeat delete!

    # Case B: Retry deletion when absence polls exhaust with remaining IDs.
    idx.fetch_hook = None
    (raw_root / "kubernetes/retire.md").write_text(
        "Version three text for bounded retry.", encoding="utf-8"
    )
    monkeypatch.setattr(reg, "save_state", _crash_before_completed)
    with pytest.raises(RuntimeError, match="Simulated crash after ack"):
        pipe_c.ingest_corpus(manifest1, raw_root)
    monkeypatch.undo()

    # Re-insert v2 to trigger one bounded delete retry.
    idx.stored["ns-kubernetes"][v2_id] = v2_rec
    idx.delete_calls.clear()
    res_retry = pipe.recover_document("k8s-retire")
    assert res_retry.state == "COMPLETED"
    assert len(idx.delete_calls) == 1
    assert idx.delete_calls[0]["ids"] == [v2_id]
    assert v2_id not in idx.stored["ns-kubernetes"]

    # Case C: A malformed response with mismatched vector ID must not delete.
    (raw_root / "kubernetes/retire.md").write_text(
        "Version four text for malformed check.", encoding="utf-8"
    )
    monkeypatch.setattr(reg, "save_state", _crash_before_completed)
    with pytest.raises(RuntimeError, match="Simulated crash after ack"):
        pipe_c.ingest_corpus(manifest1, raw_root)
    monkeypatch.undo()

    st_ack4 = reg.load_state_if_exists(readonly=True)
    assert st_ack4 is not None
    v4_id = st_ack4.entries["k8s-retire"].active_vector_ids[0]
    v3_id = st_ack4.entries["k8s-retire"].previous_vector_ids_pending_retire[0]
    v4_rec = dict(idx.stored["ns-kubernetes"][v4_id])
    idx.delete_calls.clear()

    def _malformed_absence_fetch(
        _call_n: int, ids: Sequence[str], namespace: str, _t: Any
    ) -> _FakeFetchResp:
        if v3_id in ids:
            return _FakeFetchResp(
                vectors={
                    v3_id: _FakeFetchedVec(
                        "wrong-id", list(v4_rec["values"]), dict(v4_rec["metadata"])
                    )
                },
                namespace=namespace,
            )
        return _FakeFetchResp(
            vectors={
                v4_id: _FakeFetchedVec(
                    v4_id, list(v4_rec["values"]), dict(v4_rec["metadata"])
                )
            },
            namespace=namespace,
        )

    idx.fetch_hook = _malformed_absence_fetch
    with pytest.raises(VectorStoreVerificationError, match="mismatch"):
        pipe.recover_document("k8s-retire")
    assert idx.delete_calls == []  # Malformed response never triggers retry delete!
