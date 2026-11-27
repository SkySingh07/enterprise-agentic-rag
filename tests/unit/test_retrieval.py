"""Offline unit tests for Phase 3A query embedding, Pinecone retrieval, and CLI."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import Settings
from scripts.retrieve_chunks import run_retrieval_cli
from src.ingestion.embedder import EmbeddingCapabilities
from src.ingestion.tokenizer import TokenizerCapabilities
from src.ingestion.vector_store import PineconeVectorStore
from src.retrieval import (
    PineconeRetriever,
    QueryEmbeddingError,
    VectorQueryError,
    embed_query,
)


class _FakeTokenizer:
    def __init__(
        self,
        *,
        max_sequence_length: int = 256,
        token_ids: tuple[int, ...] = (101, 2001, 2002, 102),
        revision: str = "a" * 40,
    ) -> None:
        self._max_seq = max_sequence_length
        self._token_ids = token_ids
        self._revision = revision

    def inspect_capabilities(self) -> TokenizerCapabilities:
        return TokenizerCapabilities(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            resolved_revision=self._revision,
            is_fast=True,
            reported_model_max_length=self._max_seq,
            effective_max_sequence_length=self._max_seq,
            special_token_count=2,
            supports_offset_mapping=True,
            transformers_version="5.0.0",
            tokenizers_version="0.22.0",
        )

    def encode_with_offsets(self, text: str, *, add_special_tokens: bool = True) -> Any:
        return SimpleNamespace(
            input_ids=self._token_ids,
            offsets=tuple((0, 1) for _ in self._token_ids),
        )


class _FakeEmbedder:
    def __init__(
        self,
        *,
        vector: list[float] | None = None,
        revision: str = "a" * 40,
    ) -> None:
        self._vector = vector if vector is not None else [3.0] + [0.0] * 383
        self._revision = revision

    def inspect_capabilities(self) -> EmbeddingCapabilities:
        return EmbeddingCapabilities(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            resolved_revision=self._revision,
            revision_verified=True,
            embedding_dimension=384,
            max_sequence_length=256,
            device="cpu",
            tokenizer_is_fast=True,
            pad_token_id=0,
            default_prompt_name=None,
            do_lower_case=True,
            has_architectural_normalize=True,
            parameter_dtype="float32",
            sentence_transformers_version="6.3.0",
            torch_version="2.0.0",
            transformers_version="5.0.0",
            tokenizers_version="0.22.0",
        )

    def verify_preprocessed_batch(
        self,
        texts: Any,
        *,
        expected_input_counts: Any,
        reference_tokenizer: Any = None,
    ) -> None:
        return None

    def embed_batch(self, texts: Any, *, batch_size: int) -> list[list[float]]:
        return [list(self._vector)]


def _valid_meta(
    *,
    doc_id: str = "k8s-network-policies",
    domain: str = "kubernetes",
    text: str = "NetworkPolicies control traffic flow at the IP address or port level.",
) -> dict[str, Any]:
    return {
        "document_id": doc_id,
        "domain": domain,
        "title": "Kubernetes Concepts: Network Policies",
        "source_url": "https://kubernetes.io/docs/concepts/services-networking/network-policies/",
        "content_hash_sha256": "b" * 64,
        "ingestion_fingerprint": "c" * 64,
        "chunk_index": 0.0,  # JSON/protobuf float integer representation
        "segment_index": 0,
        "char_start": 0,
        "char_end": len(text),
        "text": text,
        "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
    }


def test_embed_query_normalizes_and_enforces_token_limits() -> None:
    """Query embedding produces finite L2-normalized 384d vector and blocks overflow."""
    settings = Settings(_env_file=None)
    vec = embed_query(
        "  How do NetworkPolicies work?  ",
        settings=settings,
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )
    assert len(vec) == 384
    assert math.isclose(math.hypot(*vec), 1.0, abs_tol=1e-6)
    assert math.isclose(vec[0], 1.0, abs_tol=1e-6)

    with pytest.raises(QueryEmbeddingError, match="non-empty"):
        embed_query("   ", settings=settings)

    with pytest.raises(QueryEmbeddingError, match="max_sequence_length"):
        embed_query(
            "too long",
            settings=settings,
            tokenizer=_FakeTokenizer(token_ids=tuple(range(257))),
            embedder=_FakeEmbedder(),
        )

    with pytest.raises(QueryEmbeddingError, match="non-finite"):
        embed_query(
            "nan",
            settings=settings,
            tokenizer=_FakeTokenizer(),
            embedder=_FakeEmbedder(vector=[float("nan")] + [0.0] * 383),
        )


def test_retriever_merges_namespaces_and_ranks_globally() -> None:
    """Merge 5 candidates per namespace into deterministic global top-5."""
    settings = Settings(_env_file=None)
    k8s_matches = [
        SimpleNamespace(
            id=f"k8s-vec-{i}",
            score=0.90 - i * 0.05,
            metadata=_valid_meta(doc_id="k8s-pods", domain="kubernetes"),
        )
        for i in range(5)
    ]
    net_matches = [
        SimpleNamespace(
            id=f"net-vec-{i}",
            score=0.92 - i * 0.05,
            metadata=_valid_meta(doc_id="ietf-rfc-9293", domain="networking"),
        )
        for i in range(5)
    ]

    class _FakeIndex:
        def query(self, **kwargs: Any) -> Any:
            ns = kwargs["namespace"]
            assert kwargs["top_k"] == 5
            assert kwargs["include_metadata"] is True
            assert kwargs["include_values"] is False
            matches = k8s_matches if ns == "ns-kubernetes" else net_matches
            return SimpleNamespace(namespace=ns, matches=matches)

    class _FakeClient:
        class _Indexes:
            @staticmethod
            def describe(name: str) -> Any:
                return SimpleNamespace(
                    name="enterprise-agentic-rag",
                    status=SimpleNamespace(ready=True),
                    dimension=384,
                    metric="cosine",
                    host="https://example.svc.pinecone.io",
                )

        indexes = _Indexes()

        @staticmethod
        def index(host: str) -> _FakeIndex:
            return _FakeIndex()

    store = PineconeVectorStore(settings, client=_FakeClient())
    retriever = PineconeRetriever(
        settings,
        vector_store=store,
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )
    result = retriever.retrieve("What is TCP SYN?")

    assert result.namespaces_queried == ("ns-kubernetes", "ns-networking")
    assert result.per_namespace_counts == {"ns-kubernetes": 5, "ns-networking": 5}
    assert len(result.chunks) == 5
    assert [c.vector_id for c in result.chunks] == [
        "net-vec-0",
        "k8s-vec-0",
        "net-vec-1",
        "k8s-vec-1",
        "net-vec-2",
    ]
    assert result.chunks[0].chunk_index == 0


def test_retriever_handles_empty_and_rejects_failures_and_malformed_data() -> None:
    """Empty matches succeed; failed namespace, timeout, or bad metadata fail."""
    settings = Settings(_env_file=None)

    class _EmptyStore:
        def query_namespace(self, **kwargs: Any) -> Any:
            return SimpleNamespace(namespace=kwargs["namespace"], matches=[])

    empty_res = PineconeRetriever(
        settings,
        vector_store=_EmptyStore(),  # type: ignore[arg-type]
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    ).retrieve("empty query")
    assert empty_res.chunks == ()
    assert empty_res.per_namespace_counts == {"ns-kubernetes": 0, "ns-networking": 0}

    class _PartialFailStore:
        def query_namespace(self, **kwargs: Any) -> Any:
            if kwargs["namespace"] == "ns-networking":
                raise TimeoutError("timed out")
            return SimpleNamespace(namespace="ns-kubernetes", matches=[])

    with pytest.raises(VectorQueryError, match="ns-networking"):
        PineconeRetriever(
            settings,
            vector_store=_PartialFailStore(),  # type: ignore[arg-type]
            tokenizer=_FakeTokenizer(),
            embedder=_FakeEmbedder(),
        ).retrieve("partial failure")

    class _BadScoreStore:
        def query_namespace(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                namespace=kwargs["namespace"],
                matches=[
                    SimpleNamespace(
                        id="v1",
                        score=float("nan"),
                        metadata=_valid_meta(),
                    )
                ],
            )

    with pytest.raises(VectorQueryError, match="metadata validation"):
        PineconeRetriever(
            settings,
            vector_store=_BadScoreStore(),  # type: ignore[arg-type]
            tokenizer=_FakeTokenizer(),
            embedder=_FakeEmbedder(),
        ).retrieve("bad score")

    class _MissingMetaStore:
        def query_namespace(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                namespace=kwargs["namespace"],
                matches=[SimpleNamespace(id="v1", score=0.5, metadata=None)],
            )

    with pytest.raises(VectorQueryError, match="missing metadata"):
        PineconeRetriever(
            settings,
            vector_store=_MissingMetaStore(),  # type: ignore[arg-type]
            tokenizer=_FakeTokenizer(),
            embedder=_FakeEmbedder(),
        ).retrieve("missing meta")

    with pytest.raises(VectorQueryError, match="per_namespace_top_k must be >= top_k"):
        PineconeRetriever(
            settings,
            vector_store=_EmptyStore(),  # type: ignore[arg-type]
            tokenizer=_FakeTokenizer(),
            embedder=_FakeEmbedder(),
        ).retrieve("bad k", per_namespace_top_k=3, top_k=5)


def test_retriever_enforces_default_deny_without_live_opt_in() -> None:
    """Default allow_live_api=False blocks live Pinecone calls."""
    settings = Settings(_env_file=None)
    retriever = PineconeRetriever(
        settings,
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
        allow_live_api=False,
    )
    with pytest.raises(VectorQueryError, match="ns-kubernetes"):
        retriever.retrieve("test query")


def test_retrieve_cli_dry_run_and_validation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI dry-run runs offline without Pinecone and enforces per_namespace_top_k."""
    settings = Settings(_env_file=None)
    rc = run_retrieval_cli(
        query="What is VXLAN?",
        live=False,
        settings=settings,
        embed_fn=lambda q, settings: (1.0,) + (0.0,) * 383,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out
    assert "dim=384" in out

    with pytest.raises(ValueError, match="per_namespace_top_k must be >= top_k"):
        run_retrieval_cli(
            query="What is VXLAN?",
            per_namespace_top_k=2,
            top_k=5,
            live=False,
            settings=settings,
        )


def test_vector_query_error_preserves_sanitized_diagnostics_without_leakage() -> None:
    """Diagnostics preserve stage/class/status/timing and never leak raw secrets."""
    settings = Settings(_env_file=None, pinecone_api_key="pcsk_super_secret_999")

    class _SdkError(RuntimeError):
        status = 503

    class _FailingClient:
        class _Indexes:
            @staticmethod
            def describe(name: str) -> Any:
                raise _SdkError("raw secret pcsk_super_secret_999 leaked by sdk")

        indexes = _Indexes()

    store = PineconeVectorStore(settings, client=_FailingClient())
    retriever = PineconeRetriever(
        settings,
        vector_store=store,
        tokenizer=_FakeTokenizer(),
        embedder=_FakeEmbedder(),
    )

    with pytest.raises(VectorQueryError) as exc_info:
        retriever.retrieve("sensitive user question text")

    err = exc_info.value
    assert err.diagnostic is not None
    assert err.diagnostic.stage == "describe"
    assert err.diagnostic.exception_class == "_SdkError"
    assert err.diagnostic.http_status == 503
    assert err.diagnostic.namespace == "ns-kubernetes"
    assert err.diagnostic.elapsed_ms >= 0.0
    diag_str = err.format_diagnostic()
    assert diag_str is not None
    assert "stage=describe" in diag_str
    assert "http_status=503" in diag_str
    assert "pcsk_super_secret_999" not in str(err)
    assert "pcsk_super_secret_999" not in diag_str
    assert "sensitive user question text" not in diag_str
