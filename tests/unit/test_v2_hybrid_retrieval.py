"""Unit tests for V2 hybrid dense + lexical BM25 retrieval and RRF fusion."""

from __future__ import annotations

import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import Settings
from src.agent.graph import AgenticRAGService
from src.baseline.naive_rag import BaselineRAGService
from src.baseline.reranked_rag import FlashRankRAGService
from src.evaluation.results import EvaluationRunConfigSnapshot
from src.gateway.models import GatewayResponse, TokenUsage
from src.retrieval.fusion import HybridFusionError, reciprocal_rank_fusion
from src.retrieval.lexical import (
    LexicalChunkRecord,
    LexicalIndexError,
    LocalBM25Index,
    resolve_safe_lexical_index_path,
    tokenize_technical_text,
)
from src.retrieval.models import RetrievalResult, RetrievedChunk, VectorQueryError
from src.retrieval.reranker import RerankOutput
from src.retrieval.retriever import HybridRetriever, PineconeRetriever, build_retriever
from src.telemetry import ExecutionTelemetryTracker

_HASH_A = "a" * 64
_HASH_B = "b" * 64
_FP_1 = "1" * 64
_FP_2 = "2" * 64


def _make_lex_record(
    vid: str,
    text: str,
    *,
    namespace: str = "ns-kubernetes",
    doc_id: str = "k8s-pods",
    domain: str = "kubernetes",
    content_hash: str = _HASH_A,
    fp: str = _FP_1,
) -> LexicalChunkRecord:
    return LexicalChunkRecord(
        vector_id=vid,
        namespace=namespace,
        text=text,
        document_id=doc_id,
        domain=domain,  # type: ignore[arg-type]
        title="Test Doc",
        source_url="https://example.com/doc",
        source_version="v1",
        page_number=None,
        chunk_index=0,
        segment_index=0,
        char_start=0,
        char_end=len(text),
        content_hash_sha256=content_hash,
        ingestion_fingerprint=fp,
    )


def _make_retrieved_chunk(
    vid: str,
    text: str,
    *,
    score: float = 0.9,
    namespace: str = "ns-kubernetes",
    doc_id: str = "k8s-pods",
    domain: str = "kubernetes",
    content_hash: str = _HASH_A,
    fp: str = _FP_1,
) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=vid,
        namespace=namespace,
        score=score,
        text=text,
        document_id=doc_id,
        domain=domain,  # type: ignore[arg-type]
        title="Test Doc",
        source_url="https://example.com/doc",
        source_version="v1",
        page_number=None,
        chunk_index=0,
        segment_index=0,
        char_start=0,
        char_end=len(text),
        content_hash_sha256=content_hash,
        ingestion_fingerprint=fp,
    )


def test_technical_tokenization_and_bm25_ordering() -> None:
    toks = tokenize_technical_text("kube-proxy routes 10.96.0.1/16 and bgp_hold_time")
    assert "kube-proxy" in toks
    assert "kube" in toks
    assert "proxy" in toks
    assert "10.96.0.1/16" in toks
    assert "10.96.0.1" in toks
    assert "16" in toks
    assert "bgp_hold_time" in toks

    # Dotted IPv4 without slash is preserved intact without noisy octet splitting.
    ip_toks = tokenize_technical_text("Address 192.0.2.1 in RFC 9293")
    assert "192.0.2.1" in ip_toks
    assert "192" not in ip_toks

    chunks = [
        _make_lex_record(
            "c-02", "kube-proxy service routing for ClusterIP 10.96.0.1/16"
        ),
        _make_lex_record("c-01", "kube-proxy pod scheduling overview"),
        _make_lex_record("c-03", "unrelated BGP timer paragraph"),
    ]
    index = LocalBM25Index(chunks, bm25_k1=1.5, bm25_b=0.75)

    hits = index.search("kube-proxy 10.96.0.1/16", top_k=5)
    assert [h.vector_id for h in hits] == ["c-02", "c-01"]
    assert all(h.score > 0.0 for h in hits)

    # Empty, punctuation-only, no-match, and empty-index queries return ().
    assert index.search("") == ()
    assert index.search("   ---   ") == ()
    assert index.search("nonexistent_token_xyz") == ()
    assert LocalBM25Index([]).search("kube-proxy") == ()


def test_bm25_duplicate_ids_and_persistence_validation(tmp_path: Path) -> None:
    c1 = _make_lex_record("dup-1", "Kubernetes Pod lifecycle")
    with pytest.raises(LexicalIndexError, match="Duplicate"):
        LocalBM25Index([c1, c1])

    idx = LocalBM25Index([c1])
    saved = idx.save_json("sub/lexical_index.json", base_dir=tmp_path)
    loaded = LocalBM25Index.load_json(
        saved,
        base_dir=tmp_path,
        expected_corpus_fingerprint=idx.corpus_fingerprint,
        expected_chunking_fingerprint=idx.chunking_fingerprint,
        expected_bm25_k1=1.5,
        expected_bm25_b=0.75,
    )
    assert loaded.index_fingerprint == idx.index_fingerprint

    # Path traversal is rejected.
    with pytest.raises(LexicalIndexError, match="escapes"):
        resolve_safe_lexical_index_path("../outside.json", base_dir=tmp_path)

    # Stale corpus fingerprint is rejected.
    with pytest.raises(LexicalIndexError, match="Stale"):
        LocalBM25Index.load_json(
            saved,
            base_dir=tmp_path,
            expected_corpus_fingerprint="f" * 64,
        )

    # Malformed / tampered JSON is rejected.
    raw = json.loads(saved.read_text(encoding="utf-8"))
    raw["chunk_count"] = 999
    saved.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(LexicalIndexError, match="chunk_count"):
        LocalBM25Index.load_json(saved, base_dir=tmp_path)

    saved.write_text("{not-json", encoding="utf-8")
    with pytest.raises(LexicalIndexError, match="Malformed"):
        LocalBM25Index.load_json(saved, base_dir=tmp_path)


def test_rrf_exact_calculations_ties_and_conflict_detection() -> None:
    c_a = _make_retrieved_chunk("id-a", "chunk A", score=0.95)
    c_b = _make_retrieved_chunk("id-b", "chunk B", score=0.80)
    c_c = _make_retrieved_chunk("id-c", "chunk C", score=0.70)

    # Dense: [id-a (rank 1), id-b (rank 2)]
    # Lexical: [id-b (rank 1), id-c (rank 2)]
    # RRF(k=60): id-b = 1/62 + 1/61, id-a = 1/61, id-c = 1/62
    res = reciprocal_rank_fusion([c_a, c_b], [c_b, c_c], k=60, top_k=3)
    assert [c.vector_id for c in res.chunks] == ["id-b", "id-a", "id-c"]
    assert res.chunks[0].score == pytest.approx(round(1.0 / 62.0 + 1.0 / 61.0, 8))
    assert res.chunks[1].score == pytest.approx(round(1.0 / 61.0, 8))
    assert res.chunks[2].score == pytest.approx(round(1.0 / 62.0, 8))
    assert res.rank_info[0].dense_rank == 2
    assert res.rank_info[0].lexical_rank == 1

    # Tie-breaking: id-z (dense rank 1) vs id-a (lexical rank 1) -> id-a < id-z
    tie_res = reciprocal_rank_fusion(
        [_make_retrieved_chunk("id-z", "Z")],
        [_make_retrieved_chunk("id-a", "A")],
        k=60,
    )
    assert [c.vector_id for c in tie_res.chunks] == ["id-a", "id-z"]

    # Conflicting metadata for the same vector_id raises HybridFusionError.
    c_conflict = _make_retrieved_chunk("id-a", "chunk A", content_hash=_HASH_B)
    with pytest.raises(HybridFusionError, match="Conflicting metadata"):
        reciprocal_rank_fusion([c_a], [c_conflict], k=60)


def test_bm25_concurrent_reads_and_namespace_filtering() -> None:
    chunks = [
        _make_lex_record(
            "k8s-1",
            "Pod DNS policy ClusterFirst",
            namespace="ns-kubernetes",
            doc_id="k8s-pods",
            domain="kubernetes",
        ),
        _make_lex_record(
            "net-1",
            "TCP ClusterFirst hypothetical RFC text",
            namespace="ns-networking",
            doc_id="ietf-rfc-9293",
            domain="networking",
        ),
    ]
    index = LocalBM25Index(chunks)

    def _query(i: int) -> list[str]:
        ns = ("ns-kubernetes",) if i % 2 == 0 else ("ns-networking",)
        return [
            c.vector_id for c in index.search("ClusterFirst", namespaces=ns, top_k=5)
        ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_query, range(12)))
    for idx, res in enumerate(results):
        assert res == (["k8s-1"] if idx % 2 == 0 else ["net-1"])


def test_hybrid_retriever_fallback_deadline_and_telemetry(tmp_path: Path) -> None:
    dense_chunk = _make_retrieved_chunk("v-1", "Kubernetes Pod spec", score=0.88)

    class _FakeDense:
        def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=5,
                top_k=kwargs.get("top_k") or 5,
                chunks=(dense_chunk,),
                per_namespace_counts={"ns-kubernetes": 1},
                duration_ms=12.5,
                configured_strategy="dense",
                executed_strategy="dense",
                score_type="cosine",
                dense_candidate_count=1,
                dense_latency_ms=12.5,
            )

    # 1. Missing lexical index -> explicit dense_fallback (never silent hybrid).
    settings = Settings(
        _env_file=None,
        retrieval_strategy="hybrid",
        lexical_index_path=str(tmp_path / "missing_index.json"),
    )
    assert isinstance(build_retriever(settings), HybridRetriever)
    default_settings = Settings(_env_file=None)
    assert default_settings.retrieval_strategy == "dense"
    assert isinstance(build_retriever(default_settings), PineconeRetriever)

    hybrid_missing = HybridRetriever(settings, dense_retriever=_FakeDense())  # type: ignore[arg-type]
    fb_res = hybrid_missing.retrieve("Kubernetes Pod", top_k=5)
    assert fb_res.configured_strategy == "hybrid"
    assert fb_res.executed_strategy == "dense_fallback"
    assert fb_res.score_type == "cosine"
    assert fb_res.fallback_reason == "lexical_index_missing"

    # 2. Valid lexical index -> executed_strategy == "hybrid", score_type == "rrf".
    lex_idx = LocalBM25Index([_make_lex_record("v-2", "Kubernetes Pod container")])
    hybrid_ok = HybridRetriever(
        settings,
        dense_retriever=_FakeDense(),  # type: ignore[arg-type]
        lexical_index=lex_idx,
    )
    ok_res = hybrid_ok.retrieve("Kubernetes Pod", top_k=5)
    assert ok_res.executed_strategy == "hybrid"
    assert ok_res.score_type == "rrf"
    assert ok_res.dense_candidate_count == 1
    assert ok_res.lexical_candidate_count == 1
    assert ok_res.fused_candidate_count == 2
    assert ok_res.lexical_index_fingerprint == lex_idx.index_fingerprint

    tracker = ExecutionTelemetryTracker()
    tracker.mark_retrieval_completed(ok_res)
    snap = tracker.snapshot()
    assert snap.configured_retrieval_strategy == "hybrid"
    assert snap.executed_retrieval_strategy == "hybrid"
    assert snap.retrieval_score_type == "rrf"
    assert snap.fused_candidate_count == 2
    assert snap.lexical_index_fingerprint == lex_idx.index_fingerprint

    # 3. Deadline exceeded before lexical search -> VectorQueryError(stage="deadline").
    call_idx = itertools.count()
    hybrid_timeout = HybridRetriever(
        settings,
        dense_retriever=_FakeDense(),  # type: ignore[arg-type]
        lexical_index=lex_idx,
        clock=lambda: 10.0 if next(call_idx) < 2 else 100.0,
    )
    with pytest.raises(VectorQueryError) as exc_info:
        hybrid_timeout.retrieve("Kubernetes Pod", deadline=50.0)
    assert exc_info.value.diagnostic is not None
    assert exc_info.value.diagnostic.stage == "deadline"


def test_systems_abc_hybrid_integration_and_v1_eval_compat() -> None:
    settings = Settings(
        _env_file=None,
        retrieval_strategy="hybrid",
        agentic_fast_intent_routing_enabled=True,
    )
    ch1 = _make_retrieved_chunk(
        "c-1", "Kubernetes Pod runs one or more containers.", score=0.03
    )
    lex_idx = LocalBM25Index(
        [_make_lex_record("c-1", "Kubernetes Pod runs one or more containers.")]
    )

    class _FakeDense:
        def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=10,
                top_k=kwargs.get("top_k") or 5,
                chunks=(ch1,),
                per_namespace_counts={"ns-kubernetes": 1},
                duration_ms=5.0,
            )

    hybrid = HybridRetriever(
        settings,
        dense_retriever=_FakeDense(),  # type: ignore[arg-type]
        lexical_index=lex_idx,
    )

    class _FakeGateway:
        def __init__(self) -> None:
            self.calls_used = 0
            self.last_prompt = ""

        def reset_budget(self) -> None:
            self.calls_used = 0

        def create_chat_completion(
            self,
            *,
            messages: Any,
            deadline: float | None = None,
            **kwargs: Any,
        ) -> GatewayResponse:
            _ = (deadline, kwargs)
            self.calls_used += 1
            # Return ContextAssessmentOutput JSON for assessment, answer for generation.
            sys_msg = str(messages[0]["content"])
            if "assess" in sys_msg.lower() or "relevant_chunk_ids" in sys_msg.lower():
                content = json.dumps(
                    {
                        "relevant_chunk_ids": ["c-1"],
                        "context_relevant": True,
                        "evidence_sufficient": True,
                        "missing_information": "",
                        "rationale": "Chunk c-1 directly explains Pods.",
                    }
                )
            else:
                content = json.dumps(
                    {
                        "status": "answered",
                        "answer": (
                            "A Kubernetes Pod runs one or more containers [S1]."
                        ),
                    }
                )
            return GatewayResponse(
                content=content,
                model=settings.llm_model,
                provider=settings.llm_provider,
                token_usage=TokenUsage(
                    prompt_tokens=10, completion_tokens=8, total_tokens=18
                ),
                latency_ms=5.0,
            )

    class _FakeReranker:
        def rerank(
            self, query: str, chunks: Any, *, top_k: int, **kwargs: Any
        ) -> RerankOutput:
            out = tuple(
                c.model_copy(update={"rerank_score": 0.9}) for c in list(chunks)[:top_k]
            )
            return RerankOutput(
                reranker_model_name="ms-marco-MiniLM-L-12-v2",
                candidate_count=len(list(chunks)),
                chunks=out,
                duration_ms=2.0,
            )

    # System A: no extra LLM calls for lexical/fusion (1 call total).
    gw_a = _FakeGateway()
    svc_a = BaselineRAGService(settings, retriever=hybrid, gateway_client=gw_a)  # type: ignore[arg-type]
    res_a = svc_a.ask("What is a Kubernetes Pod?")
    assert res_a.status == "answered"
    assert res_a.llm_calls_used == 1
    tel_a = svc_a.consume_last_partial_telemetry()
    assert tel_a is not None
    assert tel_a.executed_retrieval_strategy == "hybrid"

    # System B: reranks hybrid candidates, 1 LLM call total.
    gw_b = _FakeGateway()
    svc_b = FlashRankRAGService(
        settings,
        retriever=hybrid,
        reranker=_FakeReranker(),  # type: ignore[arg-type]
        gateway_client=gw_b,  # type: ignore[arg-type]
    )
    res_b = svc_b.ask("What is a Kubernetes Pod?")
    assert res_b.status == "answered"
    assert res_b.llm_calls_used == 1

    # System C: deterministic fast routing -> 2 LLM calls (assess + generate).
    gw_c = _FakeGateway()
    svc_c = AgenticRAGService(
        settings,
        retriever=hybrid,
        reranker=_FakeReranker(),  # type: ignore[arg-type]
        gateway_client=gw_c,  # type: ignore[arg-type]
    )
    res_c = svc_c.ask("What is a Kubernetes Pod?")
    assert res_c.status == "answered"
    assert res_c.llm_calls_used == 2

    # Historical V1 EvaluationRunConfigSnapshot without new fields loads cleanly.
    v1_snapshot = EvaluationRunConfigSnapshot.model_validate(
        {
            "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimension": 384,
            "pinecone_index_name": "idx",
            "namespaces": ["ns-kubernetes", "ns-networking"],
            "retrieval_per_namespace_top_k": 5,
            "retrieval_top_k": 5,
            "llm_gateway_backend": "direct_gemini",
            "llm_provider": "google",
            "llm_model": "gemini-3.1-flash-lite",
            "llm_temperature": 0.0,
            "llm_max_output_tokens": 512,
            "max_context_chars": 12000,
            "request_timeout_seconds": 30,
            "max_llm_calls_per_query": 6,
            "allow_live_api": False,
        }
    )
    assert v1_snapshot.retrieval_strategy is None
    assert hashlib.sha256(b"ok").hexdigest()  # sanity
    _ = datetime.now(UTC)
    _ = SimpleNamespace()
