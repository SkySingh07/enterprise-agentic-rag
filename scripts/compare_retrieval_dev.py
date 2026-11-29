"""Reproducible offline retrieval comparison on dev_questions.json.

Compares local exact cosine similarity (MiniLM), BM25-only (diagnostic), and
Hybrid RRF (k=60) over the verified 994-chunk local corpus without external API
calls or held-out test set access.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import get_settings  # noqa: E402
from src.evaluation.dataset import load_evaluation_dataset  # noqa: E402
from src.evaluation.metrics import _evaluate_evidence_set  # noqa: E402
from src.evaluation.results import EvaluatedChunkRecord  # noqa: E402
from src.ingestion.embedder import SentenceTransformerEmbedder  # noqa: E402
from src.ingestion.tokenizer import HuggingFaceFastTokenizer  # noqa: E402
from src.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402
from src.retrieval.lexical import (  # noqa: E402
    LocalBM25Index,
    build_lexical_index_from_local_corpus,
)
from src.retrieval.models import RetrievedChunk  # noqa: E402
from src.retrieval.retriever import embed_query  # noqa: E402


def _dot(
    a: tuple[float, ...] | list[float], b: tuple[float, ...] | list[float]
) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _to_eval_records(chunks: tuple[RetrievedChunk, ...]) -> list[EvaluatedChunkRecord]:
    return [
        EvaluatedChunkRecord(
            vector_id=c.vector_id,
            namespace=c.namespace,
            document_id=c.document_id,
            domain=c.domain,
            title=c.title,
            source_url=c.source_url,
            source_version=c.source_version,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            segment_index=c.segment_index,
            char_start=c.char_start,
            char_end=c.char_end,
            content_hash_sha256=c.content_hash_sha256,
            score=c.score,
            rerank_score=c.rerank_score,
            text=c.text,
            supplied_to_llm=False,
        )
        for c in chunks
    ]


def main() -> int:
    settings = get_settings()
    t_build0 = time.perf_counter()
    index = build_lexical_index_from_local_corpus(settings)
    build_ms = round((time.perf_counter() - t_build0) * 1000.0, 2)

    index_path = Path(settings.lexical_index_path)
    saved_path = index.save_json(index_path, base_dir=Path.cwd())
    index_size_kb = round(saved_path.stat().st_size / 1024.0, 2)

    # Reload via safe JSON loader to include verified load path.
    loaded_index = LocalBM25Index.load_json(saved_path, base_dir=Path.cwd())
    artifact = loaded_index.to_artifact()

    tok = HuggingFaceFastTokenizer(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    emb = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )

    chunk_texts = [c.text for c in artifact.chunks]
    chunk_vecs: list[list[float]] = []
    for start in range(0, len(chunk_texts), 32):
        batch = chunk_texts[start : start + 32]
        chunk_vecs.extend(emb.embed_batch(batch, batch_size=32))

    dataset = load_evaluation_dataset(Path("data/evaluation/dev_questions.json"))
    eval_questions = [
        q for q in dataset.questions if q.supporting_document_ids or q.evidence_passages
    ]
    top_k = settings.retrieval_top_k
    lex_pool_k = settings.lexical_candidate_top_k
    namespaces = (
        settings.pinecone_namespace_kubernetes,
        settings.pinecone_namespace_networking,
    )

    stats: dict[str, dict[str, list[float]]] = {
        name: {
            "doc_prec": [],
            "doc_rec": [],
            "ev_rec": [],
            "ev_cov": [],
            "latency_ms": [],
        }
        for name in ("local_exact_cosine", "bm25_only", "hybrid_rrf")
    }
    overlap_counts: list[int] = []

    for q in eval_questions:
        # 1. Local exact cosine dense retrieval
        t0 = time.perf_counter()
        q_vec = embed_query(q.question, settings=settings, tokenizer=tok, embedder=emb)
        scored_dense = []
        for ch, vec in zip(artifact.chunks, chunk_vecs, strict=True):
            if ch.namespace not in namespaces:
                continue
            scored_dense.append((_dot(q_vec, vec), ch))
        scored_dense.sort(key=lambda item: (-item[0], item[1].vector_id))
        dense_top = tuple(
            RetrievedChunk(
                vector_id=ch.vector_id,
                namespace=ch.namespace,
                score=round(sc, 6),
                text=ch.text,
                document_id=ch.document_id,
                domain=ch.domain,
                title=ch.title,
                source_url=ch.source_url,
                source_version=ch.source_version,
                page_number=ch.page_number,
                chunk_index=ch.chunk_index,
                segment_index=ch.segment_index,
                char_start=ch.char_start,
                char_end=ch.char_end,
                content_hash_sha256=ch.content_hash_sha256,
                ingestion_fingerprint=ch.ingestion_fingerprint,
            )
            for sc, ch in scored_dense[:top_k]
        )
        dense_ms = (time.perf_counter() - t0) * 1000.0

        # 2. BM25-only (top_k diagnostic, and lex_pool_k for fusion)
        t1 = time.perf_counter()
        bm25_top = loaded_index.search(q.question, namespaces=namespaces, top_k=top_k)
        bm25_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        bm25_pool = loaded_index.search(
            q.question, namespaces=namespaces, top_k=lex_pool_k
        )
        fused = reciprocal_rank_fusion(
            dense_top, bm25_pool, k=settings.rrf_k, top_k=top_k
        )
        hybrid_ms = dense_ms + (time.perf_counter() - t2) * 1000.0

        dense_ids = {c.vector_id for c in dense_top}
        bm25_ids = {c.vector_id for c in bm25_top}
        overlap_counts.append(len(dense_ids & bm25_ids))

        for mode, chunks, lat_ms in (
            ("local_exact_cosine", dense_top, dense_ms),
            ("bm25_only", bm25_top, bm25_ms),
            ("hybrid_rrf", fused.chunks, hybrid_ms),
        ):
            ev_recs = _to_eval_records(chunks)
            if q.supporting_document_ids:
                u_docs = {c.document_id for c in ev_recs}
                hits = len(u_docs & set(q.supporting_document_ids))
                stats[mode]["doc_prec"].append(hits / len(u_docs) if u_docs else 0.0)
                stats[mode]["doc_rec"].append(hits / len(q.supporting_document_ids))
            if q.evidence_passages:
                rec, cov = _evaluate_evidence_set(
                    q.evidence_passages,
                    ev_recs,
                    source_hashes_sha256=dataset.source_hashes_sha256,
                    offset_semantics=dataset.offset_semantics,
                )
                if rec is not None:
                    stats[mode]["ev_rec"].append(rec)
                if cov is not None:
                    stats[mode]["ev_cov"].append(cov)
            stats[mode]["latency_ms"].append(lat_ms)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    summary = {
        "note": (
            "Offline dev_questions.json experiment using local exact cosine "
            "(not live Pinecone)"
        ),
        "question_count": len(eval_questions),
        "corpus_chunks": loaded_index.chunk_count,
        "top_k": top_k,
        "lexical_candidate_top_k": lex_pool_k,
        "rrf_k": settings.rrf_k,
        "index_build_ms": build_ms,
        "index_size_kb": index_size_kb,
        "mean_top_k_overlap_dense_vs_bm25": round(
            sum(overlap_counts) / len(overlap_counts), 2
        ),
        "methods": {
            mode: {
                "doc_precision_at_k": _mean(vals["doc_prec"]),
                "doc_recall_at_k": _mean(vals["doc_rec"]),
                "evidence_recall": _mean(vals["ev_rec"]),
                "evidence_coverage": _mean(vals["ev_cov"]),
                "mean_latency_ms": round(_mean(vals["latency_ms"]), 2),
            }
            for mode, vals in stats.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
