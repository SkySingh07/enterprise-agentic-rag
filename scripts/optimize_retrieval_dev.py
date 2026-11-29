"""Offline candidate budget, reranking, and context optimization experiment.

Evaluates dense vs. hybrid RRF, candidate pool sizes (5, 10, 20), final context
sizes (3, 5, 8), FlashRank reranking, and ranked vs. overlap-aware context
selection on ``data/evaluation/dev_questions.json`` only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import get_settings  # noqa: E402
from src.baseline.context import (  # noqa: E402
    build_context,
    compute_context_redundancy,
    select_context_chunks,
)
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
from src.retrieval.models import RetrievalResult, RetrievedChunk  # noqa: E402
from src.retrieval.reranker import FlashRankReranker  # noqa: E402
from src.retrieval.retriever import embed_query  # noqa: E402


def _dot(
    a: tuple[float, ...] | list[float], b: tuple[float, ...] | list[float]
) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _to_eval_records(
    chunks: tuple[RetrievedChunk, ...],
    *,
    supplied_ids: set[str] | None = None,
) -> list[EvaluatedChunkRecord]:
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
            supplied_to_llm=(
                c.vector_id in supplied_ids if supplied_ids is not None else False
            ),
        )
        for c in chunks
    ]


def main() -> int:
    settings = get_settings()
    t_idx0 = time.perf_counter()
    index_path = Path(settings.lexical_index_path)
    if index_path.exists():
        loaded_index = LocalBM25Index.load_json(index_path, base_dir=Path.cwd())
        index_load_ms = round((time.perf_counter() - t_idx0) * 1000.0, 2)
    else:
        loaded_index = build_lexical_index_from_local_corpus(settings)
        loaded_index.save_json(index_path, base_dir=Path.cwd())
        index_load_ms = round((time.perf_counter() - t_idx0) * 1000.0, 2)
    artifact = loaded_index.to_artifact()

    t_warm0 = time.perf_counter()
    tok = HuggingFaceFastTokenizer(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    emb = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    tok_caps = tok.inspect_capabilities()
    emb_caps = emb.inspect_capabilities()
    reranker = FlashRankReranker(settings, allow_download=False)
    reranker.warm_up()
    warmup_ms = round((time.perf_counter() - t_warm0) * 1000.0, 2)

    chunk_texts = [c.text for c in artifact.chunks]
    chunk_vecs: list[list[float]] = []
    for start in range(0, len(chunk_texts), 32):
        chunk_vecs.extend(
            emb.embed_batch(chunk_texts[start : start + 32], batch_size=32)
        )

    dataset = load_evaluation_dataset(Path("data/evaluation/dev_questions.json"))
    eval_questions = [
        q for q in dataset.questions if q.supporting_document_ids or q.evidence_passages
    ]
    namespaces = (
        settings.pinecone_namespace_kubernetes,
        settings.pinecone_namespace_networking,
    )

    # Precompute deterministic per-question dense & lexical rankings once.
    precomputed: list[dict[str, Any]] = []
    for q in eval_questions:
        t_q0 = time.perf_counter()
        q_vec = embed_query(q.question, settings=settings, tokenizer=tok, embedder=emb)
        q_embed_ms = (time.perf_counter() - t_q0) * 1000.0

        t_d0 = time.perf_counter()
        scored_dense = []
        for ch, vec in zip(artifact.chunks, chunk_vecs, strict=True):
            if ch.namespace in namespaces:
                scored_dense.append((_dot(q_vec, vec), ch))
        scored_dense.sort(key=lambda item: (-item[0], item[1].vector_id))
        dense_20 = tuple(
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
            for sc, ch in scored_dense[:20]
        )
        dense_scan_ms = (time.perf_counter() - t_d0) * 1000.0

        t_l0 = time.perf_counter()
        lex_20 = loaded_index.search(q.question, namespaces=namespaces, top_k=20)
        lex_ms = (time.perf_counter() - t_l0) * 1000.0

        precomputed.append(
            {
                "question": q,
                "q_embed_ms": q_embed_ms,
                "dense_20": dense_20,
                "dense_scan_ms": dense_scan_ms,
                "lex_20": lex_20,
                "lex_ms": lex_ms,
            }
        )

    configs: list[dict[str, Any]] = [
        {
            "name": "1_dense_k5_ranked",
            "mode": "dense",
            "pool_k": 5,
            "top_k": 5,
            "rerank": False,
            "selection": "ranked",
        },
        {
            "name": "2_dense_flashrank_p10_k5_ranked",
            "mode": "dense",
            "pool_k": 10,
            "top_k": 5,
            "rerank": True,
            "selection": "ranked",
        },
        {
            "name": "3_hybrid_p10_k5_ranked",
            "mode": "hybrid",
            "pool_k": 10,
            "top_k": 5,
            "rerank": False,
            "selection": "ranked",
        },
        {
            "name": "4_hybrid_p20_k5_ranked",
            "mode": "hybrid",
            "pool_k": 20,
            "top_k": 5,
            "rerank": False,
            "selection": "ranked",
        },
        {
            "name": "5_hybrid_flashrank_p10_k5_ranked",
            "mode": "hybrid",
            "pool_k": 10,
            "top_k": 5,
            "rerank": True,
            "selection": "ranked",
        },
        {
            "name": "6_hybrid_flashrank_p20_k3_ranked",
            "mode": "hybrid",
            "pool_k": 20,
            "top_k": 3,
            "rerank": True,
            "selection": "ranked",
        },
        {
            "name": "7_hybrid_flashrank_p20_k5_ranked",
            "mode": "hybrid",
            "pool_k": 20,
            "top_k": 5,
            "rerank": True,
            "selection": "ranked",
        },
        {
            "name": "8_hybrid_flashrank_p20_k8_ranked",
            "mode": "hybrid",
            "pool_k": 20,
            "top_k": 8,
            "rerank": True,
            "selection": "ranked",
        },
        {
            "name": "9_dense_flashrank_p10_k5_overlap",
            "mode": "dense",
            "pool_k": 10,
            "top_k": 5,
            "rerank": True,
            "selection": "overlap_aware",
        },
        {
            "name": "10_hybrid_p20_k5_overlap",
            "mode": "hybrid",
            "pool_k": 20,
            "top_k": 5,
            "rerank": False,
            "selection": "overlap_aware",
        },
        {
            "name": "11_hybrid_flashrank_p20_k5_overlap",
            "mode": "hybrid",
            "pool_k": 20,
            "top_k": 5,
            "rerank": True,
            "selection": "overlap_aware",
        },
    ]

    summary_rows: list[dict[str, Any]] = []
    per_question_compare: dict[str, dict[str, Any]] = {}

    for cfg in configs:
        doc_prec: list[float] = []
        doc_rec: list[float] = []
        cand_ev_rec: list[float] = []
        cand_ev_cov: list[float] = []
        pack_ev_rec: list[float] = []
        pack_ev_cov: list[float] = []
        redundancies: list[float] = []
        ctx_chars: list[int] = []
        ctx_tokens: list[int] = []
        ret_lat: list[float] = []
        rerank_lat: list[float] = []
        sel_lat: list[float] = []
        overlaps: list[int] = []
        excluded_total = 0

        for item in precomputed:
            q = item["question"]
            pool_k = cfg["pool_k"]
            top_k = cfg["top_k"]
            dense_pool = item["dense_20"][:pool_k]
            lex_pool = item["lex_20"][:pool_k]
            overlaps.append(
                len({c.vector_id for c in dense_pool} & {c.vector_id for c in lex_pool})
            )

            if cfg["mode"] == "dense":
                candidates = dense_pool
                r_ms = item["q_embed_ms"] + item["dense_scan_ms"]
            else:
                t_f0 = time.perf_counter()
                fused = reciprocal_rank_fusion(
                    dense_pool,
                    lex_pool,
                    k=settings.rrf_k,
                    top_k=pool_k,
                )
                f_ms = (time.perf_counter() - t_f0) * 1000.0
                candidates = fused.chunks
                r_ms = (
                    item["q_embed_ms"] + item["dense_scan_ms"] + item["lex_ms"] + f_ms
                )
            ret_lat.append(r_ms)

            if cfg["rerank"]:
                rerank_k = pool_k if cfg["selection"] == "overlap_aware" else top_k
                rr_out = reranker.rerank(q.question, candidates, top_k=rerank_k)
                reranked = rr_out.chunks
                rerank_lat.append(rr_out.duration_ms)
            else:
                reranked = (
                    candidates[:top_k] if cfg["selection"] == "ranked" else candidates
                )
                rerank_lat.append(0.0)

            sel = select_context_chunks(
                reranked,
                strategy=cfg["selection"],
                max_chunks=top_k,
                max_context_chars=settings.max_context_chars,
                overlap_threshold=settings.context_overlap_threshold,
            )
            sel_lat.append(sel.selection_latency_ms)
            excluded_total += len(sel.excluded_redundant_chunk_ids)

            res_obj = RetrievalResult(
                query=q.question,
                namespaces_queried=namespaces,
                per_namespace_top_k=pool_k,
                top_k=top_k,
                chunks=sel.selected_chunks,
                per_namespace_counts={ns: 0 for ns in namespaces},
                duration_ms=round(r_ms, 2),
            )
            ctx = build_context(res_obj, max_context_chars=settings.max_context_chars)
            supplied_ids = {c.vector_id for c in ctx.citations}
            packed_chunks = tuple(
                c for c in sel.selected_chunks if c.vector_id in supplied_ids
            )
            redundancies.append(compute_context_redundancy(packed_chunks))
            ctx_chars.append(ctx.total_chars)
            ctx_tokens.append(
                len(
                    tok.encode_with_offsets(
                        ctx.context_text, add_special_tokens=False
                    ).input_ids
                )
                if ctx.context_text
                else 0
            )

            cand_recs = _to_eval_records(sel.selected_chunks)
            pack_recs = _to_eval_records(packed_chunks, supplied_ids=supplied_ids)

            if q.supporting_document_ids:
                u_docs = {c.document_id for c in pack_recs}
                hits = len(u_docs & set(q.supporting_document_ids))
                doc_prec.append(hits / len(u_docs) if u_docs else 0.0)
                doc_rec.append(hits / len(q.supporting_document_ids))
            if q.evidence_passages:
                c_rec, c_cov = _evaluate_evidence_set(
                    q.evidence_passages,
                    cand_recs,
                    source_hashes_sha256=dataset.source_hashes_sha256,
                    offset_semantics=dataset.offset_semantics,
                )
                p_rec, p_cov = _evaluate_evidence_set(
                    q.evidence_passages,
                    pack_recs,
                    source_hashes_sha256=dataset.source_hashes_sha256,
                    offset_semantics=dataset.offset_semantics,
                )
                if c_rec is not None:
                    cand_ev_rec.append(c_rec)
                if c_cov is not None:
                    cand_ev_cov.append(c_cov)
                if p_rec is not None:
                    pack_ev_rec.append(p_rec)
                if p_cov is not None:
                    pack_ev_cov.append(p_cov)

            if cfg["name"] in (
                "7_hybrid_flashrank_p20_k5_ranked",
                "11_hybrid_flashrank_p20_k5_overlap",
            ):
                per_question_compare.setdefault(q.question_id, {})[cfg["name"]] = {
                    "category": q.category,
                    "doc_recall": round(
                        len(
                            {c.document_id for c in pack_recs}
                            & set(q.supporting_document_ids)
                        )
                        / len(q.supporting_document_ids),
                        4,
                    )
                    if q.supporting_document_ids
                    else None,
                    "packed_ev_recall": round(p_rec, 4)
                    if q.evidence_passages and p_rec is not None
                    else None,
                    "packed_ev_cov": round(p_cov, 4)
                    if q.evidence_passages and p_cov is not None
                    else None,
                    "redundancy": redundancies[-1],
                    "excluded_ids": list(sel.excluded_redundant_chunk_ids),
                    "ctx_chars": ctx.total_chars,
                }

        def _mean(xs: list[float] | list[int]) -> float:
            return round(sum(xs) / len(xs), 4) if xs else 0.0

        summary_rows.append(
            {
                "config": cfg["name"],
                "doc_precision_at_k": _mean(doc_prec),
                "doc_recall_at_k": _mean(doc_rec),
                "candidate_ev_recall": _mean(cand_ev_rec),
                "candidate_ev_cov": _mean(cand_ev_cov),
                "packed_ev_recall": _mean(pack_ev_rec),
                "packed_ev_cov": _mean(pack_ev_cov),
                "context_redundancy": _mean(redundancies),
                "mean_ctx_chars": round(_mean(ctx_chars), 1),
                "mean_ctx_tokens": round(_mean(ctx_tokens), 1),
                "mean_retrieval_ms": round(_mean(ret_lat), 2),
                "mean_rerank_ms": round(_mean(rerank_lat), 2),
                "mean_selection_ms": round(_mean(sel_lat), 2),
                "mean_dense_lex_overlap": round(_mean(overlaps), 2),
                "excluded_redundant_total": excluded_total,
            }
        )

    out_payload = {
        "note": (
            "Offline dev_questions.json experiment using local exact cosine "
            "(not live Pinecone) and cached MiniLM + FlashRank."
        ),
        "corpus_fingerprint": loaded_index.corpus_fingerprint,
        "lexical_index_fingerprint": loaded_index.index_fingerprint,
        "embedding_model": tok_caps.model_name,
        "embedding_revision": emb_caps.resolved_revision,
        "reranker_model": settings.reranker_model_name,
        "index_load_ms": index_load_ms,
        "model_warmup_ms": warmup_ms,
        "question_count": len(eval_questions),
        "results": summary_rows,
        "per_question_ranked_vs_overlap_p20_k5": per_question_compare,
    }
    out_path = Path("data/evaluation_runs/dev_retrieval_optimization.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps(out_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
