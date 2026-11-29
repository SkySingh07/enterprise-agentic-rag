"""Phase 3C end-to-end Baseline RAG CLI."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import Settings, get_settings  # noqa: E402
from src.agent import AgentExecutionError, AgenticRAGService  # noqa: E402
from src.baseline import BaselineError, BaselineRAGService  # noqa: E402
from src.baseline.reranked_rag import FlashRankRAGService  # noqa: E402
from src.gateway import GatewayError  # noqa: E402
from src.retrieval import RetrievalError, embed_query  # noqa: E402


def run_ask_cli(
    *,
    query: str,
    system: str = "baseline",
    per_namespace_top_k: int | None = None,
    candidate_top_k: int | None = None,
    top_k: int | None = None,
    live: bool = False,
    settings: Settings | None = None,
    service_cls: type[BaselineRAGService] = BaselineRAGService,
    embed_fn: object = None,
) -> int:
    """Run offline dry-run or live end-to-end RAG (baseline/flashrank/agentic)."""
    if system not in ("baseline", "flashrank", "agentic"):
        raise ValueError(f"Unsupported system: {system!r}")
    effective_settings = settings or get_settings()
    effective_per_ns = (
        per_namespace_top_k
        if per_namespace_top_k is not None
        else effective_settings.retrieval_per_namespace_top_k
    )
    effective_top_k = top_k if top_k is not None else effective_settings.retrieval_top_k
    effective_cand_k = (
        candidate_top_k
        if candidate_top_k is not None
        else effective_settings.reranker_candidate_top_k
    )
    if effective_per_ns <= 0 or effective_top_k <= 0 or effective_cand_k <= 0:
        raise ValueError("top_k, candidate_top_k, and per_namespace_top_k must be > 0")
    if system == "baseline" and effective_per_ns < effective_top_k:
        raise ValueError("per_namespace_top_k must be >= top_k")
    if system in ("flashrank", "agentic"):
        if effective_cand_k < effective_top_k:
            raise ValueError("candidate_top_k must be >= top_k")
        if per_namespace_top_k is None:
            effective_per_ns = max(effective_per_ns, effective_cand_k)
        elif effective_per_ns < effective_cand_k:
            raise ValueError("per_namespace_top_k must be >= candidate_top_k")

    if not live:
        embed_callable = embed_fn or embed_query
        vec = embed_callable(query, settings=effective_settings)
        norm = math.hypot(*vec)
        print(
            f"[DRY-RUN] system={system} "
            f"backend={effective_settings.llm_gateway_backend} "
            f"provider={effective_settings.llm_provider} "
            f"model={effective_settings.llm_model} "
            f"index={effective_settings.pinecone_index_name} "
            f"per_ns_top_k={effective_per_ns} top_k={effective_top_k} "
            f"query_dim={len(vec)} query_norm={norm:.6f} "
            "(offline only; no Pinecone or LLM calls executed)"
        )
        return 0

    if system == "baseline":
        active_svc: Any = service_cls(effective_settings, allow_live_api=True)
        try:
            result = active_svc.ask(
                query,
                per_namespace_top_k=effective_per_ns,
                top_k=effective_top_k,
            )
        finally:
            close_fn = getattr(active_svc, "close", None)
            if callable(close_fn):
                close_fn()
    elif system == "flashrank":
        fr_service = FlashRankRAGService(effective_settings, allow_live_api=True)
        try:
            result = fr_service.ask(
                query,
                per_namespace_top_k=effective_per_ns,
                candidate_top_k=effective_cand_k,
                top_k=effective_top_k,
            )
        finally:
            fr_service.close()
    else:
        ag_service = AgenticRAGService(effective_settings, allow_live_api=True)
        try:
            result = ag_service.ask(
                query,
                per_namespace_top_k=effective_per_ns,
                candidate_top_k=effective_cand_k,
                top_k=effective_top_k,
            )
        finally:
            ag_service.close()

    print(f"Status: {result.status}")
    print(f"Answer:\n{result.answer_text}\n")
    if result.citations:
        used_set = set(result.used_citation_ids)
        print("Citations:")
        for cit in result.citations:
            marker = "*" if cit.citation_id in used_set else " "
            print(
                f"  {marker} {cit.citation_id} {cit.title} "
                f"({cit.document_id}, score={cit.score:.4f}) -> {cit.source_url}"
            )
        print()

    print(
        f"Stats: provider={result.provider} model={result.model} "
        f"retrieved={result.retrieved_chunks} "
        f"omitted={result.omitted_context_chunks} "
        f"llm_calls={result.llm_calls_used} "
        f"tokens={result.token_usage.total_tokens} "
        f"retrieval_ms={result.retrieval_latency_ms:.2f} "
        f"generation_ms={result.generation_latency_ms:.2f} "
        f"total_ms={result.total_latency_ms:.2f}"
    )
    return 0


def main() -> int:
    """CLI entrypoint for Phase 3C end-to-end Baseline RAG."""
    parser = argparse.ArgumentParser(
        description="Ask a technical question using Phase 3C Baseline RAG."
    )
    parser.add_argument(
        "--query",
        required=True,
        help="User question to answer.",
    )
    parser.add_argument(
        "--system",
        default="baseline",
        choices=["baseline", "flashrank", "agentic"],
        help="RAG system ('baseline', 'flashrank', or 'agentic').",
    )
    parser.add_argument(
        "--per-namespace-top-k",
        type=int,
        default=None,
        help="Candidates fetched per namespace (must be >= --top-k).",
    )
    parser.add_argument(
        "--candidate-top-k",
        type=int,
        default=None,
        help="Candidate pool size for flashrank/agentic systems.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Global top-k retrieved chunks merged across namespaces.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live Pinecone + Portkey/Gemini calls (defaults to dry-run).",
    )
    args = parser.parse_args()

    try:
        return run_ask_cli(
            query=args.query,
            system=args.system,
            per_namespace_top_k=args.per_namespace_top_k,
            candidate_top_k=args.candidate_top_k,
            top_k=args.top_k,
            live=args.live,
        )
    except (
        ValueError,
        RetrievalError,
        BaselineError,
        AgentExecutionError,
        GatewayError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        fmt = getattr(exc, "format_diagnostic", None)
        if callable(fmt):
            diag_line = fmt()
            if diag_line:
                print(f"Diagnostic: {diag_line}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
