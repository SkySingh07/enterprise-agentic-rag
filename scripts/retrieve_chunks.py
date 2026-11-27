"""Lightweight Phase 3A retrieval smoke-test CLI."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import Settings, get_settings  # noqa: E402
from src.retrieval import (  # noqa: E402
    PineconeRetriever,
    RetrievalError,
    embed_query,
)


def run_retrieval_cli(
    *,
    query: str,
    namespaces: Sequence[str] | None = None,
    per_namespace_top_k: int | None = None,
    top_k: int | None = None,
    live: bool = False,
    settings: Settings | None = None,
    retriever_cls: type[PineconeRetriever] = PineconeRetriever,
    embed_fn: object = None,
) -> int:
    """Execute offline query-embedding dry-run or live Pinecone retrieval."""
    effective_settings = settings or get_settings()
    target_namespaces = tuple(
        namespaces
        if namespaces
        else (
            effective_settings.pinecone_namespace_kubernetes,
            effective_settings.pinecone_namespace_networking,
        )
    )
    effective_per_ns = (
        per_namespace_top_k
        if per_namespace_top_k is not None
        else effective_settings.retrieval_per_namespace_top_k
    )
    effective_top_k = top_k if top_k is not None else effective_settings.retrieval_top_k
    if effective_per_ns <= 0 or effective_top_k <= 0:
        raise ValueError("top_k and per_namespace_top_k must be positive")
    if effective_per_ns < effective_top_k:
        raise ValueError("per_namespace_top_k must be >= top_k")

    if not live:
        embed_callable = embed_fn or embed_query
        vec = embed_callable(query, settings=effective_settings)
        norm = math.hypot(*vec)
        print(
            f"[DRY-RUN] index={effective_settings.pinecone_index_name} "
            f"namespaces={','.join(target_namespaces)} "
            f"per_ns_top_k={effective_per_ns} top_k={effective_top_k} "
            f"dim={len(vec)} norm={norm:.6f} "
            "(offline only; no Pinecone queries executed)"
        )
        return 0

    retriever = retriever_cls(effective_settings, allow_live_api=True)
    result = retriever.retrieve(
        query,
        namespaces=target_namespaces,
        per_namespace_top_k=effective_per_ns,
        top_k=effective_top_k,
    )
    print(
        f"[LIVE] index={effective_settings.pinecone_index_name} "
        f"namespaces={','.join(result.namespaces_queried)} "
        f"returned={len(result.chunks)} duration_ms={result.duration_ms:.2f}"
    )
    for idx, chunk in enumerate(result.chunks, start=1):
        preview = " ".join(chunk.text.split())
        if len(preview) > 220:
            preview = preview[:217] + "..."
        print(
            f"[{idx}] score={chunk.score:.4f} | {chunk.namespace} | "
            f"{chunk.document_id} ({chunk.domain})"
        )
        print(f"    title: {chunk.title}")
        print(f"    source: {chunk.source_url}")
        print(f"    vector_id: {chunk.vector_id}")
        print(f"    text: {preview}")
    return 0


def main() -> int:
    """CLI entrypoint for Phase 3A retrieval smoke tests."""
    parser = argparse.ArgumentParser(
        description="Run Phase 3A query embedding and Pinecone dense retrieval."
    )
    parser.add_argument(
        "--query",
        required=True,
        help="User question to embed and search.",
    )
    parser.add_argument(
        "--namespace",
        dest="namespaces",
        action="append",
        help=(
            "Target Pinecone namespace (repeatable; defaults to "
            "ns-kubernetes and ns-networking)."
        ),
    )
    parser.add_argument(
        "--per-namespace-top-k",
        type=int,
        default=None,
        help="Candidates fetched per namespace (must be >= --top-k).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Global top-k results returned after merging.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live Pinecone queries (defaults to offline dry-run).",
    )
    args = parser.parse_args()

    try:
        return run_retrieval_cli(
            query=args.query,
            namespaces=args.namespaces,
            per_namespace_top_k=args.per_namespace_top_k,
            top_k=args.top_k,
            live=args.live,
        )
    except (ValueError, RetrievalError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        fmt = getattr(exc, "format_diagnostic", None)
        if callable(fmt):
            diag_line = fmt()
            if diag_line:
                print(f"Diagnostic: {diag_line}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
