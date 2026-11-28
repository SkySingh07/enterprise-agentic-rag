"""Phase 3A dense retrieval package."""

from src.retrieval.models import (
    QueryEmbeddingError,
    RerankerError,
    RetrievalError,
    RetrievalFailureDiagnostic,
    RetrievalResult,
    RetrievedChunk,
    VectorQueryError,
)
from src.retrieval.reranker import FlashRankReranker, RerankBackend, RerankOutput
from src.retrieval.retriever import PineconeRetriever, embed_query

__all__ = [
    "FlashRankReranker",
    "PineconeRetriever",
    "QueryEmbeddingError",
    "RerankBackend",
    "RerankOutput",
    "RerankerError",
    "RetrievalError",
    "RetrievalFailureDiagnostic",
    "RetrievalResult",
    "RetrievedChunk",
    "VectorQueryError",
    "embed_query",
]
