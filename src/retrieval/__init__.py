"""Phase 3A dense retrieval package."""

from src.retrieval.models import (
    QueryEmbeddingError,
    RetrievalError,
    RetrievalFailureDiagnostic,
    RetrievalResult,
    RetrievedChunk,
    VectorQueryError,
)
from src.retrieval.retriever import PineconeRetriever, embed_query

__all__ = [
    "PineconeRetriever",
    "QueryEmbeddingError",
    "RetrievalError",
    "RetrievalFailureDiagnostic",
    "RetrievalResult",
    "RetrievedChunk",
    "VectorQueryError",
    "embed_query",
]
