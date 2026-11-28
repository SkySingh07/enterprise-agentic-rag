"""Phase 3B baseline context construction and grounded answer generation."""

from src.baseline.context import build_context
from src.baseline.generator import BaselineGenerator, build_baseline_messages
from src.baseline.models import (
    AnswerGenerationError,
    BaselineAnswerResult,
    BaselineAnswerStatus,
    BaselineError,
    BaselineRAGResult,
    CitationReference,
    ConstructedContext,
    ContextBudgetError,
)
from src.baseline.naive_rag import BaselineRAGService
from src.baseline.reranked_rag import FlashRankRAGService

__all__ = [
    "AnswerGenerationError",
    "BaselineAnswerResult",
    "BaselineAnswerStatus",
    "BaselineError",
    "BaselineGenerator",
    "BaselineRAGResult",
    "BaselineRAGService",
    "CitationReference",
    "ConstructedContext",
    "ContextBudgetError",
    "FlashRankRAGService",
    "build_baseline_messages",
    "build_context",
]
