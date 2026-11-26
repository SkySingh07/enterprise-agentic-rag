"""Phase 3B baseline context construction and grounded answer generation."""

from src.baseline.context import build_context
from src.baseline.generator import BaselineGenerator, build_baseline_messages
from src.baseline.models import (
    AnswerGenerationError,
    BaselineAnswerResult,
    BaselineAnswerStatus,
    BaselineError,
    CitationReference,
    ConstructedContext,
    ContextBudgetError,
)

__all__ = [
    "AnswerGenerationError",
    "BaselineAnswerResult",
    "BaselineAnswerStatus",
    "BaselineError",
    "BaselineGenerator",
    "CitationReference",
    "ConstructedContext",
    "ContextBudgetError",
    "build_baseline_messages",
    "build_context",
]
