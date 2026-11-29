"""Typed models for Phase 7 NeMo Guardrails decisions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

GuardrailStage = Literal["input", "retrieval", "output"]
GuardrailEngine = Literal["nemo_rails", "deterministic_actions", "disabled"]


class GuardrailEngineError(RuntimeError):
    """Raised when the configured security engine fails to initialize or execute."""


class GuardrailDecision(BaseModel):
    """Sanitized guardrail decision recorded in execution telemetry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: GuardrailStage
    allowed: bool
    engine: GuardrailEngine
    reason: str | None = None
    triggered_rules: tuple[str, ...] = ()
    quarantined_chunk_ids: tuple[str, ...] = ()
    llm_calls_used: int = Field(default=0, ge=0)
