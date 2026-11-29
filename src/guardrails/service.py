"""NeMo Guardrails integration and deterministic security boundary (Phase 7)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config.guardrails.actions import (
    check_input_safety,
    check_output_safety,
    check_retrieval_safety,
)
from config.settings import Settings
from src.guardrails.models import (
    GuardrailDecision,
    GuardrailEngine,
    GuardrailEngineError,
)
from src.logging import get_logger
from src.retrieval.models import RetrievedChunk
from src.telemetry import get_active_telemetry

logger = get_logger(__name__)


class GuardrailsService:
    """Input, retrieval-context, and output guardrails with optional NeMo runtime."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._enabled = settings.guardrails_enabled
        self._config_dir = Path(settings.guardrails_config_dir)
        self._use_nemo = settings.guardrails_use_nemo_runtime
        self._rails_config: Any = None
        self._engine: GuardrailEngine = (
            "disabled" if not self._enabled else "deterministic_actions"
        )

        if self._enabled and self._use_nemo:
            self._init_nemo_config()

    @property
    def engine(self) -> GuardrailEngine:
        return self._engine

    @property
    def nemo_config_loaded(self) -> bool:
        return self._rails_config is not None

    def _init_nemo_config(self) -> None:
        try:
            from nemoguardrails import RailsConfig
        except ImportError as exc:
            raise GuardrailEngineError(
                "guardrails_use_nemo_runtime=True requires `nemoguardrails` "
                "(`uv sync --extra guardrails`)"
            ) from exc

        if not self._config_dir.is_dir():
            raise GuardrailEngineError(
                f"Guardrails config directory not found: {self._config_dir}"
            )
        try:
            self._rails_config = RailsConfig.from_path(str(self._config_dir))
        except Exception as exc:
            raise GuardrailEngineError(
                f"Failed to load NeMo RailsConfig ({type(exc).__name__})"
            ) from exc
        # RailsConfig.from_path() validates YAML/Colang only; deterministic_actions
        # actually executes checks without LLMRails event-loop/LLM coupling.
        self._engine = "deterministic_actions"
        logger.info(
            "nemo_guardrails_config_validated",
            config_dir=str(self._config_dir),
            flows_configured=bool(self._rails_config),
            execution_engine=self._engine,
        )

    def check_input(self, question: str) -> GuardrailDecision:
        """Validate user input against jailbreak and prompt-injection patterns."""
        if not self._enabled:
            return GuardrailDecision(
                stage="input", allowed=True, engine="disabled", llm_calls_used=0
            )
        try:
            res = check_input_safety(question)
        except Exception as exc:
            telemetry = get_active_telemetry()
            if telemetry is not None:
                telemetry.record_guardrail_failure(
                    stage="input",
                    engine=self._engine,
                    error_class=type(exc).__name__,
                )
            logger.error(
                "guardrail_engine_failed",
                stage="input",
                engine=self._engine,
                error_class=type(exc).__name__,
            )
            raise GuardrailEngineError(
                f"Input guardrail execution failed ({type(exc).__name__})"
            ) from exc
        decision = GuardrailDecision(
            stage="input",
            allowed=bool(res["allowed"]),
            engine=self._engine,
            reason=res.get("reason"),
            triggered_rules=tuple(res.get("triggered_rules", ())),
            llm_calls_used=0,
        )
        if not decision.allowed:
            logger.warning(
                "guardrail_input_blocked",
                reason=decision.reason,
                triggered_rules=list(decision.triggered_rules),
                engine=decision.engine,
            )
        return decision

    def check_retrieval(
        self, chunks: Sequence[RetrievedChunk]
    ) -> tuple[tuple[RetrievedChunk, ...], GuardrailDecision]:
        """Filter out chunks containing embedded indirect prompt injections."""
        if not self._enabled:
            return tuple(chunks), GuardrailDecision(
                stage="retrieval", allowed=True, engine="disabled", llm_calls_used=0
            )
        try:
            res = check_retrieval_safety(chunks)
        except Exception as exc:
            telemetry = get_active_telemetry()
            if telemetry is not None:
                telemetry.record_guardrail_failure(
                    stage="retrieval",
                    engine=self._engine,
                    error_class=type(exc).__name__,
                )
            logger.error(
                "guardrail_engine_failed",
                stage="retrieval",
                engine=self._engine,
                error_class=type(exc).__name__,
            )
            raise GuardrailEngineError(
                f"Retrieval guardrail execution failed ({type(exc).__name__})"
            ) from exc
        quarantined = set(res.get("quarantined_ids", ()))
        clean_chunks = tuple(ch for ch in chunks if ch.vector_id not in quarantined)
        decision = GuardrailDecision(
            stage="retrieval",
            allowed=len(quarantined) == 0,
            engine=self._engine,
            reason="indirect_prompt_injection_quarantined" if quarantined else None,
            triggered_rules=tuple(res.get("triggered_rules", ())),
            quarantined_chunk_ids=tuple(sorted(quarantined)),
            llm_calls_used=0,
        )
        if quarantined:
            logger.warning(
                "guardrail_retrieval_quarantined",
                quarantined_count=len(quarantined),
                triggered_rules=list(decision.triggered_rules),
                engine=decision.engine,
            )
        return clean_chunks, decision

    def check_output(self, answer_text: str) -> GuardrailDecision:
        """Verify generated answer does not leak credentials or secrets."""
        if not self._enabled:
            return GuardrailDecision(
                stage="output", allowed=True, engine="disabled", llm_calls_used=0
            )
        try:
            res = check_output_safety(answer_text)
        except Exception as exc:
            telemetry = get_active_telemetry()
            if telemetry is not None:
                telemetry.record_guardrail_failure(
                    stage="output",
                    engine=self._engine,
                    error_class=type(exc).__name__,
                )
            logger.error(
                "guardrail_engine_failed",
                stage="output",
                engine=self._engine,
                error_class=type(exc).__name__,
            )
            raise GuardrailEngineError(
                f"Output guardrail execution failed ({type(exc).__name__})"
            ) from exc
        decision = GuardrailDecision(
            stage="output",
            allowed=bool(res["allowed"]),
            engine=self._engine,
            reason=res.get("reason"),
            triggered_rules=tuple(res.get("triggered_rules", ())),
            llm_calls_used=0,
        )
        if not decision.allowed:
            logger.warning(
                "guardrail_output_blocked",
                reason=decision.reason,
                triggered_rules=list(decision.triggered_rules),
                engine=decision.engine,
            )
        return decision
