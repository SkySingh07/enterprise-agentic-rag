"""Typed models and exceptions for the Phase 3B Portkey LLM gateway."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class GatewayError(Exception):
    """Base exception for Portkey LLM gateway failures."""

    def __init__(
        self,
        message: str = "",
        *,
        http_status: int | None = None,
        failure_stage: str | None = None,
        validation_category: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.failure_stage = failure_stage
        self.validation_category = validation_category
        self.retryable = retryable


class GatewayAuthError(GatewayError):
    """Raised when live gateway access is disabled or credentials are missing."""


class GatewayTimeoutError(GatewayError):
    """Raised when a gateway call exceeds the shared request deadline."""


class GatewayBudgetError(GatewayError):
    """Raised when the logical LLM call budget is exhausted."""


class GatewayRateLimitError(GatewayError):
    """Raised when the provider or gateway returns HTTP 429 rate limiting."""


class TokenUsage(BaseModel):
    """Optional token usage reported by the provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class GatewayResponse(BaseModel):
    """Validated response returned by PortkeyGatewayClient."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    content: str = Field(min_length=1)
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cache_hit: bool = False
    physical_attempts: int = Field(default=1, ge=0)
    retry_count: int = Field(default=0, ge=0)
    fallback_used: bool = False
    backoff_latency_ms: float = Field(default=0.0, ge=0.0)
    pacing_latency_ms: float = Field(default=0.0, ge=0.0)
