"""Centralized, validated application configuration using Pydantic Settings."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AppEnvironment = Literal["development", "staging", "production", "test"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env files.

    Precedence order (highest to lowest):
        1. Explicit constructor keyword arguments.
        2. Process environment variables (case-insensitive).
        3. Dotenv file values (relative paths resolve against the current working
           directory, ``Path.cwd()``).
        4. Field defaults defined on this class.

    Notes:
        - All external service credentials remain optional during Phase 1.
        - Numeric boundaries (timeout, LLM call budget, retrieval retries, and
          daily spend cap) validate configuration only; runtime enforcement will be
          implemented in later phases.
        - ``hide_input_in_errors=True`` prevents Pydantic from echoing raw input
          values in ``ValidationError`` text, but it is not a complete security
          boundary (for example, secrets still reside in memory and custom error
          messages could leak data if explicitly interpolated).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        hide_input_in_errors=True,
    )

    # Application metadata
    app_name: str = Field(
        default="Enterprise Agentic RAG",
        min_length=1,
        max_length=100,
        description="Human-readable service name.",
    )
    app_env: AppEnvironment = Field(
        default="development",
        description="Deployment environment identifier.",
    )
    debug: bool = Field(
        default=False,
        description=(
            "Enable verbose debug behavior (prohibited when app_env=production)."
        ),
    )
    log_level: LogLevel = Field(
        default="INFO",
        description="Minimum log level for application structured logging.",
    )

    # Execution and cost control boundaries (configuration-only in Phase 1)
    request_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=30,
        description="Global request execution deadline in seconds (hard limit: 30s).",
    )
    max_llm_calls_per_query: int = Field(
        default=8,
        ge=1,
        le=8,
        description=(
            "Maximum logical LLM calls permitted for a single user query (1-8)."
        ),
    )
    max_retrieval_retries: int = Field(
        default=2,
        ge=0,
        le=2,
        description=(
            "Maximum additional retrieval attempts after initial retrieval (0-2)."
        ),
    )
    dev_max_daily_usd: float = Field(
        default=1.00,
        ge=0.0,
        le=100.0,
        description=(
            "Soft application-side daily spending limit in USD for development. "
            "Does not guarantee provider-side billing limits."
        ),
    )

    # Optional external service credentials (Phase 1 requires none)
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="OpenAI API key (optional in Phase 1).",
    )
    portkey_api_key: SecretStr | None = Field(
        default=None,
        description="Portkey gateway API key (optional in Phase 1).",
    )
    pinecone_api_key: SecretStr | None = Field(
        default=None,
        description="Pinecone vector database API key (optional in Phase 1).",
    )
    llama_cloud_api_key: SecretStr | None = Field(
        default=None,
        description="LlamaCloud / LlamaParse API key (optional in Phase 1).",
    )
    langchain_api_key: SecretStr | None = Field(
        default=None,
        description="LangSmith tracing API key (optional in Phase 1).",
    )
    logfire_token: SecretStr | None = Field(
        default=None,
        description="Pydantic Logfire telemetry token (optional in Phase 1).",
    )

    @field_validator("app_name", mode="before")
    @classmethod
    def _strip_app_name(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("app_env", mode="before")
    @classmethod
    def _normalize_app_env(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "openai_api_key",
        "portkey_api_key",
        "pinecone_api_key",
        "llama_cloud_api_key",
        "langchain_api_key",
        "logfire_token",
        mode="before",
    )
    @classmethod
    def _normalize_empty_secret(cls, value: Any) -> Any:
        """Convert empty or whitespace-only credential values to None."""
        if value is None:
            return None
        if isinstance(value, SecretStr):
            return value if value.get_secret_value().strip() else None
        if isinstance(value, str):
            return value if value.strip() else None
        return value

    @model_validator(mode="after")
    def _reject_production_debug(self) -> Self:
        """Prevent verbose debug mode from being enabled in production."""
        if self.app_env == "production" and self.debug:
            raise ValueError(
                "debug mode cannot be enabled when app_env is 'production'"
            )
        return self


def get_settings(env_file: Path | str | None = ".env") -> Settings:
    """Create a validated, uncached Settings instance.

    Args:
        env_file: Path to a dotenv file (relative paths resolve against the current
            working directory), or None to ignore dotenv files.

    Returns:
        A validated Settings instance.
    """
    return Settings(_env_file=env_file)
