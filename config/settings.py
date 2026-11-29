"""Centralized, validated application configuration using Pydantic Settings."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AppEnvironment = Literal["development", "staging", "production", "test"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
EmbeddingDevice = Literal["cpu"]
PineconeMetric = Literal["cosine"]
LlamaParseTier = Literal["fast", "cost_effective", "agentic", "agentic_plus"]
LlmGatewayBackend = Literal["direct_gemini", "portkey"]
RetrievalStrategy = Literal["dense", "hybrid"]
ContextSelectionStrategy = Literal["ranked", "overlap_aware"]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env files.

    Precedence order (highest to lowest):
        1. Explicit constructor keyword arguments.
        2. Process environment variables (case-insensitive).
        3. Dotenv file values (relative paths resolve against the current working
           directory, ``Path.cwd()``).
        4. Field defaults defined on this class.

    Notes:
        - All external service credentials remain optional during Phases 1-2B.
        - Constructing Settings never loads embedding weights or initializes
          external service clients.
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
    max_physical_attempts_per_query: int = Field(
        default=16,
        ge=1,
        le=32,
        description=(
            "Maximum physical API attempts per query (initial + retries + fallback)."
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
    agentic_fast_intent_routing_enabled: bool = Field(
        default=False,
        description=(
            "Enable conservative deterministic fast-path intent routing in System C "
            "(defaults to False to preserve LLM classification until evaluated)."
        ),
    )
    dev_max_daily_usd: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description=(
            "Soft application-side daily spending limit in USD for development. "
            "Does not guarantee provider-side billing limits."
        ),
    )

    # Phase 2 ingestion, chunking, embedding, and Pinecone configuration
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
        max_length=200,
        description="HuggingFace/SentenceTransformers embedding model identifier.",
    )
    embedding_device: EmbeddingDevice = Field(
        default="cpu",
        description="Execution device for local embeddings (CPU-only).",
    )
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Batch size for local embedding inference.",
    )
    embedding_dimension: Literal[384] = Field(
        default=384,
        description="Dense vector dimension matching all-MiniLM-L6-v2 (384).",
    )
    chunk_size_tokens: int = Field(
        default=220,
        ge=16,
        le=254,
        description=(
            "Target chunk payload size in tokens (must remain <= 254 to reserve "
            "special tokens within the 256-token MiniLM context window)."
        ),
    )
    chunk_overlap_tokens: int = Field(
        default=30,
        ge=0,
        le=128,
        description="Token overlap between consecutive chunks (must be < chunk size).",
    )
    pinecone_index_name: str = Field(
        default="enterprise-agentic-rag",
        min_length=1,
        max_length=45,
        pattern=r"^[a-z0-9-]+$",
        description="Target Pinecone serverless index name (lowercase + hyphens).",
    )
    pinecone_metric: PineconeMetric = Field(
        default="cosine",
        description="Pinecone similarity metric (fixed to cosine).",
    )
    pinecone_namespace_kubernetes: str = Field(
        default="ns-kubernetes",
        min_length=1,
        max_length=64,
        description="Pinecone namespace for Kubernetes documentation.",
    )
    pinecone_namespace_intel: str = Field(
        default="ns-intel",
        min_length=1,
        max_length=64,
        description="Pinecone namespace for Intel architecture/networking docs.",
    )
    pinecone_namespace_networking: str = Field(
        default="ns-networking",
        min_length=1,
        max_length=64,
        description="Pinecone namespace for computer networking RFCs/specs.",
    )
    retrieval_per_namespace_top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of dense candidates fetched per Pinecone namespace.",
    )
    retrieval_top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Global top-k retrieved chunks returned after merging namespaces.",
    )
    retrieval_strategy: RetrievalStrategy = Field(
        default="dense",
        description="Retrieval strategy ('dense' default, or opt-in 'hybrid' RRF).",
    )
    lexical_index_path: str = Field(
        default="data/processed/lexical_index.json",
        min_length=1,
        max_length=260,
        description="Path to the persisted local BM25 lexical index JSON artifact.",
    )
    bm25_k1: float = Field(
        default=1.5,
        ge=0.1,
        le=5.0,
        description="Okapi BM25 term-frequency saturation parameter k1.",
    )
    bm25_b: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Okapi BM25 document length normalization parameter b.",
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        le=1000,
        description="Reciprocal Rank Fusion smoothing constant k (initial default 60).",
    )
    lexical_candidate_top_k: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Maximum lexical BM25 candidates retrieved before RRF fusion.",
    )
    context_selection_strategy: ContextSelectionStrategy = Field(
        default="ranked",
        description="Context selection strategy ('ranked' default or 'overlap_aware').",
    )
    context_overlap_threshold: float = Field(
        default=0.65,
        ge=0.1,
        le=1.0,
        description=(
            "Compatible source-span overlap ratio at or above which lower-ranked "
            "chunks are excluded by overlap-aware context selection."
        ),
    )
    context_candidate_pool_top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description=(
            "Approved candidate pool size inspected before overlap-aware selection."
        ),
    )

    # Phase 5 FlashRank reranking configuration
    reranker_model_name: str = Field(
        default="ms-marco-MiniLM-L-12-v2",
        min_length=1,
        max_length=200,
        description="Local CPU FlashRank cross-encoder model identifier.",
    )
    reranker_cache_dir: str = Field(
        default="models/flashrank",
        min_length=1,
        max_length=260,
        description="Local cache directory for FlashRank ONNX model files.",
    )
    reranker_max_length: int = Field(
        default=512,
        ge=64,
        le=512,
        description="Maximum token sequence length for FlashRank reranking.",
    )
    reranker_candidate_top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Candidate pool size retrieved before FlashRank reranking.",
    )

    # Phase 3B/3C baseline context and LLM gateway configuration
    llm_gateway_backend: LlmGatewayBackend = Field(
        default="direct_gemini",
        description="Explicit LLM gateway backend ('direct_gemini' or 'portkey').",
    )
    llm_provider: str = Field(
        default="google",
        min_length=1,
        max_length=64,
        description="Portkey provider slug for chat completions (default: google).",
    )
    llm_model: str = Field(
        default="gemini-3.1-flash-lite",
        min_length=1,
        max_length=128,
        description="Configured chat completion model identifier.",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for grounded answer generation.",
    )
    llm_max_output_tokens: int = Field(
        default=512,
        ge=64,
        le=4096,
        description="Maximum completion tokens requested from the LLM.",
    )
    max_context_chars: int = Field(
        default=12_000,
        ge=500,
        le=50_000,
        description="Maximum character budget for formatted retrieval context.",
    )

    # Phase 4D semantic evaluation budgets and timeouts
    eval_max_calls_per_question: int = Field(
        default=12,
        ge=1,
        le=50,
        description="Maximum semantic evaluation LLM calls per question.",
    )
    eval_max_calls_per_run: int = Field(
        default=120,
        ge=1,
        le=1000,
        description="Maximum semantic evaluation LLM calls per evaluation run.",
    )
    eval_metric_timeout_seconds: int = Field(
        default=90,
        ge=1,
        le=300,
        description="Per-metric semantic evaluation deadline in seconds.",
    )
    eval_call_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=60,
        description="Maximum deadline per individual semantic gateway call in seconds.",
    )
    eval_run_timeout_seconds: int = Field(
        default=1200,
        ge=10,
        le=3600,
        description="Total semantic evaluation run deadline in seconds.",
    )
    eval_requests_per_minute: float = Field(
        default=12.0,
        ge=0.0,
        le=60.0,
        description=(
            "Shared benchmark pacing limit in requests per minute (0 disables)."
        ),
    )

    # Phase 7 Guardrails, self-hosted Portkey, and observability configuration
    guardrails_enabled: bool = Field(
        default=True,
        description="Enable input, retrieval, and output security guardrails.",
    )
    guardrails_config_dir: str = Field(
        default="config/guardrails",
        min_length=1,
        max_length=260,
        description="Directory containing NeMo Guardrails YAML and Colang files.",
    )
    guardrails_use_nemo_runtime: bool = Field(
        default=False,
        description="Load NeMo RailsConfig runtime alongside deterministic checks.",
    )
    portkey_base_url: str = Field(
        default="http://localhost:8787/v1",
        min_length=1,
        max_length=260,
        description="Base URL for open-source self-hosted Portkey gateway.",
    )
    portkey_max_retries: int = Field(
        default=2,
        ge=0,
        le=3,
        description="Maximum bounded transient retries inside PortkeyGatewayClient.",
    )
    portkey_retry_base_delay_seconds: float = Field(
        default=0.5,
        ge=0.0,
        le=5.0,
        description="Base exponential backoff delay for transient Portkey retries.",
    )
    portkey_cache_enabled: bool = Field(
        default=False,
        description="Enable exact-match response cache (disabled during evaluation).",
    )
    portkey_fallback_model: str | None = Field(
        default=None,
        max_length=100,
        description="Optional explicit free-tier fallback model for Portkey.",
    )
    logfire_enabled: bool = Field(
        default=False,
        description="Enable optional Pydantic Logfire instrumentation.",
    )
    langsmith_enabled: bool = Field(
        default=False,
        description="Enable optional LangSmith tracing.",
    )
    langsmith_project: str = Field(
        default="enterprise-agentic-rag",
        min_length=1,
        max_length=128,
        description="LangSmith project name when langsmith_enabled=True.",
    )
    observability_capture_raw_text: bool = Field(
        default=False,
        description="Never transmit raw questions, prompts, or chunks by default.",
    )
    api_auth_enabled: bool = Field(
        default=False,
        description="Require X-API-Key or Bearer authentication on /ask.",
    )
    api_auth_key: SecretStr | None = Field(
        default=None,
        description="Dedicated application API key (never reused for LLM/Pinecone).",
    )
    api_rate_limit_global_rpm: int = Field(
        default=30,
        ge=1,
        le=600,
        description="Single-process global API requests per minute limit.",
    )
    api_rate_limit_client_rpm: int = Field(
        default=12,
        ge=1,
        le=600,
        description="Single-process per-client API requests per minute limit.",
    )
    api_max_concurrent_executions: int = Field(
        default=2,
        ge=1,
        le=16,
        description="Maximum concurrent expensive RAG executions in API process.",
    )
    api_max_request_bytes: int = Field(
        default=32_768,
        ge=1024,
        le=1_048_576,
        description="Maximum HTTP request body size in bytes for /ask.",
    )
    ingestion_parse_timeout_seconds: int = Field(
        default=180,
        ge=10,
        le=600,
        description="Timeout in seconds for external PDF parsing jobs.",
    )
    vector_store_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=120,
        description="Timeout in seconds for Pinecone vector store API calls.",
    )
    ingestion_verification_max_polls: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum bounded fetch polls when verifying upserted chunks.",
    )
    llamaparse_tier: LlamaParseTier = Field(
        default="cost_effective",
        description="LlamaParse v2 parsing tier (defaults to cost_effective).",
    )
    llamaparse_version: str = Field(
        default="2026-11-19",
        min_length=1,
        max_length=64,
        pattern=r"^(latest|\d{4}-\d{2}-\d{2})$",
        description=(
            "Requested LlamaParse API version ('YYYY-MM-DD' dated pin or 'latest')."
        ),
    )
    max_document_bytes: int = Field(
        default=26_214_400,
        ge=1024,
        le=104_857_600,
        description=(
            "Maximum document size in bytes for verified parsing snapshots "
            "(1 KiB to 100 MiB; default 25 MiB)."
        ),
    )

    # Optional external service credentials (Phase 1-2B require none)
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="OpenAI API key (optional).",
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Google Gemini API key for free-tier Portkey routing (optional).",
    )
    portkey_api_key: SecretStr | None = Field(
        default=None,
        description="Portkey gateway API key (optional).",
    )
    portkey_virtual_key: SecretStr | None = Field(
        default=None,
        description="Optional Portkey virtual key for vault-backed provider auth.",
    )
    pinecone_api_key: SecretStr | None = Field(
        default=None,
        description="Pinecone vector database API key (optional).",
    )
    llama_cloud_api_key: SecretStr | None = Field(
        default=None,
        description="LlamaCloud / LlamaParse API key (optional).",
    )
    langchain_api_key: SecretStr | None = Field(
        default=None,
        description="LangSmith tracing API key (optional).",
    )
    logfire_token: SecretStr | None = Field(
        default=None,
        description="Pydantic Logfire telemetry token (optional).",
    )

    @field_validator(
        "app_name",
        "embedding_model_name",
        "pinecone_index_name",
        "pinecone_namespace_kubernetes",
        "pinecone_namespace_intel",
        "pinecone_namespace_networking",
        "llamaparse_version",
        "llm_provider",
        "llm_model",
        mode="before",
    )
    @classmethod
    def _strip_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator(
        "app_env",
        "embedding_device",
        "pinecone_metric",
        "llamaparse_tier",
        "llm_gateway_backend",
        "retrieval_strategy",
        "context_selection_strategy",
        mode="before",
    )
    @classmethod
    def _normalize_lowercase_enums(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("embedding_dimension", mode="before")
    @classmethod
    def _coerce_embedding_dimension(cls, value: Any) -> Any:
        """Coerce integer strings from env/.env while preserving strict Literal[384]."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.isdigit() or (
                stripped.startswith("-") and stripped[1:].isdigit()
            ):
                return int(stripped)
        return value

    @field_validator(
        "openai_api_key",
        "gemini_api_key",
        "portkey_api_key",
        "portkey_virtual_key",
        "pinecone_api_key",
        "llama_cloud_api_key",
        "langchain_api_key",
        "logfire_token",
        "api_auth_key",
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
    def _validate_cross_field_constraints(self) -> Self:
        """Validate cross-field operational and architectural invariants."""
        if self.app_env == "production" and self.debug:
            raise ValueError(
                "debug mode cannot be enabled when app_env is 'production'"
            )
        if self.api_auth_enabled:
            auth_val = (
                self.api_auth_key.get_secret_value().strip()
                if self.api_auth_key is not None
                else ""
            )
            if not auth_val:
                raise ValueError(
                    "api_auth_key must be non-empty when api_auth_enabled is True"
                )
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be strictly smaller than chunk_size_tokens"
            )
        namespaces = {
            self.pinecone_namespace_kubernetes,
            self.pinecone_namespace_intel,
            self.pinecone_namespace_networking,
        }
        if len(namespaces) != 3:
            raise ValueError(
                "pinecone domain namespaces (kubernetes, intel, networking) "
                "must be distinct"
            )
        if self.retrieval_per_namespace_top_k < self.retrieval_top_k:
            raise ValueError("retrieval_per_namespace_top_k must be >= retrieval_top_k")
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
