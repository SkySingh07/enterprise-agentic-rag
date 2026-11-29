"""Shared Pytest fixtures for isolated unit tests."""

import logging
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog

MANAGED_ENV_VARS = frozenset(
    {
        "APP_NAME",
        "APP_ENV",
        "DEBUG",
        "LOG_LEVEL",
        "REQUEST_TIMEOUT_SECONDS",
        "MAX_LLM_CALLS_PER_QUERY",
        "MAX_PHYSICAL_ATTEMPTS_PER_QUERY",
        "MAX_RETRIEVAL_RETRIES",
        "AGENTIC_FAST_INTENT_ROUTING_ENABLED",
        "DEV_MAX_DAILY_USD",
        "EMBEDDING_MODEL_NAME",
        "EMBEDDING_DEVICE",
        "EMBEDDING_BATCH_SIZE",
        "EMBEDDING_DIMENSION",
        "CHUNK_SIZE_TOKENS",
        "CHUNK_OVERLAP_TOKENS",
        "PINECONE_INDEX_NAME",
        "PINECONE_METRIC",
        "PINECONE_NAMESPACE_KUBERNETES",
        "PINECONE_NAMESPACE_INTEL",
        "PINECONE_NAMESPACE_NETWORKING",
        "RETRIEVAL_PER_NAMESPACE_TOP_K",
        "RETRIEVAL_TOP_K",
        "RERANKER_MODEL_NAME",
        "RERANKER_CACHE_DIR",
        "RERANKER_MAX_LENGTH",
        "RERANKER_CANDIDATE_TOP_K",
        "INGESTION_PARSE_TIMEOUT_SECONDS",
        "VECTOR_STORE_TIMEOUT_SECONDS",
        "INGESTION_VERIFICATION_MAX_POLLS",
        "LLAMAPARSE_TIER",
        "LLAMAPARSE_VERSION",
        "MAX_DOCUMENT_BYTES",
        "LLM_GATEWAY_BACKEND",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
        "LLM_MAX_OUTPUT_TOKENS",
        "MAX_CONTEXT_CHARS",
        "EVAL_MAX_CALLS_PER_QUESTION",
        "EVAL_MAX_CALLS_PER_RUN",
        "EVAL_METRIC_TIMEOUT_SECONDS",
        "EVAL_CALL_TIMEOUT_SECONDS",
        "EVAL_RUN_TIMEOUT_SECONDS",
        "EVAL_REQUESTS_PER_MINUTE",
        "GUARDRAILS_ENABLED",
        "GUARDRAILS_CONFIG_DIR",
        "GUARDRAILS_USE_NEMO_RUNTIME",
        "PORTKEY_BASE_URL",
        "PORTKEY_MAX_RETRIES",
        "PORTKEY_RETRY_BASE_DELAY_SECONDS",
        "PORTKEY_CACHE_ENABLED",
        "PORTKEY_FALLBACK_MODEL",
        "LOGFIRE_ENABLED",
        "LANGSMITH_ENABLED",
        "LANGSMITH_PROJECT",
        "OBSERVABILITY_CAPTURE_RAW_TEXT",
        "API_AUTH_ENABLED",
        "API_AUTH_KEY",
        "API_RATE_LIMIT_GLOBAL_RPM",
        "API_RATE_LIMIT_CLIENT_RPM",
        "API_MAX_CONCURRENT_EXECUTIONS",
        "API_MAX_REQUEST_BYTES",
        "RETRIEVAL_STRATEGY",
        "LEXICAL_INDEX_PATH",
        "BM25_K1",
        "BM25_B",
        "RRF_K",
        "LEXICAL_CANDIDATE_TOP_K",
        "CONTEXT_SELECTION_STRATEGY",
        "CONTEXT_OVERLAP_THRESHOLD",
        "CONTEXT_CANDIDATE_POOL_TOP_K",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "PORTKEY_API_KEY",
        "PORTKEY_VIRTUAL_KEY",
        "PINECONE_API_KEY",
        "LLAMA_CLOUD_API_KEY",
        "LANGCHAIN_API_KEY",
        "LOGFIRE_TOKEN",
    }
)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate tests from host env vars (case-insensitively) and local .env files."""
    for env_key in list(os.environ.keys()):
        if env_key.upper() in MANAGED_ENV_VARS:
            monkeypatch.delenv(env_key, raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def reset_logging_state() -> Iterator[None]:
    """Reset structlog contextvars, root handlers, and named logger levels."""
    structlog.contextvars.clear_contextvars()
    structlog.reset_defaults()

    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_root_level = root_logger.level
    original_named_levels = {
        name: logger.level
        for name, logger in logging.Logger.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }

    yield

    structlog.contextvars.clear_contextvars()
    structlog.reset_defaults()
    root_logger.handlers.clear()
    root_logger.handlers.extend(original_handlers)
    root_logger.setLevel(original_root_level)

    for name, logger in logging.Logger.manager.loggerDict.items():
        if isinstance(logger, logging.Logger):
            logger.setLevel(original_named_levels.get(name, logging.NOTSET))
