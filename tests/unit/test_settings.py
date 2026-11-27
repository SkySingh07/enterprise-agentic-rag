"""Unit tests for centralized Pydantic Settings configuration."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from config.settings import Settings, get_settings


def test_default_configuration_without_credentials() -> None:
    """Settings load safe defaults even when no credentials or .env exist."""
    settings = get_settings(env_file=None)

    assert settings.app_name == "Enterprise Agentic RAG"
    assert settings.app_env == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.request_timeout_seconds == 30
    assert settings.max_llm_calls_per_query == 8
    assert settings.max_retrieval_retries == 2
    assert settings.dev_max_daily_usd == 0.00

    assert settings.openai_api_key is None
    assert settings.gemini_api_key is None
    assert settings.portkey_api_key is None
    assert settings.pinecone_api_key is None
    assert settings.llama_cloud_api_key is None
    assert settings.langchain_api_key is None
    assert settings.logfire_token is None

    # Phase 2 ingestion/embedding/Pinecone defaults
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_device == "cpu"
    assert settings.embedding_batch_size == 32
    assert settings.embedding_dimension == 384
    assert settings.chunk_size_tokens == 220
    assert settings.chunk_overlap_tokens == 30
    assert settings.pinecone_index_name == "enterprise-agentic-rag"
    assert settings.pinecone_metric == "cosine"
    assert settings.pinecone_namespace_kubernetes == "ns-kubernetes"
    assert settings.pinecone_namespace_intel == "ns-intel"
    assert settings.pinecone_namespace_networking == "ns-networking"
    assert settings.ingestion_parse_timeout_seconds == 180
    assert settings.vector_store_timeout_seconds == 30
    assert settings.ingestion_verification_max_polls == 5
    assert settings.llamaparse_tier == "cost_effective"
    assert settings.llamaparse_version == "2026-11-19"
    assert settings.max_document_bytes == 26_214_400


def test_environment_variable_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables override defaults within valid architecture limits."""
    monkeypatch.setenv("APP_NAME", "Custom RAG Service")
    monkeypatch.setenv("APP_ENV", "STAGING")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "25")
    monkeypatch.setenv("MAX_LLM_CALLS_PER_QUERY", "6")
    monkeypatch.setenv("MAX_RETRIEVAL_RETRIES", "1")
    monkeypatch.setenv("DEV_MAX_DAILY_USD", "2.50")

    settings = get_settings(env_file=None)

    assert settings.app_name == "Custom RAG Service"
    assert settings.app_env == "staging"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"
    assert settings.request_timeout_seconds == 25
    assert settings.max_llm_calls_per_query == 6
    assert settings.max_retrieval_retries == 1
    assert settings.dev_max_daily_usd == 2.50


def test_precedence_kwargs_over_env_over_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Explicit kwargs override env vars, and env vars override .env file values."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=FromDotEnv",
                "REQUEST_TIMEOUT_SECONDS=10",
                "MAX_LLM_CALLS_PER_QUERY=3",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("MAX_LLM_CALLS_PER_QUERY", "5")

    settings = Settings(_env_file=env_file, max_llm_calls_per_query=7)

    assert settings.app_name == "FromDotEnv"
    assert settings.request_timeout_seconds == 20
    assert settings.max_llm_calls_per_query == 7


def test_dotenv_file_loading_and_empty_secret_normalization(tmp_path: Path) -> None:
    """Empty credential strings in env or .env files normalize cleanly to None."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_ENV=staging",
                "OPENAI_API_KEY=",
                "PORTKEY_API_KEY=   ",
                "PINECONE_API_KEY=dummy-pinecone-value",
            ]
        ),
        encoding="utf-8",
    )

    settings = get_settings(env_file=env_file)

    assert settings.app_env == "staging"
    assert settings.openai_api_key is None
    assert settings.portkey_api_key is None
    assert isinstance(settings.pinecone_api_key, SecretStr)
    assert settings.pinecone_api_key.get_secret_value() == "dummy-pinecone-value"


def test_empty_env_var_credentials_normalized_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank environment variables for credentials become None."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("LOGFIRE_TOKEN", "   \t  ")

    settings = get_settings(env_file=None)

    assert settings.openai_api_key is None
    assert settings.logfire_token is None


def test_production_debug_mode_rejected() -> None:
    """Enabling debug=True in production fails model validation."""
    with pytest.raises(ValidationError, match="debug"):
        Settings(_env_file=None, app_env="production", debug=True)

    prod_safe = Settings(_env_file=None, app_env="production", debug=False)
    assert prod_safe.app_env == "production"
    assert prod_safe.debug is False


def test_exact_boundary_values_accepted() -> None:
    """Exact minimum and maximum permitted architecture bounds are accepted."""
    min_settings = Settings(
        _env_file=None,
        request_timeout_seconds=1,
        max_llm_calls_per_query=1,
        max_retrieval_retries=0,
        dev_max_daily_usd=0.0,
    )
    assert min_settings.request_timeout_seconds == 1
    assert min_settings.max_llm_calls_per_query == 1
    assert min_settings.max_retrieval_retries == 0
    assert min_settings.dev_max_daily_usd == 0.0

    max_settings = Settings(
        _env_file=None,
        request_timeout_seconds=30,
        max_llm_calls_per_query=8,
        max_retrieval_retries=2,
        dev_max_daily_usd=100.0,
    )
    assert max_settings.request_timeout_seconds == 30
    assert max_settings.max_llm_calls_per_query == 8
    assert max_settings.max_retrieval_retries == 2
    assert max_settings.dev_max_daily_usd == 100.0


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("app_name", "   "),
        ("app_env", "local_unknown"),
        ("log_level", "TRACE"),
        ("request_timeout_seconds", 0),
        ("request_timeout_seconds", 31),
        ("max_llm_calls_per_query", 0),
        ("max_llm_calls_per_query", 9),
        ("max_retrieval_retries", -1),
        ("max_retrieval_retries", 3),
        ("dev_max_daily_usd", -0.01),
        ("dev_max_daily_usd", 100.01),
        ("embedding_model_name", "   "),
        ("embedding_device", "cuda"),
        ("embedding_batch_size", 0),
        ("embedding_batch_size", 257),
        ("embedding_dimension", 768),
        ("chunk_size_tokens", 15),
        ("chunk_size_tokens", 255),
        ("chunk_overlap_tokens", -1),
        ("chunk_overlap_tokens", 129),
        ("pinecone_index_name", "Invalid_Index_Name"),
        ("pinecone_metric", "dotproduct"),
        ("pinecone_namespace_kubernetes", "  "),
        ("pinecone_namespace_kubernetes", "k" * 65),
        ("pinecone_namespace_intel", "i" * 65),
        ("pinecone_namespace_networking", "n" * 65),
        ("ingestion_parse_timeout_seconds", 9),
        ("ingestion_parse_timeout_seconds", 601),
        ("vector_store_timeout_seconds", 0),
        ("vector_store_timeout_seconds", 121),
        ("ingestion_verification_max_polls", 0),
        ("ingestion_verification_max_polls", 21),
        ("llamaparse_tier", "unsupported_tier"),
        ("llamaparse_version", "  "),
        ("llamaparse_version", "v1.0.0"),
        ("max_document_bytes", 1023),
        ("max_document_bytes", 104_857_601),
    ],
)
def test_invalid_configuration_values_rejected(
    field_name: str, invalid_value: object
) -> None:
    """Out-of-bounds or invalid values raise ValidationError naming the field."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, **{field_name: invalid_value})

    error_locs = {err["loc"][0] for err in exc_info.value.errors() if err.get("loc")}
    assert field_name in error_locs


def test_validation_error_hides_sensitive_input() -> None:
    """ValidationError omits raw input values when hide_input_in_errors=True."""
    dummy_secret_input = {"nested": "dummy-secret-not-a-string"}
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, openai_api_key=dummy_secret_input)

    assert "dummy-secret-not-a-string" not in str(exc_info.value)


def test_secret_str_protects_credentials_in_representations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SecretStr fields are masked in repr, str, dict, and JSON outputs."""
    secret_marker = "test-placeholder-secret-987654"
    monkeypatch.setenv("OPENAI_API_KEY", secret_marker)
    monkeypatch.setenv("PORTKEY_API_KEY", "portkey-placeholder-123456")

    settings = get_settings(env_file=None)

    assert secret_marker not in repr(settings)
    assert secret_marker not in str(settings)
    assert secret_marker not in str(settings.model_dump())
    assert secret_marker not in settings.model_dump_json()
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == secret_marker


def test_phase2_environment_variable_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2 settings support env var overrides and case normalization."""
    monkeypatch.setenv("EMBEDDING_DEVICE", "CPU")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "16")
    monkeypatch.setenv("CHUNK_SIZE_TOKENS", "200")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "25")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "custom-rag-idx-1")
    monkeypatch.setenv("PINECONE_METRIC", "COSINE")
    monkeypatch.setenv("LLAMAPARSE_TIER", "FAST")
    monkeypatch.setenv("INGESTION_PARSE_TIMEOUT_SECONDS", "240")
    monkeypatch.setenv("VECTOR_STORE_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("INGESTION_VERIFICATION_MAX_POLLS", "8")
    monkeypatch.setenv("LLAMAPARSE_VERSION", "2026-11-12")
    monkeypatch.setenv("MAX_DOCUMENT_BYTES", "1048576")

    settings = get_settings(env_file=None)

    assert settings.embedding_device == "cpu"
    assert settings.embedding_batch_size == 16
    assert settings.chunk_size_tokens == 200
    assert settings.chunk_overlap_tokens == 25
    assert settings.pinecone_index_name == "custom-rag-idx-1"
    assert settings.pinecone_metric == "cosine"
    assert settings.llamaparse_tier == "fast"
    assert settings.llamaparse_version == "2026-11-12"
    assert settings.max_document_bytes == 1_048_576
    assert settings.ingestion_parse_timeout_seconds == 240
    assert settings.vector_store_timeout_seconds == 45
    assert settings.ingestion_verification_max_polls == 8


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    """Cross-field validation rejects overlap >= chunk_size."""
    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        Settings(_env_file=None, chunk_size_tokens=100, chunk_overlap_tokens=100)

    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        Settings(_env_file=None, chunk_size_tokens=64, chunk_overlap_tokens=80)

    valid = Settings(_env_file=None, chunk_size_tokens=254, chunk_overlap_tokens=128)
    assert valid.chunk_size_tokens == 254
    assert valid.chunk_overlap_tokens == 128


def test_pinecone_domain_namespaces_must_be_distinct() -> None:
    """Cross-field validation rejects duplicate domain namespace names."""
    with pytest.raises(ValidationError, match="distinct"):
        Settings(
            _env_file=None,
            pinecone_namespace_kubernetes="shared-ns",
            pinecone_namespace_intel="shared-ns",
        )


def test_duplicate_namespaces_after_whitespace_normalization_rejected() -> None:
    """Namespaces colliding after whitespace stripping are rejected."""
    with pytest.raises(ValidationError, match="distinct"):
        Settings(
            _env_file=None,
            pinecone_namespace_kubernetes="  ns-shared  ",
            pinecone_namespace_networking="ns-shared",
        )


def test_valid_custom_distinct_namespaces_accepted_and_normalized() -> None:
    """Custom distinct namespace names are accepted and stripped."""
    settings = Settings(
        _env_file=None,
        pinecone_namespace_kubernetes="  custom-k8s  ",
        pinecone_namespace_intel="  custom-intel ",
        pinecone_namespace_networking=" custom-net  ",
    )

    assert settings.pinecone_namespace_kubernetes == "custom-k8s"
    assert settings.pinecone_namespace_intel == "custom-intel"
    assert settings.pinecone_namespace_networking == "custom-net"


def test_embedding_dimension_from_env_and_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """EMBEDDING_DIMENSION='384' loads as integer 384 from env vars and .env."""
    env_file = tmp_path / ".env"
    env_file.write_text("EMBEDDING_DIMENSION=384\n", encoding="utf-8")

    from_dotenv = get_settings(env_file=env_file)
    assert from_dotenv.embedding_dimension == 384
    assert type(from_dotenv.embedding_dimension) is int

    monkeypatch.setenv("EMBEDDING_DIMENSION", "384")
    from_env = get_settings(env_file=None)
    assert from_env.embedding_dimension == 384
    assert type(from_env.embedding_dimension) is int


@pytest.mark.parametrize("bad_dim", ["768", "not-an-int", "384.5"])
def test_invalid_embedding_dimension_from_env_rejected(
    monkeypatch: pytest.MonkeyPatch, bad_dim: str
) -> None:
    """Invalid EMBEDDING_DIMENSION values via env vars raise ValidationError."""
    monkeypatch.setenv("EMBEDDING_DIMENSION", bad_dim)
    with pytest.raises(ValidationError) as exc_info:
        get_settings(env_file=None)

    error_locs = {err["loc"][0] for err in exc_info.value.errors() if err.get("loc")}
    assert "embedding_dimension" in error_locs


def test_phase2_exact_boundary_values_accepted() -> None:
    """Exact minimum and maximum Phase 2 numeric bounds are accepted."""
    min_phase2 = Settings(
        _env_file=None,
        embedding_batch_size=1,
        chunk_size_tokens=16,
        chunk_overlap_tokens=0,
        ingestion_parse_timeout_seconds=10,
        vector_store_timeout_seconds=1,
        ingestion_verification_max_polls=1,
        max_document_bytes=1024,
    )
    assert min_phase2.embedding_batch_size == 1
    assert min_phase2.chunk_size_tokens == 16
    assert min_phase2.chunk_overlap_tokens == 0
    assert min_phase2.ingestion_parse_timeout_seconds == 10
    assert min_phase2.vector_store_timeout_seconds == 1
    assert min_phase2.ingestion_verification_max_polls == 1
    assert min_phase2.max_document_bytes == 1024

    max_phase2 = Settings(
        _env_file=None,
        embedding_batch_size=256,
        ingestion_parse_timeout_seconds=600,
        vector_store_timeout_seconds=120,
        ingestion_verification_max_polls=20,
        max_document_bytes=104_857_600,
        llamaparse_version="latest",
    )
    assert max_phase2.embedding_batch_size == 256
    assert max_phase2.ingestion_parse_timeout_seconds == 600
    assert max_phase2.vector_store_timeout_seconds == 120
    assert max_phase2.ingestion_verification_max_polls == 20
    assert max_phase2.max_document_bytes == 104_857_600
    assert max_phase2.llamaparse_version == "latest"


def test_non_default_embedding_model_identifier_accepted() -> None:
    """Valid non-default embedding model identifiers are accepted at config level."""
    settings = Settings(
        _env_file=None,
        embedding_model_name="  BAAI/bge-small-en-v1.5  ",
    )
    assert settings.embedding_model_name == "BAAI/bge-small-en-v1.5"


def test_managed_env_vars_covers_all_settings_fields() -> None:
    """Test fixture MANAGED_ENV_VARS covers every Settings field name."""
    from tests.conftest import MANAGED_ENV_VARS

    expected_env_names = {name.upper() for name in Settings.model_fields}
    missing = expected_env_names - MANAGED_ENV_VARS
    assert missing == set(), f"Unisolated Settings fields: {sorted(missing)}"
