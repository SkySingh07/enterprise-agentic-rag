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
    assert settings.dev_max_daily_usd == 1.00

    assert settings.openai_api_key is None
    assert settings.portkey_api_key is None
    assert settings.pinecone_api_key is None
    assert settings.llama_cloud_api_key is None
    assert settings.langchain_api_key is None
    assert settings.logfire_token is None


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
