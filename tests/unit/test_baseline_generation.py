"""Offline unit tests for Phase 3B context, Portkey gateway, and baseline generator."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from config.settings import Settings
from src.baseline import (
    AnswerGenerationError,
    BaselineGenerator,
    ContextBudgetError,
    build_baseline_messages,
    build_context,
)
from src.gateway import (
    DirectGeminiGatewayClient,
    GatewayAuthError,
    GatewayBudgetError,
    GatewayRateLimitError,
    GatewayTimeoutError,
    PortkeyGatewayClient,
    build_gateway_client,
)
from src.logging import configure_logging
from src.retrieval.models import RetrievalResult, RetrievedChunk


def _sample_chunk(
    idx: int,
    *,
    text: str = "NetworkPolicy egress rules restrict outbound pod traffic.",
    domain: str = "kubernetes",
) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=f"vec-{idx}",
        namespace="ns-kubernetes" if domain == "kubernetes" else "ns-networking",
        score=0.95 - idx * 0.05,
        text=text,
        document_id=f"doc-{idx}",
        domain=domain,  # type: ignore[arg-type]
        title=f"Document {idx}",
        source_url="https://kubernetes.io/docs/concepts/services-networking/network-policies/",
        chunk_index=idx,
        segment_index=0,
        char_start=0,
        char_end=len(text),
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="b" * 64,
    )


def _sample_retrieval(
    chunks: tuple[RetrievedChunk, ...],
    *,
    query: str = "How does NetworkPolicy restrict egress?",
) -> RetrievalResult:
    return RetrievalResult(
        query=query,
        namespaces_queried=("ns-kubernetes", "ns-networking"),
        per_namespace_top_k=5,
        top_k=5,
        chunks=chunks,
        per_namespace_counts={"ns-kubernetes": len(chunks), "ns-networking": 0},
        duration_ms=10.0,
    )


def _fake_portkey_sdk_client(content: str) -> Any:
    class _Completions:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return SimpleNamespace(
                model="gpt-4o-mini",
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=25,
                    total_tokens=125,
                ),
            )

    comp = _Completions()
    return SimpleNamespace(chat=SimpleNamespace(completions=comp)), comp


def test_phase3b_settings_validation() -> None:
    """Verify Phase 3B/3C LLM, zero-cost budget, and SecretStr settings."""
    s = Settings(
        _env_file=None,
        gemini_api_key="gm_secret_123",
        portkey_virtual_key="vk_secret_123",
    )
    assert s.dev_max_daily_usd == 0.0
    assert s.llm_gateway_backend == "direct_gemini"
    assert s.llm_provider == "google"
    assert s.llm_model == "gemini-3.1-flash-lite"
    assert s.max_context_chars == 12_000
    assert "gm_secret_123" not in repr(s)
    assert "vk_secret_123" not in repr(s)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_gateway_backend="unknown_backend")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_context_chars=100)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_temperature=1.5)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_max_output_tokens=16)


def test_context_budget_includes_headers_and_preserves_whole_chunks() -> None:
    """Context builder accounts for headers/separators and never truncates chunks."""
    c1 = _sample_chunk(1, text="First chunk body.")
    c2 = _sample_chunk(2, text="Second chunk body.")
    retrieval = _sample_retrieval((c1, c2))

    one_block = build_context(_sample_retrieval((c1,)), max_context_chars=1000)
    assert one_block.total_chars == len(one_block.context_text)

    # Budget fits chunk 1 + header, but not chunk 2 + separator.
    bounded = build_context(retrieval, max_context_chars=one_block.total_chars + 5)
    assert bounded.included_chunks == 1
    assert bounded.omitted_chunks == 1
    assert [c.citation_id for c in bounded.citations] == ["[S1]"]
    assert "First chunk body." in bounded.context_text
    assert "Second chunk body." not in bounded.context_text

    # First chunk exceeding budget fails explicitly rather than silently truncating.
    with pytest.raises(ContextBudgetError, match="exceeds max_context_chars"):
        build_context(retrieval, max_context_chars=50)


def test_prompt_preserves_question_and_untrusted_data_instructions() -> None:
    """Prompt explicitly marks context as untrusted data and keeps original query."""
    ctx = build_context(_sample_retrieval((_sample_chunk(1),)), max_context_chars=2000)
    messages = build_baseline_messages("What is Pod egress?", ctx)
    assert len(messages) == 2
    assert "untrusted" in messages[0]["content"].lower()
    assert "only" in messages[0]["content"].lower()
    assert "What is Pod egress?" in messages[1]["content"]


def test_gateway_budget_deadline_and_auth_enforcement() -> None:
    """Gateway enforces allow_live_api, budget before submit, and deadlines."""
    settings = Settings(_env_file=None)
    denied = PortkeyGatewayClient(settings, allow_live_api=False)
    with pytest.raises(GatewayAuthError, match="allow_live_api=True"):
        denied.create_chat_completion(messages=[{"role": "user", "content": "hi"}])

    # Missing Gemini key for default Google provider fails without requiring OpenAI key.
    no_provider_key = PortkeyGatewayClient(
        Settings(_env_file=None, portkey_api_key="pk_test"),
        allow_live_api=True,
    )
    with pytest.raises(GatewayAuthError, match="GEMINI_API_KEY"):
        no_provider_key.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}]
        )
    assert no_provider_key.calls_used == 0

    # Paid provider and virtual-key routing are blocked when dev_max_daily_usd=0.0.
    paid_blocked = PortkeyGatewayClient(
        Settings(
            _env_file=None,
            dev_max_daily_usd=0.0,
            llm_provider="openai",
            portkey_api_key="pk_test",
            openai_api_key="sk_test",
        ),
        allow_live_api=True,
    )
    with pytest.raises(GatewayAuthError, match="dev_max_daily_usd=0.0"):
        paid_blocked.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}]
        )

    vk_blocked = PortkeyGatewayClient(
        Settings(
            _env_file=None,
            dev_max_daily_usd=0.0,
            portkey_api_key="pk_test",
            portkey_virtual_key="vk_test",
        ),
        allow_live_api=True,
    )
    with pytest.raises(GatewayAuthError, match="PORTKEY_VIRTUAL_KEY is disallowed"):
        vk_blocked.create_chat_completion(messages=[{"role": "user", "content": "hi"}])

    # HTTP 429 triggers sanitized GatewayRateLimitError without automatic retry.
    class _RateLimitClient:
        def __init__(self) -> None:
            self.attempts = 0
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs: Any) -> Any:
            self.attempts += 1
            err = RuntimeError("Too many requests")
            err.status_code = 429  # type: ignore[attr-defined]
            raise err

    rl_sdk = _RateLimitClient()
    no_retry_settings = Settings(_env_file=None, portkey_max_retries=0)
    rl_gw = PortkeyGatewayClient(no_retry_settings, client=rl_sdk)
    with pytest.raises(GatewayRateLimitError, match="429"):
        rl_gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert rl_sdk.attempts == 1
    assert rl_gw.calls_used == 1

    # Budget is consumed even when the provider call fails.
    class _FailingClient:
        class _Chat:
            class _Completions:
                @staticmethod
                def create(**kwargs: Any) -> Any:
                    raise TimeoutError("gateway timeout")

            completions = _Completions()

        chat = _Chat()

    failing_gw = PortkeyGatewayClient(
        no_retry_settings,
        max_calls=1,
        client=_FailingClient(),
    )
    with pytest.raises(GatewayTimeoutError):
        failing_gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert failing_gw.calls_used == 1
    assert failing_gw.remaining_calls == 0

    with pytest.raises(GatewayBudgetError, match="exhausted"):
        failing_gw.create_chat_completion(messages=[{"role": "user", "content": "hi"}])

    # Post-response deadline check triggers GatewayTimeoutError.
    ticks = iter([100.0, 100.0, 100.0, 110.0])
    sdk_client, _ = _fake_portkey_sdk_client(
        json.dumps({"status": "answered", "answer": "Answer [S1]."})
    )
    late_gw = PortkeyGatewayClient(
        no_retry_settings,
        client=sdk_client,
        clock=lambda: next(ticks),
    )
    with pytest.raises(GatewayTimeoutError, match="after shared request deadline"):
        late_gw.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            deadline=105.0,
        )


def test_generator_handles_empty_citations_and_privacy_safe_logging() -> None:
    """Generator handles empty retrieval, citations, and privacy-safe logging."""
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)

    settings = Settings(
        _env_file=None,
        portkey_api_key="pk_secret_999",
        openai_api_key="sk_secret_999",
    )

    # Empty retrieval short-circuits without calling gateway.
    empty_gen = BaselineGenerator(settings, allow_live_api=False)
    empty_res = empty_gen.generate(_sample_retrieval(()))
    assert empty_res.status == "insufficient_context"
    assert empty_res.citations == ()
    assert empty_res.model == "none"

    # Valid answered JSON with [S1].
    sdk_ok, comp_ok = _fake_portkey_sdk_client(
        json.dumps(
            {
                "status": "answered",
                "answer": "NetworkPolicy egress rules restrict outbound traffic [S1].",
            }
        )
    )
    gw_ok = PortkeyGatewayClient(settings, client=sdk_ok)
    res_ok = BaselineGenerator(settings, gateway_client=gw_ok).generate(
        _sample_retrieval((_sample_chunk(1),))
    )
    assert res_ok.status == "answered"
    assert res_ok.used_citation_ids == ("[S1]",)
    assert res_ok.token_usage.total_tokens == 125
    assert len(comp_ok.calls) == 1

    # Answered without citations fails.
    sdk_no_cit, _ = _fake_portkey_sdk_client(
        json.dumps({"status": "answered", "answer": "Uncited claim."})
    )
    with pytest.raises(AnswerGenerationError, match="at least one valid"):
        BaselineGenerator(
            settings,
            gateway_client=PortkeyGatewayClient(settings, client=sdk_no_cit),
        ).generate(_sample_retrieval((_sample_chunk(1),)))

    # Unknown citation [S99] fails.
    sdk_bad_cit, _ = _fake_portkey_sdk_client(
        json.dumps({"status": "answered", "answer": "Fabricated source [S99]."})
    )
    with pytest.raises(AnswerGenerationError, match=r"unknown citation.*\[S99\]"):
        BaselineGenerator(
            settings,
            gateway_client=PortkeyGatewayClient(settings, client=sdk_bad_cit),
        ).generate(_sample_retrieval((_sample_chunk(1),)))

    # Malformed non-JSON response fails.
    sdk_bad_json, _ = _fake_portkey_sdk_client("Not JSON at all.")
    with pytest.raises(AnswerGenerationError, match="not valid JSON"):
        BaselineGenerator(
            settings,
            gateway_client=PortkeyGatewayClient(settings, client=sdk_bad_json),
        ).generate(_sample_retrieval((_sample_chunk(1),)))

    # Explicit insufficient_context status succeeds with 0 citations.
    sdk_insuff, _ = _fake_portkey_sdk_client(
        json.dumps(
            {
                "status": "insufficient_context",
                "answer": "The supplied context does not specify BGP timers.",
            }
        )
    )
    res_insuff = BaselineGenerator(
        settings,
        gateway_client=PortkeyGatewayClient(settings, client=sdk_insuff),
    ).generate(_sample_retrieval((_sample_chunk(1),)))
    assert res_insuff.status == "insufficient_context"
    assert res_insuff.used_citation_ids == ()

    # Verify secrets, raw question, context, and completion never appear in logs.
    logs = log_stream.getvalue()
    assert "pk_secret_999" not in logs
    assert "sk_secret_999" not in logs
    assert "How does NetworkPolicy restrict egress?" not in logs
    assert "NetworkPolicy egress rules restrict outbound pod traffic." not in logs
    assert "NetworkPolicy egress rules restrict outbound traffic [S1]." not in logs


def test_direct_gemini_gateway_and_explicit_backend_selection() -> None:
    """DirectGemini works without PORTKEY_API_KEY and enforces budget/429/deadlines."""
    s_direct = Settings(_env_file=None, gemini_api_key="gm_only_123")
    assert isinstance(build_gateway_client(s_direct), DirectGeminiGatewayClient)

    s_portkey = Settings(_env_file=None, llm_gateway_backend="portkey")
    assert isinstance(build_gateway_client(s_portkey), PortkeyGatewayClient)

    # Default-deny without allow_live_api=True.
    denied = DirectGeminiGatewayClient(s_direct, allow_live_api=False)
    with pytest.raises(GatewayAuthError, match="allow_live_api=True"):
        denied.create_chat_completion(messages=[{"role": "user", "content": "hi"}])

    # Missing GEMINI_API_KEY fails without requiring PORTKEY_API_KEY.
    no_key = DirectGeminiGatewayClient(Settings(_env_file=None), allow_live_api=True)
    with pytest.raises(GatewayAuthError, match="GEMINI_API_KEY"):
        no_key.create_chat_completion(messages=[{"role": "user", "content": "hi"}])

    # Successful HTTP 200 response via injected HTTP client.
    class _FakeHttp:
        def __init__(self, status_code: int, body: Any) -> None:
            self._status = status_code
            self._body = body
            self.calls: list[dict[str, Any]] = []

        def post(self, url: str, **kwargs: Any) -> Any:
            self.calls.append({"url": url, **kwargs})
            return SimpleNamespace(status_code=self._status, json=lambda: self._body)

    http_ok = _FakeHttp(
        200,
        {
            "model": "gemini-3.1-flash-lite",
            "choices": [{"message": {"content": "Answer [S1]."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )
    gw_ok = DirectGeminiGatewayClient(s_direct, http_client=http_ok, max_calls=1)
    resp = gw_ok.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert resp.content == "Answer [S1]."
    assert resp.provider == "google"
    assert resp.token_usage.total_tokens == 15
    assert gw_ok.calls_used == 1
    assert "generativelanguage.googleapis.com" in http_ok.calls[0]["url"]

    # HTTP 429 raises GatewayRateLimitError without automatic retry.
    http_429 = _FakeHttp(429, {"error": "rate limit"})
    gw_429 = DirectGeminiGatewayClient(s_direct, http_client=http_429, max_calls=2)
    with pytest.raises(GatewayRateLimitError, match="429"):
        gw_429.create_chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert len(http_429.calls) == 1
    assert gw_429.calls_used == 1


def test_grouped_citations_are_parsed_deduplicated_and_validated() -> None:
    """Grouped citations like [S1, S4] are expanded, deduplicated, and validated."""
    settings = Settings(_env_file=None)
    chunks = (
        _sample_chunk(1, text="Chunk 1."),
        _sample_chunk(2, text="Chunk 2."),
        _sample_chunk(3, text="Chunk 3."),
        _sample_chunk(4, text="Chunk 4."),
    )
    retrieval = _sample_retrieval(chunks)

    sdk_grouped, _ = _fake_portkey_sdk_client(
        json.dumps(
            {
                "status": "answered",
                "answer": "Pods use egress [S1], rules [S1, S4], and selectors [S3].",
            }
        )
    )
    res = BaselineGenerator(
        settings,
        gateway_client=PortkeyGatewayClient(settings, client=sdk_grouped),
    ).generate(retrieval)
    assert res.used_citation_ids == ("[S1]", "[S4]", "[S3]")

    # Unknown ID inside grouped citation is rejected.
    sdk_bad_group, _ = _fake_portkey_sdk_client(
        json.dumps(
            {
                "status": "answered",
                "answer": "Claim supported by [S1, S99].",
            }
        )
    )
    with pytest.raises(AnswerGenerationError, match=r"unknown citation.*\[S99\]"):
        BaselineGenerator(
            settings,
            gateway_client=PortkeyGatewayClient(settings, client=sdk_bad_group),
        ).generate(retrieval)

    # Malformed token inside grouped citation is rejected.
    sdk_malformed_group, _ = _fake_portkey_sdk_client(
        json.dumps(
            {
                "status": "answered",
                "answer": "Claim supported by [S1, foo].",
            }
        )
    )
    with pytest.raises(AnswerGenerationError, match="malformed citation"):
        BaselineGenerator(
            settings,
            gateway_client=PortkeyGatewayClient(settings, client=sdk_malformed_group),
        ).generate(retrieval)
