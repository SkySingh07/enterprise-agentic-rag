"""Reproducible offline compatibility tests for actual ragas==0.4.4 metrics.

Note: `ragas.metrics.collections.*.score()` internally calls `asyncio.run(...)`,
which creates a Windows ProactorEventLoop socket pair and can hang inside the
restricted Windows sandbox. Run this file outside the sandbox:
    uv run --locked --extra ingest --extra eval pytest \
        tests/unit/test_ragas_compatibility.py -v
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import Settings
from src.evaluation.ragas_adapter import (
    BudgetedEvalGateway,
    RagasMetricRunner,
    _build_ragas_embedding_adapter,
    _build_ragas_llm_adapter,
)
from src.gateway.client import DirectGeminiGatewayClient


class _FakeTokenizer:
    def __init__(self, model_name: str, max_len: int = 256) -> None:
        self._model_name = model_name
        self._max_len = max_len

    def inspect_capabilities(self) -> Any:
        return SimpleNamespace(
            model_name=self._model_name,
            resolved_revision="a" * 40,
            effective_max_sequence_length=self._max_len,
            transformers_version="5.24.1",
            tokenizers_version="0.22.2",
        )

    def encode_with_offsets(self, text: str, *, add_special_tokens: bool = True) -> Any:
        _ = add_special_tokens
        return SimpleNamespace(input_ids=list(range(max(1, len(text.split())))))


class _FakeEmbedder:
    def __init__(self, model_name: str, max_len: int = 256) -> None:
        self._model_name = model_name
        self._max_len = max_len

    def inspect_capabilities(self) -> Any:
        return SimpleNamespace(
            model_name=self._model_name,
            embedding_dimension=384,
            device="cpu",
            resolved_revision="a" * 40,
            max_sequence_length=self._max_len,
            transformers_version="5.24.1",
            tokenizers_version="0.22.2",
        )

    def verify_preprocessed_batch(self, *args: Any, **kwargs: Any) -> None:
        return None

    def embed_batch(self, texts: list[str], *, batch_size: int = 1) -> list[Any]:
        _ = batch_size
        return [[1.0] + [0.0] * 383 for _ in texts]


class _SchemaAwareRagasHttp:
    """Mock DirectGemini HTTP client returning valid JSON for each RAGAS schema."""

    def __init__(self) -> None:
        self.calls = 0

    def post(self, url: str, **kwargs: Any) -> Any:
        self.calls += 1
        body = kwargs.get("json", {})
        sys_text = body["messages"][0]["content"]
        schema = json.loads(sys_text.split("JSON schema:\n", 1)[1])
        props = set(schema.get("properties", {}).keys())

        if "statements" in props and "StatementGenerator" in json.dumps(schema):
            payload: dict[str, Any] = {"statements": ["A Pod is a deployable unit."]}
        elif "statements" in props:
            payload = {
                "statements": [
                    {
                        "statement": "A Pod is a deployable unit.",
                        "reason": "Supported by context.",
                        "verdict": 1,
                    }
                ]
            }
        elif "question" in props:
            payload = {"question": "What is a Pod?", "noncommittal": 0}
        elif "verdict" in props:
            payload = {"reason": "Context is relevant.", "verdict": 1}
        elif "classifications" in props:
            payload = {
                "classifications": [
                    {
                        "statement": "A Pod is a deployable unit.",
                        "reason": "Attributed to context.",
                        "attributed": 1,
                    }
                ]
            }
        else:
            payload = {"statements": ["A Pod is a deployable unit."]}

        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "model": "gemini-3.1-flash-lite",
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )


def test_actual_ragas_collections_metrics_and_adapters() -> None:
    """Exercise actual ragas==0.4.4 metric classes via our adapters."""
    settings = Settings(_env_file=None)
    http = _SchemaAwareRagasHttp()
    gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=http),
    )
    gw.start_run(run_deadline=9999999999.0)
    gw.start_question()

    runner = RagasMetricRunner(
        settings,
        eval_gateway=gw,
        tokenizer=_FakeTokenizer(settings.embedding_model_name),
        embedder=_FakeEmbedder(settings.embedding_model_name),
        answer_relevancy_strictness=1,
    )

    for metric_name in (
        "ragas_faithfulness",
        "ragas_answer_relevancy",
        "ragas_context_precision",
        "ragas_context_recall",
    ):
        score = runner.score_metric(
            metric_name,
            user_input="What is a Pod?",
            response="A Pod is a deployable unit.",
            retrieved_contexts=["Pods are the smallest deployable units."],
            reference="A Pod is the smallest deployable unit.",
        )
        assert 0.0 <= score <= 1.0

    assert gw.run_calls_used == http.calls
    assert gw.run_calls_used >= 4


def test_ragas_llm_and_embedding_async_signatures() -> None:
    """Verify sync and async signatures on _GatewayRagasLLM and embedding adapter."""
    settings = Settings(_env_file=None)
    http = _SchemaAwareRagasHttp()
    gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=http),
    )
    gw.start_run(run_deadline=9999999999.0)
    gw.start_question()

    llm = _build_ragas_llm_adapter(gw)
    emb = _build_ragas_embedding_adapter(
        settings,
        tokenizer=_FakeTokenizer(settings.embedding_model_name),
        embedder=_FakeEmbedder(settings.embedding_model_name),
    )

    from pydantic import BaseModel

    class _SimpleOut(BaseModel):
        question: str
        noncommittal: int

    sync_res = llm.generate("Generate a question", _SimpleOut)
    async_res = asyncio.run(llm.agenerate("Generate a question", _SimpleOut))
    assert sync_res.question == "What is a Pod?"
    assert async_res.question == "What is a Pod?"

    vec_sync = emb.embed_text("Pod")
    vec_async = asyncio.run(emb.aembed_text("Pod"))
    assert len(vec_sync) == 384
    assert len(vec_async) == 384
    assert gw.run_calls_used == 2


@pytest.mark.parametrize("bad_json", ["not-json", "{}"])
def test_ragas_llm_adapter_rejects_malformed_structured_output(bad_json: str) -> None:
    """Verify _GatewayRagasLLM rejects malformed or schema-invalid responses."""
    from pydantic import BaseModel

    class _SimpleOut(BaseModel):
        verdict: int
        reason: str

    class _BadHttp:
        @staticmethod
        def post(url: str, **kwargs: Any) -> Any:
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "model": "gemini-3.1-flash-lite",
                    "choices": [{"message": {"content": bad_json}}],
                },
            )

    settings = Settings(_env_file=None)
    gw = BudgetedEvalGateway(
        settings,
        gateway_client=DirectGeminiGatewayClient(settings, http_client=_BadHttp()),
    )
    gw.start_run(run_deadline=9999999999.0)
    gw.start_question()
    llm = _build_ragas_llm_adapter(gw)
    with pytest.raises(Exception, match="malformed"):
        llm.generate("Judge", _SimpleOut)
