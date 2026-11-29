"""Offline end-to-end unit tests for Phase 3C BaselineRAGService and scripts/ask.py."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import Settings
from scripts.ask import run_ask_cli
from src.baseline import AnswerGenerationError, BaselineRAGService
from src.gateway import GatewayTimeoutError, PortkeyGatewayClient
from src.retrieval.models import RetrievalResult, RetrievedChunk, VectorQueryError


def _sample_chunk(idx: int = 1) -> RetrievedChunk:
    text = "NetworkPolicy egress rules restrict outbound pod connections."
    return RetrievedChunk(
        vector_id=f"vec-{idx}",
        namespace="ns-kubernetes",
        score=0.89,
        text=text,
        document_id="k8s-network-policies",
        domain="kubernetes",
        title="Kubernetes Concepts: Network Policies",
        source_url="https://kubernetes.io/docs/concepts/services-networking/network-policies/",
        chunk_index=idx,
        segment_index=0,
        char_start=0,
        char_end=len(text),
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="b" * 64,
    )


def _sample_sdk_client(answer_json: str) -> tuple[Any, Any]:
    class _Completions:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return SimpleNamespace(
                model="gemini-3.1-flash-lite",
                choices=[SimpleNamespace(message=SimpleNamespace(content=answer_json))],
                usage=SimpleNamespace(
                    prompt_tokens=90,
                    completion_tokens=20,
                    total_tokens=110,
                ),
            )

    comp = _Completions()
    return SimpleNamespace(chat=SimpleNamespace(completions=comp)), comp


def test_baseline_rag_end_to_end_reuses_clients_and_resets_budget() -> None:
    """Service reuses retriever/gateway and resets per-question budget."""
    settings = Settings(_env_file=None)
    seen_deadlines: list[float | None] = []

    class _FakeRetriever:
        def __init__(self) -> None:
            self.calls = 0

        def retrieve(
            self,
            query: str,
            *,
            namespaces: Any = None,
            per_namespace_top_k: int | None = None,
            top_k: int | None = None,
            timeout_seconds: float | None = None,
            deadline: float | None = None,
        ) -> RetrievalResult:
            self.calls += 1
            seen_deadlines.append(deadline)
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes", "ns-networking"),
                per_namespace_top_k=per_namespace_top_k or 5,
                top_k=top_k or 5,
                chunks=(_sample_chunk(1),),
                per_namespace_counts={"ns-kubernetes": 1, "ns-networking": 0},
                duration_ms=8.5,
            )

    sdk_client, comp = _sample_sdk_client(
        json.dumps(
            {
                "status": "answered",
                "answer": "NetworkPolicy egress rules restrict outbound traffic [S1].",
            }
        )
    )
    gw = PortkeyGatewayClient(settings, max_calls=1, client=sdk_client)
    retriever = _FakeRetriever()
    service = BaselineRAGService(
        settings,
        retriever=retriever,  # type: ignore[arg-type]
        gateway_client=gw,
    )

    res1 = service.ask("How do NetworkPolicies restrict egress?")
    res2 = service.ask("Can I ask a second question?")

    assert retriever.calls == 2
    assert len(comp.calls) == 2
    assert all(d is not None for d in seen_deadlines)
    assert res1.status == "answered"
    assert res1.provider == "google"
    assert res1.model == "gemini-3.1-flash-lite"
    assert res1.used_citation_ids == ("[S1]",)
    assert res1.retrieved_chunks == 1
    assert res1.llm_calls_used == 1
    assert res1.token_usage.total_tokens == 110
    assert res2.llm_calls_used == 1


def test_baseline_rag_empty_retrieval_and_error_paths() -> None:
    """Empty retrieval uses 0 LLM calls; failures propagate without fabricating."""
    settings = Settings(_env_file=None)

    class _EmptyRetriever:
        def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes", "ns-networking"),
                per_namespace_top_k=5,
                top_k=5,
                chunks=(),
                per_namespace_counts={"ns-kubernetes": 0, "ns-networking": 0},
                duration_ms=5.0,
            )

    sdk_client, comp = _sample_sdk_client(
        json.dumps({"status": "answered", "answer": "Should not be called [S1]."})
    )
    gw = PortkeyGatewayClient(settings, client=sdk_client)
    res_empty = BaselineRAGService(
        settings,
        retriever=_EmptyRetriever(),  # type: ignore[arg-type]
        gateway_client=gw,
    ).ask("Unknown topic?")
    assert res_empty.status == "insufficient_context"
    assert res_empty.llm_calls_used == 0
    assert comp.calls == []

    # Retrieval failure propagates cleanly.
    class _FailingRetriever:
        def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
            raise VectorQueryError("Pinecone unreachable")

    with pytest.raises(VectorQueryError, match="Pinecone unreachable"):
        BaselineRAGService(
            settings,
            retriever=_FailingRetriever(),  # type: ignore[arg-type]
            gateway_client=gw,
        ).ask("Will fail?")

    # Shared deadline exhaustion after retrieval prevents generation.
    ticks = [100.0, 120.0]
    tick_idx = 0

    def _step_clock() -> float:
        nonlocal tick_idx
        val = ticks[min(tick_idx, len(ticks) - 1)]
        tick_idx += 1
        return val

    class _SlowRetriever:
        def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes", "ns-networking"),
                per_namespace_top_k=5,
                top_k=5,
                chunks=(_sample_chunk(1),),
                per_namespace_counts={"ns-kubernetes": 1, "ns-networking": 0},
                duration_ms=20000.0,
            )

    with pytest.raises(GatewayTimeoutError, match="after retrieval"):
        BaselineRAGService(
            settings,
            retriever=_SlowRetriever(),  # type: ignore[arg-type]
            gateway_client=gw,
            clock=_step_clock,
        ).ask("Timed out?", timeout_seconds=10.0)

    # Invalid citation in LLM output raises AnswerGenerationError.
    bad_sdk, _ = _sample_sdk_client(
        json.dumps({"status": "answered", "answer": "Bad citation [S9]."})
    )
    with pytest.raises(AnswerGenerationError, match="unknown citation"):
        BaselineRAGService(
            settings,
            retriever=_SlowRetriever(),  # type: ignore[arg-type]
            gateway_client=PortkeyGatewayClient(settings, client=bad_sdk),
        ).ask("Bad citation?")


def test_ask_cli_dry_run_and_mocked_live(capsys: pytest.CaptureFixture[str]) -> None:
    """scripts/ask.py runs offline dry-run by default and formats live output."""
    settings = Settings(
        _env_file=None,
        portkey_api_key="pk_secret_000",
        gemini_api_key="gm_secret_000",
    )

    rc_dry = run_ask_cli(
        query="What is a Kubernetes Service?",
        live=False,
        settings=settings,
        embed_fn=lambda q, settings: (1.0,) + (0.0,) * 383,
    )
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "[DRY-RUN]" in out_dry
    assert "backend=direct_gemini" in out_dry
    assert "provider=google" in out_dry
    assert "gemini-3.1-flash-lite" in out_dry
    assert "pk_secret_000" not in out_dry
    assert "gm_secret_000" not in out_dry

    class _FakeService:
        def __init__(self, settings: Settings, *, allow_live_api: bool = False) -> None:
            assert allow_live_api is True

        def ask(self, query: str, **kwargs: Any) -> Any:
            from src.baseline.models import BaselineRAGResult, CitationReference
            from src.gateway.models import TokenUsage

            return BaselineRAGResult(
                question=query,
                status="answered",
                answer_text="A Service exposes pods over the network [S1].",
                citations=(
                    CitationReference(
                        citation_id="[S1]",
                        vector_id="vec-1",
                        namespace="ns-kubernetes",
                        document_id="k8s-services",
                        domain="kubernetes",
                        title="Kubernetes Concepts: Services",
                        source_url="https://kubernetes.io/docs/concepts/services-networking/service/",
                        chunk_index=0,
                        score=0.91,
                    ),
                ),
                used_citation_ids=("[S1]",),
                namespaces_queried=("ns-kubernetes", "ns-networking"),
                per_namespace_counts={"ns-kubernetes": 1, "ns-networking": 0},
                retrieved_chunks=1,
                omitted_context_chunks=0,
                retrieval_latency_ms=10.0,
                generation_latency_ms=25.0,
                total_latency_ms=35.0,
                model="gemini-3.1-flash-lite",
                provider="google",
                token_usage=TokenUsage(total_tokens=110),
                llm_calls_used=1,
            )

    rc_live = run_ask_cli(
        query="What is a Kubernetes Service?",
        live=True,
        settings=settings,
        service_cls=_FakeService,  # type: ignore[arg-type]
    )
    assert rc_live == 0
    out_live = capsys.readouterr().out
    assert "Status: answered" in out_live
    assert "A Service exposes pods over the network [S1]." in out_live
    assert "[S1] Kubernetes Concepts: Services" in out_live
    assert "pk_secret_000" not in out_live
    assert "gm_secret_000" not in out_live
