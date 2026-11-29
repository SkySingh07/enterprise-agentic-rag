"""Offline unit tests for Phase 6 System C LangGraph Agentic RAG."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from scripts.ask import run_ask_cli
from scripts.evaluate import run_evaluate_cli
from src.agent import AgentExecutionError, AgenticRAGService
from src.baseline.models import AnswerGenerationError
from src.evaluation import (
    AgenticSystemAdapter,
    EvaluationRunner,
    build_run_metadata,
    evaluate_run,
    load_evaluation_dataset,
    render_markdown_summary,
)
from src.gateway.models import (
    GatewayAuthError,
    GatewayRateLimitError,
    GatewayResponse,
    GatewayTimeoutError,
    TokenUsage,
)
from src.retrieval.models import RetrievalResult, RetrievedChunk
from src.retrieval.reranker import FlashRankReranker


def _make_chunk(
    idx: int,
    *,
    score: float = 0.9,
    text: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=f"vec-{idx}",
        namespace="ns-kubernetes",
        score=score,
        text=text or f"Chunk {idx} technical documentation content.",
        document_id="k8s-pods",
        domain="kubernetes",
        title="Kubernetes Pods",
        source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
        chunk_index=idx,
        segment_index=0,
        char_start=idx * 50,
        char_end=idx * 50 + 40,
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="b" * 64,
    )


class _ScriptedGateway:
    """Deterministic gateway tracking calls_used and reset_budget invocations."""

    def __init__(self, responses: Sequence[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls_used = 0
        self.reset_count = 0
        self.seen_messages: list[list[dict[str, str]]] = []

    def reset_budget(self) -> None:
        self.reset_count += 1
        self.calls_used = 0

    def create_chat_completion(
        self,
        *,
        messages: Sequence[dict[str, str]],
        deadline: float | None = None,
    ) -> GatewayResponse:
        _ = deadline
        self.calls_used += 1
        self.seen_messages.append([dict(m) for m in messages])
        if not self._responses:
            raise AssertionError("Scripted gateway ran out of responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return GatewayResponse(
            content=nxt,
            model="gemini-3.1-flash-lite",
            provider="google",
            latency_ms=15.0,
            token_usage=TokenUsage(
                prompt_tokens=10, completion_tokens=5, total_tokens=15
            ),
        )


class _ScriptedRetriever:
    def __init__(self, batches: Sequence[Sequence[RetrievedChunk]]) -> None:
        self._batches = [tuple(b) for b in batches]
        self.queries: list[str] = []

    def retrieve(
        self,
        query: str,
        *,
        namespaces: Any = None,
        per_namespace_top_k: int | None = None,
        top_k: int | None = None,
        deadline: float | None = None,
    ) -> RetrievalResult:
        _ = namespaces, deadline
        self.queries.append(query)
        idx = min(len(self.queries) - 1, len(self._batches) - 1)
        chunks = self._batches[idx]
        return RetrievalResult(
            query=query,
            namespaces_queried=("ns-kubernetes",),
            per_namespace_top_k=per_namespace_top_k or 10,
            top_k=top_k or 10,
            chunks=chunks,
            per_namespace_counts={"ns-kubernetes": len(chunks)},
            duration_ms=20.0,
        )


class _SimpleRankBackend:
    def rerank(
        self, query: str, passages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        _ = query
        return [
            {"id": p["id"], "score": 0.9 - i * 0.01} for i, p in enumerate(passages)
        ]


def test_agentic_first_pass_answer_and_shared_budget() -> None:
    """Verify first-pass in-domain answer, citations, and single budget reset."""
    settings = Settings(_env_file=None)
    chunks = [_make_chunk(0), _make_chunk(1)]
    gw = _ScriptedGateway(
        [
            json.dumps({"intent": "in_domain", "message": "Kubernetes question."}),
            json.dumps(
                {
                    "relevant_chunk_ids": ["vec-0"],
                    "context_relevant": True,
                    "evidence_sufficient": True,
                    "missing_information": "",
                    "rationale": "Chunk vec-0 answers it.",
                }
            ),
            json.dumps(
                {
                    "status": "answered",
                    "answer": "A Pod is the smallest deployable unit [S1].",
                }
            ),
        ]
    )
    ret = _ScriptedRetriever([chunks])
    svc = AgenticRAGService(
        settings,
        retriever=ret,  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
        gateway_client=gw,  # type: ignore[arg-type]
    )
    res = svc.ask("What is a Pod?")

    assert res.status == "answered"
    assert res.llm_calls_used == 3
    assert gw.reset_count == 1  # Never reset between graph nodes
    assert res.retrieval_attempt_count == 1
    assert res.query_rewrite_count == 0
    assert res.used_citation_ids == ("[S1]",)
    assert res.citations[0].vector_id == "vec-0"
    assert res.termination_reason == "answered"
    assert res.nodes_visited == (
        "analyze_question",
        "retrieve_and_rerank",
        "assess_context",
        "generate_answer",
    )


def test_agentic_query_rewrite_dedup_and_original_question_preservation() -> None:
    """Verify rewrite finds missing evidence while keeping original_question."""
    settings = Settings(_env_file=None)
    ret = _ScriptedRetriever(
        [
            [_make_chunk(0, score=0.80, text="General Pod intro.")],
            [
                _make_chunk(0, score=0.75, text="General Pod intro."),
                _make_chunk(1, score=0.92, text="ConfigMap max size is 1 MiB."),
            ],
        ]
    )
    gw = _ScriptedGateway(
        [
            json.dumps({"intent": "in_domain", "message": "ConfigMap limit."}),
            json.dumps(
                {
                    "relevant_chunk_ids": ["vec-0"],
                    "context_relevant": True,
                    "evidence_sufficient": False,
                    "missing_information": "Exact ConfigMap size limit.",
                    "rationale": "Need exact limit.",
                }
            ),
            json.dumps(
                {
                    "rewritten_query": "Kubernetes ConfigMap 1 MiB size limit",
                    "focus_note": "Target ConfigMap size limit.",
                }
            ),
            json.dumps(
                {
                    "relevant_chunk_ids": ["vec-1"],
                    "context_relevant": True,
                    "evidence_sufficient": True,
                    "missing_information": "",
                    "rationale": "vec-1 has exact limit.",
                }
            ),
            json.dumps(
                {
                    "status": "answered",
                    "answer": "ConfigMap data cannot exceed 1 MiB [S1].",
                }
            ),
        ]
    )
    svc = AgenticRAGService(
        settings,
        retriever=ret,  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
        gateway_client=gw,  # type: ignore[arg-type]
    )
    res = svc.ask("What is the ConfigMap size limit?")

    assert res.status == "answered"
    assert res.retrieval_attempt_count == 2
    assert res.query_rewrite_count == 1
    assert ret.queries == [
        "What is the ConfigMap size limit?",
        "Kubernetes ConfigMap 1 MiB size limit",
    ]
    # Final generation prompt must preserve the original user question.
    assert "What is the ConfigMap size limit?" in gw.seen_messages[-1][1]["content"]
    assert res.citations[0].vector_id == "vec-1"


def test_agentic_retry_exhaustion_ambiguous_off_topic_and_malformed_output() -> None:
    """Verify retry cap (3 total), clarify, refuse_off_topic, and bad JSON."""
    settings = Settings(_env_file=None, max_retrieval_retries=2)

    # 1) Retry exhaustion -> 3 total retrieval attempts, 2 rewrites -> insufficient.
    insufficient_assess = json.dumps(
        {
            "relevant_chunk_ids": [],
            "context_relevant": False,
            "evidence_sufficient": False,
            "missing_information": "Missing spec.",
            "rationale": "Not enough info.",
        }
    )
    gw_exhaust = _ScriptedGateway(
        [
            json.dumps({"intent": "in_domain", "message": "In domain."}),
            insufficient_assess,
            json.dumps({"rewritten_query": "query attempt 2", "focus_note": "retry 1"}),
            insufficient_assess,
            json.dumps({"rewritten_query": "query attempt 3", "focus_note": "retry 2"}),
            insufficient_assess,
        ]
    )
    ret_exhaust = _ScriptedRetriever([[_make_chunk(0)]])
    res_ex = AgenticRAGService(
        settings,
        retriever=ret_exhaust,  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
        gateway_client=gw_exhaust,  # type: ignore[arg-type]
    ).ask("What is X?")
    assert res_ex.status == "insufficient_context"
    assert res_ex.retrieval_attempt_count == 3
    assert res_ex.query_rewrite_count == 2
    assert res_ex.nodes_visited[-1] == "terminate_safe"

    # 2) Ambiguous -> clarify without retrieval.
    ret_unused = _ScriptedRetriever([[_make_chunk(0)]])
    gw_ambig = _ScriptedGateway(
        [
            json.dumps(
                {
                    "intent": "ambiguous",
                    "message": "Do you mean Kubernetes Services or Linux systemd?",
                }
            )
        ]
    )
    res_amb = AgenticRAGService(
        settings,
        retriever=ret_unused,  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
        gateway_client=gw_ambig,  # type: ignore[arg-type]
    ).ask("How do services work?")
    assert res_amb.status == "clarify"
    assert res_amb.retrieval_attempt_count == 0
    assert ret_unused.queries == []

    # 3) Off-topic -> refuse_off_topic without retrieval.
    gw_off = _ScriptedGateway(
        [
            json.dumps(
                {
                    "intent": "off_topic",
                    "message": "I only answer Kubernetes and networking questions.",
                }
            )
        ]
    )
    res_off = AgenticRAGService(
        settings,
        retriever=ret_unused,  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
        gateway_client=gw_off,  # type: ignore[arg-type]
    ).ask("What is the boiling point of ethanol?")
    assert res_off.status == "refuse_off_topic"
    assert res_off.retrieval_attempt_count == 0

    # 4) Malformed JSON -> AgentExecutionError.
    gw_bad = _ScriptedGateway(["not valid json"])
    with pytest.raises(AgentExecutionError, match="malformed"):
        AgenticRAGService(
            settings,
            retriever=ret_unused,  # type: ignore[arg-type]
            reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
            gateway_client=gw_bad,  # type: ignore[arg-type]
        ).ask("What is a Pod?")


def test_agentic_budget_deadline_citations_and_gateway_halt_telemetry() -> None:
    """Verify budget cap, fake-clock deadline, citation check, and halt telemetry."""
    # 1) Small budget (max_llm_calls_per_query=3) blocks rewrite and terminates safely.
    small_settings = Settings(_env_file=None, max_llm_calls_per_query=3)
    gw_budget = _ScriptedGateway(
        [
            json.dumps({"intent": "in_domain", "message": "ok"}),
            json.dumps(
                {
                    "relevant_chunk_ids": [],
                    "context_relevant": False,
                    "evidence_sufficient": False,
                    "missing_information": "More context",
                    "rationale": "Insufficient.",
                }
            ),
        ]
    )
    res_bud = AgenticRAGService(
        small_settings,
        retriever=_ScriptedRetriever([[_make_chunk(0)]]),  # type: ignore[arg-type]
        reranker=FlashRankReranker(small_settings, ranker_backend=_SimpleRankBackend()),
        gateway_client=gw_budget,  # type: ignore[arg-type]
    ).ask("What is a Pod?")
    assert res_bud.status == "insufficient_context"
    assert res_bud.query_rewrite_count == 0
    assert res_bud.llm_calls_used == 2

    # 2) Fake-clock deadline exceeded -> GatewayTimeoutError.
    now = [0.0]

    def _clock() -> float:
        now[0] += 20.0
        return now[0]

    settings = Settings(_env_file=None)
    with pytest.raises(GatewayTimeoutError):
        AgenticRAGService(
            settings,
            retriever=_ScriptedRetriever([[_make_chunk(0)]]),  # type: ignore[arg-type]
            reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
            gateway_client=_ScriptedGateway(
                [json.dumps({"intent": "in_domain", "message": "ok"})]
            ),  # type: ignore[arg-type]
            clock=_clock,
        ).ask("What is a Pod?")

    # 3) Unknown citation in final generation raises AnswerGenerationError.
    gw_cit = _ScriptedGateway(
        [
            json.dumps({"intent": "in_domain", "message": "ok"}),
            json.dumps(
                {
                    "relevant_chunk_ids": ["vec-0"],
                    "context_relevant": True,
                    "evidence_sufficient": True,
                    "missing_information": "",
                    "rationale": "Sufficient.",
                }
            ),
            json.dumps({"status": "answered", "answer": "Pods do X [S99]."}),
        ]
    )
    with pytest.raises(AnswerGenerationError, match="unknown citation"):
        AgenticRAGService(
            settings,
            retriever=_ScriptedRetriever([[_make_chunk(0)]]),  # type: ignore[arg-type]
            reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
            gateway_client=gw_cit,  # type: ignore[arg-type]
        ).ask("What is a Pod?")

    # 4) Gateway 429 / 401 halts runner and preserves partial retrieval/call telemetry.
    for exc_obj, expected_status in (
        (GatewayRateLimitError("429"), "rate_limit_error"),
        (GatewayAuthError("401"), "generation_error"),
    ):
        gw_err = _ScriptedGateway(
            [
                json.dumps({"intent": "in_domain", "message": "ok"}),
                exc_obj,
            ]
        )
        svc_err = AgenticRAGService(
            settings,
            retriever=_ScriptedRetriever([[_make_chunk(0)]]),  # type: ignore[arg-type]
            reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
            gateway_client=gw_err,  # type: ignore[arg-type]
        )
        adapter = AgenticSystemAdapter(settings, service=svc_err)
        dev_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "evaluation"
            / "dev_questions.json"
        )
        ds = load_evaluation_dataset(dev_path)
        sub_ds = ds.model_copy(update={"questions": (ds.questions[0],)})
        run_err = EvaluationRunner(settings).run(
            sub_ds, system=adapter, total_dataset_questions=len(ds.questions)
        )
        assert run_err.records[0].status == expected_status
        assert run_err.records[0].retrieval_latency_ms == pytest.approx(20.0)
        assert run_err.records[0].llm_calls_used == 2


def test_system_c_cli_dry_run_and_evaluation_reporting(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Verify ask.py and evaluate.py dry-run + System C evaluation reporting."""
    settings = Settings(_env_file=None)

    rc_ask = run_ask_cli(
        query="What is a Pod?",
        system="agentic",
        live=False,
        settings=settings,
        embed_fn=lambda q, settings: (0.1,) * 384,
    )
    assert rc_ask == 0
    assert "system=agentic" in capsys.readouterr().out

    rc_eval = run_evaluate_cli(
        system="agentic",
        max_questions=2,
        output_dir=tmp_path / "dry",
        settings=settings,
    )
    assert rc_eval == 0
    eval_out = capsys.readouterr().out
    assert "System: agentic" in eval_out
    assert "logical_gen=16, physical_gen_max=32" in eval_out

    # Full adapter -> runner -> evaluate_run -> reporting round-trip.
    gw = _ScriptedGateway(
        [
            json.dumps({"intent": "in_domain", "message": "ok"}),
            json.dumps(
                {
                    "relevant_chunk_ids": ["vec-0"],
                    "context_relevant": True,
                    "evidence_sufficient": True,
                    "missing_information": "",
                    "rationale": "Sufficient.",
                }
            ),
            json.dumps(
                {
                    "status": "answered",
                    "answer": "ConfigMap max size is 1 MiB [S1].",
                }
            ),
        ]
    )
    svc = AgenticRAGService(
        settings,
        retriever=_ScriptedRetriever([[_make_chunk(0)]]),  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_SimpleRankBackend()),
        gateway_client=gw,  # type: ignore[arg-type]
    )
    adapter = AgenticSystemAdapter(settings, service=svc)
    dev_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "evaluation"
        / "dev_questions.json"
    )
    ds = load_evaluation_dataset(dev_path)
    sub_ds = ds.model_copy(update={"questions": (ds.questions[0],)})
    run_res = EvaluationRunner(settings).run(
        sub_ds, system=adapter, total_dataset_questions=len(ds.questions)
    )
    det = evaluate_run(run_res, sub_ds, k=5)
    meta = build_run_metadata(run_id="r_c", run_result=run_res, settings=settings)
    md = render_markdown_summary(
        metadata=meta, run_result=run_res, deterministic_report=det
    )
    assert "Agentic Workflow Telemetry (System C)" in md
    assert "Mean Retrieval Attempts:** 1.00" in md
