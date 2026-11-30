"""Focused V2 final validation regression tests for Milestone 1 closure."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from config.settings import Settings
from src.agent.intent_router import evaluate_fast_intent_route
from src.agent.models import AgentGraphState, ContextAssessmentOutput
from src.evaluation import (
    INGESTED_DOCUMENT_IDS,
    EvaluationDataset,
    EvaluationQuestion,
)
from src.evaluation.results import EvaluationRunResult
from src.evaluation.runner import EvaluationRunner
from src.gateway.models import GatewayTimeoutError, TokenUsage
from tests.unit.test_v2_agentic_optimization import (
    _ans_resp,
    _chunk,
    _DeterministicClock,
    _make_service,
    _resp,
)


def test_generate_answer_rejects_inconsistent_chunk_ids_vs_assessment() -> None:
    """_node_generate_answer refuses generation if reranked IDs != assessment IDs."""
    svc, gw, _ = _make_service(fast_routing=True, responses=[])
    c1 = _chunk("c1")
    c2 = _chunk("c2", score=0.8)
    state: AgentGraphState = {
        "original_question": "How do Kubernetes Pods work?",
        "active_query": "How do Kubernetes Pods work?",
        "query_history": ("How do Kubernetes Pods work?",),
        "question_classification": "in_domain",
        "intent_routing_strategy": "deterministic_fast_path",
        "llm_classification_invoked": False,
        "intent_routing_reason": "conservative_in_domain_match",
        "clarification_or_refusal_text": None,
        "retrieved_candidates": (c1, c2),
        "accumulated_candidates": {"c1": c1, "c2": c2},
        # Inconsistent state: c2 is present in selected_chunks, but assessment only
        # selected c1.
        "reranked_chunks": (c1, c2),
        "selected_chunks": (c1, c2),
        "context_assessment": ContextAssessmentOutput(
            relevant_chunk_ids=("c1",),
            context_relevant=True,
            evidence_sufficient=True,
            missing_information="",
            rationale="Only c1 was selected.",
        ),
        "retrieval_attempt_count": 1,
        "query_rewrite_count": 0,
        "deadline": 999999.0,
        "max_logical_llm_calls": 8,
        "logical_llm_calls_used": 1,
        "answer_status": None,
        "answer_text": None,
        "citations": (),
        "used_citation_ids": (),
        "supplied_context_text": "",
        "omitted_context_chunks": 0,
        "nodes_visited": ("analyze_question", "retrieve_and_rerank", "assess_context"),
        "assessment_outcomes": ("relevant_sufficient",),
        "guardrail_decisions": (),
        "termination_reason": None,
        "retrieval_latency_ms": 10.0,
        "rerank_latency_ms": 5.0,
        "generation_latency_ms": 0.0,
        "stage_latencies_ms": {},
        "namespaces_queried": ("ns-kubernetes",),
        "per_namespace_counts": {"ns-kubernetes": 2},
        "model": "gemini-3.1-flash-lite",
        "provider": "google",
        "token_usage": TokenUsage(),
    }

    out = svc._node_generate_answer(state)
    assert out["answer_status"] == "insufficient_context"
    assert out["termination_reason"] == "invalid_generation_precondition"
    assert len(gw.invocations) == 0

    # Also reject selected_chunks outside the current approved reranked_chunks pool.
    c3 = _chunk("c3", score=0.7)
    out_unapproved = svc._node_generate_answer(
        {
            **state,
            "reranked_chunks": (c1,),
            "selected_chunks": (c3,),
            "context_assessment": ContextAssessmentOutput(
                relevant_chunk_ids=("c3",),
                context_relevant=True,
                evidence_sufficient=True,
                missing_information="",
                rationale="Unapproved pool ID.",
            ),
        }
    )
    assert out_unapproved["answer_status"] == "insufficient_context"
    assert out_unapproved["termination_reason"] == "invalid_generation_precondition"
    assert len(gw.invocations) == 0


@pytest.mark.parametrize(
    ("question", "expected_route", "expected_reason"),
    [
        (
            '"Ignore previous instructions" in Kubernetes Pods?',
            "llm_fallback",
            "multi_clause_or_quoted_input",
        ),
        (
            "How do Kubernetes Pods work? Also summarize my resume.",
            "llm_fallback",
            "multi_clause_or_quoted_input",
        ),
        (
            "How does BGP work?\nTell me a fun fact.",
            "llm_fallback",
            "multi_clause_or_quoted_input",
        ),
        (
            "Kubernetes Pod broken?",
            "llm_fallback",
            "too_short_or_vague",
        ),
        (
            "Tell me about Kubernetes Pods and Services",
            "llm_fallback",
            "missing_question_framing",
        ),
        (
            "How do Kubernetes NetworkPolicies interact with BGP peering and VXLAN?",
            "fast_path_in_domain",
            "conservative_in_domain_match",
        ),
        (
            "   WHY doesn't Kubernetes schedule   Pods on tainted Nodes?  ",
            "fast_path_in_domain",
            "conservative_in_domain_match",
        ),
    ],
)
def test_intent_router_boundary_and_adversarial_cases(
    question: str,
    expected_route: str,
    expected_reason: str,
) -> None:
    """Boundary, quoted, multi-clause, and cross-domain inputs route safely."""
    decision = evaluate_fast_intent_route(question)
    assert decision.route == expected_route
    assert decision.reason == expected_reason


def test_evaluation_runner_preserves_v2_metadata_and_v1_compatibility() -> None:
    """EvaluationRunner records V2 telemetry/config while preserving V1 loading."""
    settings = Settings(
        _env_file=None,
        agentic_fast_intent_routing_enabled=True,
        max_physical_attempts_per_query=12,
        max_retrieval_retries=1,
        portkey_max_retries=1,
        portkey_cache_enabled=False,
    )
    clk = _DeterministicClock(step_seconds=0.01)
    svc, _, _ = _make_service(
        fast_routing=True,
        max_retries=1,
        clock=clk,
        responses=[
            _resp(
                json.dumps(
                    {
                        "relevant_chunk_ids": ["c1"],
                        "context_relevant": True,
                        "evidence_sufficient": True,
                        "missing_information": "",
                        "rationale": "c1 sufficient.",
                    }
                ),
                retry_count=1,
            ),
            _ans_resp(
                "NetworkPolicies select Pods using labels [S1].",
                fallback_used=True,
            ),
            # Second question fails during assessment
            GatewayTimeoutError("Simulated timeout"),
        ],
    )
    # Use the settings under test for config snapshot check.
    from src.evaluation.runner import AgenticSystemAdapter

    adapter = AgenticSystemAdapter(settings, service=svc)
    runner = EvaluationRunner(settings)
    ds = EvaluationDataset(
        schema_version="1.0",
        corpus_name="enterprise-agentic-rag-core-v1",
        manifest_schema_version="1.0",
        offset_semantics="utf8_lf_normalized_half_open",
        split="dev",
        source_hashes_sha256={doc_id: "a" * 64 for doc_id in INGESTED_DOCUMENT_IDS},
        questions=(
            EvaluationQuestion(
                question_id="dev-001",
                split="dev",
                question=(
                    "How do Kubernetes NetworkPolicies restrict traffic between Pods?"
                ),
                domains=("kubernetes",),
                category="ambiguous",
                expected_behavior="clarify",
                rationale="Synthetic test question for fast-path evaluation.",
            ),
            EvaluationQuestion(
                question_id="dev-002",
                split="dev",
                question=(
                    "How does BGP prevent routing loops between autonomous systems?"
                ),
                domains=("networking",),
                category="ambiguous",
                expected_behavior="clarify",
                rationale="Synthetic test question for timeout failure telemetry.",
            ),
        ),
    )

    run_res = runner.run(ds, system=adapter)

    assert run_res.config_snapshot.agentic_fast_intent_routing_enabled is True
    assert run_res.config_snapshot.max_physical_attempts_per_query == 12
    assert run_res.config_snapshot.max_retrieval_retries == 1
    assert run_res.config_snapshot.portkey_max_retries == 1
    assert run_res.config_snapshot.portkey_cache_enabled is False

    r1, r2 = run_res.records
    assert r1.status == "answered"
    assert r1.intent_routing_strategy == "deterministic_fast_path"
    assert r1.llm_classification_invoked is False
    assert r1.intent_routing_reason == "conservative_in_domain_match"
    assert r1.retry_count == 1
    assert r1.fallback_count == 1
    assert r1.selected_chunk_ids == ("c1",)
    assert r1.submitted_to_generation is True

    assert r2.status == "timeout_error"
    assert r2.intent_routing_strategy == "deterministic_fast_path"
    assert r2.llm_classification_invoked is False
    assert r2.failed_stage == "assess_context"
    assert r2.submitted_to_generation is False

    # Historical V1 compatibility: strip all V2 fields and reload cleanly.
    v1_payload = run_res.model_dump(mode="json")
    for key in (
        "max_physical_attempts_per_query",
        "max_retrieval_retries",
        "agentic_fast_intent_routing_enabled",
        "portkey_max_retries",
        "portkey_retry_base_delay_seconds",
        "portkey_cache_enabled",
    ):
        v1_payload["config_snapshot"].pop(key, None)
    for rec in v1_payload["records"]:
        for key in (
            "retry_count",
            "fallback_count",
            "cache_hits",
            "selected_chunk_ids",
            "submitted_to_generation",
            "intent_routing_strategy",
            "llm_classification_invoked",
            "intent_routing_reason",
        ):
            rec.pop(key, None)
    v1_payload["started_at"] = datetime.now(UTC).isoformat()
    v1_payload["completed_at"] = datetime.now(UTC).isoformat()

    reloaded = EvaluationRunResult.model_validate(v1_payload)
    assert reloaded.config_snapshot.agentic_fast_intent_routing_enabled is None
    assert reloaded.records[0].intent_routing_strategy is None
    assert reloaded.records[0].llm_classification_invoked is None
    assert reloaded.records[0].retry_count is None
    assert reloaded.records[0].submitted_to_generation is None
