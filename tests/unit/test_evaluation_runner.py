"""Offline unit tests for Phase 4B evaluation models, adapter, and runner."""

from __future__ import annotations

import io

import pytest

from config.settings import Settings
from src.baseline.models import (
    AnswerGenerationError,
    BaselineRAGResult,
    CitationReference,
)
from src.evaluation import (
    INGESTED_DOCUMENT_IDS,
    BaselineSystemAdapter,
    EvaluatedChunkRecord,
    EvaluationDataset,
    EvaluationError,
    EvaluationQuestion,
    EvaluationRunner,
    SystemEvaluationOutput,
    SystemId,
)
from src.gateway.models import (
    GatewayAuthError,
    GatewayRateLimitError,
    GatewayTimeoutError,
    TokenUsage,
)
from src.logging import configure_logging
from src.retrieval.models import (
    RetrievalFailureDiagnostic,
    RetrievedChunk,
    VectorQueryError,
)


def _synthetic_dataset(
    *,
    split: str = "dev",
    count: int = 3,
) -> EvaluationDataset:
    hashes = {doc_id: "a" * 64 for doc_id in INGESTED_DOCUMENT_IDS}
    questions = tuple(
        EvaluationQuestion(
            question_id=f"{split}-{i:03d}",
            split=split,  # type: ignore[arg-type]
            question=f"Synthetic question number {i}?",
            domains=("kubernetes",),
            category="ambiguous",
            expected_behavior="clarify",
            rationale="Synthetic rationale for testing.",
        )
        for i in range(1, count + 1)
    )
    return EvaluationDataset(
        schema_version="1.0",
        corpus_name="enterprise-agentic-rag-core-v1",
        manifest_schema_version="1.0",
        offset_semantics="utf8_lf_normalized_half_open",
        source_hashes_sha256=hashes,
        split=split,  # type: ignore[arg-type]
        questions=questions,
    )


def _sample_retrieved_chunk(idx: int) -> RetrievedChunk:
    text = f"Chunk {idx} body text."
    return RetrievedChunk(
        vector_id=f"vec-{idx}",
        namespace="ns-kubernetes",
        score=0.9 - idx * 0.05,
        text=text,
        document_id="k8s-pods",
        domain="kubernetes",
        title="Kubernetes Concepts: Pods",
        source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
        chunk_index=idx,
        segment_index=0,
        char_start=0,
        char_end=len(text),
        content_hash_sha256="b" * 64,
        ingestion_fingerprint="c" * 64,
    )


def test_baseline_system_adapter_isolates_ground_truth_and_maps_context() -> None:
    """Adapter passes only raw question and distinguishes supplied vs omitted chunks."""
    settings = Settings(_env_file=None)
    seen_questions: list[str] = []

    class _FakeService:
        def ask(self, question: str) -> BaselineRAGResult:
            seen_questions.append(question)
            c1 = _sample_retrieved_chunk(1)
            c2 = _sample_retrieved_chunk(2)
            return BaselineRAGResult(
                question=question,
                status="answered",
                answer_text="Pods are the smallest unit [S1].",
                citations=(
                    CitationReference(
                        citation_id="[S1]",
                        vector_id=c1.vector_id,
                        namespace=c1.namespace,
                        document_id=c1.document_id,
                        domain=c1.domain,
                        title=c1.title,
                        source_url=c1.source_url,
                        chunk_index=c1.chunk_index,
                        score=c1.score,
                    ),
                ),
                used_citation_ids=("[S1]",),
                namespaces_queried=("ns-kubernetes", "ns-networking"),
                per_namespace_counts={"ns-kubernetes": 2, "ns-networking": 0},
                retrieved_chunks=2,
                omitted_context_chunks=1,
                retrieval_latency_ms=10.0,
                generation_latency_ms=20.0,
                total_latency_ms=30.0,
                model="gemini-3.1-flash-lite",
                provider="google",
                token_usage=TokenUsage(
                    prompt_tokens=50, completion_tokens=10, total_tokens=60
                ),
                llm_calls_used=1,
                retrieved_chunk_records=(c1, c2),
                supplied_context_text="[S1] ... Chunk 1 body text.",
            )

    adapter = BaselineSystemAdapter(settings, service=_FakeService())  # type: ignore[arg-type]
    out1 = adapter.evaluate_question("What is a Pod?")
    out2 = adapter.evaluate_question("Second question?")

    assert seen_questions == ["What is a Pod?", "Second question?"]
    assert len(out1.retrieved_chunks) == 2
    assert out1.retrieved_chunks[0].supplied_to_llm is True
    assert out1.retrieved_chunks[1].supplied_to_llm is False
    assert out1.supplied_context_text == "[S1] ... Chunk 1 body text."
    assert out2.status == "answered"


def test_runner_preserves_outcomes_failures_missing_telemetry_and_max_questions() -> (
    None
):
    """Runner preserves order, failures, missing telemetry, and max_questions."""
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)

    settings = Settings(
        _env_file=None,
        pinecone_api_key="pcsk_secret_111",
        gemini_api_key="gm_secret_111",
    )
    ds = _synthetic_dataset(split="dev", count=6)

    class _MixedSystem:
        system_id: SystemId = "system_a_baseline"

        def __init__(self) -> None:
            self.questions_seen: list[str] = []

        def evaluate_question(self, question: str) -> SystemEvaluationOutput:
            self.questions_seen.append(question)
            idx = len(self.questions_seen)
            if idx == 1:
                return SystemEvaluationOutput(
                    status="answered",
                    answer_text="Answer [S1].",
                    retrieved_chunks=(
                        EvaluatedChunkRecord(
                            vector_id="v1",
                            namespace="ns-kubernetes",
                            document_id="k8s-pods",
                            domain="kubernetes",
                            title="Pods",
                            source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
                            chunk_index=0,
                            score=0.88,
                            text="Pod text.",
                            supplied_to_llm=True,
                        ),
                    ),
                    supplied_context_text="[S1] Pod text.",
                    used_citation_ids=("[S1]",),
                    token_usage=None,  # Missing telemetry stays None
                )
            if idx == 2:
                return SystemEvaluationOutput(
                    status="insufficient_context",
                    answer_text="Insufficient context.",
                )
            if idx == 3:
                diag = RetrievalFailureDiagnostic(
                    stage="query",
                    exception_class="PineconeApiException",
                    http_status=503,
                    namespace="ns-kubernetes",
                    elapsed_ms=12.0,
                    remaining_ms=29988.0,
                )
                raise VectorQueryError(
                    "Vector query failed for namespace 'ns-kubernetes'",
                    diagnostic=diag,
                )
            if idx == 4:
                raise AnswerGenerationError("pcsk_secret_111 raw leak attempt")
            raise GatewayTimeoutError("timed out")

    system = _MixedSystem()
    runner = EvaluationRunner(settings, allow_live_api=False)
    res = runner.run(ds, system=system, max_questions=5)

    assert res.total_dataset_questions == 6
    assert res.attempted_count == 5
    assert res.completed_count == 2
    assert res.failed_count == 3
    assert res.unattempted_count == 0
    assert [r.question_id for r in res.records] == [
        "dev-001",
        "dev-002",
        "dev-003",
        "dev-004",
        "dev-005",
    ]
    assert [r.status for r in res.records] == [
        "answered",
        "insufficient_context",
        "retrieval_error",
        "generation_error",
        "timeout_error",
    ]
    assert res.records[0].token_usage is None
    assert "http_status=503" in (res.records[2].failure_diagnostic or "")
    assert "pcsk_secret_111" not in res.model_dump_json()
    assert "gm_secret_111" not in res.model_dump_json()
    assert "pcsk_secret_111" not in log_stream.getvalue()
    assert "gm_secret_111" not in log_stream.getvalue()


def test_runner_halts_on_rate_limit_or_auth_and_blocks_held_out_split() -> None:
    """Rate-limit/auth errors halt remaining questions; held-out split is blocked."""
    settings = Settings(_env_file=None)
    runner = EvaluationRunner(settings, allow_live_api=False)

    # Held-out execution is blocked using a synthetic test-split fixture.
    held_out = _synthetic_dataset(split="test", count=2)
    with pytest.raises(EvaluationError, match="Held-out 'test' dataset"):
        runner.run(
            held_out,
            system=BaselineSystemAdapter(settings, allow_live_api=False),
        )

    dev_ds = _synthetic_dataset(split="dev", count=4)

    class _RateLimitSystem:
        system_id: SystemId = "system_a_baseline"

        def __init__(self) -> None:
            self.calls = 0

        def evaluate_question(self, question: str) -> SystemEvaluationOutput:
            self.calls += 1
            if self.calls == 2:
                raise GatewayRateLimitError("HTTP 429")
            return SystemEvaluationOutput(
                status="insufficient_context",
                answer_text="Insufficient context.",
            )

    rl_sys = _RateLimitSystem()
    res_rl = runner.run(dev_ds, system=rl_sys)
    assert rl_sys.calls == 2
    assert res_rl.attempted_count == 2
    assert res_rl.completed_count == 1
    assert res_rl.failed_count == 1
    assert res_rl.unattempted_count == 2
    assert [r.status for r in res_rl.records] == [
        "insufficient_context",
        "rate_limit_error",
        "unattempted",
        "unattempted",
    ]

    class _AuthFailSystem:
        system_id: SystemId = "system_a_baseline"

        def evaluate_question(self, question: str) -> SystemEvaluationOutput:
            raise GatewayAuthError("missing key")

    res_auth = runner.run(dev_ds, system=_AuthFailSystem())
    assert res_auth.attempted_count == 1
    assert res_auth.unattempted_count == 3
    assert res_auth.records[0].status == "generation_error"
    assert res_auth.records[1].status == "unattempted"


def test_wrapped_auth_deadline_budget_reset_and_run_metadata() -> None:
    """Verify wrapped auth/deadline classification, budget reset, and run metadata."""
    from types import SimpleNamespace

    from src.baseline.naive_rag import BaselineRAGService
    from src.gateway.client import PortkeyGatewayClient
    from src.ingestion.models import VectorStoreAuthError
    from src.retrieval.models import RetrievalResult

    settings = Settings(_env_file=None, max_llm_calls_per_query=1)

    # 1. Wrapped VectorStoreAuthError inside VectorQueryError halts run.
    ds = _synthetic_dataset(split="dev", count=3)

    class _WrappedAuthSystem:
        system_id: SystemId = "system_a_baseline"

        def evaluate_question(self, question: str) -> SystemEvaluationOutput:
            cause = VectorStoreAuthError(
                "rejected",
                failure_stage="describe",
                cause_exception_class="UnauthorizedError",
                http_status=401,
            )
            diag = RetrievalFailureDiagnostic(
                stage="describe",
                exception_class="UnauthorizedError",
                http_status=401,
                namespace="ns-kubernetes",
                elapsed_ms=5.0,
                remaining_ms=29995.0,
            )
            raise VectorQueryError(
                "Vector query failed for namespace 'ns-kubernetes'",
                diagnostic=diag,
            ) from cause

    runner = EvaluationRunner(settings)
    res_wrapped_auth = runner.run(ds, system=_WrappedAuthSystem())
    assert res_wrapped_auth.config_snapshot.allow_live_api is False
    assert res_wrapped_auth.attempted_count == 1
    assert res_wrapped_auth.unattempted_count == 2
    assert res_wrapped_auth.records[0].status == "retrieval_error"
    assert res_wrapped_auth.records[0].failure_category == "vector_store_auth_or_config"
    assert res_wrapped_auth.records[1].status == "unattempted"

    # 2. Wrapped deadline VectorQueryError classifies as timeout_error.
    class _WrappedDeadlineSystem:
        system_id: SystemId = "system_a_baseline"

        def evaluate_question(self, question: str) -> SystemEvaluationOutput:
            diag = RetrievalFailureDiagnostic(
                stage="deadline",
                exception_class="TimeoutError",
                namespace="ns-kubernetes",
                elapsed_ms=30001.0,
                remaining_ms=-1.0,
            )
            raise VectorQueryError("Retrieval deadline exceeded", diagnostic=diag)

    res_dl = runner.run(ds, system=_WrappedDeadlineSystem(), max_questions=1)
    assert res_dl.total_dataset_questions == 3
    assert res_dl.attempted_count == 1
    assert res_dl.unattempted_count == 0
    assert res_dl.records[0].status == "timeout_error"
    assert res_dl.completed_at >= res_dl.started_at
    assert res_dl.dataset_sha256
    assert res_dl.corpus_name == "enterprise-agentic-rag-core-v1"

    # 3. Per-question budget reset & fresh deadline via real BaselineRAGService.
    class _FakeRetriever:
        def __init__(self) -> None:
            self.deadlines: list[float] = []

        def retrieve(
            self, query: str, *, deadline: float | None = None, **_: object
        ) -> RetrievalResult:
            assert deadline is not None
            self.deadlines.append(deadline)
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes", "ns-networking"),
                per_namespace_top_k=5,
                top_k=5,
                chunks=(_sample_retrieved_chunk(1),),
                per_namespace_counts={"ns-kubernetes": 1, "ns-networking": 0},
                duration_ms=5.0,
            )

    class _OnceFailSdk:
        def __init__(self) -> None:
            self.calls = 0
            self.chat = SimpleNamespace(completions=self)

        def create(self, **_: object) -> object:
            self.calls += 1
            if self.calls == 1:
                raise GatewayTimeoutError("q1 timeout")
            return SimpleNamespace(
                model="gemini-3.1-flash-lite",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"status":"answered","answer":"Ok [S1]."}'
                        )
                    )
                ],
                usage=None,
            )

    import itertools

    ticks = itertools.chain(
        [100.0, 101.0, 102.0, 102.0, 200.0, 201.0, 202.0, 202.0, 203.0],
        itertools.repeat(204.0),
    )
    fake_ret = _FakeRetriever()
    gw = PortkeyGatewayClient(
        settings,
        max_calls=1,
        client=_OnceFailSdk(),
        clock=lambda: next(ticks),
    )
    svc = BaselineRAGService(
        settings,
        retriever=fake_ret,  # type: ignore[arg-type]
        gateway_client=gw,
        clock=lambda: next(ticks),
    )
    adapter = BaselineSystemAdapter(settings, service=svc)
    res_budget = runner.run(_synthetic_dataset(split="dev", count=2), system=adapter)
    assert [r.status for r in res_budget.records] == ["timeout_error", "answered"]
    assert fake_ret.deadlines[1] > fake_ret.deadlines[0]
