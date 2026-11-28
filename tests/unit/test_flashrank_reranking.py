"""Offline unit tests for Phase 5 FlashRank reranking (System B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from scripts.evaluate import run_evaluate_cli
from src.baseline.models import BaselineRAGResult
from src.baseline.naive_rag import BaselineRAGService
from src.baseline.reranked_rag import FlashRankRAGService
from src.evaluation import (
    BaselineSystemAdapter,
    EvaluationRunner,
    FlashRankSystemAdapter,
    build_run_metadata,
    evaluate_run,
    load_evaluation_dataset,
    render_markdown_summary,
)
from src.gateway.models import GatewayResponse, GatewayTimeoutError, TokenUsage
from src.retrieval.models import RerankerError, RetrievalResult, RetrievedChunk
from src.retrieval.reranker import FlashRankReranker


def _make_chunk(
    idx: int,
    *,
    score: float,
    doc_id: str = "k8s-pods",
    text: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=f"vec-{idx}",
        namespace="ns-kubernetes",
        score=score,
        text=text or f"Chunk {idx} about Kubernetes Pods.",
        document_id=doc_id,
        domain="kubernetes",
        title="Pods",
        source_url="https://kubernetes.io/docs/concepts/workloads/pods/",
        chunk_index=idx,
        segment_index=0,
        char_start=idx * 40,
        char_end=idx * 40 + 35,
        content_hash_sha256="a" * 64,
        ingestion_fingerprint="b" * 64,
    )


def test_flashrank_ordering_tie_breaking_and_metadata_preservation() -> None:
    """Verify reranking reorders top-10 to top-5 and preserves provenance/scores."""
    settings = Settings(_env_file=None)
    candidates = [_make_chunk(i, score=0.90 - i * 0.02) for i in range(10)]

    class _FakeBackend:
        def rerank(
            self, query: str, passages: list[dict[str, Any]]
        ) -> list[dict[str, Any]]:
            assert query == "What is a Pod?"
            assert len(passages) == 10
            # Reverse priority: vec-9 highest, vec-8 & vec-7 tied on rerank_score.
            scores = {
                "vec-9": 0.99,
                "vec-8": 0.85,
                "vec-7": 0.85,  # Lower cosine score than vec-8 -> deterministic tie
                "vec-6": 0.70,
                "vec-5": 0.60,
            }
            return [
                {"id": p["id"], "score": scores.get(p["id"], 0.10)} for p in passages
            ]

    reranker = FlashRankReranker(settings, ranker_backend=_FakeBackend())
    out = reranker.rerank("  What is a Pod?  ", candidates, top_k=5)

    assert out.candidate_count == 10
    assert out.reranker_model_name == settings.reranker_model_name
    assert [c.vector_id for c in out.chunks] == [
        "vec-9",
        "vec-7",
        "vec-8",
        "vec-6",
        "vec-5",
    ]
    # Original cosine similarity score & provenance preserved alongside rerank_score.
    assert out.chunks[0].score == pytest.approx(0.90 - 9 * 0.02)
    assert out.chunks[0].rerank_score == pytest.approx(0.99)
    assert out.chunks[0].char_start == 9 * 40
    assert out.chunks[0].content_hash_sha256 == "a" * 64


def test_flashrank_empty_invalid_output_missing_cache_and_deadline(
    tmp_path: Path,
) -> None:
    """Verify empty input, strict output validation, no download, and deadlines."""
    settings = Settings(
        _env_file=None,
        reranker_cache_dir=str(tmp_path / "flashrank_cache"),
    )

    # 1) Missing local cache with allow_download=False fails lazily on rerank/warm_up.
    lazy_reranker = FlashRankReranker(settings, allow_download=False)
    with pytest.raises(RerankerError, match="not cached locally"):
        lazy_reranker.warm_up()

    # 2) Empty candidate list returns empty RerankOutput safely.
    empty_out = lazy_reranker.rerank("What is a Pod?", [], top_k=5)
    assert empty_out.chunks == ()
    assert empty_out.candidate_count == 0

    candidates = [_make_chunk(0, score=0.9), _make_chunk(1, score=0.8)]

    # 3) Invalid outputs never fall back to baseline ranking.
    bad_outputs: list[Any] = [
        [{"id": "vec-0", "score": 0.9}],  # Mismatched count
        [{"id": "unknown", "score": 0.9}, {"id": "vec-1", "score": 0.8}],  # Unknown
        [{"id": "vec-0", "score": 0.9}, {"id": "vec-0", "score": 0.8}],  # Duplicate
        [{"id": "vec-0", "score": float("nan")}, {"id": "vec-1", "score": 0.8}],  # NaN
    ]
    for bad in bad_outputs:

        class _BadBackend:
            def __init__(self, payload: Any) -> None:
                self._payload = payload

            def rerank(self, query: str, passages: list[dict[str, Any]]) -> Any:
                return self._payload

        r = FlashRankReranker(settings, ranker_backend=_BadBackend(bad))
        with pytest.raises(RerankerError):
            r.rerank("What is a Pod?", candidates, top_k=5)

    # 4) Backend exception raises RerankerError without fallback.
    class _CrashBackend:
        def rerank(self, query: str, passages: list[dict[str, Any]]) -> Any:
            raise RuntimeError("onnx failed")

    with pytest.raises(RerankerError, match="RuntimeError"):
        FlashRankReranker(settings, ranker_backend=_CrashBackend()).rerank(
            "What is a Pod?", candidates, top_k=5
        )

    # 5) Deadline exceeded before rerank raises RerankerError.
    now = [10.0]

    class _OkBackend:
        def rerank(self, query: str, passages: list[dict[str, Any]]) -> Any:
            now[0] = 25.0
            return [{"id": p["id"], "score": 0.5} for p in passages]

    r_dl = FlashRankReranker(
        settings, ranker_backend=_OkBackend(), clock=lambda: now[0]
    )
    with pytest.raises(RerankerError, match="deadline"):
        r_dl.rerank("What is a Pod?", candidates, top_k=5, deadline=20.0)


def test_system_b_orchestration_and_system_a_backward_compatibility() -> None:
    """Verify FlashRankRAGService (System B) and unchanged System A behavior."""
    settings = Settings(_env_file=None)
    candidates = tuple(_make_chunk(i, score=0.95 - i * 0.02) for i in range(10))
    seen_retrieve_args: list[tuple[int, int]] = []

    class _FakeRetriever:
        def retrieve(
            self,
            query: str,
            *,
            namespaces: Any = None,
            per_namespace_top_k: int | None = None,
            top_k: int | None = None,
            deadline: float | None = None,
        ) -> RetrievalResult:
            eff_per_ns = (
                per_namespace_top_k
                if per_namespace_top_k is not None
                else settings.retrieval_per_namespace_top_k
            )
            eff_top_k = top_k if top_k is not None else settings.retrieval_top_k
            seen_retrieve_args.append((eff_per_ns, eff_top_k))
            return RetrievalResult(
                query=query,
                namespaces_queried=("ns-kubernetes",),
                per_namespace_top_k=eff_per_ns,
                top_k=eff_top_k,
                chunks=candidates[:eff_top_k],
                per_namespace_counts={"ns-kubernetes": len(candidates[:eff_top_k])},
                duration_ms=15.0,
            )

    class _FakeRankBackend:
        def rerank(
            self, query: str, passages: list[dict[str, Any]]
        ) -> list[dict[str, Any]]:
            # Put vec-7 first so citation [S1] must point to vec-7!
            return [
                {"id": p["id"], "score": 0.99 if p["id"] == "vec-7" else 0.50}
                for p in passages
            ]

    class _FakeGateway:
        def __init__(self, *, fail_timeout: bool = False) -> None:
            self.calls_used = 0
            self._fail_timeout = fail_timeout

        def reset_budget(self) -> None:
            self.calls_used = 0

        def create_chat_completion(self, **kwargs: Any) -> GatewayResponse:
            self.calls_used += 1
            if self._fail_timeout:
                raise GatewayTimeoutError("timed out")
            return GatewayResponse(
                content=json.dumps(
                    {
                        "status": "answered",
                        "answer": "A Pod is a deployable unit [S1].",
                    }
                ),
                model="gemini-3.1-flash-lite",
                provider="google",
                latency_ms=25.0,
                token_usage=TokenUsage(
                    prompt_tokens=100, completion_tokens=12, total_tokens=112
                ),
            )

    # System B: retrieves 10 candidates, reranks to 5, cites reranked [S1] = vec-7.
    svc_b = FlashRankRAGService(
        settings,
        retriever=_FakeRetriever(),  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_FakeRankBackend()),
        gateway_client=_FakeGateway(),  # type: ignore[arg-type]
    )
    res_b: BaselineRAGResult = svc_b.ask("What is a Pod?")
    assert seen_retrieve_args == [(10, 10)]
    assert res_b.retrieved_chunks == 5
    assert res_b.citations[0].vector_id == "vec-7"
    assert res_b.rerank_latency_ms is not None
    assert res_b.reranker_model_name == settings.reranker_model_name
    assert res_b.retrieved_chunk_records[0].rerank_score == pytest.approx(0.99)

    # System A remains unchanged (top_k=5, rerank_latency_ms=None).
    svc_a = BaselineRAGService(
        settings,
        retriever=_FakeRetriever(),  # type: ignore[arg-type]
        gateway_client=_FakeGateway(),  # type: ignore[arg-type]
    )
    res_a = svc_a.ask("What is a Pod?")
    assert seen_retrieve_args[-1] == (5, 5)
    assert res_a.rerank_latency_ms is None
    assert res_a.reranker_model_name is None
    assert res_a.citations[0].vector_id == "vec-0"

    # System B partial telemetry preserved on generation timeout.
    svc_b_to = FlashRankRAGService(
        settings,
        retriever=_FakeRetriever(),  # type: ignore[arg-type]
        reranker=FlashRankReranker(settings, ranker_backend=_FakeRankBackend()),
        gateway_client=_FakeGateway(fail_timeout=True),  # type: ignore[arg-type]
    )
    adapter_b_to = FlashRankSystemAdapter(settings, service=svc_b_to)
    dev_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "evaluation"
        / "dev_questions.json"
    )
    ds = load_evaluation_dataset(dev_path)
    sub_ds = ds.model_copy(update={"questions": (ds.questions[0],)})
    run_to = EvaluationRunner(settings).run(
        sub_ds,
        system=adapter_b_to,
        total_dataset_questions=len(ds.questions),
    )
    assert run_to.records[0].status == "timeout_error"
    assert run_to.records[0].retrieval_latency_ms == pytest.approx(15.0)
    assert run_to.records[0].rerank_latency_ms is not None
    assert run_to.records[0].llm_calls_used == 1

    # System A adapter still has system_id="system_a_baseline" and no reranker config.
    adapter_a = BaselineSystemAdapter(settings, service=svc_a)
    assert adapter_a.system_id == "system_a_baseline"


def test_evaluate_cli_supports_system_b_dry_run_and_reporting(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Verify CLI dry-run, arg validation, and System B reporting metadata."""
    settings = Settings(_env_file=None)

    # Dry-run for --system flashrank is lazy and displays reranker info.
    rc_dry = run_evaluate_cli(
        system="flashrank",
        max_questions=2,
        candidate_top_k=10,
        top_k=5,
        output_dir=tmp_path / "dry",
        settings=settings,
    )
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    assert "[DRY-RUN]" in dry_out
    assert "System: flashrank" in dry_out
    assert f"reranker={settings.reranker_model_name}" in dry_out
    assert "candidate_top_k=10" in dry_out

    # --candidate-top-k rejected for --system baseline.
    with pytest.raises(ValueError, match="only supported with --system flashrank"):
        run_evaluate_cli(
            system="baseline",
            candidate_top_k=10,
            output_dir=tmp_path / "bad",
            settings=settings,
        )

    # Live-mode (with mocked System B) writes reranker metadata & latency summary.
    class _FakeSysB:
        system_id = "system_b_flashrank"

        def evaluate_question(self, question: str) -> Any:
            from src.evaluation.results import (
                EvaluatedChunkRecord,
                SystemEvaluationOutput,
            )

            return SystemEvaluationOutput(
                status="answered",
                answer_text="ConfigMap max size is 1 MiB [S1].",
                retrieved_chunks=(
                    EvaluatedChunkRecord(
                        vector_id="v1",
                        namespace="ns-kubernetes",
                        document_id="k8s-configmaps",
                        domain="kubernetes",
                        title="ConfigMaps",
                        source_url="https://kubernetes.io/docs/concepts/configuration/configmap/",
                        chunk_index=0,
                        score=0.82,
                        rerank_score=0.97,
                        text=(
                            "A ConfigMap is not designed to hold large chunks. "
                            "The data stored in a ConfigMap cannot exceed 1 MiB."
                        ),
                        supplied_to_llm=True,
                    ),
                ),
                used_citation_ids=("[S1]",),
                retrieval_latency_ms=12.0,
                rerank_latency_ms=45.0,
                generation_latency_ms=80.0,
                total_latency_ms=137.0,
                provider="google",
                model="gemini-3.1-flash-lite",
                llm_calls_used=1,
            )

    rc_live = run_evaluate_cli(
        system="flashrank",
        question_ids=["dev-001"],
        candidate_top_k=10,
        top_k=5,
        output_dir=tmp_path / "live",
        live=True,
        acknowledge_free_tier=True,
        settings=settings,
        warmup_fn=lambda _s: (object(), object(), "a" * 40, 10.0),
        system_factory=lambda _s: _FakeSysB(),  # type: ignore[return-value]
    )
    assert rc_live == 0
    run_dir = next((tmp_path / "live").iterdir())
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["system_id"] == "system_b_flashrank"
    assert meta["reranker_config"]["reranker_model_name"] == (
        settings.reranker_model_name
    )
    assert meta["reranker_config"]["reranker_candidate_top_k"] == 10
    assert meta["reranker_config"]["final_top_k"] == 5
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Rerank (FlashRank) | 45.00 |" in summary

    # Direct evaluate_run + build_run_metadata compatibility check.
    dev_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "evaluation"
        / "dev_questions.json"
    )
    ds = load_evaluation_dataset(dev_path)
    sub_ds = ds.model_copy(update={"questions": (ds.questions[0],)})
    run_res = EvaluationRunner(settings).run(sub_ds, system=_FakeSysB())  # type: ignore[arg-type]
    det = evaluate_run(run_res, sub_ds, k=5)
    meta_obj = build_run_metadata(
        run_id="r1",
        run_result=run_res,
        settings=settings,
        rerank_warmup_duration_ms=12.5,
    )
    md = render_markdown_summary(
        metadata=meta_obj, run_result=run_res, deterministic_report=det
    )
    assert "warmup=12.50 ms" in md


def test_flashrank_accepts_numpy_float32_scores() -> None:
    """Verify FlashRank numpy.float32 scores are coerced cleanly to Python float."""
    import numpy as np

    settings = Settings(_env_file=None)
    candidates = [_make_chunk(0, score=0.7), _make_chunk(1, score=0.9)]

    class _NumpyBackend:
        def rerank(
            self, query: str, passages: list[dict[str, Any]]
        ) -> list[dict[str, Any]]:
            return [
                {
                    "id": p["id"],
                    "score": np.float32(0.95 if p["id"] == "vec-0" else 0.12),
                }
                for p in passages
            ]

    out = FlashRankReranker(settings, ranker_backend=_NumpyBackend()).rerank(
        "What is a Pod?", candidates, top_k=2
    )
    assert [c.vector_id for c in out.chunks] == ["vec-0", "vec-1"]
    assert isinstance(out.chunks[0].rerank_score, float)
    assert out.chunks[0].rerank_score == pytest.approx(0.95, rel=1e-5)


@pytest.mark.local_model
def test_real_flashrank_model_reranks_sample_passages() -> None:
    """Exercise the actual cached FlashRank ONNX model without Pinecone or Gemini."""
    cache_dir = Path(__file__).resolve().parents[2] / "models" / "flashrank"
    settings = Settings(_env_file=None, reranker_cache_dir=str(cache_dir))
    reranker = FlashRankReranker(settings, allow_download=False)
    warmup_ms = reranker.warm_up()
    assert warmup_ms >= 0.0

    # Distractor has higher cosine score (0.95) than relevant ConfigMap chunk (0.71).
    distractor = _make_chunk(
        0,
        score=0.95,
        doc_id="k8s-pods",
        text="Pods are the smallest deployable units of computing in Kubernetes.",
    )
    relevant = _make_chunk(
        1,
        score=0.71,
        doc_id="k8s-configmaps",
        text="The data stored in a ConfigMap cannot exceed 1 MiB.",
    )
    out = reranker.rerank(
        "What is the maximum size of data that can be stored in a ConfigMap?",
        [distractor, relevant],
        top_k=1,
    )
    assert len(out.chunks) == 1
    assert out.chunks[0].vector_id == "vec-1"
    assert out.chunks[0].score == pytest.approx(0.71)
    assert out.chunks[0].rerank_score is not None
    assert isinstance(out.chunks[0].rerank_score, float)
    assert out.chunks[0].rerank_score > 0.5
