"""Phase 5 lazy-loading CPU FlashRank cross-encoder reranker."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from config.settings import Settings
from src.logging import get_logger
from src.retrieval.models import RerankerError, RetrievedChunk

logger = get_logger(__name__)


@runtime_checkable
class RerankBackend(Protocol):
    """Protocol for testable FlashRank-compatible reranking backends."""

    def rerank(
        self, query: str, passages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Score and return reranked passage dicts with 'id' and 'score'."""
        ...


class RerankOutput(BaseModel):
    """Validated Phase 5 reranking result preserving cosine and rerank scores."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    chunks: tuple[RetrievedChunk, ...]
    reranker_model_name: str = Field(min_length=1)
    candidate_count: int = Field(ge=0)
    duration_ms: float = Field(ge=0.0)


class _FlashRankBackendAdapter:
    """Lazy wrapper around installed flashrank==0.2.10 Ranker."""

    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: Path,
        max_length: int,
        allow_download: bool,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._max_length = max_length
        self._allow_download = allow_download
        self._ranker: Any = None
        self._rerank_request_cls: Any = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._ranker is not None:
            return
        with self._lock:
            if self._ranker is not None:
                return

            model_dir = self._cache_dir / self._model_name
            if not self._allow_download:
                has_onnx = model_dir.is_dir() and any(model_dir.glob("*.onnx"))
                if not has_onnx:
                    raise RerankerError(
                        "FlashRank model is not cached locally and "
                        "allow_download=False "
                        f"(expected ONNX model under {model_dir})"
                    )

            try:
                from flashrank import Ranker, RerankRequest
            except ImportError as exc:
                raise RerankerError("flashrank package is not installed") from exc

            if self._allow_download:
                self._cache_dir.mkdir(parents=True, exist_ok=True)

            self._ranker = Ranker(
                model_name=self._model_name,
                cache_dir=str(self._cache_dir),
                max_length=self._max_length,
            )
            self._rerank_request_cls = RerankRequest

    def warm_up(self) -> None:
        self._ensure_loaded()

    def rerank(
        self, query: str, passages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self._ensure_loaded()
        request = self._rerank_request_cls(query=query, passages=passages)
        return list(self._ranker.rerank(request))


class FlashRankReranker:
    """CPU-only lazy FlashRank cross-encoder reranker with strict validation."""

    def __init__(
        self,
        settings: Settings,
        *,
        ranker_backend: RerankBackend | None = None,
        allow_download: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._model_name = settings.reranker_model_name
        self._cache_dir = Path(settings.reranker_cache_dir)
        self._allow_download = allow_download
        self._clock = clock
        self._infer_lock = threading.Lock()
        self._backend: RerankBackend = ranker_backend or _FlashRankBackendAdapter(
            model_name=settings.reranker_model_name,
            cache_dir=self._cache_dir,
            max_length=settings.reranker_max_length,
            allow_download=allow_download,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def warm_up(self) -> float:
        """Explicitly initialize the local FlashRank ONNX session outside deadlines."""
        start = self._clock()
        warm = getattr(self._backend, "warm_up", None)
        if callable(warm):
            warm()
        return round(max(0.0, self._clock() - start) * 1000.0, 2)

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
        deadline: float | None = None,
    ) -> RerankOutput:
        """Rerank candidate chunks against the original query without fallback."""
        if not isinstance(query, str) or not query.strip():
            raise RerankerError("Rerank query must be a non-empty string")
        normalized_query = query.strip()

        effective_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        if isinstance(effective_top_k, bool) or effective_top_k < 1:
            raise RerankerError("top_k must be a positive integer")

        if deadline is not None and self._clock() > deadline:
            raise RerankerError("Request deadline exceeded before FlashRank reranking")

        start = self._clock()
        if not chunks:
            return RerankOutput(
                chunks=(),
                reranker_model_name=self._model_name,
                candidate_count=0,
                duration_ms=round(max(0.0, self._clock() - start) * 1000.0, 2),
            )

        by_id: dict[str, tuple[int, RetrievedChunk]] = {}
        passages: list[dict[str, Any]] = []
        for idx, ch in enumerate(chunks):
            if ch.vector_id in by_id:
                raise RerankerError(
                    f"Duplicate candidate vector_id in rerank input: {ch.vector_id!r}"
                )
            by_id[ch.vector_id] = (idx, ch)
            passages.append({"id": ch.vector_id, "text": ch.text})

        acquired = (
            self._infer_lock.acquire(timeout=max(0.001, deadline - self._clock()))
            if deadline is not None
            else self._infer_lock.acquire()
        )
        if not acquired:
            raise RerankerError(
                "Request deadline exceeded waiting for FlashRank reranker lock"
            )
        try:
            raw_results = self._backend.rerank(normalized_query, passages)
        except RerankerError:
            raise
        except Exception as exc:
            raise RerankerError(
                f"FlashRank reranking failed ({type(exc).__name__})"
            ) from None
        finally:
            self._infer_lock.release()

        if deadline is not None and self._clock() > deadline:
            raise RerankerError("FlashRank reranking exceeded shared request deadline")

        if not isinstance(raw_results, Sequence) or isinstance(
            raw_results, (str, bytes)
        ):
            raise RerankerError("FlashRank backend returned non-sequence output")
        if len(raw_results) != len(chunks):
            raise RerankerError(
                "FlashRank backend returned mismatched result count "
                f"({len(raw_results)} != {len(chunks)})"
            )

        scored: list[tuple[float, float, int, RetrievedChunk]] = []
        seen_ids: set[str] = set()
        for item in raw_results:
            if not isinstance(item, Mapping):
                raise RerankerError("FlashRank output item must be a mapping")
            item_id = item.get("id")
            if not isinstance(item_id, str) or item_id not in by_id:
                raise RerankerError(
                    f"FlashRank returned unknown passage id: {item_id!r}"
                )
            if item_id in seen_ids:
                raise RerankerError(
                    f"FlashRank returned duplicate passage id: {item_id!r}"
                )
            seen_ids.add(item_id)

            raw_score = item.get("score")
            if isinstance(raw_score, bool) or not isinstance(raw_score, Real):
                raise RerankerError("FlashRank returned non-numeric score")
            r_score = float(raw_score)
            if not math.isfinite(r_score):
                raise RerankerError("FlashRank returned non-finite score")

            orig_idx, orig_chunk = by_id[item_id]
            updated = orig_chunk.model_copy(update={"rerank_score": r_score})
            scored.append((-r_score, -orig_chunk.score, orig_idx, updated))

        scored.sort(key=lambda row: (row[0], row[1], row[2]))
        final_chunks = tuple(row[3] for row in scored[:effective_top_k])
        duration_ms = round(max(0.0, self._clock() - start) * 1000.0, 2)

        logger.info(
            "flashrank_rerank_completed",
            model=self._model_name,
            candidate_count=len(chunks),
            returned_count=len(final_chunks),
            duration_ms=duration_ms,
        )
        return RerankOutput(
            chunks=final_chunks,
            reranker_model_name=self._model_name,
            candidate_count=len(chunks),
            duration_ms=duration_ms,
        )
