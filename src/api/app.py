"""FastAPI backend exposing /health, /ready, and /ask for Systems A, B, and C."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from config.settings import Settings, get_settings
from src.agent.graph import AgenticRAGService
from src.agent.models import AgentExecutionError
from src.api.models import AskRequest, AskResponse, HealthResponse, ReadyResponse
from src.api.security import (
    ConcurrencyAdmissionGate,
    SlidingWindowRateLimiter,
    verify_api_credentials,
)
from src.baseline.models import BaselineError
from src.baseline.naive_rag import BaselineRAGService
from src.baseline.reranked_rag import FlashRankRAGService
from src.gateway.client import build_gateway_client
from src.gateway.models import (
    GatewayAuthError,
    GatewayBudgetError,
    GatewayError,
    GatewayRateLimitError,
    GatewayTimeoutError,
)
from src.guardrails.models import GuardrailEngineError
from src.ingestion.embedder import SentenceTransformerEmbedder
from src.ingestion.tokenizer import HuggingFaceFastTokenizer
from src.logging import configure_logging, get_logger, request_context
from src.observability import ObservabilityManager
from src.retrieval.lexical import LexicalIndexError
from src.retrieval.models import RetrievalError
from src.retrieval.reranker import FlashRankReranker
from src.retrieval.retriever import (
    build_retriever,
    embed_query,
    load_verified_lexical_index,
)

logger = get_logger(__name__)


def _warm_shared_models(
    settings: Settings,
) -> tuple[Any, Any, FlashRankReranker, float]:
    t0 = time.monotonic()
    tokenizer = HuggingFaceFastTokenizer(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model_name,
        allow_download=False,
    )
    tokenizer.inspect_capabilities()
    embedder.inspect_capabilities()
    embed_query("warmup", settings=settings, tokenizer=tokenizer, embedder=embedder)

    reranker = FlashRankReranker(settings, allow_download=False)
    reranker.warm_up()
    warmup_ms = round(max(0.0, time.monotonic() - t0) * 1000.0, 2)
    return tokenizer, embedder, reranker, warmup_ms


def create_app(
    settings: Settings | None = None,
    *,
    allow_live_api: bool | None = None,
    warm_up_on_startup: bool = True,
    service_factory: Callable[[str, Settings], Any] | None = None,
    rate_limit_clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Construct the FastAPI app with startup warm-up and request-scoped state."""
    eff_settings = settings or get_settings()
    eff_live = (
        allow_live_api
        if allow_live_api is not None
        else os.environ.get("API_ALLOW_LIVE_API", "false").lower() == "true"
    )
    if eff_live or eff_settings.app_env == "production":
        auth_val = (
            eff_settings.api_auth_key.get_secret_value().strip()
            if eff_settings.api_auth_key is not None
            else ""
        )
        if not eff_settings.api_auth_enabled or not auth_val:
            raise ValueError(
                "api_auth_enabled=True and a non-empty api_auth_key are "
                "required when app_env='production' or allow_live_api=True"
            )

    rate_limiter = SlidingWindowRateLimiter(
        global_rpm=eff_settings.api_rate_limit_global_rpm,
        client_rpm=eff_settings.api_rate_limit_client_rpm,
        clock=rate_limit_clock,
    )
    admission_gate = ConcurrencyAdmissionGate(
        eff_settings.api_max_concurrent_executions
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(log_level=eff_settings.log_level)
        ObservabilityManager(eff_settings).configure()
        application.state.settings = eff_settings
        application.state.allow_live_api = eff_live
        application.state.service_factory = service_factory
        application.state.rate_limiter = rate_limiter
        application.state.admission_gate = admission_gate
        application.state.models_warmed = False
        application.state.warmup_duration_ms = None
        application.state.tokenizer = None
        application.state.embedder = None
        application.state.reranker = None
        application.state.lexical_index = None
        application.state.lexical_index_error = None
        application.state.http_client = (
            httpx.Client(
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10)
            )
            if eff_live and eff_settings.llm_gateway_backend == "direct_gemini"
            else None
        )

        if warm_up_on_startup and service_factory is None:
            tok, emb, rerank, w_ms = _warm_shared_models(eff_settings)
            application.state.tokenizer = tok
            application.state.embedder = emb
            application.state.reranker = rerank
            if eff_settings.retrieval_strategy == "hybrid":
                try:
                    application.state.lexical_index = load_verified_lexical_index(
                        eff_settings
                    )
                except LexicalIndexError as exc:
                    application.state.lexical_index_error = str(exc)
                    logger.warning(
                        "api_startup_lexical_index_unavailable",
                        error_class=type(exc).__name__,
                    )
            application.state.warmup_duration_ms = w_ms
            application.state.models_warmed = True
            logger.info("api_startup_warmup_completed", warmup_duration_ms=w_ms)
        elif not warm_up_on_startup:
            application.state.models_warmed = True
        try:
            yield
        finally:
            http_client = getattr(application.state, "http_client", None)
            if http_client is not None:
                http_client.close()
                application.state.http_client = None

    application = FastAPI(
        title="Enterprise Agentic RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = eff_settings
    application.state.allow_live_api = eff_live
    application.state.service_factory = service_factory
    application.state.rate_limiter = rate_limiter
    application.state.admission_gate = admission_gate

    @application.middleware("http")
    async def enforce_request_size_limit(request: Request, call_next: Any) -> Any:
        if request.method == "POST" and request.url.path == "/ask":
            max_bytes = eff_settings.api_max_request_bytes
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "detail": "Request payload exceeds maximum allowed size."
                        },
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)
        return await call_next(request)

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @application.get("/ready", response_model=ReadyResponse)
    def ready(request: Request) -> ReadyResponse:
        st = request.app.state
        is_ready = bool(getattr(st, "models_warmed", False))
        resp = ReadyResponse(
            ready=is_ready,
            models_warmed=is_ready,
            embedding_model=st.settings.embedding_model_name,
            reranker_model=st.settings.reranker_model_name,
            warmup_duration_ms=getattr(st, "warmup_duration_ms", None),
            allow_live_api=bool(getattr(st, "allow_live_api", False)),
        )
        if not is_ready:
            raise HTTPException(status_code=503, detail="Models are not warmed up yet")
        return resp

    @application.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        st = request.app.state
        client_id = verify_api_credentials(request, st.settings)
        rl = st.rate_limiter.check_and_record(client_id)
        if not rl.allowed:
            raise HTTPException(
                status_code=429,
                detail="API rate limit exceeded; retry later.",
                headers={"Retry-After": str(rl.retry_after_seconds)},
            )
        if not st.admission_gate.try_acquire():
            raise HTTPException(
                status_code=503,
                detail="Server busy; concurrent execution limit reached.",
            )

        request_id = uuid.uuid4().hex[:12]

        # Build request-scoped service reusing warmed immutable models so
        # concurrent requests never share mutable gateway budgets or graph state.
        factory = getattr(st, "service_factory", None)
        svc: Any = None
        req_gateway: Any = None
        try:
            with request_context(request_id):
                if factory is not None:
                    svc = factory(payload.system, st.settings)
                else:
                    retriever = build_retriever(
                        st.settings,
                        tokenizer=st.tokenizer,
                        embedder=st.embedder,
                        lexical_index=getattr(st, "lexical_index", None),
                        lexical_index_error=getattr(st, "lexical_index_error", None),
                        allow_live_api=st.allow_live_api,
                    )
                    req_gateway = build_gateway_client(
                        st.settings,
                        allow_live_api=st.allow_live_api,
                        http_client=getattr(st, "http_client", None),
                    )
                    if payload.system == "baseline":
                        svc = BaselineRAGService(
                            st.settings,
                            retriever=retriever,
                            gateway_client=req_gateway,
                            allow_live_api=st.allow_live_api,
                        )
                    elif payload.system == "flashrank":
                        svc = FlashRankRAGService(
                            st.settings,
                            retriever=retriever,
                            reranker=st.reranker,
                            gateway_client=req_gateway,
                            allow_live_api=st.allow_live_api,
                        )
                    else:
                        svc = AgenticRAGService(
                            st.settings,
                            retriever=retriever,
                            reranker=st.reranker,
                            gateway_client=req_gateway,
                            allow_live_api=st.allow_live_api,
                        )

                if payload.system == "baseline":
                    res = svc.ask(
                        payload.query,
                        per_namespace_top_k=payload.per_namespace_top_k,
                        top_k=payload.top_k,
                    )
                else:
                    res = svc.ask(
                        payload.query,
                        per_namespace_top_k=payload.per_namespace_top_k,
                        candidate_top_k=payload.candidate_top_k,
                        top_k=payload.top_k,
                    )
        except ValidationError as exc:
            logger.warning(
                "api_internal_validation_failed",
                request_id=request_id,
                system=payload.system,
                error_class=type(exc).__name__,
            )
            raise HTTPException(
                status_code=502,
                detail="Internal response validation failed.",
            ) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except GuardrailEngineError:
            raise HTTPException(
                status_code=503,
                detail="Security guardrail engine unavailable.",
            ) from None
        except GatewayAuthError:
            raise HTTPException(
                status_code=503,
                detail="LLM gateway unavailable or live API disabled.",
            ) from None
        except GatewayRateLimitError:
            raise HTTPException(
                status_code=429,
                detail="Upstream LLM rate limit exceeded; retry later.",
            ) from None
        except GatewayTimeoutError:
            raise HTTPException(
                status_code=504,
                detail="Request exceeded the 30-second execution deadline.",
            ) from None
        except (
            GatewayBudgetError,
            RetrievalError,
            BaselineError,
            AgentExecutionError,
            GatewayError,
        ) as exc:
            logger.warning(
                "api_ask_failed",
                request_id=request_id,
                system=payload.system,
                error_class=type(exc).__name__,
            )
            raise HTTPException(
                status_code=502,
                detail=f"RAG pipeline error ({type(exc).__name__}).",
            ) from None
        finally:
            try:
                if req_gateway is not None:
                    req_gateway.close()
                elif svc is not None:
                    close_svc = getattr(svc, "close", None)
                    if callable(close_svc):
                        close_svc()
            finally:
                st.admission_gate.release()

        return AskResponse(
            request_id=request_id,
            system=payload.system,
            status=res.status,
            answer_text=res.answer_text,
            citations=res.citations,
            used_citation_ids=res.used_citation_ids,
            retrieval_latency_ms=res.retrieval_latency_ms,
            rerank_latency_ms=getattr(res, "rerank_latency_ms", None),
            generation_latency_ms=res.generation_latency_ms,
            total_latency_ms=res.total_latency_ms,
            model=res.model,
            provider=res.provider,
            token_usage=res.token_usage,
            llm_calls_used=res.llm_calls_used,
            retrieval_attempts=getattr(res, "retrieval_attempt_count", 1),
            query_rewrites=getattr(res, "query_rewrite_count", 0),
            guardrail_decisions=getattr(res, "guardrail_decisions", ()),
            termination_reason=getattr(res, "termination_reason", res.status),
        )

    return application


def get_default_app() -> FastAPI:
    """Lazy entrypoint factory for uvicorn (`--factory`)."""
    return create_app()
