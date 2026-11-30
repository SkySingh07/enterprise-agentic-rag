# Enterprise Agentic RAG — Guardrails, LLM Gateway & Evals

A production-style technical documentation assistant over official **Kubernetes** and **computer networking** (TCP RFC 9293, IPv4 RFC 791, VXLAN RFC 7348, BGP RFC 4271) documentation, featuring three progressive RAG architectures (**System A: Baseline**, **System B: FlashRank Reranking**, **System C: LangGraph Agentic RAG**), **NeMo Guardrails**, **self-hosted Portkey LLM Gateway**, **Logfire & LangSmith observability**, **RAGAS + LLM-as-a-Judge evaluation**, **FastAPI**, **Streamlit**, and **Docker Compose**.

---

## Architecture Overview

```mermaid
flowchart TD
    UI["Streamlit UI (:8501)"] -->|POST /ask| API["FastAPI Backend (:8000)"]
    API --> GR_IN["Input Guardrail (0 LLM calls)"]
    GR_IN -->|Blocked| TERM["Safe Refusal"]
    GR_IN -->|Allowed| AGENT["LangGraph StateGraph (System C)"]
    AGENT --> ANALYZE["1. Analyze Question (in_domain / ambiguous / off_topic)"]
    ANALYZE --> RETRIEVE["2. Pinecone Dense Retrieval (MiniLM 384d, top-10)"]
    RETRIEVE --> RERANK["3. FlashRank Cross-Encoder Rerank (top-5)"]
    RERANK --> GR_RET["Retrieval Guardrail (Quarantine Indirect Injections)"]
    GR_RET --> ASSESS["4. Assess Relevance & Sufficiency vs original_question"]
    ASSESS -->|Sufficient| GEN["5. Grounded Generator + [S<n>] Citation Validator"]
    ASSESS -->|Insufficient & Budget OK| REWRITE["Rewrite Query (max 2 retries)"] --> RETRIEVE
    GEN --> GR_OUT["Output Guardrail (Secret Leak Check)"] --> RESP["Structured Response"]
    GEN -.-> GW["Direct Gemini / Self-Hosted Portkey Gateway"]
    API -.-> OBS["Logfire & LangSmith (Opt-in, Privacy-Redacted)"]
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| **API & UI** | FastAPI `0.165.0`, Uvicorn `0.54.0`, Streamlit `1.67.0` |
| **Orchestration** | LangGraph `1.2.24` (typed `StateGraph`, deterministic routing, `recursion_limit=20`) |
| **Embeddings & Vector DB** | `sentence-transformers/all-MiniLM-L6-v2` (CPU, 384d), Pinecone Serverless |
| **Reranking** | FlashRank `0.2.10` (`ms-marco-MiniLM-L-12-v2`, CPU ONNX) |
| **LLM Gateway** | Direct Gemini (`gemini-3.1-flash-lite` default) & self-hosted Portkey (`portkey-ai`) |
| **Security** | NeMo Guardrails `0.25.0` (input/retrieval/output rails + deterministic actions) |
| **Observability** | `structlog`, Pydantic Logfire `6.0.1`, LangSmith `0.16.2` (disabled by default) |
| **Evaluation** | Deterministic metrics + `ragas==0.4.4` + custom structured LLM-as-a-Judge |
| **Tooling** | Python `3.11.15`, `uv`, Pydantic v2, Pytest, Ruff, Docker Compose |

---

## System A vs. System B vs. System C

| Feature | System A (`baseline`) | System B (`flashrank`) | System C (`agentic`, Default) |
|---|---|---|---|
| **Retrieval** | Pinecone top-5 | Pinecone top-10 candidates | Pinecone top-10, deduplicated across retries |
| **Reranking** | None | FlashRank top-5 | FlashRank top-5 against `original_question` |
| **Triage & Grading** | None | None | Intent triage + combined relevance/sufficiency |
| **Query Rewriting** | None | None | Up to 2 rewrites (3 total attempts) |
| **Guardrails** | Prompt untrusted tags | Prompt untrusted tags | Input, retrieval quarantine, output secret checks |
| **Shared Limits** | 30s deadline, 1 call | 30s deadline, 1 call | 30s deadline, 8 logical LLM calls |

### Observed Held-Out Benchmark Results (`test` Split — 30 Questions)

> **Note:** Held-out results are aggregated directly across all `30` individual question records (`3` batches of `10` questions per system, Git commit `8e444c8`, `dirty=False`) under matched retrieval (`candidate_top_k=10`, `top_k=5`) and `gemini-3.1-flash-lite`. See [docs/BENCHMARK_RESULTS.md](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docs/BENCHMARK_RESULTS.md) for the full per-category breakdown, development split comparison, and methodology notes.

| Metric | System A (Baseline) | System B (FlashRank) | System C (Agentic) |
|---|---:|---:|---:|
| **Completed / Attempted** | **27 / 30** (90.0%) | 24 / 30 (80.0%) | 20 / 30 (66.7%) |
| **Strict Behavior Accuracy** | **0.6000** | 0.5000 | **0.6000** |
| **Binary Accuracy** | **0.7333** | 0.6667 | 0.6667 |
| **Document Precision@5** | 0.8704 (18/18) | 0.8148 (18/18) | **0.9167 (18/18)** |
| **Document Recall@5** | **0.9722 (18/18)** | 0.9444 (18/18) | 0.9167 (18/18) |
| **Retrieved Evidence Recall** | 0.7500 (18/18) | **0.8056 (18/18)** | **0.8056 (18/18)** |
| **Supplied Evidence Recall** | 0.7941 (17/18) | 0.8214 (14/18) | **0.9545 (11/18)** |
| **Citation Evidence Overlap** | 0.7304 (17/17) | 0.7857 (14/14) | **0.9394 (11/11)** |
| **RAGAS Faithfulness** | 0.9364 (11/16) | 0.9286 (7/16) | **0.9444 (9/11)** |
| **RAGAS Answer Relevancy** | **0.8480 (15/16)** | 0.8383 (10/16) | 0.8448 (10/11) |
| **RAGAS Context Precision** | 0.5576 (11/17) | N/A (0/14) | **1.0000 (10/11)** |
| **RAGAS Context Recall** | 0.7059 (17/17) | 0.8636 (11/14) | **0.9000 (10/11)** |
| **Judge Correctness / Completeness** | 1.0000 / 0.9615 (13/14) | 1.0000 / 0.9375 (8/13) | **1.0000 / 1.0000 (8/11)** |
| **Mean / p95 Total Latency (ms)** | **5048.15 / 9386.90** (`27/30`) | 7125.71 / 15516.60 (`24/30`) | 8944.75 / 18852.35 (`20/30`) |
| **Gen LLM Calls (Total / Mean)** | 30 / 1.00 | 30 / 1.00 | 78 / 2.60 |

### Observed Development Benchmark Results (`dev` Split — 15 Questions)

> **Note:** Development results are from `data/evaluation/dev_questions.json` (`15` questions) under matched retrieval (`candidate_top_k=10`, `top_k=5`) and `gemini-3.1-flash-lite` (`12.0 RPM` pacing).

| Metric | System A (`20261128T105415Z_...`) | System B (`20261128T104152Z_...`) | System C (`20261128T141141Z_...`) |
|---|---:|---:|---:|
| **Completed / Selected** | 13 / 15 | 13 / 15 | 12 / 15 |
| **Strict Behavior Accuracy** | 0.4667 | 0.6000 | **0.6667** |
| **Binary Accuracy** | 0.6000 | 0.6667 | **0.7333** |
| **Document Precision@5** | 0.7407 (9/9) | 0.7593 (9/9) | **0.9286 (7/9)** |
| **Document Recall@5** | 0.9444 (9/9) | 0.9444 (9/9) | **1.0000 (7/9)** |
| **Retrieved Evidence Recall** | 0.7778 (9/9) | 0.8889 (9/9) | **0.9286 (7/9)** |
| **Supplied Evidence Recall** | 0.7143 (7/9) | **0.8750 (8/9)** | 0.7500 (6/9) |
| **Citation Evidence Overlap** | 0.6190 (7/7) | **0.7083 (8/8)** | 0.6667 (5/5) |
| **RAGAS Faithfulness** | **1.0000 (5/7)** | 0.9345 (6/9) | 0.7500 (4/5) |
| **RAGAS Answer Relevancy** | 0.8505 (7/7) | 0.8605 (8/9) | **0.8719 (4/5)** |
| **RAGAS Context Precision** | 0.5714 (7/7) | **0.8194 (6/8)** | 0.8000 (5/6) |
| **RAGAS Context Recall** | 0.7857 (7/7) | 0.8571 (7/8) | **0.9167 (6/6)** |
| **Judge Correctness / Completeness** | 1.0000 (4/5) | 1.0000 (7/7) | 1.0000 (5/5) |
| **Mean Total Latency (ms)** | 4114.38 (13/15) | 8045.62 (13/15) | 9472.50 (12/15) |

> **Benchmark Limitations:** Systems A, B, and C each experienced transient free-tier Gemini `503` / generation failures and timeouts (`test`: `3/30` A, `6/30` B, `10/30` C; `dev`: `2/15` A, `2/15` B, `3/15` C), producing differing observation counts across conditional metrics. Unavailable metrics are reported as `N/A` and never coerced to `0` (in held-out System B, all `14` applicable `ragas_context_precision` evaluations failed due to `8` `GatewayTimeoutError` deadline expirations and `6` HTTP `503` `GatewayError` responses). Additionally, `AgenticSystemAdapter.consume_last_partial_telemetry` does not record `query_rewrite_count` or `retrieval_attempt_count` on failed System C calls (`None` on all `10` failed held-out runs, even when up to `6` LLM calls ran before failure), so held-out rewrite/attempt counts reflect the `20` completed runs only; see [docs/BENCHMARK_RESULTS.md](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docs/BENCHMARK_RESULTS.md) for details.

---

## Installation & Environment Configuration

```powershell
# 1. Install dependencies (including optional extras)
uv sync --locked --extra ingest --extra eval --extra guardrails

# 2. Copy template and populate free-tier keys (never commit .env)
Copy-Item .env.example .env
```

Key `.env` variables:
- `GEMINI_API_KEY` & `PINECONE_API_KEY` (required for live retrieval/generation)
- `LLM_GATEWAY_BACKEND=direct_gemini` (default; set `portkey` for local self-hosted Portkey)
- `DEV_MAX_DAILY_USD=0.0` (application-side safeguard; configure hard caps in vendor dashboards)
- `LOGFIRE_ENABLED=false`, `LANGSMITH_ENABLED=false`, `OBSERVABILITY_CAPTURE_RAW_TEXT=false`

---

## Startup Instructions

### Local Non-Docker Startup (Windows PowerShell)

```powershell
# Terminal 1: Start FastAPI backend (set API_ALLOW_LIVE_API=true for live cloud calls)
$env:API_ALLOW_LIVE_API="true"
uv run --locked --extra eval --extra guardrails uvicorn src.api.app:get_default_app --factory --host 127.0.0.1 --port 8000

# Terminal 2: Start Streamlit UI (run from project root so `src` resolves on sys.path)
uv run --locked python -m streamlit run src/frontend/app.py --server.port 8501 --browser.gatherUsageStats=false
```

### Docker Compose Startup

> **Prerequisites & Validation Scope:** Requires Docker Desktop with WSL 2 (`linux/amd64`), pre-populated local MiniLM (`${HF_HOME:-${USERPROFILE}/.cache/huggingface}`) and FlashRank (`models/flashrank`) caches mounted read-only, and `.env` (with `API_AUTH_KEY` when `API_AUTH_ENABLED=true` or `API_ALLOW_LIVE_API=true`). Containers run as non-root `appuser` (`10001`), pin `uv==0.11.9` (`--no-cache`) and `portkeyai/gateway@sha256:552b5399...`, enforce offline HF loading (`TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`), and bind only to `127.0.0.1`. Offline container builds, health/readiness, auth, and `AppTest` UI checks are verified in [docs/DEPLOYMENT_VALIDATION.md](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docs/DEPLOYMENT_VALIDATION.md); normal Compose startup with host `.env`, browser DOM rendering, and live containerized `/ask` calls remain unverified.

```powershell
# Build backend and frontend images (verified)
docker compose -f docker/docker-compose.yml build backend
docker compose -f docker/docker-compose.yml build frontend

# Start FastAPI (:8000) + Streamlit (:8501); frontend waits for backend healthy
docker compose -f docker/docker-compose.yml up -d

# Optional: include self-hosted open-source Portkey gateway (:8787)
docker compose -f docker/docker-compose.yml --profile portkey up -d

# Shutdown
docker compose -f docker/docker-compose.yml down
```

---

## API Usage Examples

```powershell
# Health & readiness
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready

# Query System C (default)
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"query\": \"What is the maximum size of a Kubernetes ConfigMap?\", \"system\": \"agentic\"}"
```

---

## Evaluation Commands (Development & Held-Out Opt-In)

```powershell
# System C development benchmark (15 questions, ~90-140 calls at 12 RPM)
uv run --locked --extra ingest --extra eval python scripts/evaluate.py --system agentic --split dev --candidate-top-k 10 --top-k 5 --per-namespace-top-k 10 --semantic --live --acknowledge-free-tier-eligibility

# Held-out 30-question test split (bounded batches of 10 to stay within free-tier quota)
uv run --locked --extra ingest --extra eval python scripts/evaluate.py --system agentic --split test --start-index 0 --max-questions 10 --candidate-top-k 10 --top-k 5 --per-namespace-top-k 10 --semantic --live --acknowledge-free-tier-eligibility --allow-held-out-test
```

---

## Corpus Scope, Limitations & Future Improvements

- **Indexed Corpus:** `9` official documents (`994` Pinecone vectors across `ns-kubernetes` and `ns-networking`). **Intel PDF ingestion and live LlamaParse parsing remain deferred/unverified** in the live index; answerable evaluation questions exclude Intel-specific topics accordingly.
- **Guardrails Limitation:** Deterministic + NeMo Colang rails provide defense-in-depth and zero-cost filtering, not a guarantee against novel adversarial attacks.
- **Free-Tier Pacing:** `12.0 RPM` pacing keeps runs within Gemini's `15 RPM` limit; long runs can be split via `--start-index` and `--max-questions`.
- **Future Improvements:** Ingest Intel technical PDFs via LlamaParse, add hybrid BM25 + dense retrieval, and deploy with a dedicated Redis cache for self-hosted Portkey.

---

## Interview Talking Points

1. **Controlled 3-Way Ablation:** Isolating vector retrieval (System A) -> FlashRank cross-encoder reranking over a matched 10-candidate pool (System B, boosting evidence recall `77.78% -> 88.89%` and strict accuracy `46.67% -> 60.00%`) -> LangGraph agentic triage/grading/rewriting (System C).
2. **Bounded Agentic Execution:** Enforcing a single shared `30s` deadline, `8`-call logical budget (never reset across nodes), max `2` query rewrites, and LangGraph `recursion_limit=20`.
3. **Zero-Cost Gateway & Security:** Defaulting to `direct_gemini` while supporting self-hosted open-source Portkey with `Retry-After` bounded retries, physical vs. logical call accounting, and `<UNTRUSTED_*>` prompt isolation + NeMo Guardrails.
4. **Concurrency & Cold-Start Hygiene:** Warming MiniLM and FlashRank once at FastAPI startup while constructing request-scoped gateway budgets and graph state per `/ask` request.

---

## Repository Structure

```text
enterprise-agentic-rag/
├── config/
│   ├── settings.py               # Pydantic BaseSettings, budgets, deadlines, pacing
│   ├── portkey_config.json       # Self-hosted Portkey Gemini config
│   └── guardrails/               # NeMo Guardrails YAML, Colang flows, actions.py
├── data/
│   ├── registry.json             # Corpus manifest & SHA-256 provenance
│   └── evaluation/               # dev_questions.json (15) & test_questions.json (30)
├── docker/
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   ├── docker-compose.yml
│   └── docker-compose.portkey.yml
├── docs/ARCHITECTURE.md
├── scripts/                      # ask.py, evaluate.py, retrieve_chunks.py, ingest.py
├── src/
│   ├── agent/                    # System C LangGraph StateGraph & prompts
│   ├── api/                      # FastAPI backend (/health, /ready, /ask)
│   ├── baseline/                 # System A & System B services + citation validator
│   ├── evaluation/               # Runner, deterministic metrics, RAGAS/Judge, reporting
│   ├── frontend/                 # Streamlit chat UI & benchmark dashboard
│   ├── gateway/                  # DirectGemini & resilient Portkey clients
│   ├── guardrails/               # GuardrailsService (NeMo + deterministic actions)
│   ├── ingestion/                # Chunking, MiniLM CPU embedder, Pinecone store
│   ├── logging.py                # Structured JSON logger with secret redaction
│   ├── observability.py          # Opt-in privacy-safe Logfire & LangSmith manager
│   └── retrieval/                # PineconeRetriever & FlashRankReranker
└── tests/unit/                   # Offline unit & integration test suite
```

## V2 Core Reliability Updates (`development/v2`)

> **Scope Note:** Published V1 benchmark metrics in [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md) reflect the frozen V1 three-call baseline and have not been re-run against live APIs in V2. V2 behavior is verified via deterministic offline regression tests and controlled mocked comparisons.

- **Request-Scoped Execution Telemetry:** [src/telemetry.py](src/telemetry.py) captures partial failure telemetry, stage latencies, evidence stages (`raw`, `reranked`, `approved`, `selected`, `prepared`, `submitted`), and `complete`/`partial`/`unknown` token accounting without masking exceptions or exposing raw text/secrets.
- **Gateway Connection Pooling & Bounded Retries:** Lazy, reusable HTTPX connection pooling (owned clients closed on `close()`, injected clients left caller-owned), separate `MAX_LLM_CALLS_PER_QUERY` (logical) vs. `MAX_PHYSICAL_ATTEMPTS_PER_QUERY` (physical) budgets, and conservative retry eligibility (auth/quota/unknown-cause `429` and ambiguous read timeouts are never retried; cache hits do not fabricate attempt/token counts).
- **Strict Context-Grader Validation:** System C validates `relevant_chunk_ids` strictly against guardrail-approved candidates (no silent fallback to all chunks) and verifies exact ID equality before generation.
- **Opt-In Two-Call Fast Path (`AGENTIC_FAST_INTENT_ROUTING_ENABLED=false`):** Defaults to `false` (preserving the 3-call LLM classification path). When enabled, clearly specific in-domain queries bypass LLM classification after input guardrails (2 calls: `assess_context` + `generate_answer`), while ambiguous, mixed-intent, quoted, or multi-clause inputs fall back to LLM classification. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#11-v2-core-reliability-architecture).
- **Consistent Guardrails & Truthful Engine Reporting (Milestone 2 & M4.2):** Systems A, B, and C share input, retrieval, and output guardrails (`deterministic_actions`, 0 extra LLM calls, fail-closed `GuardrailEngineError` on engine failure). `GUARDRAILS_USE_NEMO_RUNTIME=true` validates `RailsConfig` while truthfully reporting `engine="deterministic_actions"` (even in Linux Docker where `LLMRails` initializes cleanly, Colang runtime enforcement is not integrated into `GuardrailsService` and a mocked `LLMRails.generate` test did not block injection).
- **Self-Hosted Portkey Verification (`LLM_GATEWAY_BACKEND`):** `direct_gemini` remains the default backend. `PortkeyGatewayClient` (`portkey_ai==2.3.4`) is offline-verified via `httpx.MockTransport` and via an injected client against self-hosted `portkeyai/gateway@sha256:552b5399...` (`1.15.2`, `127.0.0.1:8787:8787`) with a local mock upstream. Live Gemini forwarding through the default transport, self-hosted caching (returned `DISABLED`), and gateway-side `x-portkey-config` fallback (returned `400`) remain unverified/unsupported; `physical_attempts` does not capture gateway-internal retries.
- **Privacy-Safe Observability (`LOGFIRE_ENABLED=false`, `LANGSMITH_ENABLED=false`):** Systems A, B, and C emit correlated root and stage-level spans/runs via [src/observability.py](file:///c:/Users/HP/Projects/enterprise-agentic-rag/src/observability.py) using an explicit attribute allowlist (`OBSERVABILITY_CAPTURE_RAW_TEXT=false`), failure-isolated Logfire/LangSmith hooks, and zero network export by default. Verified offline via OpenTelemetry `InMemorySpanExporter` and offline `RunTree` capture; cloud export is unverified.
- **API Protection, Concurrency & M4.2 Docker Validation (`src/api/`, `docker/`):** Configurable constant-time `API_AUTH_KEY` authentication (required for `APP_ENV=production` and `allow_live_api=True`; forwarded server-side by Streamlit via `RAG_API_KEY`), single-process sliding-window rate limiting (`HTTP 429` + `Retry-After`), non-blocking concurrency admission (`HTTP 503`), streaming body-size enforcement (`HTTP 413`), and narrowly scoped CPU model locks. Hardened Docker images (non-root `appuser`, `2.44 GB` backend, `2.41 GB` frontend), offline health/readiness, internal network connectivity, `401`/`422` auth checks, and Streamlit `AppTest` (`0` exceptions) are documented in [docs/DEPLOYMENT_VALIDATION.md](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docs/DEPLOYMENT_VALIDATION.md); normal Compose `.env` startup, live browser DOM inspection, and live containerized `/ask` remain unverified.
- **Opt-In Hybrid Dense + Lexical Retrieval (`RETRIEVAL_STRATEGY=dense` default):** Combines MiniLM/Pinecone dense retrieval with a local Okapi BM25 index (`src/retrieval/lexical.py`, `k1=1.5`, `b=0.75`) and 1-based Reciprocal Rank Fusion (`src/retrieval/fusion.py`, `RRF_K=60`) across Systems A, B, and C with zero extra LLM calls. Build the verified local index via `uv run --locked --extra ingest python scripts/build_lexical_index.py` (persisted as validated JSON with corpus/chunking fingerprints; no `pickle`) and compare against local exact cosine on `dev_questions.json` via `uv run --locked --extra ingest --extra eval python scripts/compare_retrieval_dev.py`. Missing or stale lexical indexes fall back explicitly (`executed_strategy="dense_fallback"`). Dense-only remains the default until dev-set evaluation supports switching.
- **Opt-In Overlap-Aware Context Selection (`CONTEXT_SELECTION_STRATEGY=ranked` default):** Provenance-based selection (`src/baseline/context.py`) excludes lower-ranked chunks with `>= CONTEXT_OVERLAP_THRESHOLD` (`0.65`) span overlap within the same `(document_id, content_hash_sha256, segment_index)` so non-redundant approved chunks can backfill up to `top_k`. FastAPI `lifespan()` warms the read-only lexical index once at startup when `RETRIEVAL_STRATEGY=hybrid`, and `HybridRetriever` bounds lock waiting by the request deadline. Reproducible candidate-budget and context-selection experiments run via `uv run --locked --extra ingest --extra eval python scripts/optimize_retrieval_dev.py` (outputs saved to gitignored `data/evaluation_runs/dev_retrieval_optimization.json`).
- **V2 Evaluation Datasets & Experiment Plan (`data/evaluation/v2_dev_questions.json`, `V2_EXPERIMENT_PLAN.md`, `V2_HELD_OUT_PROTOCOL.md`):** Preserves V1 `dev_questions.json` (`15`) and `test_questions.json` (`30`) untouched, adds a **30**-question V2 development dataset (`--dataset-version v2`), extends `scripts/evaluate.py` with `--retrieval-strategy`, `--fast-intent-routing`, `--portkey-max-retries`, physical request budget estimates, and warmed hybrid retrieval, and adds `aggregate_evaluation_batches()` for non-overlapping batch aggregation. Live stages remain gated on explicit user approval.
