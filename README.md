# Enterprise Agentic RAG — Guardrails, LLM Gateway & Evals (V2)

A completed engineering and evaluation portfolio project building a controlled, three-architecture technical documentation assistant over official **Kubernetes** and **computer networking** (TCP RFC 9293, IPv4 RFC 791, VXLAN RFC 7348, BGP-4 RFC 4271) documentation. The repository implements **System A (Baseline Vector RAG)**, **System B (FlashRank Cross-Encoder Reranking)**, and **System C (LangGraph Agentic RAG)** behind shared deterministic guardrails, a centralized LLM gateway layer, request-scoped telemetry, FastAPI/Streamlit interfaces, Docker Compose packaging, and reproducible development and held-out evaluations.

> [!NOTE]
> **Portfolio Scope:** V2 is a completed research and engineering portfolio project evaluated under free-tier quotas and offline regression suites—**not** a production-ready system. See [Known Limitations](#known-limitations) and [docs/BENCHMARK_RESULTS_V2.md](docs/BENCHMARK_RESULTS_V2.md) for explicit verification boundaries.

---

## Architecture & Three-System Comparison

```mermaid
flowchart TD
    UI["Streamlit UI (:8501)"] -->|POST /ask| API["FastAPI Backend (:8000)\nAuth, Rate Limit, Admission Gate"]
    API --> GR_IN["Input Guardrail\n(deterministic_actions, 0 LLM calls)"]
    GR_IN -->|Blocked| TERM["Safe Refusal"]
    GR_IN -->|Allowed| SYS{"Selected System\n(A / B / C)"}
    SYS -->|"A: baseline"| RET_A["Pinecone Dense (top-5)\nRanked Context"]
    SYS -->|"B: flashrank"| RET_B["Pinecone Dense (top-10)\n-> FlashRank (top-5)"]
    SYS -->|"C: agentic (default)"| AGENT["LangGraph StateGraph\nIntent Triage -> Retrieve/Rerank -> Assess -> Rewrite (<=2)"]
    RET_A & RET_B & AGENT --> GR_RET["Retrieval Guardrail\n(Quarantine Untrusted Chunks)"]
    GR_RET --> GEN["Grounded Generator + [S<n>] Citation Validator"]
    GEN --> GR_OUT["Output Guardrail\n(Secret & Credential Check)"] --> RESP["Structured Response + Telemetry"]
    GEN -.-> GW["Direct Gemini (default) / Self-Hosted Portkey"]
    API -.-> OBS["structlog + Opt-in Logfire / LangSmith (disabled by default)"]
```

| Feature | System A (`baseline`) | System B (`flashrank`) | System C (`agentic`, Default API) |
|---|---|---|---|
| **Retrieval** | Pinecone dense (`per_ns_top_k=5`, `top_k=5`) | Pinecone dense (`per_ns_top_k=10`, `candidate_top_k=10`) | Pinecone dense (`per_ns_top_k=10`, cumulative across retries) |
| **Reranking** | None | FlashRank `ms-marco-MiniLM-L-12-v2` (`top_k=5`) | FlashRank `ms-marco-MiniLM-L-12-v2` vs. `original_question` |
| **Intent & Assessment** | None | None | Intent triage (`fast=false` default; `fast=true` in V2 held-out) + strict `assess_context` |
| **Query Rewriting** | None | None | Up to `2` rewrites (`3` retrieval attempts max) |
| **Guardrails** | Shared input, retrieval quarantine & output (`0` LLM calls) | Same shared deterministic guardrails | Same shared deterministic guardrails |
| **Budgets & Deadlines** | `30s` deadline, `1` LLM call | `30s` deadline, `1` LLM call | `30s` deadline, `8` logical calls, `16` physical attempts |

Opt-in V2 retrieval features (`RETRIEVAL_STRATEGY=hybrid` Okapi BM25 + RRF fusion, `CONTEXT_SELECTION_STRATEGY=overlap_aware`, and `AGENTIC_FAST_INTENT_ROUTING_ENABLED=true`) default to off (`dense`, `ranked`, `false`) in [config/settings.py](config/settings.py).

---

## Technology Stack & Validation Status

| Layer | Technology & Version | Validation Status |
|---|---|---|
| **API & UI** | FastAPI `>=0.165.0`, Uvicorn `>=0.54.0`, Streamlit `>=1.67.0` | Offline FastAPI + Streamlit `AppTest` verified; live browser DOM unverified |
| **Orchestration** | LangGraph `>=1.2.24` (`StateGraph`, `recursion_limit=20`) | Tested offline & benchmarked live in M3/M4.1 |
| **Embeddings & Vector DB** | `all-MiniLM-L6-v2` (`384d`, CPU), Pinecone Serverless | `9` docs / `994` vectors indexed (`ns-kubernetes`, `ns-networking`); `3` Intel PDFs deferred |
| **Reranking** | FlashRank `>=0.2.10` (`ms-marco-MiniLM-L-12-v2`, CPU ONNX) | Offline & live benchmarked |
| **LLM Gateway** | `direct_gemini` (`gemini-3.1-flash-lite`) & `portkey-ai` `>=2.3.4` | `direct_gemini` live-benchmarked; Portkey verified via mock upstream (`disabled` cache / `400` fallback; live Gemini transport unverified) |
| **Security Perimeter** | Deterministic Python rails + optional `nemoguardrails>=0.25.0` | `deterministic_actions` active (`0` LLM calls); `RailsConfig` loads in Linux Docker, Colang runtime blocking **not** integrated |
| **Observability** | `structlog>=26.1.0`, `logfire>=6.0.1`, LangSmith `RunTree` | Offline `InMemorySpanExporter` & `RunTree` verified; disabled by default; cloud export unverified |
| **Evaluation** | Deterministic metrics + `ragas>=0.4.4` + structured judge | Live V1 (`dev`/`test`) & V2 (`dev`/`test`) complete |
| **Containers & CI** | Docker Compose, `uv==0.11.9`, Ruff `>=0.17.6`, Pytest `>=9.2.0` | Offline Docker build/health/auth verified; local CI checks pass; remote GitHub Actions unverified until push |

---

## Held-Out V2 Benchmark Results (`v2_test_questions.json`, `n=45`)

Evaluated on frozen revision `6c3f67c0561b8114b1080277254c17caebef9f59` (`git_dirty=false`, dataset SHA-256 `258e485c9ef069006a5fd5a246da9ae2219cc2447049c5760e23233dc8d9b644`) using `gemini-3.1-flash-lite` (`temp=0.0`, `12.0 RPM` pacing, caching disabled). All attempted generation failures are preserved in operational and end-to-end accuracy metrics; semantic means exclude missing (`failed`) and `not_applicable` observations.

| Metric | System A (`baseline`) | System B (`flashrank`) | System C (`agentic`) |
|---|---:|---:|---:|
| **Completed / Attempted (Failed)** | **35 / 45** (`10`) | **35 / 45** (`10`) | 30 / 45 (`15`) |
| **Strict Behavior Accuracy** *(all 45)* | 44.44% | 48.89% | **64.44%** |
| **Binary Decision Accuracy** *(all 45)* | 60.00% | **66.67%** | 64.44% |
| **Citation Validity** (`obs/app`) | 100.00% (`25/25`) | 100.00% (`27/27`) | 100.00% (`18/18`) |
| **Citation Evidence Overlap** (`obs/app`) | 0.6583 (`20/20`) | 0.6894 (`22/22`) | **0.9167 (`18/18`)** |
| **RAGAS Faithfulness** (`obs/app`) | 0.8824 (`17/19`) | 0.9430 (`19/20`) | **0.9657 (`17/18`)** |
| **RAGAS Answer Relevancy** (`obs/app`) | 0.8174 (`19/19`) | 0.7829 (`20/20`) | **0.8330 (`17/18`)** |
| **RAGAS Context Precision** (`obs/app`) | 0.5632 (`19/21`) | 0.7944 (`17/23`) | **0.9000 (`13/19`)** |
| **RAGAS Context Recall** (`obs/app`) | 0.6667 (`21/21`) | 0.6818 (`22/23`) | **0.8611 (`18/19`)** |
| **Judge Correctness / Completeness** (`obs/app`) | 1.0000 / 0.9667 (`15/16`) | 1.0000 / **0.9737 (`19/19`)** | 1.0000 / 0.9533 (`15/18`) |
| **Mean Attempted Latency** (`n=45`) | 8.972 s | **8.955 s** | 13.546 s |
| **Mean / P95 Completed Latency** | **6.954 s** / 17.289 s (`35`) | 7.301 s / **12.333 s** (`35`) | 10.471 s / 20.998 s (`30`) |
| **Gen Calls (Logical / Physical)** | 45 / 45 | 45 / 45 | 88 / 89 |
| **Observed Gen Tokens** | 64,462 (`35 obs, 10 unk`) | 63,860 (`35 obs, 10 unk`) | 74,232 (`31 comp, 6 part, 8 unk`) |
| **Semantic Logical Calls** *(8 batches)* | 196 | 203 | 174 |

Combined across systems: **`178` generation logical calls** (`179` physical attempts), **`573` semantic logical calls** (`67` eligible records out of `135`; `68` non-eligible), and **`751` combined logical calls**.

### Quality, Latency, Reliability & Resource Trade-Offs

- **Reliability & Latency (`System B` leads practical balance):** System B matched System A's execution completion (`77.78%`), led binary answer-vs-abstention accuracy (`66.67%`), achieved the lowest completed P95 latency (`12.333s`), and boosted context precision (`0.5632 -> 0.7944`) and faithfulness (`0.8824 -> 0.9430`) without extra LLM calls (`1.00/question`).
- **Triage & Evidence Precision vs. Timeout Risk (`System C`):** System C led strict behavior accuracy (`64.44%`, scoring `5/5` on both `ambiguous` and `off_topic`) and recorded the highest observed RAGAS means (`0.9657` faithfulness, `0.9000` context precision), but incurred `15/45` failures (`13` timeouts, `12` total failures at `assess_context`) and `11.11%` strict accuracy on `multi_doc` because `12.0 RPM` pacing waits consumed the shared `30s` deadline.

Full tables, failure stages, category breakdowns, semantic token accounting, and provenance hashes are documented in [docs/BENCHMARK_RESULTS_V2.md](docs/BENCHMARK_RESULTS_V2.md) and [data/evaluation/v2_held_out_summary.json](data/evaluation/v2_held_out_summary.json). Historical V1 results remain in [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md).

---

## Setup, Startup & Docker Instructions

### Local Environment (Windows PowerShell + `uv`)

```powershell
# 1. Install locked dependencies (Python 3.11.15)
uv sync --locked --extra ingest --extra eval --extra guardrails

# 2. Create local .env from template (never commit .env)
Copy-Item .env.example .env
```

```powershell
# Terminal 1: FastAPI backend (enable live external calls only when intended)
$env:API_ALLOW_LIVE_API="true"
uv run --locked --extra eval --extra guardrails uvicorn src.api.app:get_default_app --factory --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit frontend (from repo root)
uv run --locked python -m streamlit run src/frontend/app.py --server.port 8501 --browser.gatherUsageStats=false
```

### Docker Compose (`docker/`)

Requires Docker Desktop (WSL 2 `linux/amd64`), pre-populated host Hugging Face (`all-MiniLM-L6-v2`) and `models/flashrank` caches mounted read-only, and `.env`. Containers run as non-root `appuser` (`10001`), enforce offline HF loading, and bind to `127.0.0.1`. See [docs/DEPLOYMENT_VALIDATION.md](docs/DEPLOYMENT_VALIDATION.md) for measured image sizes, offline validation scope, and unverified Compose items.

```powershell
docker compose -f docker/docker-compose.yml build backend frontend
docker compose -f docker/docker-compose.yml up -d
# Optional self-hosted Portkey profile (:8787)
docker compose -f docker/docker-compose.yml --profile portkey up -d
docker compose -f docker/docker-compose.yml down
```

---

## Offline Testing & CI

```powershell
# Lint checks
uv run --locked --no-sync ruff check .

# Full offline regression suite (mocks external APIs; skips local-weight/live tests)
uv run --locked --no-sync pytest -ra -m "not local_model and not integration"
```

- **Verified local offline regression result (M4.3):** **`445 passed, 1 skipped, 3 deselected, 2 warnings`**.
- **CI Workflow:** Defined in [.github/workflows/ci.yml](.github/workflows/ci.yml) (`ubuntu-latest`, Python `3.11`, `uv==0.11.9`); remote GitHub Actions execution remains **unverified until this branch is pushed**.

---

## Free-Tier & Zero-Budget Safeguards

- `API_ALLOW_LIVE_API=false` by default (rejects live `/ask` calls with HTTP `503` without initializing external clients).
- `DEV_MAX_DAILY_USD=0.0` blocks non-`direct_gemini` paid gateways and non-`google` providers application-side (vendor billing hard caps remain the user's responsibility).
- `GUARDRAILS_USE_NEMO_RUNTIME=false`, `LOGFIRE_ENABLED=false`, and `LANGSMITH_ENABLED=false` keep local execution zero-cost and prevent external telemetry egress by default.
- Evaluation runs share a process-local `12.0 RPM` `RequestPacer` with `portkey_cache_enabled=false` and `portkey_max_retries=0`.

---

## Detailed Documentation

- **V2 Held-Out Benchmark Report:** [docs/BENCHMARK_RESULTS_V2.md](docs/BENCHMARK_RESULTS_V2.md)
- **Sanitized Machine-Readable Evidence:** [data/evaluation/v2_held_out_summary.json](data/evaluation/v2_held_out_summary.json)
- **Architecture & V2 Reliability Spec:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Docker & Offline Validation Report:** [docs/DEPLOYMENT_VALIDATION.md](docs/DEPLOYMENT_VALIDATION.md)
- **V2 Experiment Plan & M3 Dev Results:** [data/evaluation/V2_EXPERIMENT_PLAN.md](data/evaluation/V2_EXPERIMENT_PLAN.md)
- **V2 Held-Out Isolation Protocol:** [data/evaluation/V2_HELD_OUT_PROTOCOL.md](data/evaluation/V2_HELD_OUT_PROTOCOL.md)
- **Preserved V1 Benchmarks:** [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md)

---

## Known Limitations

- **Corpus Scope:** `9` Kubernetes and IETF networking documents (`994` vectors) are indexed; the `3` Intel PDFs / LlamaParse ingestion remain deferred.
- **Benchmark Methodology:** `v2_test_questions.json` is a same-project post-freeze held-out split (not an independent blind benchmark); LLM-based semantic judging is not human-validated; semantic averages cover only evaluated/applicable subsets (`67/135` eligible records); System A used `per_namespace_top_k=5` vs. `10` in Systems B/C; free-tier variability and `12.0 RPM` pacing inside a `30s` deadline caused substantial timeouts (`13` in System C).
- **Guardrails & Gateway Scope:** Security enforcement relies on `deterministic_actions`, not Colang `LLMRails` runtime blocking; self-hosted Portkey live Gemini forwarding, caching, and gateway-side fallback remain unverified.
- **Deployment & Telemetry Scope:** Normal Compose `.env` startup, live browser DOM rendering, live containerized `/ask`, cloud Logfire/LangSmith export, and remote GitHub Actions runs remain unverified.
