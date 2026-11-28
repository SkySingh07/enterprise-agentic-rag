# Enterprise Agentic RAG - Guardrails, LLM Gateway & Evals

A production-style technical documentation assistant designed to answer questions over official Kubernetes, Intel architecture, and computer networking documentation.

## Current Development Status

**Active Stage:** Phase 3C - End-to-End Baseline RAG (Free-Tier Google Gemini via Portkey)

Implemented through Phase 3C:
- Reproducible Python 3.11.15 environment managed via `uv` (`pyproject.toml` and `uv.lock`), including CPU-only PyTorch routing (`https://download.pytorch.org/whl/cpu`), `sentence-transformers`, `pinecone`, and optional `[ingest]` (`llama-cloud`).
- Centralized, validated application configuration using Pydantic Settings (`config/settings.py`) covering Phase 1 core settings and Phase 2 ingestion/embedding/Pinecone defaults (`220` payload tokens, `30` nominal overlap, `384` dims, `cosine`, `cost_effective` LlamaParse tier, `2026-11-19` LlamaParse version, `26214400` max document bytes).
- Structured UTC JSON logging (`src/logging.py`) integrating `structlog` and Python's standard `logging` with `request_id` context isolation and secret/privacy redaction.
- Manifest-driven local corpus discovery and provenance validation (`src/ingestion/models.py`, `src/ingestion/discovery.py`) featuring strict path/symlink/junction containment checks, hard-link alias rejection, streaming `SHA-256` hashing with file-descriptor consistency verification, verified pre-parse byte reading (`read_verified_document_bytes`), and typed ingestion exceptions.
- Deterministic Phase 2D document parsing (`src/ingestion/parser.py`) supporting local UTF-8 Markdown/plain-text extraction (`LocalTextParser`) and explicit-opt-in, deadline-bounded LlamaCloud PDF parsing (`LlamaCloudPdfParser`) producing immutable `ParsedDocument` and `ParsedSegment` contracts.
- Tokenizer-aware Phase 2E chunking (`src/ingestion/tokenizer.py`, `src/ingestion/chunker.py`) featuring lazy, offline-default fast-tokenizer inspection without loading weights (`HuggingFaceFastTokenizer`), MiniLM 256-token sequence ceiling verification, whole-segment offset proposals with untruncated candidate re-tokenization, guaranteed forward progress, and interval-based runtime non-whitespace coverage verification producing immutable `ChunkedDocument` and `DocumentChunk` records.
- Verified CPU-only Phase 2F embedding generation (`src/ingestion/embedder.py`) featuring lazy offline-default `SentenceTransformerEmbedder`, strict SafeTensors (`use_safetensors=True`), commit-matched snapshot and `modules.json` architecture validation, pre-flight `SentenceTransformer.preprocess(..., processing_kwargs={"text": {"truncation": False}})` checks (batch dimensions, `pad_token_id`, masks, token IDs, and runtime version parity), `torch.inference_mode()`, centralized `math.hypot` L2 normalization, distinct `parameter_dtype` / output dtype tracking, and immutable `EmbeddedDocument` and `EmbeddedChunk` records.
- Default-deny Phase 2G Pinecone vector storage (`src/ingestion/vector_store.py`) implementing lazy client initialization (`allow_live_api=False`, `RetryConfig(max_retries=0)`), pre-write index/schema/HTTPS-host validation, canonical SHA-256 ingestion fingerprints and `{document_id}__{fingerprint}__{chunk_index:05d}` IDs, deeply immutable metadata/vectors, byte-budgeted sequential upserts (`batch_size=50`, `<= 1,800,000` bytes), prepared-record upserts, URI-budgeted eventual-consistency fetch/ID/absence verification, explicit ID-only deletion, and structured failure recovery state.
- Atomic Phase 2H ingestion registry & pipeline orchestration (`src/ingestion/registry.py`, `src/ingestion/pipeline.py`) providing versioned single-target JSON state (`data/processed/ingestion_registry.json`), OS-backed single-writer locking with fail-closed stale lock handling, integrity-verified transient staging retained through replacement retirement, strict reproducibility checks on unchanged-document skips, bounded crash recovery, and mandatory fetch-absence verification before retiring previous versions.
- Isolated offline unit test suite (`tests/unit/`) with Pytest markers (`local_model`, `integration`) excluded by default unless explicitly opted in.

Future capabilities described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (Baseline RAG, FlashRank reranking, LangGraph orchestration, NeMo Guardrails, Portkey gateway, RAGAS evaluation, FastAPI, and Streamlit) are planned for subsequent phases and are not yet implemented.

## Prerequisites

- **OS:** Windows (PowerShell)
- **Python:** 3.11.15 (project-local `.venv`)
- **Package Manager:** `uv`

## Environment Setup

1. Ensure the project dependencies (including optional `ingest` and `eval` extras) are synchronized in the local virtual environment:
   ```powershell
   uv sync --locked --extra ingest --extra eval
   ```
2. Verify the Python interpreter resolved by `uv`:
   ```powershell
   uv run --locked --extra ingest python --version
   ```

## Configuration

Copy `.env.example` to `.env` if you wish to override default settings locally:

```powershell
Copy-Item .env.example .env
```

### Configuration Precedence & Path Resolution
Settings follow standard Pydantic precedence (highest to lowest):
1. Explicit constructor keyword arguments.
2. Process environment variables (case-insensitive).
3. `.env` file values (relative paths such as `".env"` resolve against the current working directory).
4. Field defaults defined in `config/settings.py`.

All external service credentials remain optional during offline development and testing (Phases 1-2B). External credentials are stored using Pydantic `SecretStr` (with empty or whitespace-only strings normalized to `None`), preventing raw secret exposure in model representations or serialization.

### Architecture Configuration Limits & Restrictions
- `request_timeout_seconds`: `1` to `30` (default `30`, enforcing the architecture's 30-second global request deadline ceiling).
- `max_llm_calls_per_query`: `1` to `8` (default `8`).
- `max_retrieval_retries`: `0` to `2` (default `2`).
- `dev_max_daily_usd`: `0.0` to `100.0` (default `1.00`).
- `embedding_dimension`: fixed at `384` (`all-MiniLM-L6-v2` Cosine index).
- `chunk_size_tokens` / `chunk_overlap_tokens`: `220` / `30` defaults (`chunk_overlap_tokens < chunk_size_tokens`).
- **Production Debug Restriction:** Setting `debug=true` when `app_env=production` is rejected at configuration validation time.
- **Validation vs. Runtime Enforcement:** Phases 1-2B validate these bounds at configuration load time only. Runtime enforcement of deadlines, call budgets, retry loops, and spending tracking will be implemented in later phases. Application-side spending settings never guarantee provider-side billing limits.

## Logging Privacy, Handler Ownership & Limitations

- **Privacy Policy:** Do not log raw user queries, prompts, completions, retrieved document contents, or credentials in ordinary log messages. By default, `src/logging.py` redacts both credential keys and raw RAG/LLM payload keys (`prompt`, `completion`, `document_text`, `context`, `query`, and nested equivalents) while preserving operational metadata (`request_id`, `document_id`, `chunk_count`, `token_count`, `latency_ms`).
- **Redaction Limitations:** `SecretStr`, `hide_input_in_errors=True`, field-name matching, and regex-based redaction are defense-in-depth mechanisms, not absolute security guarantees. Arbitrary unstructured secrets or secrets manually interpolated into custom error text can still leak if passed outside recognized fields or patterns.
- **Handler Ownership:** `configure_logging()` sets an explicit level on its handler (preventing child loggers from bypassing the threshold) and replaces only application-owned handlers when re-invoked. Third-party handlers attached to the root logger are preserved and are **not** protected by the application's redaction pipeline.

## Corpus Preparation (Phase 2I)

The curated 12-document corpus manifest is tracked at `data/corpus_manifest.json` (5 Kubernetes Markdown docs, 3 Intel E810/800 Series PDFs, and 4 IETF networking RFCs). Raw and processed documents remain excluded from Git via `.gitignore` (`data/raw/`, `data/processed/`).

1. Download the public corpus into `data/raw/{kubernetes,intel,networking}/`:
   ```powershell
   uv run --locked --extra ingest python scripts/fetch_corpus.py
   ```
   Existing local files are skipped by default (pass `--overwrite` to re-download).
2. Validate the manifest and local document discovery:
   ```powershell
   uv run --locked --extra ingest python -c "from pathlib import Path; from src.ingestion.discovery import discover_documents; r = discover_documents(Path('data/corpus_manifest.json'), Path('data/raw')); print(r.corpus_name, len(r.documents), r.unlisted_files)"
   ```

### Licensing & Third-Party Processing Notes
- **Kubernetes documentation:** Licensed under `CC-BY-4.0` (`kubernetes/website`, commit-pinned).
- **IETF RFCs:** Published under IETF Trust / RFC Editor terms. Note that RFC 791 (IPv4) and RFC 4271 (BGP-4) have subsequent updating RFCs; RFC 9293 obsoletes RFC 793.
- **Intel documentation:** Intel proprietary technical documentation downloaded from public Intel URLs. Public download availability does not by itself grant permission for third-party cloud processing (such as LlamaParse or hosted LLM APIs); verify licensing/terms before submitting proprietary PDFs to external services.

## Live Ingestion (Phase 2J)

`scripts/ingest_corpus.py` invokes `IngestionPipeline` with `--domain` / `--document-id` filtering while keeping Intel PDFs excluded (`allow_download=False`, LlamaParse disabled).

1. Create a Pinecone serverless index matching `config/settings.py`:
   - **Index name:** `enterprise-agentic-rag`
   - **Dimensions:** `384`
   - **Metric:** `cosine`
   - **Region:** AWS `us-east-1` (Starter free tier)
   - **Namespaces (created on upsert):** `ns-kubernetes`, `ns-networking` (`ns-intel` remains unused while Intel PDFs are excluded)
2. Configure `PINECONE_API_KEY` in `.env` without overwriting an existing `.env` file:
   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```
   Then set `PINECONE_API_KEY` inside `.env` (or `$env:PINECONE_API_KEY` in PowerShell).
3. Run an offline dry-run (no cloud calls or registry writes):
   ```powershell
   uv run --locked --extra ingest python scripts/ingest_corpus.py --document-id k8s-configmaps
   ```
4. Run the 1-document live smoke test and verify idempotent rerun behavior:
   ```powershell
   uv run --locked --extra ingest python scripts/ingest_corpus.py --document-id k8s-configmaps --live
   uv run --locked --extra ingest python scripts/ingest_corpus.py --document-id k8s-configmaps --live
   ```
5. Ingest all 9 authorized Kubernetes and networking documents:
   ```powershell
   uv run --locked --extra ingest python scripts/ingest_corpus.py --domain kubernetes --domain networking --live
   ```

## Retrieval Smoke Test (Phase 3A)

`scripts/retrieve_chunks.py` embeds the query locally on CPU (`sentence-transformers/all-MiniLM-L6-v2`, `allow_download=False`) and searches `ns-kubernetes` and `ns-networking` (`per_namespace_top_k=5`, merged to global `top_k=5`).

1. Run an offline query-embedding dry-run (no Pinecone calls):
   ```powershell
   uv run --locked --extra ingest python scripts/retrieve_chunks.py --query "How does a Kubernetes NetworkPolicy restrict pod egress traffic?"
   ```
2. Run a live retrieval smoke test (requires `PINECONE_API_KEY` in `.env` or environment):
   ```powershell
   uv run --locked --extra ingest python scripts/retrieve_chunks.py --query "How does a Kubernetes NetworkPolicy restrict pod egress traffic?" --live
   ```

## Baseline Context & Portkey LLM Configuration (Phase 3B–3C)

Phase 3B–3C adds bounded context construction (`src/baseline/context.py`), grounded prompt/citation validation (`src/baseline/generator.py`), a centralized Portkey gateway client (`src/gateway/client.py`), end-to-end orchestration (`src/baseline/naive_rag.py`), and `scripts/ask.py`.

Under the project's zero-cost policy (`DEV_MAX_DAILY_USD=0.00`), live generation defaults to **direct Google Gemini free tier** via Gemini's OpenAI-compatible endpoint (`LLM_GATEWAY_BACKEND=direct_gemini`, `LLM_PROVIDER=google`, `LLM_MODEL=gemini-3.1-flash-lite`) and blocks paid-provider routing. Ensure your Google AI Studio account is configured for free-tier usage without paid billing. (`LLM_GATEWAY_BACKEND=portkey` is preserved for future self-hosted Portkey evaluation in Phase 7.)

For live end-to-end execution with `direct_gemini`, configure `.env` with:
- `PINECONE_API_KEY` (Pinecone Starter free-tier index)
- `GEMINI_API_KEY` (Google AI Studio free-tier key; `PORTKEY_API_KEY` and `OPENAI_API_KEY` are not required)

Run an offline dry-run (no Pinecone or Portkey calls, no live credentials required):
```powershell
uv run --locked --extra ingest python scripts/ask.py --query "How does a Kubernetes NetworkPolicy restrict pod egress traffic?"
```

Run a live end-to-end Baseline RAG smoke test:
```powershell
uv run --locked --extra ingest python scripts/ask.py --query "How does a Kubernetes NetworkPolicy restrict pod egress traffic?" --live
```

## Semantic Evaluation (Phase 4D)

Phase 4D adds optional `ragas==0.4.4` (`Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithReference`, `ContextRecall`) and a structured `SemanticJudge` (`judge_answer_correctness`, `judge_answer_completeness`) routed through `BudgetedEvalGateway` (`DirectGeminiGatewayClient` + local CPU `all-MiniLM-L6-v2` embeddings, `allow_live_api=False` default).

Separate semantic evaluation budgets in `.env`:
- `EVAL_MAX_CALLS_PER_QUESTION=12`
- `EVAL_MAX_CALLS_PER_RUN=120`
- `EVAL_METRIC_TIMEOUT_SECONDS=30`
- `EVAL_RUN_TIMEOUT_SECONDS=300`

## Baseline Evaluation CLI & Reporting (Phase 4E.1)

Phase 4E.1 adds `scripts/evaluate.py` and `src/evaluation/reporting.py` for offline dry-runs and reproducible baseline development-set evaluation:

```powershell
# Offline dry-run (default; no Pinecone, Gemini, or embedding calls)
uv run --locked --extra ingest --extra eval python scripts/evaluate.py --system baseline --split dev --max-questions 3 --semantic

# Live development-set run (requires explicit --live and free-tier acknowledgement)
uv run --locked --extra ingest --extra eval python scripts/evaluate.py --system baseline --split dev --max-questions 3 --semantic --live --acknowledge-free-tier-eligibility
```

## FlashRank Reranking — System B (Phase 5)

Phase 5 adds `FlashRankReranker` (`src/retrieval/reranker.py`), `FlashRankRAGService` (`src/baseline/reranked_rag.py`), and `FlashRankSystemAdapter` (`system_b_flashrank`).
- **Default model:** `ms-marco-MiniLM-L-12-v2` (CPU ONNX via `flashrank`, cached under `models/flashrank`, `allow_download=False` by default).
- **Candidate pool & final context:** Retrieves `reranker_candidate_top_k=10` candidates and reranks to `retrieval_top_k=5` chunks against the original user question while preserving original cosine scores, `rerank_score`, provenance, and the 30-second shared request deadline.
- **Matched comparison CLI:**
```powershell
# Offline dry-run for System B (lazy; no model downloads or API calls)
uv run --locked --extra ingest --extra eval python scripts/evaluate.py --system flashrank --split dev --candidate-top-k 10 --top-k 5 --per-namespace-top-k 10 --semantic
```

## LangGraph Agentic RAG — System C (Phase 6)

Phase 6 adds `AgenticRAGService` (`src/agent/graph.py`) and `AgenticSystemAdapter` (`system_c_agentic`) using `langgraph==1.2.24`:
- **Graph flow:** `START -> analyze_question` (`in_domain`, `ambiguous -> clarify`, `off_topic -> refuse_off_topic`) `-> retrieve_and_rerank` (10 candidates -> FlashRank top-5, deduplicated across attempts) `-> assess_context` (combined relevance + sufficiency against `original_question`) `-> generate_answer` | `rewrite_query` | `terminate_safe` (`insufficient_context`).
- **Execution limits:** Shared 30-second request deadline, shared 8 logical LLM call budget (never reset between nodes), max 2 additional retrieval attempts (3 total), and LangGraph `recursion_limit=20`.
- **CLI usage:**
```powershell
# Offline dry-run for System C ask & evaluation
uv run --locked --extra ingest python scripts/ask.py --system agentic --query "How does a Kubernetes NetworkPolicy restrict pod egress traffic?"
uv run --locked --extra ingest --extra eval python scripts/evaluate.py --system agentic --split dev --candidate-top-k 10 --top-k 5 --per-namespace-top-k 10 --semantic
```

## Security, Self-Hosted Portkey & Observability (Phase 7)

- **Guardrails (`src/guardrails/`, `config/guardrails/`):** Input, retrieval-context (indirect injection quarantine), and output (credential leak prevention) guardrails execute deterministically with zero extra LLM calls; optional NeMo Guardrails runtime (`nemoguardrails==0.25.0`, `uv sync --extra guardrails`) can be enabled via `GUARDRAILS_USE_NEMO_RUNTIME=true`. Guardrails provide defense-in-depth and do not guarantee security.
- **Self-Hosted Portkey (`docker/docker-compose.portkey.yml`, `config/portkey_config.json`):** `PortkeyGatewayClient` supports local open-source Portkey (`PORTKEY_BASE_URL=http://localhost:8787/v1`) with bounded retries (`429`/`503`/timeouts respecting `Retry-After` and deadlines), separate physical vs. logical call tracking, exact-match caching (disabled during evaluation), and explicit free-tier Gemini fallback (`PORTKEY_FALLBACK_MODEL`). `LLM_GATEWAY_BACKEND=direct_gemini` remains the default.
- **Observability (`src/observability.py`):** Configurable Logfire (`LOGFIRE_ENABLED=false`) and LangSmith (`LANGSMITH_ENABLED=false`) tracing are disabled by default and redact raw questions, prompts, completions, document chunks, and secrets (`OBSERVABILITY_CAPTURE_RAW_TEXT=false`).

Artifacts are written atomically to `data/evaluation_runs/<run_id>/` (git-ignored by default):
- `run_metadata.json`, `generation_results.json`, `deterministic_metrics.json`, `summary.md`, and `semantic_metrics.json` (only when `--semantic` is enabled).
- **Data sensitivity:** Evaluation artifacts can contain questions, generated answers, reference answers, and retrieved document text; handle accordingly. No API keys, credentials, or complete environment variables are recorded.
- **Safeguards:** `--acknowledge-free-tier-eligibility` and `DEV_MAX_DAILY_USD=0` are application-side safeguards and do not guarantee against provider billing. Held-out `--split test` execution is blocked in Phase 4E.1.

## Running Tests & Quality Checks

Default test execution excludes `local_model` (model weight downloads) and `integration` (cloud API calls) tests:

```powershell
uv run --locked --extra ingest pytest -v
uv run --locked --extra ingest ruff check .
uv run --locked --extra ingest ruff format --check .
uv lock --check
```

## Current Repository Structure

```text
enterprise-agentic-rag/
├── AGENTS.md                 # Engineering workflow, security, and coding rules
├── .env.example              # Documented environment variable template
├── .gitignore
├── .python-version           # Pinned to 3.11
├── pyproject.toml            # Project metadata, dependencies, Ruff & Pytest config
├── uv.lock                   # Reproducible dependency lockfile
├── README.md                 # Project overview and Phase 2B setup instructions
├── docs/
│   └── ARCHITECTURE.md       # Approved system architecture and roadmap
├── config/
│   ├── __init__.py
│   └── settings.py           # Pydantic BaseSettings configuration
├── src/
│   ├── __init__.py
│   ├── logging.py            # Structured JSON logging & secret redaction
│   └── ingestion/
│       ├── __init__.py
│       ├── models.py         # Manifest, discovery, parsed, chunk, and vector Pydantic models
│       ├── discovery.py      # Path-safe local discovery, SHA-256 hashing & verified reads
│       ├── parser.py         # Local UTF-8 & opt-in LlamaCloud PDF parsing
│       ├── tokenizer.py      # Lazy offline-default fast tokenizer adapter & ceiling checks
│       ├── chunker.py        # Segment-aware sliding-window chunker & coverage check
│       ├── embedder.py       # Offline-default CPU embeddings, pre-flight & L2 norm
│       ├── vector_store.py   # Default-deny Pinecone batch upsert, fetch verify & deletion
│       ├── registry.py       # Atomic JSON registry, staging & single-writer advisory lock
│       └── pipeline.py       # Orchestrated ingestion, skip checks, recovery & retirement
└── tests/
    ├── __init__.py
    ├── conftest.py           # Isolated environment and logging fixtures
    └── unit/
        ├── __init__.py
        ├── test_settings.py           # Configuration validation & SecretStr tests
        ├── test_logging.py            # JSON formatting, correlation & redaction tests
        ├── test_ingestion_models.py   # Manifest, URL, path, and ingestion model tests
        ├── test_document_discovery.py # Discovery security, hashing & consistency tests
        ├── test_parser.py             # Offline parser routing, LlamaCloud mocks & limits tests
        ├── test_chunker.py            # Offline tokenizer, chunking, budget & coverage tests
        ├── test_embedder.py           # Offline embedder pre-flight, norm & privacy tests
        ├── test_vector_store.py       # Offline Pinecone batching, verify & recovery tests
        ├── test_ingestion_registry.py # Atomic persistence, locking, staging & corruption tests
        └── test_ingestion_pipeline.py # End-to-end orchestration, recovery & retirement tests
```
