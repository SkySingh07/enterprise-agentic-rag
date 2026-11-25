# Enterprise Agentic RAG - Guardrails, LLM Gateway & Evals

A production-style technical documentation assistant designed to answer questions over official Kubernetes, Intel architecture, and computer networking documentation.

## Current Development Status

**Active Stage:** Phase 1 - Environment Configuration & Dependency Verification

Implemented in Phase 1:
- Reproducible Python 3.11.15 environment managed via `uv` (`pyproject.toml` and `uv.lock`).
- Centralized, validated application configuration using Pydantic Settings (`config/settings.py`) with optional `SecretStr` credential handling.
- Structured UTC JSON logging (`src/logging.py`) integrating `structlog` and Python's standard `logging` with `request_id` context isolation and secret/privacy redaction.
- Isolated unit test suite (`tests/unit/`) and Ruff linting/formatting checks.

Future capabilities described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (document ingestion, Pinecone indexing, Baseline RAG, FlashRank reranking, LangGraph orchestration, NeMo Guardrails, Portkey gateway, RAGAS evaluation, FastAPI, and Streamlit) are planned for subsequent phases and are not yet implemented.

## Prerequisites

- **OS:** Windows (PowerShell)
- **Python:** 3.11.15 (project-local `.venv`)
- **Package Manager:** `uv`

## Environment Setup

1. Ensure the project dependencies are synchronized in the local virtual environment:
   ```powershell
   uv sync
   ```
2. Verify the Python interpreter resolved by `uv`:
   ```powershell
   uv run --locked python --version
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

All external service credentials are optional in Phase 1. Empty or whitespace-only credential strings in environment variables or `.env` files are normalized to `None`.

### Architecture Configuration Limits & Restrictions
- `request_timeout_seconds`: `1` to `30` (default `30`, enforcing the architecture's 30-second global request deadline ceiling).
- `max_llm_calls_per_query`: `1` to `8` (default `8`).
- `max_retrieval_retries`: `0` to `2` (default `2`).
- `dev_max_daily_usd`: `0.0` to `100.0` (default `1.00`).
- **Production Debug Restriction:** Setting `debug=true` when `app_env=production` is rejected at configuration validation time.
- **Validation vs. Runtime Enforcement:** Phase 1 validates these bounds at configuration load time only. Runtime enforcement of deadlines, call budgets, retry loops, and spending tracking will be implemented in later phases. Application-side spending settings never guarantee provider-side billing limits.

## Logging Privacy, Handler Ownership & Limitations

- **Privacy Policy:** Do not log raw user queries, prompts, completions, retrieved document contents, or credentials in ordinary log messages. By default, `src/logging.py` redacts both credential keys and raw RAG/LLM payload keys (`prompt`, `completion`, `document_text`, `context`, `query`, and nested equivalents) while preserving operational metadata (`request_id`, `document_id`, `chunk_count`, `token_count`, `latency_ms`).
- **Redaction Limitations:** `SecretStr`, `hide_input_in_errors=True`, field-name matching, and regex-based redaction are defense-in-depth mechanisms, not absolute security guarantees. Arbitrary unstructured secrets or secrets manually interpolated into custom error text can still leak if passed outside recognized fields or patterns.
- **Handler Ownership:** `configure_logging()` sets an explicit level on its handler (preventing child loggers from bypassing the threshold) and replaces only application-owned handlers when re-invoked. Third-party handlers attached to the root logger are preserved and are **not** protected by the application's redaction pipeline.

## Running Tests & Quality Checks

Run the locked unit test suite, linter, formatter check, and lockfile verification via `uv`:

```powershell
uv run --locked pytest -v
uv run --locked ruff check .
uv run --locked ruff format --check .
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
├── README.md                 # Project overview and Phase 1 setup instructions
├── docs/
│   └── ARCHITECTURE.md       # Approved system architecture and roadmap
├── config/
│   ├── __init__.py
│   └── settings.py           # Pydantic BaseSettings configuration
├── src/
│   ├── __init__.py
│   └── logging.py            # Structured JSON logging & secret redaction
└── tests/
    ├── __init__.py
    ├── conftest.py           # Isolated environment and logging fixtures
    └── unit/
        ├── __init__.py
        ├── test_settings.py  # Configuration validation & SecretStr tests
        └── test_logging.py   # JSON formatting, correlation & redaction tests
```
