# M4.2 Docker Deployment & Offline Validation Report

This document records the hardened Docker deployment configuration, measured offline container results, security boundaries, and remaining validation gaps for **Milestone 4.2**.

---

## 1. Docker Deployment & Prerequisites

### Host & Container Environment

- **Validated host platform:** Windows with Docker Desktop `4.100.1`, Docker Engine `29.9.3`, Docker Compose `5.7.1`, WSL 2 backend, `linux/amd64` (`x86_64`), `8` CPUs, `3.699 GiB` Docker memory limit.
- **Image hardening ([Dockerfile.backend](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docker/Dockerfile.backend), [Dockerfile.frontend](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docker/Dockerfile.frontend)):**
  - Base image: `python:3.11-slim` (`Python 3.11.18` at build time; mutable tag — see Section 5).
  - Package manager: pinned `uv==0.11.9` with `uv sync --locked --no-dev --no-cache` (`--extra guardrails` on backend; `--extra eval` excluded from backend runtime).
  - Non-root execution: `appuser` / `appgroup` (UID/GID `10001`), `HOME=/tmp`, root-owned read-only `/app/.venv`, and targeted ownership only on `/app/logs`, `/app/models`, `/app/hf_cache`, `/app/data`, `/app/data/processed`, and `/app/data/evaluation_runs` (eliminating duplicate `.venv` layer bloat).
  - Direct virtualenv entrypoints (`CMD`) avoid runtime `uv` cache initialization:
    - Backend: `/app/.venv/bin/uvicorn src.api.app:get_default_app --factory --host 0.0.0.0 --port 8000`
    - Frontend: `/app/.venv/bin/python -m streamlit run src/frontend/app.py --server.port=8501 --server.address=0.0.0.0 --browser.gatherUsageStats=false`
  - Built-in Python stdlib `HEALTHCHECK`s probe `http://127.0.0.1:8000/ready` (backend) and `http://127.0.0.1:8501/_stcore/health` (frontend).
- **Portkey gateway pinning ([docker-compose.yml](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docker/docker-compose.yml), [docker-compose.portkey.yml](file:///c:/Users/HP/Projects/enterprise-agentic-rag/docker/docker-compose.portkey.yml)):**
  - Pinned to `portkeyai/gateway@sha256:552b53994ffe08149af5d0de9c3e810d85d9d14d7b4cac7c0ade8bc48787d26c` (`linux/amd64`, `@portkey-ai/gateway@1.15.2`).

### Required Local Caches & Read-Only Mounts

| Host Path | Container Path | Mode | Purpose |
|---|---|---|---|
| `../models` | `/app/models` | `:ro` | Local FlashRank ONNX cache (`models/flashrank/ms-marco-MiniLM-L-12-v2`) |
| `${HF_HOME:-${USERPROFILE}/.cache/huggingface}` | `/app/hf_cache` | `:ro` | Local Hugging Face cache (`all-MiniLM-L6-v2` snapshot `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) |
| `../data/processed` | `/app/data/processed` | `:ro` | Optional local BM25 lexical index (`lexical_index.json`) for `RETRIEVAL_STRATEGY=hybrid` |
| `../data/evaluation_runs` | `/app/data/evaluation_runs` | `:ro` | Saved evaluation run artifacts for dashboard inspection |

Offline model loading is enforced in `backend` via `HF_HOME=/app/hf_cache`, `TRANSFORMERS_OFFLINE=1`, and `HF_HUB_OFFLINE=1`, matching `allow_download=False` in `_warm_shared_models()`.

### Security, Ports & Offline-Safe Defaults

- **Localhost-only bindings:** `127.0.0.1:8000:8000` (backend), `127.0.0.1:8501:8501` (frontend), and `127.0.0.1:8787:8787` (optional Portkey profile).
- **API authentication:** When `API_AUTH_ENABLED=true` (required when `APP_ENV=production` or `API_ALLOW_LIVE_API=true`), configure `API_AUTH_KEY` in `.env` (never commit `.env` or print credentials). Compose forwards `RAG_API_KEY=${API_AUTH_KEY:-}` to the frontend container, which sends `X-API-Key` server-side to `POST /ask`.
- **Offline-safe & observability defaults:** `API_ALLOW_LIVE_API=${API_ALLOW_LIVE_API:-false}` defaults to `false`; `LOGFIRE_ENABLED` and `LANGSMITH_ENABLED` default to `false` in `config/settings.py` (when running Compose with `env_file: ../.env`, explicitly set `LOGFIRE_ENABLED=false` and `LANGSMITH_ENABLED=false` in `.env` for offline runs).

### Build & Startup Commands

**Verified image builds & isolated offline tests (executed in M4.2):**

```powershell
# Build backend and frontend images
docker compose -f docker/docker-compose.yml build backend
docker compose -f docker/docker-compose.yml build frontend
```

**Normal Compose deployment (configured & syntax-validated, not yet exercised end-to-end with `.env`):**

```powershell
# Start backend (:8000) and frontend (:8501); frontend waits for backend healthy
docker compose -f docker/docker-compose.yml up -d

# Optional: include self-hosted Portkey gateway (:8787)
docker compose -f docker/docker-compose.yml --profile portkey up -d

# Stop containers
docker compose -f docker/docker-compose.yml down
```

---

## 2. Measured Offline Deployment Results

### Image Sizes & Build Durations

| Image | Image ID (Short) | Uncompressed Size | Content Size | Build Duration |
|---|---|---:|---:|---:|
| Backend (original, recursive `chown`) | `2454108b4478` | `4,629,133,202` bytes (`4.63 GB`) | `992 MB` | `797.15 s` |
| Backend (final, targeted `chown` + `--no-cache`) | `4eff369b244d` | `2,439,629,267` bytes (`2.44 GB`) | `530 MB` | `223.86 s` |
| Frontend (final) | `8d8665dcddfb` | `2,405,922,400` bytes (`2.41 GB`) | `524 MB` | `250.44 s` |
| Portkey (`@portkey-ai/gateway@1.15.2`) | `552b53994ffe` | `278,061,242` bytes (`~265.18 MiB`) | — | Pulled |

### Runtime Health, Warm-Up, Auth & Memory Measurements

- **Backend isolated startup (`--network none`):**
  - FastAPI lifespan model warm-up (`all-MiniLM-L6-v2` + FlashRank `ms-marco-MiniLM-L-12-v2`): `31.15 s` (`warmup_duration_ms=31150.11`; `37.75 s` in the subsequent `--internal` network run).
  - `/health` returned HTTP `200` (`{"status":"ok","version":"0.1.0"}`); `/ready` returned HTTP `200` (`models_warmed=true`, `allow_live_api=false`); Docker healthcheck reached `healthy`; `NET I/O = 0B / 0B`.
- **Offline backend–frontend integration (`--internal` Docker network):**
  - Both containers reached `Status=running Health=healthy`.
  - Frontend reached `http://backend:8000/health` (`200`), `http://backend:8000/ready` (`200`), and served `/_stcore/health` (`200 ok`) and `/` (`200`, `7,863` bytes).
  - Offline authentication checks against `POST http://backend:8000/ask` (with `API_AUTH_ENABLED=true` and a dummy key): missing `X-API-Key` → `401`; wrong `X-API-Key` → `401`; valid dummy `X-API-Key` with empty JSON `{}` → `422` (rejected at Pydantic validation before any service execution).
- **Streamlit UI script check:** `streamlit.testing.v1.AppTest` (`default_timeout=60`) executed `src/frontend/app.py` inside `docker-frontend:latest` (`--network none`) with `0` exceptions (`titles=['Enterprise Agentic RAG — Technical Documentation Assistant']`, `tabs=2`).
- **Idle memory (`docker stats --no-stream`):**
  - Backend idle memory: `545.9 MiB` (`0.28%` CPU, `35` PIDs)
  - Frontend idle memory: `55.34 MiB` (`0.72%` CPU, `6` PIDs)
  - Portkey idle memory (separate isolated container): `46.7 MiB` (`0.00%` CPU, `23` PIDs)
  - **Estimated combined three-service idle memory:** `~647.94 MiB` (estimate derived by summing separate measurements rather than a simultaneous three-container run).

---

## 3. Portkey Gateway Validation & Limitations

Validated against `portkeyai/gateway@sha256:552b53994ffe08149af5d0de9c3e810d85d9d14d7b4cac7c0ade8bc48787d26c` (`@portkey-ai/gateway@1.15.2`) on an `--internal` Docker network using a local Python `ThreadingHTTPServer` mock upstream and synthetic credentials:

- **Startup & mock forwarding:** Portkey started cleanly in ~1–2 seconds with zero external services and forwarded OpenAI-compatible chat completions (`custom_host`) with usage parsing (`prompt_tokens=12`, `completion_tokens=8`, `total_tokens=20`).
- **Application gateway compatibility:** [PortkeyGatewayClient](file:///c:/Users/HP/Projects/enterprise-agentic-rag/src/gateway/client.py) was verified using an **injected** `Portkey` client configured with `custom_host` (`calls_used=1`, `physical_attempts=1`).
- **Default transport unverified:** `PortkeyGatewayClient._prepare_transport()` does not pass `custom_host`, so actual Gemini forwarding through the default application transport remains unverified.
- **Gateway-side retries & attempt accounting:** With `x-portkey-config` `retry.attempts=2` on HTTP `503`, `1` application-to-Portkey request produced `2` actual upstream requests (`200` after retry). Application `physical_attempts` counters count client-to-Portkey submissions and do **not** capture gateway-internal retries.
- **Timeout propagation:** Against a `2.5 s` delayed mock upstream (`0.5 s` timeout), `PortkeyGatewayClient` raised `GatewayTimeoutError` (`failure_stage="deadline"`). Because the test harness only set `max_retries=0` on `pk_slow.openai_client` (not all nested SDK clients), `2` upstream hits were recorded; exact retry suppression on timeout was not established in that mock run.
- **Error redaction:** Upstream HTTP `401` echoing a synthetic secret raised `GatewayAuthError` (`http_status=401`) without leaking the secret in the exception message.
- **Self-hosted caching:** `x-portkey-config` `cache.mode="simple"` returned `x-portkey-cache-status: DISABLED` and hit upstream on every request (self-hosted gateway caching is disabled without an external cache store).
- **Gateway-side fallback:** `x-portkey-config` `strategy.mode="fallback"` returned HTTP `400` and remains unverified; Python-level model fallback (`llm_fallback_model`) in `_BaseGatewayClient` is a separate mechanism.

---

## 4. NeMo Guardrails Validation & Limitations

Validated inside `docker-backend:latest` (`--network none`, `nemoguardrails==0.25.0`):

- **Active security boundary:** Deterministic Python actions ([config/guardrails/actions.py](file:///c:/Users/HP/Projects/enterprise-agentic-rag/config/guardrails/actions.py)) remain the active security boundary across input, retrieval quarantine, and output secret checks (`engine="deterministic_actions"`, `0` LLM calls, fail-closed `GuardrailEngineError` on missing config or action failure).
- **What `guardrails_use_nemo_runtime=True` does:** [GuardrailsService._init_nemo_config](file:///c:/Users/HP/Projects/enterprise-agentic-rag/src/guardrails/service.py) validates `RailsConfig.from_path()` only and still sets `self._engine = "deterministic_actions"`.
- **Linux Docker initialization:** `RailsConfig.from_path("config/guardrails")` and direct `LLMRails` initialization succeeded inside Linux Docker (the Windows `ProactorEventLoop` hang did not reproduce).
- **Mocked NeMo runtime gap:** When `LLMRails(rc, llm=FakeListLLM(...))` was invoked directly with `rails.generate(...)` on an injection prompt, it executed the registered actions (`check_input_safety`, `check_retrieval_safety`, `check_output_safety`) yet still returned `'Mocked NeMo response'` instead of blocking (Colang flows lack `bot refuse unsafe request` / `bot refuse unsafe output` definitions and async system-action wiring).
- **No operational NeMo runtime protection:** Actual Colang runtime enforcement is **not** integrated into `GuardrailsService`. Do not claim operational NeMo runtime protection; preserve the existing deterministic security boundary.

---

## 5. Outstanding / Unverified Validation

The following items remain unverified after M4.2 offline validation:

1. Normal `docker compose -f docker/docker-compose.yml up` using host `.env` settings.
2. Live browser DOM rendering and interactive Streamlit UI behavior (`chrome_devtools` MCP tools were unavailable).
3. Live containerized `POST /ask` execution.
4. Live Portkey-to-Gemini integration through the default `PortkeyGatewayClient` transport.
5. Hybrid retrieval (`RETRIEVAL_STRATEGY=hybrid`) initialization inside Docker.
6. Concurrent inference memory and CPU consumption under load.
7. True NeMo Guardrails Colang runtime enforcement.
8. Mutable `python:3.11-slim` base-image tag (pinning to an immutable digest is a future hardening option).
