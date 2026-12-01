# Enterprise Agentic RAG — System Architecture & Implementation Plan

**Project:** Enterprise Agentic RAG — Guardrails, LLM Gateway & Evals  
**Target Domain:** Official Kubernetes, Intel Architecture, and Computer Networking Documentation  
**Environment:** Windows (PowerShell) | Python 3.11.15 (`.venv`) | `uv` Package Manager  
**Status:** V2 Complete (Implementation, M4.1 Held-Out Evaluation, M4.2 Docker Validation & M4.3 Offline CI Complete)
**Benchmark Reports:** [V2 Held-Out Report](BENCHMARK_RESULTS_V2.md) | [V1 Historical Report](BENCHMARK_RESULTS.md) | [Docker Validation](DEPLOYMENT_VALIDATION.md)

---

## 1. System Architecture

The system follows a modular, layered architecture separating data ingestion, vector retrieval, cross-encoder reranking, agentic orchestration, LLM gateway routing, defensive guardrails, and observability.

```mermaid
flowchart TD
    subgraph ClientBoundary ["Client Layer & API Boundary"]
        ClientUI["Streamlit Frontend (:8501)"]
        APIGateway["FastAPI Backend (:8000)\n(Rate Limiter, Payload Validator, Request ID)"]
    end

    subgraph SecurityPerimeter ["Security & Safety Boundary (NeMo Guardrails)"]
        InputRail["1. Input Rail\n(Direct Injection, Jailbreak, Scope Check)"]
        UntrustedDocRail["2. Retrieval Rail\n(Indirect Prompt Injection in Retrieved Chunks)"]
        OutputRail["3. Output Rail\n(Fact Grounding, Safe Networking Whitelist)"]
    end

    subgraph Orchestrator ["Agent Orchestration Layer (LangGraph)"]
        State["AgentState Container\n(Logical Budgets, Deadlines, Original Query)"]
        RouterNode["Multi-Domain Router"]
        RetrieverNode["Vector Retrieval Node"]
        RerankerNode["FlashRank Reranker Node"]
        RelevanceGrader["Document Relevance Grader"]
        SufficiencyGrader["Context Sufficiency Grader\n(Evaluated vs Original Query)"]
        QueryRewriter["Query Reformulation Node"]
        GeneratorNode["Grounded Generator Node"]
        GroundingValidator["Citation & Grounding Validator"]
        SafeTerminator["Safe Termination Node"]
    end

    subgraph GatewayBoundary ["Resilience & Gateway Layer (Portkey)"]
        GatewayClient["Centralized Gateway Client\n(SDK retries=0, 15s timeout)"]
        ExactCache["Exact-Match Cache\n(Model + PromptVer + CorpusHash + Context)"]
        Failover["Model & Provider Failover Engine\n(OpenAI Primary -> Model/Provider Fallbacks)"]
    end

    subgraph Storage ["Document Storage & Vector Indexing"]
        DocIngest["Idempotent Ingestion & Hasher\n(SHA-256, Safe Chunk Replacement)"]
        MiniLM["all-MiniLM-L6-v2 Embedder\n(Verified Tokenizer Limits, 384d)"]
        PineconeStore[("Pinecone Serverless (384d Cosine)\nNamespaces: ns-k8s, ns-intel, ns-net")]
    end

    subgraph ObservabilityLayer ["Observability & Evaluation"]
        StructuredLog["Local Structured Logger\n(JSON, Request ID, Redaction)"]
        Logfire["Pydantic Logfire\n(Optional App Telemetry & OTel)"]
        LangSmith["LangSmith Tracing\n(Optional LLM Graph Tracing)"]
        EvalEngine["Ablation & Security Evaluators\n(Dev vs Held-Out Set, Cache Disabled)"]
    end

    %% Client and Ingress
    ClientUI -->|HTTP / Buffered SSE| APIGateway
    APIGateway --> StructuredLog
    APIGateway --> InputRail
    InputRail -->|Sanitized Request| State

    %% Agent Core Flow
    State --> RouterNode
    RouterNode --> RetrieverNode
    RetrieverNode -->|Configurable Top-K Query| PineconeStore
    PineconeStore -->|Chunks + Query-Time Vector Scores| RerankerNode
    RerankerNode -->|ranker.rerank + Rerank Scores| UntrustedDocRail
    UntrustedDocRail -->|Clean Chunks| RelevanceGrader

    RelevanceGrader --> SufficiencyGrader
    SufficiencyGrader -->|Sufficient vs Original Query| GeneratorNode
    SufficiencyGrader -->|Insufficient & Reserved Budget OK| QueryRewriter
    SufficiencyGrader -->|Exhausted / Ambiguous / Off-Topic| SafeTerminator
    QueryRewriter --> RetrieverNode

    %% Generation and Outgress
    GeneratorNode --> GatewayClient
    GatewayClient --> ExactCache
    ExactCache --> Failover
    Failover --> GeneratorNode
    GeneratorNode --> GroundingValidator
    GroundingValidator --> OutputRail
    OutputRail -->|Validated Output Only| APIGateway
    SafeTerminator --> APIGateway

    %% Ingestion Pipeline
    DocIngest --> MiniLM --> PineconeStore

    %% Telemetry hooks
    APIGateway -.-> Logfire
    State -.-> LangSmith
    GeneratorNode -.-> EvalEngine
```

---

## 2. LangGraph Agentic Workflow

The LangGraph state machine separates individual chunk relevance from overall context sufficiency evaluated against the **original user question**. It enforces an immutable retry cap (at most 2 additional retrieval attempts), a configurable wall-clock deadline, and a logical LLM-call/token budget that reserves capacity for final answer generation and output validation.

```mermaid
flowchart TD
    START([User Query Received]) --> InitState["Initialize AgentState\n(original_query, deadline, logical_budget, reserved_calls=2)"]

    InitState --> CheckInputGuard{"NeMo Input Rail\nCheck"}
    CheckInputGuard -- Adversarial / Off-Topic --> TermOffTopic["Terminate: Off-Topic / Policy Refusal\n(Safe static response)"]
    CheckInputGuard -- Valid Query --> RouteDomain["Node: Multi-Domain Router\n(Assign namespaces: k8s, intel, net, multi)"]

    RouteDomain --> CheckAmbiguity{"Is Query\nAmbiguous?"}
    CheckAmbiguity -- Yes --> TermAmbiguous["Terminate: Ambiguous Query\n(Request targeted clarification)"]
    CheckAmbiguity -- No --> RetrieveDocs["Node: Retrieve Chunks\n(Single or cross-domain namespace query)"]

    RetrieveDocs --> RerankDocs["Node: FlashRank Rerank\n(ranker.rerank, preserve vector + rerank scores)"]
    RerankDocs --> DocGuard{"Retrieval Rail\nUntrusted Data Check"}
    DocGuard -- Injection Detected --> Quarantine["Drop Quarantined Chunks"] --> GradeRelevance
    DocGuard -- Clean --> GradeRelevance["Node: Grade Document Relevance\n(Filter irrelevant noise chunks)"]

    GradeRelevance --> EvaluateSufficiency{"Node: Evaluate Context Sufficiency\n(Do relevant chunks sufficiently answer original_query?)"}

    EvaluateSufficiency -- Sufficient --> GenerateAnswer["Node: Generate Grounded Answer\n(Inline citations [chunk_id])"]

    EvaluateSufficiency -- Insufficient --> CheckBudget{"Check Budgets & Bounds:\nretries < 2 AND\n(logical_budget - reserved_calls) >= 2 AND\nnow < deadline"}

    CheckBudget -- Permitted --> RewriteQuery["Node: Reformulate Query\n(Preserve original_query; refine current_query)"]
    RewriteQuery -->|retries += 1| RetrieveDocs

    CheckBudget -- Exhausted / Deadline --> TermInsufficient["Terminate: Insufficient Context\n(Report known context gaps safely)"]

    GenerateAnswer --> ValidateGrounding["Node: Validate Citations & Grounding\n(Verify cited IDs exist & support claims)"]
    ValidateGrounding --> GroundingCheck{"Grounded &\nCitations Valid?"}

    GroundingCheck -- Failed Validation --> RegenCheck{"Budget allows\n1 Regeneration?"}
    RegenCheck -- Yes --> GenerateAnswer
    RegenCheck -- No --> TermInsufficient

    GroundingCheck -- Validated --> OutputGuard{"NeMo Output Rail\n(Safety Check + IP/Networking Whitelist)"}
    OutputGuard -- Safe --> DeliverResponse([Deliver Validated Answer & Citations])
    OutputGuard -- Unsafe --> TermInsufficient

    TermOffTopic --> DeliverResponse
    TermAmbiguous --> DeliverResponse
    TermInsufficient --> DeliverResponse
```

### Key State Machine Guarantees
- **Original Query Preservation:** `original_query` is immutable once initialized. Rewritten search queries populate `current_query` and `query_history` so context sufficiency and grounding checks always judge against the user's true intent.
- **Reserved Budget Enforcement:** Before triggering a query rewrite and another retrieval pass, the router confirms that after deducting costs for the rewrite and grading, at least 2 logical LLM calls (and sufficient token allowance) remain reserved for final generation and grounding validation.
- **Separate Transport Accounting:** Logical LLM-call and token budgets count logical agent invocations (`route`, `grade`, `rewrite`, `generate`, `validate`). Gateway-level HTTP retries and fallback attempts are accounted for separately in gateway telemetry.
- **Deterministic Safe Termination:** Every state branch (`ambiguous`, `off_topic`, `insufficient_context`, `failed`, `success`) terminates explicitly at `END` with a structured user response.

---

## 3. Project Directory Structure

```text
enterprise-agentic-rag/
├── AGENTS.md                     # Engineering, workflow, and safety rules
├── .env.example                  # Template with empty credential placeholders
├── .gitignore
├── .python-version               # Pinned to 3.11.15
├── pyproject.toml                # uv dependency groups & optional runtime features
├── uv.lock                       # Deterministic lockfile
├── README.md
├── docs/
│   └── ARCHITECTURE.md           # Authoritative architecture specification
├── docker/
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   ├── Dockerfile.nemo           # Isolated sidecar fallback for NeMo Guardrails
│   └── docker-compose.yml
├── data/
│   ├── registry.json             # Document provenance, hashes, chunking config, chunk IDs
│   ├── raw/                      # 10-20 authoritative source documents
│   │   ├── kubernetes/           # Official Kubernetes Markdown docs
│   │   ├── intel/                # Intel Ethernet 800 / DPDK / QAT docs
│   │   └── networking/           # RFC 9293 (TCP), RFC 791, RFC 7348, RFC 4271
│   ├── processed/                # Normalized Markdown & extraction artifacts
│   └── evaluation/
│       ├── dev_questions.json    # Development tuning split
│       └── test_questions.json   # Held-out evaluation split
├── config/
│   ├── __init__.py
│   ├── settings.py               # Pydantic BaseSettings & budget configs
│   ├── portkey_config.json       # Gateway retry, fallback, and cache schemas
│   └── guardrails/               # NeMo Guardrails configurations
│       ├── config.yml
│       ├── actions.py            # Custom actions & networking entity whitelist
│       └── rails/
│           ├── input.co          # Direct injection & scope rails
│           ├── retrieval.co      # Indirect injection inspection for chunks
│           └── output.co         # Grounding & credential safety checks
├── src/
│   ├── __init__.py
│   ├── logging.py                # Structured JSON logger with secret redaction
│   ├── gateway/                  # Centralized LLM Gateway
│   │   ├── __init__.py
│   │   ├── client.py             # Portkey wrapper (sdk max_retries=0, 15s timeout)
│   │   └── schemas.py            # Cache isolation keys & budget counters
│   ├── ingestion/                # Document Ingestion Subsystem
│   │   ├── __init__.py
│   │   ├── manifest.py           # SHA-256 content tracking & safe chunk retirement
│   │   ├── parser.py             # Native MD/HTML parser + LlamaParse for complex PDFs
│   │   ├── chunker.py            # Tokenizer-aware chunker (verified limits + special tokens)
│   │   ├── embedder.py           # all-MiniLM-L6-v2 embedder (384d)
│   │   └── indexer.py            # Idempotent upsert & replacement verification
│   ├── baseline/                 # Baseline Vector-Search RAG (Condition A)
│   │   ├── __init__.py
│   │   └── naive_rag.py
│   ├── retrieval/                # Search & Reranking Subsystem (Condition B)
│   │   ├── __init__.py
│   │   ├── vector_store.py       # Pinecone client (single & cross-domain retrieval)
│   │   └── reranker.py           # FlashRank ranker.rerank() & score preservation
│   ├── agent/                    # LangGraph Orchestration (Condition C)
│   │   ├── __init__.py
│   │   ├── state.py              # TypedDict AgentState schema
│   │   ├── nodes.py              # Grader, sufficiency, rewriter, generator, validator
│   │   ├── edges.py              # Conditional edges & budget/deadline checks
│   │   └── graph.py              # StateGraph compilation
│   ├── guardrails/               # Security Runtime
│   │   ├── __init__.py
│   │   └── service.py            # NeMo engine or isolated container client
│   ├── observability/            # Optional External Telemetry
│   │   ├── __init__.py
│   │   └── telemetry.py          # Logfire & LangSmith integration (redacted, optional)
│   └── evaluation/               # Evaluation & Ablation Framework
│       ├── __init__.py
│       ├── metrics.py            # RAGAS, citation accuracy, refusal accuracy, latency, cost
│       ├── ablation_runner.py    # Controlled A/B/C evaluator (caching disabled)
│       ├── llm_judge.py          # Domain-specific judge rubric
│       └── security_eval.py      # Separate FPR/FNR security evaluation suite
├── api/                          # FastAPI Application
│   ├── __init__.py
│   ├── main.py
│   ├── dependencies.py
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── chat.py               # Buffered validation before response release
│   │   ├── ingest.py             # Protected localhost/auth-gated admin endpoint
│   │   └── eval.py               # Protected localhost/auth-gated eval endpoint
│   └── schemas.py
├── frontend/
│   ├── __init__.py
│   └── app.py                    # Streamlit UI (Chat, Citations, Ablation Dashboard)
└── tests/
    ├── conftest.py               # Mocked external dependencies & fixtures
    ├── unit/
    ├── integration/              # Opt-in paid service integration tests
    └── security/                 # Direct/indirect injection & benign technical tests
```

---

## 4. Core Component Specifications

### 4.1 Document Ingestion & Provenance
- **Initial Corpus Scope:** Start with 10–20 representative official documents:
  - **Kubernetes:** Pod networking, Services, Ingress, NetworkPolicies, and `kube-proxy` modes (native Markdown extracted directly from `kubernetes/website`, licensed under CC-BY-4.0 / Apache 2.0).
  - **Intel:** Intel Ethernet 800 Series specs, DPDK Programmer's Guide (PMD, Mempool), and Intel QAT documentation (native Markdown or complex PDFs parsed via **LlamaParse**).
  - **Networking:** Authoritative IETF RFCs in plain text/HTML, explicitly tracking superseded standards—for example, indexing **RFC 9293** (Transmission Control Protocol, August 2022) as the current standard obsoleting **RFC 793**, alongside **RFC 791** (IPv4), **RFC 7348** (VXLAN), and **RFC 4271** (BGP-4).
- **Ingestion Metadata Schema:** Every indexed vector stores provenance and ingestion-time attributes (query-time scores are **never** stored at ingestion):
  - `chunk_id`: Deterministic identifier `{document_id}_{content_hash[:10]}_{chunk_cfg_hash[:6]}_{chunk_index:04d}`
  - `document_id`, `source_url`, `document_title`, `document_version`, `license`
  - `domain` (`kubernetes` | `intel` | `networking`)
  - `section_path`, `page_number` (where applicable), `content_hash` (SHA-256), `chunking_config`
  - `text`: Raw chunk payload
- **Tokenizer Verification & Truncation Prevention:** Chunking defaults to `chunk_size=220` tokens and `overlap=30` tokens as configurable experimental settings. Prior to chunking, the `all-MiniLM-L6-v2` tokenizer is inspected programmatically to verify its `model_max_length` (typically 256 in SentenceTransformers or 512 in base BERT) and reserve slots for special tokens (`[CLS]`, `[SEP]`), ensuring zero silent truncation during embedding.
- **Safe Idempotent Updates:** On document update, new replacement chunks are embedded, upserted, and verified in Pinecone **before** retiring and deleting obsolete chunks from the previous document hash.
- **Phase 2C–2J Implementation Requirements (Recorded in Phase 2B):**
  - Registry recovery must retain enough information (including `pending_chunk_ids`, stale IDs, and document fingerprints) to resume pending uploads safely across restarts.
  - Registry scoping must identify the actual target Pinecone index, namespace, and embedding configuration.
  - Single-writer ingestion locks must handle stale lock detection and safe recovery.
  - Remote verification on unchanged-document ingestion should verify all expected chunk IDs via `fetch` by default for the initial small corpus rather than relying solely on local cache state.
  - Parser versions must be pinned or recorded where supported (e.g., LlamaCloud dated parsing versions); `"latest"` alone is not a reproducible version identifier.
  - The future ingestion fingerprint must include relevant provenance metadata changes in addition to raw content and processing configuration.
  - Discovery and parsing timestamps (`discovered_at`, `parsed_at`) must not affect deterministic fingerprints.
  - Discovery-to-parsing file consistency is enforced by `read_verified_document_bytes()`, which re-verifies path containment, link/reparse absence, byte size (`max_document_bytes`), and `SHA-256` integrity against `DiscoveredDocument` immediately before parsing.
  - **Phase 2D Parsing Contracts & Operational Limits:**
    - `ParsedDocument` stores immutable `ParsedSegment` sequences (`page_number` uses 1-based indexing for PDFs with strictly increasing unique page numbers preserving blank-page gaps, and stays `None` for local `.md`/`.txt`) and derives `full_text` dynamically rather than duplicating text fields. Extracted text preserves exact leading indentation, trailing whitespace, blank lines, and final newlines after normalizing CRLF/CR line endings to LF.
    - Parser version provenance tracks installed `sdk_version` (`importlib.metadata.version("llama-cloud")`), `requested_parser_version`, and `actual_parser_version` separately. `actual_parser_version` remains `None` for LlamaCloud because installed `llama-cloud` response schemas do not expose a documented backend parser revision; an accepted requested version is not proof of the actual backend version.
    - `read_verified_document_bytes()` preserves `DiscoveryError` and `PathSecurityError`, while parsers translate snapshot read/security failures at the parsing boundary into sanitized `ParsingSourceError` and `ParsingSecurityError` subclasses of `ParsingError`.
    - `LlamaCloudPdfParser` enforces explicit opt-in (`allow_live_api=True`), disables SDK hidden retries (`max_retries=0`), never resubmits ambiguous failed uploads/submissions, validates initial job status and returned `job.id`, starts its monotonic deadline before snapshot verification and client initialization, and checks remaining budget before and after every SDK call.
    - **Completeness & Deadline Limitations:** When `metadata.document.confidence_breakdown.total_pages` is present, it verifies returned page counts against total parsed pages; when absent, contiguous returned page numbers alone cannot establish whether trailing pages are missing. Additionally, synchronous `llama-cloud` HTTP calls cannot cancel an in-flight request mid-flight or automatically cancel remote server-side jobs when a local polling deadline expires.
  - **Phase 2E Chunking & Tokenizer Contracts:**
    - `HuggingFaceFastTokenizer` initializes lazily without loading PyTorch model weights, defaults strictly to `allow_download=False` (`local_files_only=True`, `trust_remote_code=False`, `token=False`), validates fast offset-mapping support, handles Hugging Face unlimited `model_max_length` sentinels, inspects `sentence_bert_config.json` from the same resolved snapshot hash when available, enforces a 256-token ceiling for `sentence-transformers/all-MiniLM-L6-v2`, requires `sentence_bert_config.json` or an explicitly verified limit for arbitrary alternative models, and stores `resolved_revision=None` when commit identity cannot be established (residual reproducibility limitation for unpinned/local directory artifacts).
    - `chunk_parsed_document()` independently re-enforces the MiniLM 256-token limit even for injected tokenizers, enforces strict integer contracts and sanitized `ChunkingError` boundaries around all external/injected tokenizer calls, keeps each `DocumentChunk` within one contiguous `ParsedSegment` (`segment_index`, preserved PDF `page_number` including blank-page gaps, `page_number=None` for local `.md`/`.txt`), slices original text via half-open `[char_start, char_end)` offsets, independently re-tokenizes payload and `input_prefix + chunk.text` without truncation, treats `chunk_overlap_tokens` (`30`) as nominal, uses bounded non-monotonic candidate shrink fallback when binary search does not locate a fit, scans segment spans monotonically ($O(N)$ across chunks in a segment), verifies $O(K \log K)$ interval coverage over all non-whitespace characters (with tokenization cost proportional to candidate text length), and leaves cross-page context unstitched by design. Phase 2F must independently verify the loaded embedding model matches `chunking_config`, sequence limits, and live untruncated input lengths.
  - **Phase 2F Embedding Generation Contracts & Operational Limits:**
    - `SentenceTransformerEmbedder` enforces CPU-only lazy loading (`allow_download=False` default, `local_files_only=True`, `trust_remote_code=False`, `token=False`, `backend="torch"`, `model_kwargs={"use_safetensors": True}`), requires `model.safetensors` (rejecting pickle `.bin` fallback), validates `modules.json` safe relative paths and built-in module architectures (allowing legitimate parameterless `Normalize` declarations without an empty physical folder on disk while still enforcing strict path checks), accounts for legitimate Hub cache symlinks into the repository `blobs/` store while blocking external escapes, requires the resolved HF Hub snapshot commit directory hash to match the resolved lowercase 40-character commit SHA (requiring explicit `allow_unpinned_local_model=True` for unpinned local directories with `resolved_revision=None`, `revision_verified=False`, and avoiding logging local directory paths), distinguishes missing snapshots (`EmbeddingModelCacheMissError`) from incomplete or invalid snapshots (`EmbeddingError`), executes in `model.eval()` and `torch.inference_mode()`, and reuses one loaded model and default reference tokenizer across batches. Note that a commit hash identifies a repository snapshot revision and is **not** cryptographic verification of every file on disk, and bitwise vector equality across different CPUs/runtime versions is not guaranteed.
    - Before any embedding inference runs, `embed_chunked_document()` checks Phase 2E/2F model identity, sequence limits, revision parity, runtime package versions (`transformers`, `tokenizers`), and external `reference_tokenizer` compatibility; `verify_preprocessed_batch` exercises `SentenceTransformer.preprocess(texts, prompt=None, processing_kwargs={"text": {"truncation": False}})`, verifying padded matrix dimensions (`seq_width <= max_sequence_length`), exact `pad_token_id` fill in padding positions, contiguous `attention_mask` values, unpadded `input_ids` equality against direct untruncated tokenization and reference tokenizer sequences, and `chunk.input_token_count` parity. Residual limitation: `sentence-transformers==6.3.0` `.encode()` does not accept pre-tokenized features directly, so pre-flight verification and inference call `preprocess()` separately (sharing identical `prompt=None` and `processing_kwargs` options), and `.encode()` internally sorts inputs by length into batches before restoring input order.
    - `embed_chunked_document()` calls `.encode(..., normalize_embeddings=False, precision="float32", processing_kwargs={"text": {"truncation": False}})` so pre-normalization zero/near-zero vectors cannot be masked, verifies runtime architectural `Normalize` presence matches `modules.json`, records `parameter_dtype` (returning `None` when indeterminable rather than defaulting to `"float32"`), `requested_output_precision`, and `observed_output_dtype` distinctly, performs centralized `math.hypot` L2 validation/normalization (`min_vector_norm=1e-12`, `normalization_tolerance=1e-4`), rejects invalid outputs atomically, and preserves full Phase 2C–2E provenance in immutable `EmbeddedDocument` and `EmbeddedChunk` contracts.
  - **Phase 2G Pinecone Vector Storage Contracts & Operational Limits:**
    - `PineconeVectorStore` enforces lazy initialization and default-deny network policy (`allow_live_api=False`, configuring `Pinecone(..., retry_config=RetryConfig(max_retries=0))` only upon explicit opt-in with valid `SecretStr` `pinecone_api_key`). Prior to data-plane operations, `pc.indexes.describe(name)` verifies index readiness, strict dense-vector schema (`dimension=384`, `metric="cosine"`, rejecting hybrid/multi-vector schemas), and safe HTTPS `host` before opening `pc.index(host=...)`; `revalidate_target_index()` and `delete_vectors(..., revalidate_index=True)` support re-verifying the index and refuse silent resolved-host switching (`VectorStoreError`). Note that `pinecone==10.3.0` `indexes.describe(name)` takes no per-call `timeout` argument and synchronous HTTP calls cannot be hard-cancelled mid-flight once dispatched; deadline checks guard client construction, describe/open steps, payload prep, pre-submission, post-response, and pre-return completion.
    - `prepare_vector_records()` requires `embedding_config.model_name` and `chunking_config.tokenizer_model_name` to match `Settings.embedding_model_name` in addition to `embedding_dimension=384`, `device="cpu"`, and `normalization="l2"`, because equal dimensionality and `cosine` metric alone do not establish embedding-space compatibility; `embedding_model_name`, `embedding_model_revision`, and `ingestion_fingerprint` are preserved in record metadata to support downstream retrieval checks and future model registry alignment.
    - `compute_ingestion_fingerprint()` hashes canonical JSON (`sort_keys=True`) encompassing provenance, source digest/size, parser/chunking/embedding configurations, ordered chunk metadata/text, and IEEE-754 big-endian float64 `ordered_vectors_digest` while omitting operational timestamps, paths, credentials, and operational `batch_size`. Deterministic vector IDs are strictly validated via `format_vector_id()` (`{document_id}__{full_64_char_fingerprint}__{chunk_index:05d}`, never truncating the fingerprint). Runtime differences altering numeric outputs conservatively yield a new fingerprint; fingerprint identity does not verify disk model integrity.
    - Deeply immutable `VectorRecord` contracts validate Pinecone metadata (`<= 40,960` JSON bytes, keys `<= 64` bytes, zero `None` or nested dicts, exact 53-bit representable integer bounds, exact chunk text without truncation). Uploading `text` and citation provenance stores corpus text on third-party managed Pinecone infrastructure.
    - Upserts run sequentially (`batch_size=50`, `<= 1,800,000` estimated compact JSON bytes under Pinecone's 2 MB cap) using `batch_size=None` per request and monotonic deadline clamping; multi-batch writes are not server-side atomic. `VectorOperationRecoveryDetail` preserves mutually disjoint `confirmed_vector_ids`, `uncertain_or_failed_vector_ids`, and `unattempted_vector_ids`, explicitly distinguishing `confirmed_rejection`, ambiguous submitted outcomes (`ambiguous_transport`, `ambiguous_response`), pre-submission expiry (`deadline_before_submit` with unsubmitted IDs in `unattempted_vector_ids`), `late_confirmed_deadline`, `post_confirmation_error`, and `auth_rejected`.
    - Bounded `verify_vectors_present()` splits fetches by count (`<= 50`) and conservative URI length (`<= 2048` bytes), polling up to `ingestion_verification_max_polls` (`5`) without sleeping after the final poll, checking deadlines immediately after fetches and before completion, and strictly comparing non-empty string `resp.namespace`, batch-scoped vector IDs (`vec.id`), exact metadata key sets and typed values, and float coordinates (`1e-4` tolerance). Fetch visibility confirms fetch readability/record contents and does not guarantee immediate query-index freshness; `delete_vectors()` supports explicit non-empty ID lists only (`delete_all=False`, `filter=None`) and reports deletion request acknowledgement rather than guaranteed immediate physical removal or absence before Phase 2H coordination. `upsert_prepared_vectors()`, `verify_ids_present()`, and `verify_vectors_absent()` support Phase 2H recovery and retirement without duplicating SDK logic or conflating ID existence or fetch absence with full vector verification or query-index freshness.
  - **Phase 2H Registry, Atomic Persistence, Locking & Pipeline Contracts:**
    - `IngestionRegistry` stores deeply immutable `IngestionRegistryState` (`MappingProxyType` entries) at `data/processed/ingestion_registry.json`, bound to one explicit `RegistryTargetScope` (`index_name`, `index_host`, `namespaces`, `embedding_model_name`, `embedding_model_revision`, `revision_verified`, `embedding_dimension`, `metric`, `device`, `normalization`, `fingerprint_schema_version`). Corrupted/duplicate-key/non-finite/oversized registries fail closed (`RegistryCorruptionError`) and are never silently replaced.
    - Same-directory exclusive temporary files (`O_CREAT | O_EXCL`), `flush()`, `os.fsync()`, and `os.replace()` preserve prior valid registry state on pre-replacement failures and distinguish pre-`os.replace` failures (`replaced_target=False`) from post-`os.replace` directory `fsync` errors (`replaced_target=True`, which immediately halt corpus remote mutations). On Windows, directory `fsync` is unsupported via standard descriptors, and local `os.replace` never creates a distributed transaction with Pinecone. Filesystem guards validate containment and reject symlinks, NTFS reparse points/junctions, special files, and unexpected multiple hard links under a trusted local directory assumption.
    - Single-writer locking (`data/processed/ingestion.lock`) uses non-blocking OS kernel advisory locks (`msvcrt.locking` on Windows; `fcntl.flock` on POSIX) plus crash-state metadata (`status="active"|"released"`), rejecting malformed locks, age-based auto-breaks, live-process overrides, and token-only overrides; stale-lock recovery requires explicit `clear_stale_lock(confirm_writer_quiescence=True)` while holding the OS lock. Advisory locks assume local filesystem semantics (not network SMB/NFS shares).
    - Transient staging (`data/processed/staging/{document_id}__{fingerprint}.staging.json`) persists exact `PreparedDocumentVectors` prior to `PENDING_UPSERT`, verifies accidental-corruption SHA-256 checksums + scope/fingerprint parity, remains on disk through `PENDING_UPSERT`, `UPSERTED_UNVERIFIED`, and `VERIFIED_PENDING_RETIRE`, and is removed only after `COMPLETED` is persisted. Staged chunk text/vectors are sensitive local data (`.gitignore` is not access control, POSIX `0600` does not set Windows ACLs, and `os.unlink` is not secure erasure).
    - `IngestionPipeline` enforces `allow_live_api=False` and `allow_download=False` defaults, strict reproducibility (`strict_reproducibility=True` prevents silently skipping unknown LlamaParse backend versions or unpinned models) + source revalidation + remote `verify_ids_present()` before returning `skipped_unchanged`, bounded recovery (`max_recovery_attempts=3` with probe-before-rewrite and explicit operator reset), re-verification of replacement records when resuming `VERIFIED_PENDING_RETIRE`, complete retirement ID preservation until mandatory `verify_vectors_absent()` succeeds, and immediate corpus abort on global safety errors (`RegistryCorruptionError`, `RegistryPersistenceError`, `IngestionLockError`, target mismatch, `VectorStoreAuthError`).

### 4.2 Pinecone Vector Store & Retrieval
- **Index Configuration:** `384`-dimensional `cosine` metric Serverless index (e.g., AWS `us-east-1`, after verifying current region availability and pricing prior to provisioning).
- **Namespace Partitioning:** Partitioned into `ns-kubernetes`, `ns-intel`, and `ns-networking`.
- **Single & Cross-Domain Search:** Supports single-namespace filtering as well as concurrent asynchronous multi-namespace queries (`asyncio.gather`) for cross-domain questions.
- **Query-Time Scoring & Configurability:** Both `retrieval_top_k` (default experimental setting: `15`) and `rerank_top_k` (default: `4`) are configurable. Vector similarity scores are computed and attached at query time.

### 4.3 FlashRank Reranking
- **Verified API:** Uses `from flashrank import Ranker, RerankRequest` and executes `ranker.rerank(RerankRequest(query=query, passages=passages))`.
- **Dual Score Preservation:** Preserves both the original `vector_similarity_score` (from Pinecone) and the cross-encoder `rerank_score` (from FlashRank) in chunk metadata.
- **Experimental Thresholds & Benchmarking:** The initial relevance threshold (`0.25`) is treated strictly as a configurable experimental parameter. Latency and memory consumption will be benchmarked directly on the target Windows CPU during Phase 5 rather than relying on assumed estimates.

### 4.4 NVIDIA NeMo Guardrails & Security Perimeter
- **Three-Tier Inspection:**
  1. **Input Rail:** Screens incoming user queries for direct prompt injection, jailbreak patterns, and off-topic scope violations.
  2. **Retrieval Rail (Untrusted Data):** Treats all retrieved chunks as untrusted data, scanning for indirect prompt injection instructions embedded inside documentation or examples prior to LLM context assembly.
  3. **Output Rail:** Validates factual grounding and checks for credential/secret leakage before releasing generated responses.
- **Networking Entity Preservation:** Custom whitelist actions preserve valid technical entities—IPv4/IPv6 addresses, CIDR notations (`10.0.0.0/8`), DNS examples (`8.8.8.8`), MAC addresses, ASNs, and kernel `sysctl` paths—preventing false-positive PII masking.
- **Honest Security Posture & Evaluation:** Guardrails act as defense-in-depth and do **not** guarantee immunity against novel jailbreaks. Guardrail efficacy is tested separately using dedicated adversarial (direct + indirect injection) and benign technical test sets to measure False Positive Rate (FPR) and False Negative Rate (FNR).
- **Windows Fallback Strategy:** If native Windows installation encounters C++ build bottlenecks (e.g., `annoy`), NeMo Guardrails will be isolated into a dedicated Python environment or containerized HTTP sidecar (`docker/Dockerfile.nemo`).

### 4.5 Portkey LLM Gateway
- **Centralized Entrypoint:** All application LLM calls (baseline, grading, rewriting, generation) route through `src/gateway/client.py`.
- **Retry & Timeout Separation:** Client SDK retries are disabled (`max_retries=0`) to avoid duplicate retry multiplication. Retries (bounded attempts with backoff) and client timeouts (`15s` default) are managed deterministically at the gateway/transport boundary.
- **Fallback Distinction:** Separates **model-level fallback** (e.g., `gpt-4o` -> `gpt-4o-mini` within OpenAI) from **provider-level fallback** (e.g., OpenAI -> secondary provider if configured).
- **Cache Strategy & Isolation:**
  - Begins strictly with **exact-match caching** (`mode: "simple"`).
  - **Semantic caching** remains disabled until exact-match correctness is validated and remains optional thereafter.
  - Cache isolation keys incorporate `model`, `prompt_version`, `corpus_version`, and relevant `context` hashes to prevent cross-version leakage.
  - Caching is **disabled by default** for guardrail decisions and controlled evaluation runs.

### 4.6 Observability & API Security
- **Observability:** Basic structured JSON logging (`src/logging.py`) is active from Phase 1. External telemetry via **Pydantic Logfire** (application/FastAPI telemetry) and **LangSmith** (LangGraph chain traces) is optional, correlated by a unique `request_id` (UUIDv4), redacts secrets/credentials prior to egress, and disables raw prompt/completion logging by default (`LOG_RAW_PROMPTS=false`).
- **API Security (FastAPI):**
  - `POST /api/v1/ingest` and `POST /api/v1/eval` are restricted to localhost or guarded by authentication tokens.
  - Enforces payload size bounds, IP-based rate limiting, request timeouts, and generic client error responses (suppressing internal stack traces).
  - Output buffering ensures unvalidated LLM tokens are never streamed directly to the client before output guardrails approve the payload.

---

## 5. Updated Implementation Roadmap

The roadmap strictly enforces sequential validation, baseline measurement before optimization, and isolated testing per phase.

```mermaid
flowchart TD
    P1["Phase 1: Environment & Dependency Verification\n(uv lock, settings validation, structured logger, Pytest)"]
    P2["Phase 2: Document Ingestion & Pinecone Indexing\n(10-20 docs, tokenizer verify, safe chunk replacement)"]
    P3["Phase 3: Baseline RAG & Minimal Portkey Gateway\n(Centralized client, exact-match cache, Condition A)"]
    P4["Phase 4: Golden Dataset & Baseline Measurements\n(Dev/Test splits, benchmark Condition A)"]
    P5["Phase 5: FlashRank Reranking\n(ranker.rerank, CPU benchmark, Condition B)"]
    P6["Phase 6: LangGraph Agentic Orchestration\n(Sufficiency vs Relevance, budgets, Condition C)"]
    P7["Phase 7: NeMo Guardrails & Gateway Hardening\n(Untrusted doc rail, FPR/FNR tests, fallback verification)"]
    P8["Phase 8: Observability & Comparative Evaluation\n(Logfire/LangSmith correlation, 3-way ablation report)"]
    P9["Phase 9: FastAPI Backend & Streamlit Frontend\n(Rate limits, buffered validation, citation UI)"]
    P10["Phase 10: Docker Packaging & Production Audit\n(Containers, security scan, final verification)"]

    P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8 --> P9 --> P10
```

---

## 6. Dependency Verification Strategy

Dependencies are managed strictly through `uv` inside the project-local Python 3.11.15 `.venv`.

- **Tooling & Groups:**
  - `[dependency-groups]`: Holds development, linting, formatting, and test tooling (`pytest`, `pytest-asyncio`, `pytest-mock`, `ruff`, `mypy`).
  - `[project.optional-dependencies]`: Isolates heavy or environment-sensitive runtime subsystems (`ingest`, `guardrails`, `observability`, `eval`, `api`, `frontend`).
- **Incremental Resolution:** Packages are added strictly when required by the active phase via `uv add`, locking versions deterministically in `uv.lock` and running via `uv run`.
- **Pre-Install Verification:** Official documentation and package metadata are checked prior to installation to verify Python 3.11 Windows wheel availability and API signatures.
- **No Global or System Side-Effects:** Packages are never installed globally, system MSYS Python is never used, and Windows registry/system configurations are never altered.

---

## 7. Phase-Specific Acceptance Criteria

| Phase | Milestone | Verifiable Acceptance Criteria |
| :--- | :--- | :--- |
| **Phase 1** | Environment & Core Harness | `uv run pytest` passes baseline unit tests; Pydantic `BaseSettings` validates config; `src/logging.py` outputs JSON logs with `request_id` and masks simulated credentials. |
| **Phase 2** | Ingestion & Indexing | Tokenizer `model_max_length` verified programmatically; 10–20 docs ingested with zero silent truncation; deterministic IDs generated; re-ingesting an updated doc verifies new chunks in Pinecone before deleting old chunks; zero duplicates on idempotent re-run. |
| **Phase 3** | Gateway & Baseline RAG | All LLM calls route via Portkey client with `max_retries=0` on SDK; exact-match cache triggers on identical isolated requests; Condition A (Baseline RAG) executes end-to-end returning query-time vector scores. |
| **Phase 4** | Dataset & Baseline Eval | `dev_questions.json` and `test_questions.json` created (answerable, unanswerable, ambiguous, cross-domain, adversarial); Condition A metrics recorded with caching disabled. |
| **Phase 5** | FlashRank Reranking | `ranker.rerank()` integrates cleanly preserving both vector similarity and rerank scores; actual CPU latency and RAM footprint benchmarked; Condition B metrics recorded on frozen test set. |
| **Phase 6** | LangGraph Orchestration | Relevance and sufficiency graded separately against `original_query`; retries capped at 2; deadlines and reserved budgets tested via failure/exhaustion mocks; citations verified against retrieved IDs; Condition C metrics recorded. |
| **Phase 7** | Guardrails & Hardening | Input, Retrieval (untrusted chunk), and Output rails operational (`config/guardrails/`, `src/guardrails/`); `PortkeyGatewayClient` supports self-hosted Portkey (`docker/docker-compose.portkey.yml`), bounded retries, exact-match cache, and free-tier fallback; `ObservabilityManager` integrates optional privacy-safe Logfire and LangSmith (disabled by default). |
| **Phase 8** | Telemetry & Ablation | `request_id` correlates local logs, Logfire, and LangSmith (with raw prompts disabled by default and external telemetry optional); complete 3-way ablation report published reporting all metrics honestly, including any negative results. |
| **Phase 9** | API & Frontend | FastAPI enforces payload bounds, rate limits, protected admin routes, and output validation prior to release; Streamlit renders answers with verifiable citation inspection and ablation charts. |
| **Phase 10** | Docker & Final Audit | `docker compose up --build` starts cleanly; zero secrets in repo; entire unit, integration (mocked/opt-in), and security test suite passes. |

---

## 8. Evaluation & Ablation Methodology

### 8.1 Controlled Ablation Study
All three system configurations are evaluated under frozen conditions (identical document corpus, identical generator model, consistent top-k/context budgets, and response caching **disabled**):
- **Condition A:** Baseline vector-search RAG (`system_a_baseline`, `BaselineRAGService`).
- **Condition B:** Baseline RAG + FlashRank reranking (`system_b_flashrank`, `FlashRankRAGService` + `FlashRankReranker` using `ms-marco-MiniLM-L-12-v2` with `reranker_candidate_top_k=10` -> `retrieval_top_k=5`).
- **Condition C:** FlashRank + LangGraph agentic retrieval (`system_c_agentic`, `AgenticRAGService` in `src/agent/graph.py` with `analyze_question -> retrieve_and_rerank -> assess_context -> rewrite_query | generate_answer | terminate_safe`, shared 30s deadline, shared 8-call budget, max 2 retries / 3 total attempts, and `recursion_limit=20`).

### 8.2 Metric Suite & Dataset Hygiene
- **Split Isolation:** The `dev_questions.json` split is used exclusively for prompt and threshold tuning; configurations are frozen prior to executing `test_questions.json`.
- **Recorded Metrics:** Faithfulness, Answer Relevancy, Context Precision, Context Recall, Citation Accuracy, Refusal Accuracy, Latency (P50/P95), and Cost per query.
- **Reporting Integrity:** No performance targets are presented as measured outcomes. Any regressions (e.g., higher latency/cost in Condition C or failure modes on specific question types) are reported transparently.
- **Separate Security Benchmark:** Security resilience is evaluated separately from RAG quality using dedicated adversarial injection payloads and benign networking technical queries to quantify FPR and FNR.

---

## 9. Cost Management Policy

- **Official Pricing Verification:** Prior to large-scale ingestion or evaluation runs, verify current official pricing and free-tier quotas for OpenAI, Portkey, Pinecone Serverless, and LlamaParse.
- **Call Multiplier Accounting:** Cost estimations explicitly account for multi-step agentic LLM invocations (classification, relevance grading, sufficiency evaluation, query rewriting, generation, grounding validation, and output rails) separately from single-turn baseline queries.
- **No Unverified Cache Assumptions:** Worst-case budget projections assume 0% cache hits during evaluation runs.
- **Soft vs. Hard Caps:** Application-level spending and token-budget settings (`DEV_MAX_DAILY_USD`, `MAX_LLM_CALLS_PER_QUERY`) serve as operational guardrails only and **do not guarantee** provider-side billing limits; hard billing caps must be configured directly in vendor billing dashboards.

---

## 10. Technical Risks & Mitigation Strategies

| Risk | Impact | Mitigation Strategy |
| :--- | :--- | :--- |
| **NeMo Guardrails Windows Dependency Conflicts** | High | Isolate into `[project.optional-dependencies]` (`guardrails`) or deploy via isolated Docker sidecar (`Dockerfile.nemo`); never alter Windows registry or global Python environments. |
| **Indirect Prompt Injection via Documentation** | Critical | Treat all retrieved vector chunks as untrusted data; enforce Retrieval Rail inspection and never execute instructions found within retrieved texts. |
| **Premature Termination vs. Hallucination** | High | Decouple relevance from sufficiency evaluated against `original_query`; validate citations against retrieved source IDs; return explicit `insufficient_context` responses rather than guessing. |
| **Budget Starvation Before Generation** | Medium | Reserve logical LLM calls and token budget explicitly for generation and grounding validation before allowing iterative query rewrites. |
| **Duplicate SDK & Gateway Retries** | Medium | Set client SDK `max_retries=0` and manage retries/timeouts centrally in Portkey, tracking transport retries separately from logical call budgets. |
| **Over-Aggressive PII Redaction on Network Docs** | Medium | Maintain explicit technical allowlists in guardrails for RFC 1918 subnets, public DNS IPs, MAC addresses, and kernel parameters. |
| **Orphaned Vectors on Document Updates** | Medium | Upsert and verify replacement chunks in Pinecone prior to deleting obsolete chunk IDs tracked in `data/registry.json`. |
| **Uncontrolled Evaluation & API Spend** | Medium | Require opt-in flags for paid integration tests, disable caching only during formal evaluation batches, enforce configurable budget guards, and set vendor-side hard caps. |

---

## 11. V2 Core Reliability Architecture

> [!NOTE]
> The V1 ablation measurements in [docs/BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) remain preserved under the V1 baseline. V2 implementation, M3 development benchmarking (`v2_dev_questions.json`), M4.1 frozen held-out benchmarking ([docs/BENCHMARK_RESULTS_V2.md](BENCHMARK_RESULTS_V2.md) and [data/evaluation/v2_held_out_summary.json](../data/evaluation/v2_held_out_summary.json)), M4.2 Docker validation ([docs/DEPLOYMENT_VALIDATION.md](DEPLOYMENT_VALIDATION.md)), and M4.3 offline testing/CI are complete. External integrations with partial or deferred verification (NeMo Colang runtime enforcement, Portkey live Gemini forwarding/caching/fallback, Intel PDF LlamaParse ingestion, cloud Logfire/LangSmith export, and remote GitHub Actions runs) are distinguished explicitly below.

1. **Configuration & Default Routing (`AGENTIC_FAST_INTENT_ROUTING_ENABLED=false`)**
   - System C defaults to `AGENTIC_FAST_INTENT_ROUTING_ENABLED=false` (three sequential LLM calls on a first-pass answer: `analyze_question`, `assess_context`, `generate_answer`).
   - When `AGENTIC_FAST_INTENT_ROUTING_ENABLED=true`, `evaluate_fast_intent_route` in `src/agent/intent_router.py` runs **after** input guardrails (`check_input`). Only clearly specific, single-clause, interrogative, unquoted in-domain queries with `>= 2` domain anchors bypass the classification LLM call (yielding a two-call first-pass path: `assess_context` + `generate_answer`). Any ambiguity, mixed-intent, multi-clause/quoted text, or adversarial signal falls back to the LLM classifier.
   - **Limitation:** Deterministic intent routing is conservative and English-centric; non-standard phrasing or novel domain terms fall back to the three-call path.

2. **Strict Context-Grader Evidence Selection**
   - `_node_assess_context` validates `relevant_chunk_ids` strictly against the current guardrail-approved `reranked_chunks` with no fallback to all chunks. Empty positive selections, unknown/quarantined IDs, and contradictory relevance/sufficiency flags are rejected and never routed to generation.
   - `_node_generate_answer` enforces a defense-in-depth precondition verifying that `reranked_chunks` IDs match `context_assessment.relevant_chunk_ids` as an exact set before calling `BaselineGenerator.generate`.

3. **Logical vs. Physical Attempt Budgets, Retries & Pooling**
   - `max_llm_calls_per_query` (default `8`) bounds logical agent LLM calls; `max_physical_attempts_per_query` (default `16`) bounds total physical HTTP transport attempts including retries and fallbacks. Pre-retrieval budget checks (`min_logical=2, min_physical=2`) prevent retrieval when no valid completion path remains.
   - `DirectGeminiGatewayClient` and `PortkeyGatewayClient` lazily initialize reusable HTTPX connection pools (`close()` releases owned clients while leaving caller-injected clients caller-owned).
   - Bounded exponential backoff retries only confirmed transient failures (`500`, `502`, `503`, `504`, transport connect/pool errors, and explicitly transient `429` rate limits). Authentication (`401`/`403`), quota-exhaustion or unknown-cause `429`, and ambiguous read timeouts are not retried. Cache hits do not replay historical token usage or physical attempt counts.

4. **Cooperative Deadlines vs. Hard Cancellation**
   - Deadlines (`request_timeout_seconds`, max `30s`) are enforced cooperatively at node boundaries, before gateway calls, and before retry backoffs (`GatewayTimeoutError`). In-flight synchronous HTTP requests are bounded by per-request transport timeouts rather than asynchronous thread/process hard-cancellation.

5. **Request-Scoped Telemetry & Token Accounting**
   - `ExecutionTelemetryTracker` (`src/telemetry.py`) uses `ContextVar` request-local tracking and produces shallowly immutable `ExecutionTelemetrySnapshot` records even on failed paths, distinguishing `raw_retrieved_chunks`, `reranked_chunks`, `guardrail_approved_chunks`, `selected_context_chunks` (`None` if unassessed vs. `()` if empty), `prepared_context_chunk_ids`, and `submitted_to_generation` (`None` when unknown).
   - `token_accounting_status` (`none`, `complete`, `partial`, `unknown`) and `llm_calls_unreported_possible` avoid fabricating zero tokens for missing or failed calls. Historical V1 evaluation records remain loadable with missing V2 fields preserved as `None`.

6. **Milestone 2 Security Consistency & Truthful Guardrail Engine (`src/guardrails/`)**
   - **Actual Execution Engine:** `GuardrailsService` executes local deterministic checks (`config/guardrails/actions.py`: `check_input_safety`, `check_retrieval_safety`, `check_output_safety`) with `engine="deterministic_actions"` by default (`GUARDRAILS_ENABLED=true`, `GUARDRAILS_USE_NEMO_RUNTIME=false`), adding **0 LLM calls** and sub-millisecond local regex latency.
   - **NeMo Runtime Technical Blocker & M4.2 Linux Findings:** In `nemoguardrails==0.25.0`, `Guardrails` (`IORails`) is not exposed (`hasattr(nemoguardrails, "IORails") == False`), and on Windows `LLMRails.__init__` hangs on `ProactorEventLoop` self-pipe creation. Inside Linux Docker (`docker-backend:latest`, `--network none`), `RailsConfig.from_path()` and `LLMRails` initialized cleanly, **but** a mocked `LLMRails.generate(FakeListLLM)` run on an injection prompt still returned `'Mocked NeMo response'` instead of blocking (Colang flows lack `bot refuse unsafe request`/`output` definitions and async system-action wiring). `GuardrailsService` does not instantiate `LLMRails`; `guardrails_use_nemo_runtime=True` validates `RailsConfig` only and truthfully reports `engine="deterministic_actions"`. Do not claim operational NeMo runtime protection; preserve the deterministic security boundary.
   - **Fail-Closed Policy:** Missing `nemoguardrails` package/config or runtime exceptions inside `check_input`, `check_retrieval`, or `check_output` raise `GuardrailEngineError` and record `guardrail_failed_stage` / `guardrail_failure_reason` in telemetry; unvalidated content is never silently allowed.
   - **Consistent Coverage Across Systems A, B, and C:** All three systems (`BaselineRAGService`, `FlashRankRAGService`, `AgenticRAGService`) enforce input guardrails before retrieval, retrieval guardrails before generation, and output guardrails before returning responses. Applying shared guardrails to Systems A and B changes their V2 behavior relative to frozen V1 benchmarks (`docs/BENCHMARK_RESULTS.md`).
   - **Known Limitations:** Deterministic pattern matching catches known jailbreak/injection/credential signatures without LLM cost, but does not provide comprehensive semantic prompt-injection protection against novel obfuscated attacks.

7. **Portkey Gateway Verification & Accounting Boundaries**
   - **Backends:** `direct_gemini` (`DirectGeminiGatewayClient`, default) calls Gemini's OpenAI-compatible endpoint directly; `portkey` (`PortkeyGatewayClient`) targets `PORTKEY_BASE_URL` (default `http://localhost:8787/v1`) with `api_key="self-hosted"`, `x-portkey-provider: google`, and `Authorization: Bearer <GEMINI_API_KEY>` without requiring a Portkey cloud account. `PORTKEY_VIRTUAL_KEY` and non-`google` providers are blocked when `DEV_MAX_DAILY_USD=0.0`.
   - **Verification Level:** `portkey_ai==2.3.4` SDK request/header construction, `max_retries=0` enforcement, response parsing, error classification, and client cleanup are verified offline via `httpx.MockTransport`. In M4.2, `portkeyai/gateway@sha256:552b53994ffe08149af5d0de9c3e810d85d9d14d7b4cac7c0ade8bc48787d26c` (`@portkey-ai/gateway@1.15.2`) was verified in an `--internal` Docker network against a local mock HTTP upstream (including forwarding, usage parsing, `401` secret redaction, and injected `PortkeyGatewayClient` compatibility). Default-transport Gemini forwarding, self-hosted caching (returned `DISABLED`), and `x-portkey-config` fallback (returned `400`) remain unverified/unsupported.
   - **Retry & Accounting Semantics:** `PortkeyGatewayClient` disables OpenAI SDK retries (`max_retries=0`) and manages bounded retries itself. `physical_attempts` counts client-side HTTP submissions and **does not** reflect independent upstream retries or caching executed inside a self-hosted Portkey server unless those features are disabled in Portkey configuration.

8. **Milestone 2 Observability & Tracing (`src/observability.py`)**
   - **Telemetry vs. Tracing:** `ExecutionTelemetryTracker` (`src/telemetry.py`) captures deterministic request-scoped state (`ExecutionTelemetrySnapshot`) for evaluation and partial failure recovery; `ObservabilityManager` (`src/observability.py`) projects sanitized root and child traces to structured logs, optional Logfire (`logfire==6.0.1`), and optional LangSmith (`langsmith==0.16.2` `RunTree`) without duplicating instrumentation or perturbing RAG logic.
   - **Trace Hierarchy & Correlation:** Systems A (`rag.system_a_baseline`), B (`rag.system_b_flashrank`), and C (`rag.agentic_rag`) reuse the active `structlog` `request_id` (`get_current_request_id()`) when bound (e.g., from FastAPI) and emit retrospective aggregate summary children (`input_guardrail_summary`, `intent_routing_summary`, `retrieval_summary`, `rerank_summary`, `retrieval_guardrail_summary`, `context_assessment_summary`, `query_rewrite_summary`, `generation_summary`, `output_guardrail_summary`, `gateway_summary` with `summary_mode="retrospective_aggregate"` and `reported_duration_ms`). Repeated retrieval/rewrite/retry attempts and query embedding vs. vector search are aggregated in `ExecutionTelemetrySnapshot` rather than emitted as separate per-attempt spans.
   - **Opt-In & Privacy Controls:** Both `LOGFIRE_ENABLED` and `LANGSMITH_ENABLED` default to `false` (zero external client initialization or network export). `OBSERVABILITY_CAPTURE_RAW_TEXT=false` enforces an explicit attribute allowlist (`_ALLOWED_TRACE_ATTRIBUTES`) plus defense-in-depth `redact_value`; raw exception messages are never attached to spans (`error_class` only). Even when `OBSERVABILITY_CAPTURE_RAW_TEXT=true`, credential keys are stripped and redacted.
   - **Failure Isolation:** Logfire and LangSmith span/run start and completion errors are caught and logged as `error_class` warnings; tracing failures never alter RAG outputs, mask application exceptions, or consume LLM budgets.
   - **Verification Level & Optional Live Check:** Offline SDK verification uses `logfire.configure(local=True, send_to_logfire=False, ...)` with OpenTelemetry `InMemorySpanExporter` and offline `RunTree` capture (`langsmith_sink`). Cloud Logfire/LangSmith export is **not** live-verified; optional live verification requires setting `LOGFIRE_ENABLED=true` + `LOGFIRE_TOKEN` or `LANGSMITH_ENABLED=true` + `LANGCHAIN_API_KEY` in `.env` and running a single synthetic `scripts/ask.py --live` request with explicit approval.

9. **API Protection, Rate Limiting & Concurrency (`src/api/`)**
   - **API Authentication (`API_AUTH_ENABLED`, `API_AUTH_KEY`):** Dedicated `SecretStr` application key validated in constant time (`hmac.compare_digest` via `X-API-Key` or `Authorization: Bearer`) on `POST /ask`. Disabled by default for local offline dev; **required** when `APP_ENV=production` or `allow_live_api=True`. `/health` and `/ready` remain minimal and secret-free. Streamlit forwards `RAG_API_KEY` server-side via `X-API-Key` without exposing credentials in browser URLs or UI history.
   - **Single-Process Rate Limiting (`SlidingWindowRateLimiter`):** Thread-safe monotonic sliding-window limiter enforcing `API_RATE_LIMIT_GLOBAL_RPM=30` and `API_RATE_LIMIT_CLIENT_RPM=12` (bounded `max_clients=1024`, hashed client keys, ignoring `X-Forwarded-For`), returning HTTP `429` + `Retry-After` before retrieval/LLM work. Does **not** coordinate across multiple workers/replicas and does **not** guarantee upstream Gemini RPM/TPM/daily quota compliance (one RAG request can trigger multiple provider attempts).
   - **Concurrency & Payload Bounds:** `ConcurrencyAdmissionGate` (`API_MAX_CONCURRENT_EXECUTIONS=2`) rejects excess concurrent `/ask` requests immediately with HTTP `503` (no unbounded waiting queue) and releases slots in `finally:` after synchronous work finishes. Streaming body inspection enforces `API_MAX_REQUEST_BYTES=32768` (`HTTP 413`) without trusting `Content-Length`, and `AskRequest` validates retrieval bounds (`per_namespace_top_k >= candidate_top_k >= top_k`).
   - **Shared Resource Synchronization:** `HuggingFaceFastTokenizer`, `SentenceTransformerEmbedder`, and `FlashRankReranker` synchronize lazy initialization and CPU inference with narrowly scoped `threading.Lock`s (respecting remaining request deadlines in `FlashRankReranker`), while never holding locks during external network calls. `docker/docker-compose.yml` binds ports to `127.0.0.1` by default.
   - **Deferred Live/Infrastructure Verification:** Genuine NeMo `LLMRails`/`IORails` execution, self-hosted Portkey container startup and image digest pinning, live Gemini routing through Portkey, upstream Portkey retry accounting, optional cloud trace delivery, bounded cloud exporter behavior, and Docker deployment validation remain deferred outside the offline sandbox.


10. **Milestone 3: Hybrid Dense & Lexical Retrieval (`src/retrieval/lexical.py`, `src/retrieval/fusion.py`, `src/retrieval/retriever.py`)**
    - **Opt-In Strategy (`RETRIEVAL_STRATEGY=dense` default):** Dense MiniLM/Pinecone retrieval remains the default across Systems A, B, and C until controlled development-set evaluation justifies changing it. Setting `RETRIEVAL_STRATEGY=hybrid` selects `HybridRetriever` via `build_retriever()` while preserving System A (retrieval -> generation), System B (retrieval -> FlashRank -> generation), and System C (LangGraph agentic loop) distinctions and zero extra LLM calls.
    - **Local Okapi BM25 (`LocalBM25Index`):** Indexes the same canonical chunks using `k1=1.5`, `b=0.75`, and deterministic technical tokenization (`[a-z0-9]+(?:[._:/-][a-z0-9]+)*` plus `/`, `-`, `_`, `:` sub-token emission; dotted decimals kept intact; ASCII-centric, no stemming/synonyms). Precomputes inverted postings at construction/load time for thread-safe read-only concurrent queries, rejects duplicate `vector_id`s, skips zero-score chunks, and bounds query length (`256` tokens).
    - **Index Lifecycle & Consistency (`scripts/build_lexical_index.py`):** Reconstructs canonical chunks from `data/raw/` + `data/corpus_manifest.json` verified read-only against `data/processed/ingestion_registry.json` (`994` chunks across the `9` local `COMPLETED` documents; the `3` LlamaParse Intel PDFs are not in the active registry and have no local parsed snapshots). Persists strictly as validated JSON (`data/processed/lexical_index.json`, no `pickle`, path-containment checked) with `schema_version`, `tokenizer_version`, `corpus_fingerprint`, `chunking_fingerprint`, and `index_fingerprint` verification to reject stale or malformed artifacts.
    - **Reciprocal Rank Fusion (`reciprocal_rank_fusion`):** Computes `RRF(d) = sum(1 / (k + rank(d)))` using 1-based ranks (`RRF_K=60` initial default), deduplicates by `vector_id`, detects conflicting provenance metadata (`HybridFusionError`), breaks ties deterministically (`(-rrf_score, min_rank, vector_id)`), and records `score_type="rrf"` so RRF scores are never misrepresented as cosine similarity.
    - **Failure & Fallback Behavior:** Missing, stale, or malformed lexical index artifacts trigger an explicit `executed_strategy="dense_fallback"` (`score_type="cosine"`, sanitized `fallback_reason`) rather than silently reporting `"hybrid"`. Dense/deadline failures still raise `VectorQueryError`.
    - **Offline Experiment Methodology (`scripts/compare_retrieval_dev.py`):** Compares local exact cosine similarity (MiniLM), BM25-only (diagnostic), and Hybrid RRF on `data/evaluation/dev_questions.json` only (never held-out `test_questions.json`), explicitly distinguishing local exact cosine from live Pinecone retrieval.
    - **Resource Usage & Limitations:** Single-process in-memory postings suitable for small corpora (~1K chunks); no distributed lexical index, stemming, or synonym expansion.

11. **Milestone 3: Candidate Budget & Overlap-Aware Context Optimization (`src/baseline/context.py`, `src/api/app.py`)**
    - **Candidate Pool vs. Final Context Size:** `HybridRetriever.retrieve()` fetches `min(per_namespace_top_k, max(top_k, lexical_candidate_top_k))` dense candidates before RRF fusion so dense and lexical pools are comparable (slicing to `top_k` on `dense_fallback`). When `CONTEXT_SELECTION_STRATEGY=overlap_aware` (opt-in; `ranked` remains default), Systems A, B, and C inspect `CONTEXT_CANDIDATE_POOL_TOP_K=10` (or `reranker_candidate_top_k`) approved candidates after retrieval/reranking/guardrails before selecting up to `top_k` and `max_context_chars`.
    - **Overlap-Aware Selection Algorithm (`select_context_chunks`):** Preserves rank #1, then for each subsequent candidate with valid provenance `(document_id, content_hash_sha256, segment_index, char_start < char_end)` computes the fraction of its span covered by previously selected compatible spans. Candidates with `overlap_ratio >= CONTEXT_OVERLAP_THRESHOLD` (`0.65` default) are excluded as redundant (`excluded_redundant_chunk_ids`), allowing non-redundant lower-ranked guardrail-approved chunks to backfill without ever reintroducing quarantined chunks, merging chunks, comparing across different documents/revisions/segments, or overriding System C's grader-selected `relevant_chunk_ids`.
    - **Lexical Index Lifecycle & Lock Deadlines:** `create_app()` warms `application.state.lexical_index` once at startup when `RETRIEVAL_STRATEGY=hybrid` (falling back explicitly on `LexicalIndexError`) and passes it into `build_retriever()` per request. `HybridRetriever._get_lexical_index(deadline=...)` bounds lock waits by remaining request deadline (`TimeoutError` -> `VectorQueryError(stage="deadline")`).
    - **Agentic Aggregation Semantics:** Across repeated System C retrieval attempts, `ExecutionTelemetrySnapshot` sums `retrieval_latency_ms`, `rerank_latency_ms`, and `context_selection_latency_ms`, accumulates `excluded_redundant_chunk_ids` uniquely, and records the latest retrieval attempt's strategy/candidate counts.

12. **Milestone 3: V2 Evaluation Datasets, Quota Safeguards & Batch Aggregation (`src/evaluation/`, `scripts/evaluate.py`)**
    - **Versioned Datasets (`schema_version="2.0"`, `dataset_version`):** Preserves V1 `dev_questions.json` (`15`) and `test_questions.json` (`30`) unchanged while supporting `v2_dev_questions.json` (`30` questions: `8` factual, `6` conceptual, `6` multi_doc, `3` ambiguous, `4` insufficient_context, `3` off_topic) and the 45-question post-freeze `V2_HELD_OUT_PROTOCOL.md`.
    - **Validation & Isolation:** `verify_dataset_evidence()` verifies raw SHA-256 hashes and exact `utf8_lf_normalized_half_open` offsets; `validate_category_distribution()` enforces exact category counts; `find_semantic_near_duplicates()` provides an embedding-similarity review signal without auto-discarding valid shared technical terminology.
    - **Dry-Run Quota Accounting & Batch Aggregation:** `scripts/evaluate.py` forces `portkey_cache_enabled=False`, warms the lexical index once for `--retrieval-strategy hybrid`, estimates both logical generation calls and physical provider attempts (including retries and capped semantic calls) plus minimum runtime at `eval_requests_per_minute`, and `aggregate_evaluation_batches()` combines non-overlapping `EvaluationRunResult` batches by recomputing metrics from underlying records after verifying matching `system_id`, `split`, `dataset_sha256`, and `config_snapshot`.

13. **Milestone 3 Preflight: Physical Request Pacing (`src/gateway/pacing.py`, `src/gateway/client.py`, `src/evaluation/`)**
    - **Transport-Boundary Pacing:** During evaluation (`scripts/evaluate.py`), a single process-local `RequestPacer` (`eval_requests_per_minute=12.0`, `min_interval=5.0s`) is shared across the generation gateway (`build_gateway_client(..., request_pacer=shared_pacer)`) and semantic evaluation (`BudgetedEvalGateway(..., pacer=shared_pacer)`). Every outbound provider submission—including System C multi-step calls (classification, context grading, rewriting, generation), retries, eligible model fallbacks, and semantic eval calls—acquires a pacing slot right before transport. Cache hits and local budget/deadline/auth rejections never consume pacing slots. Normal API/CLI traffic uses `request_pacer=None`.
    - **Deadline & Completion Trade-Off:** `RequestPacer.wait_for_slot(deadline=...)` checks remaining deadline before sleeping, raises `GatewayTimeoutError(failure_stage="deadline")` if the wait would exceed `deadline`, and rechecks after sleeping. Because pacing waits consume part of `request_timeout_seconds` (`30s` default), multi-call agentic questions paced at `12 RPM` (`5s` per physical attempt) have less remaining budget for downstream calls/rewrites, which can increase deadline-induced `timeout_error` rates compared to unthrottled execution.
    - **Latency Accounting:** `pacing_latency_ms` is recorded separately from provider response latency and retry backoff. `QuestionEvaluationRecord` and `OperationalMetricsSummary` report both actual end-to-end `total_latency_ms` and `adjusted_latency_ms_excl_pacing` (`max(0, total_latency_ms - pacing_latency_ms)`), explicitly labeled as an **adjusted estimate** rather than measured unthrottled production latency.
    - **Process-Local Limitation:** `RequestPacer` coordinates requests only within a single Python process; evaluation configurations must be run sequentially (not concurrently) and cannot account for external processes sharing the same provider project.

14. **V2 Post-Pilot Agentic Retrieval & Assessment Reliability (`src/agent/graph.py`, `src/agent/prompts.py`, `src/gateway/client.py`)**
    - **Multi-Attempt Retrieval vs. Selection State Separation:** `AgentGraphState.reranked_chunks` preserves the pre-assessment cumulative reranked, retrieval-guardrail-approved, and context-selected pool (`top_k`) across retrieval attempts (`accumulated_candidates` -> rerank -> guardrail -> `select_context_chunks`), while `AgentGraphState.selected_chunks` holds only the chunks explicitly approved by `_node_assess_context` (reset to `()` on each new retrieval attempt). `AgenticRAGResult.retrieved_chunk_records` exports `reranked_chunks` (matching System B's stage for `retrieved_evidence_*`), while `_node_generate_answer` validates and consumes only `selected_chunks` (driving `supplied_evidence_*` and `citations`).
    - **Domain-vs.-Answerability Triage:** `_ANALYSIS_SYSTEM_PROMPT` classifies technical Kubernetes, networking, protocol, and networking-hardware questions as `in_domain` without assuming corpus coverage, leaving corpus answerability to retrieval and context assessment.
    - **Compact Alias Mapping & Bounded Assessment Budget:** `build_context_assessment_messages` uses short `C1..Cn` aliases mapped back to exact `vector_id`s in `_node_assess_context` (rejecting unknown, stale, or quarantined IDs). `_node_assess_context` reserves `min(8.0s, 0.3 * total_budget)` for generation, caps each assessment HTTP attempt at `min(10.0s, assessment_budget)` and `min(256, llm_max_output_tokens)`, and enforces `max_retries_override=1` (at most 1 retry on explicitly retryable failures regardless of `portkey_max_retries`; ambiguous read timeouts remain non-retryable, and generation never runs on unapproved context).
    - **Runtime Hard Cap vs. CLI Upper-Bound Estimate:** Runtime `max_physical_attempts_per_query=16` remains the hard gateway cap per query. In `scripts/evaluate.py`, System C planning estimates `per_q_phys_cap = min(max_physical_attempts_per_query, max_llm_calls_per_query * (1 + portkey_max_retries) + (1 + max_retrieval_retries if portkey_max_retries == 0 else 0))`, giving `11` physical requests/question (`66` for 6 pilot questions) when `portkey_max_retries=0`.

15. **Milestone 3 Benchmark Consolidation & Frozen M4 Configurations (`data/evaluation/V2_EXPERIMENT_PLAN.md`)**
    - **Milestone Status vs. Targets (`d707676c7a9823a43cd03418e9a0153af4669fb3`, `v2_dev_questions.json`, `n=30`):** M3 implementation and full dev-set evaluation are complete, with unmet targets documented transparently: execution success (`>=95%`) was unmet by all systems (`A: 80.0%`, `B1: 86.7%`, `C2: 63.3%`); strict behavior accuracy (`>=80%`) was unmet by all systems (`A: 0.6000`, `B1: 0.7333`, `C2: 0.6000`); completed mean latency (`<=6s`) and mean logical LLM calls (`<=2`) were met by `A` (`4948.50 ms`, `1.00`) and `B1` (`4896.62 ms`, `1.00`) and unmet by `C2` (`11955.53 ms`, `2.13`). `DEV_MAX_DAILY_USD=0` was enforced app-side (actual provider billing is a separate verification).
    - **Failure & Telemetry Caveats:** Failures include submitted-request `GatewayTimeoutError`s, provider `GatewayError`s, and one local `assess_context` generation-reserve rejection (`dev-v2-018` in `C2`, `failed_stage_latency_ms=0.0 ms`). Missing `pacing_latency_ms` (`A: 14`, `B1: 10`, `C2: 9`) exceeds failed + first-question counts in A/B1 and is not assumed to be zero pacing; semantic evaluation was disabled, and deterministic metrics do not independently establish semantic answer correctness.
    - **Frozen M4 Evaluation Set:** `B1` is the preferred deployment candidate based on dev results (not a proven production winner); `A`, `B1`, and `C2` are frozen at `d707676c7a9823a43cd03418e9a0153af4669fb3` for M4 held-out evaluation. V1 benchmark results and historical artifacts remain preserved.

16. **Milestone 4.2: Hardened Docker Deployment & Offline Integration Validation (`docs/DEPLOYMENT_VALIDATION.md`)**
    - **Container Hardening (`docker/`):** Pinned `uv==0.11.9` (`--no-cache`), removed `--extra eval` from backend runtime, enforced non-root `appuser` (`10001`) with `HOME=/tmp` and targeted directory ownership (reducing backend image size from `4,629,133,202` bytes to `2,439,629,267` bytes; frontend `2,405,922,400` bytes), switched to direct `/app/.venv/bin/...` entrypoints, added stdlib `/ready` and `/_stcore/health` `HEALTHCHECK`s, mounted host MiniLM/FlashRank/`data/processed`/`evaluation_runs` read-only with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and pinned Portkey to `portkeyai/gateway@sha256:552b53994ffe08149af5d0de9c3e810d85d9d14d7b4cac7c0ade8bc48787d26c`.
    - **Measured Offline Results:** Backend warm-up `31.15 s` (`--network none`), idle memory `545.9 MiB` (backend) + `55.34 MiB` (frontend) + `46.7 MiB` (Portkey, separate test) = `~647.94 MiB` estimated three-service idle total, `/health`/`/ready`/`/_stcore/health` HTTP `200`, `401`/`422` offline auth checks, and Streamlit `AppTest` (`60s` timeout, `0` exceptions).
    - **Deferred Items:** Normal Compose `.env` startup, live browser DOM rendering, live containerized `/ask`, live Portkey-to-Gemini forwarding, hybrid retrieval initialization in Docker, concurrent load memory, true NeMo Colang enforcement, and pinning `python:3.11-slim` by digest remain unverified.

17. **Milestones 4.1, 4.3 & M5 Completion Summary (`docs/BENCHMARK_RESULTS_V2.md`, `.github/workflows/ci.yml`)**
    - **Held-Out Benchmark Complete (`6c3f67c0561b8114b1080277254c17caebef9f59`):** All `45` held-out questions (`v2_test_questions.json`, SHA-256 `258e485c9ef069006a5fd5a246da9ae2219cc2447049c5760e23233dc8d9b644`) were executed across Systems `A`, `B`, and `C` (`agentic_fast_intent_routing_enabled=true` in frozen `C2`), consolidated cleanly, and evaluated semantically across `8` batches (`67/135` eligible records, `178` generation logical calls, `573` semantic logical calls, `751` combined logical calls). System `B` (`77.78%` completion, `66.67%` binary accuracy, `12.333 s` completed P95 latency) achieved the strongest practical reliability-quality trade-off under `12.0 RPM` / `30 s` constraints; System `C` achieved the highest strict accuracy (`64.44%`) and observed RAGAS means (`0.9657` faithfulness) alongside `15/45` failures (`13` timeouts, `12` at `assess_context`). Sanitized evidence is preserved in [data/evaluation/v2_held_out_summary.json](../data/evaluation/v2_held_out_summary.json).
    - **Offline Integration Suite & CI (`.github/workflows/ci.yml`):** Local offline regression passed (`445 passed, 1 skipped, 3 deselected, 2 warnings`), covering non-factory FastAPI startup/offline rejection, service wiring, request-scoped gateway cleanup, observability redaction, and Streamlit `AppTest`. Remote GitHub Actions execution remains unverified until branch push.
    - **Integration Verification Boundaries:** Implemented and locally/offline-verified subsystems (`deterministic_actions`, `DirectGeminiGatewayClient`, `HybridRetriever` local BM25, `ExecutionTelemetryTracker`, `ObservabilityManager` OTel `InMemorySpanExporter`, FastAPI protection/Streamlit `AppTest`) are distinguished from unverified integrations (Colang runtime blocking, Portkey live Gemini forwarding/caching/fallback, Intel PDF LlamaParse ingestion, cloud Logfire/LangSmith export). V2 is a completed portfolio project, not a production-ready deployment.
