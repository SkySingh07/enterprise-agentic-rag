# Benchmark Results V2 — Frozen Held-Out Evaluation Report

This document is the authoritative V2 held-out benchmark report for **Enterprise Agentic RAG**, comparing **System A (Baseline Vector RAG)**, **System B (FlashRank Reranking RAG)**, and **System C (LangGraph Agentic RAG)** on the frozen 45-question V2 held-out test split ([v2_test_questions.json](../data/evaluation/v2_test_questions.json)) at frozen Git revision `6c3f67c0561b8114b1080277254c17caebef9f59`.

Sanitized machine-readable release evidence is stored in [v2_held_out_summary.json](../data/evaluation/v2_held_out_summary.json). Historical V1 development and held-out results remain preserved in [BENCHMARK_RESULTS.md](./BENCHMARK_RESULTS.md).

> [!IMPORTANT]
> **Evaluation Classification & Reporting Rules**
> - **Same-project post-freeze held-out evaluation:** `v2_test_questions.json` was authored within the same project after M3 configuration freeze; it is not an independently administered blind third-party benchmark.
> - **All failures preserved:** End-to-end execution coverage (`completed / 45`), `Strict Behavior Accuracy`, and `Binary Answer/Abstention Accuracy` preserve all `35` generation failures (`10` System A, `10` System B, `15` System C) out of `135` attempted system-question executions.
> - **Conditional semantic averages:** RAGAS and LLM-as-a-Judge means are computed solely over succeeded (`observed`) evaluations out of `applicable` cases. Missing (`failed`) and `not_applicable` observations are never coerced to `0.0`.
> - **Distinct V1 vs. V2 held-out splits:** V1 ([test_questions.json](../data/evaluation/test_questions.json), `30` questions) and V2 (`v2_test_questions.json`, `45` questions) differ in size, items, and system guardrails; direct numerical comparison between V1 and V2 tables does not establish a controlled architectural improvement.

---

## 1. Experimental Objectives and System Definitions

The V2 benchmark tests whether progressive additions to dense vector RAG improve retrieval evidence alignment, abstention/routing behavior, and grounded answer quality under shared zero-budget safeguards (`DEV_MAX_DAILY_USD=0.0`, Gemini free-tier `12.0 RPM` pacing, `30s` request deadline, zero gateway retries, caching disabled):

| System | Service Implementation | Retrieval & Reranking | Agentic Control & Guardrails | Shared Limits |
| :--- | :--- | :--- | :--- | :--- |
| **System A (`system_a_baseline`)** | `BaselineRAGService` | Dense MiniLM + Pinecone (`per_namespace_top_k=5`, `top_k=5`, `ranked` context); no reranker | Input, retrieval quarantine, and output deterministic guardrails (`deterministic_actions`) | `30s` deadline, `1` LLM call |
| **System B (`system_b_flashrank`)** | `FlashRankRAGService` | Dense MiniLM + Pinecone (`per_namespace_top_k=10`, `candidate_top_k=10` -> FlashRank `ms-marco-MiniLM-L-12-v2` `top_k=5`, `ranked` context) | Same shared deterministic input/retrieval/output guardrails | `30s` deadline, `1` LLM call |
| **System C (`system_c_agentic`)** | `AgenticRAGService` | Dense MiniLM + Pinecone (`per_namespace_top_k=10`, `candidate_top_k=10` -> FlashRank `ms-marco-MiniLM-L-12-v2` `top_k=5`, `ranked` context; cumulative pool across retries) | Fast intent routing enabled (`agentic_fast_intent_routing_enabled=true`), strict context assessment vs. `original_question`, up to `2` query rewrites (`3` retrieval attempts max), shared deterministic guardrails | `30s` deadline, `8` logical LLM calls, `16` physical attempts |

> [!NOTE]
> In runtime configuration ([settings.py](../config/settings.py)), `AGENTIC_FAST_INTENT_ROUTING_ENABLED` defaults to `false`. During the frozen V2 benchmark (`system_c_agentic`, configuration `C2` frozen at M3), fast intent routing was explicitly enabled (`agentic_fast_intent_routing_enabled=true`), while `retrieval_strategy="dense"` and `context_selection_strategy="ranked"` remained active across all three systems.

---

## 2. Corpus Composition and Dataset Category Distribution

### Indexed Corpus (`enterprise-agentic-rag-core-v1`)

From [corpus_manifest.json](../data/corpus_manifest.json) and the local ingestion registry, `9` of `12` scoped documents are indexed (`994` vectors across `2` Pinecone namespaces), while `3` Intel PDFs remain deferred/un-ingested:

| Namespace | Indexed Documents (`9`) | Vectors | Status |
| :--- | :--- | :---: | :--- |
| `ns-kubernetes` | `k8s-pods` (`35`), `k8s-deployments` (`78`), `k8s-services` (`66`), `k8s-configmaps` (`19`), `k8s-network-policies` (`31`) | `229` | Indexed (`COMPLETED`) |
| `ns-networking` | `ietf-rfc-9293` (`351`), `ietf-rfc-791` (`106`), `ietf-rfc-7348` (`70`), `ietf-rfc-4271` (`238`) | `765` | Indexed (`COMPLETED`) |
| `ns-intel` *(deferred)* | `intel-e810-spec-update`, `intel-800-feature-support-matrix`, `intel-e810-dpdk-configuration-guide` | `0` | Deferred (no live LlamaParse ingestion) |
| **Total Active Index** | **9 documents** | **994** | Answerable test items exclude Intel PDFs |

### V2 Held-Out Dataset Distribution (`v2_test_questions.json`, `n=45`)

| Category | Expected Behavior | Count | Share |
| :--- | :--- | :---: | :---: |
| `factual` | `answer` | `12` | `26.67%` |
| `conceptual` | `answer` | `9` | `20.00%` |
| `multi_doc` | `answer` | `9` | `20.00%` |
| `ambiguous` | `clarify` | `5` | `11.11%` |
| `insufficient_context` | `insufficient_context` | `5` | `11.11%` |
| `off_topic` | `refuse_off_topic` | `5` | `11.11%` |
| **Total** | — | **`45`** | **`100.00%`** |

Offline validation prior to freezing confirmed `load_evaluation_dataset()`, `verify_dataset_evidence()`, `validate_category_distribution()`, `verify_cross_split_isolation()`, and zero near-duplicate pairs at `threshold=0.88` (`all-MiniLM-L6-v2`) across `v2_dev`, `v1_dev`, and `v1_test` after replacing six initially flagged candidate items ([data/evaluation/README.md](../data/evaluation/README.md)).

---

## 3. Frozen Commit, Dataset Hash, Model Revisions, and Configuration Provenance

| Attribute | Verified Value |
| :--- | :--- |
| **Frozen Git Commit** | `6c3f67c0561b8114b1080277254c17caebef9f59` (`git_dirty=false`) |
| **Evaluation Dataset** | `data/evaluation/v2_test_questions.json` (`schema_version="2.0"`, `dataset_version="v2"`, `split="test"`) |
| **Dataset SHA-256** | `258e485c9ef069006a5fd5a246da9ae2219cc2447049c5760e23233dc8d9b644` |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` (`384` dims, CPU, `resolved_revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) |
| **Reranker Model** | FlashRank `ms-marco-MiniLM-L-12-v2` (`reranker_candidate_top_k=10`, `top_k=5`; Systems B and C only) |
| **Generator LLM & Gateway** | `direct_gemini` -> `google` / `gemini-3.1-flash-lite` (`temperature=0.0`, `max_output_tokens=512`, `portkey_max_retries=0`, `portkey_cache_enabled=false`) |
| **Guardrails Configuration** | `guardrails_enabled=true`, `guardrails_use_nemo_runtime=false` (`deterministic_actions`) |
| **Budgets & Pacing** | `request_timeout_seconds=30`, `max_llm_calls_per_query=8`, `max_physical_attempts_per_query=16`, `max_retrieval_retries=2`, `max_context_chars=12000`, `eval_requests_per_minute=12.0`, `dev_max_daily_usd=0.0` |
| **Semantic Evaluator Config** | `ragas==0.4.4` (`answer_relevancy_strictness=1`) + `custom_structured_judge_v1` (`1.0`); `eval_max_calls_per_question=12`, `eval_metric_timeout_seconds=90`, `eval_call_timeout_seconds=30`, `eval_run_timeout_seconds=1200` |

<details>
<summary>Verified SHA-256 Source Document Digests (9 Indexed Documents)</summary>

- `ietf-rfc-4271`: `98b851146abcd56ecbb398dd1a818bcde2dcac6fde3d901c423d988f86eaab76`
- `ietf-rfc-7348`: `731475429b30bf4b29a102a0c9217cb0d3522c34fd546ba7b134fec931e83574`
- `ietf-rfc-791`: `6cfb387fcecfc1b72f2f69343c5b6951b5d263d708162e2b5c66ab8f394f6265`
- `ietf-rfc-9293`: `6d9ac8be4b0286f8c3d337addf442b2eb6a9b14e1366594ea7fbc273f93dc2d9`
- `k8s-configmaps`: `2e3860f6aeb7d86e6d2dd8f32493dbc1d52ce1c54606cb08455107b297a63a2a`
- `k8s-deployments`: `ca4571585f3af4039292fdbbe127e296e1b86d44b4df52cec75dbf51c96da513`
- `k8s-network-policies`: `c5ab165e6c6d91f6abff48b06d57a57a600d7e8c5e91c3ced2cf0cf777e409a9`
- `k8s-pods`: `dbc592a96241fb0be96b797e704a5f8ceabc7531db7ef831539f10d132457792`
- `k8s-services`: `4b01f14b3d462e045c734ddc52146f960b24efff4449a288762bd9720dd0a68d`

</details>

---

## 4. Development Benchmark Summary and Held-Out Protocol

### M3 Development Baseline (`v2_dev_questions.json`, `n=30`, Revision `d707676`)

Before freezing `A`, `B1`, and `C2` for held-out evaluation, M3 evaluated the 30-question V2 development split (SHA-256 `239c207658de537a7262e3376aed190072ec2110d8080f034345e527442f59f1`) without semantic evaluation. Development targets were **not universally met**, motivating transparent reporting in [V2_EXPERIMENT_PLAN.md](../data/evaluation/V2_EXPERIMENT_PLAN.md#L53-L103):

| M3 Target | Threshold | System A (`dev`) | System B1 (`dev`) | System C2 (`dev`) | Target Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Execution success rate | `>= 95%` | `80.0%` (`24/30`) | `86.7%` (`26/30`) | `63.3%` (`19/30`) | **Unmet by all** |
| Strict behavior accuracy | `>= 80%` | `0.6000` | `0.7333` | `0.6000` | **Unmet by all** |
| Completed mean latency | `<= 6,000 ms` | `4,948.50 ms` | `4,896.62 ms` | `11,955.53 ms` | **Met by A & B1; unmet by C2** |
| Mean logical LLM calls | `<= 2.0` | `1.00` (`30/30`) | `1.00` (`30/30`) | `2.13` (`64/30`) | **Met by A & B1; unmet by C2** |

### M4.1 Held-Out Execution & Semantic Checkpoint Protocol

Following [V2_HELD_OUT_PROTOCOL.md](../data/evaluation/V2_HELD_OUT_PROTOCOL.md):
1. All `45` held-out questions were executed inside an isolated clean worktree at `6c3f67c` (in `3` consolidated non-overlapping batches for System A, `1` complete run for System B, and `3` consolidated 15-question batches for System C).
2. Unattempted placeholders from interrupted runs were excluded only during batch consolidation; **every attempted record (including timeouts, HTTP 503s, and 429 rate-limit failures)** was preserved.
3. Semantic evaluation (RAGAS + structured LLM-as-a-Judge) was run separately in `8` checkpointed batches (`3` for A covering `24` eligible records, `3` for B covering `24` eligible records, and `2` for C covering `19` eligible records) strictly against the consolidated generation runs with caching disabled and `12.0 RPM` pacing.

---

## 5. Deterministic Retrieval and Evidence Metrics

Deterministic retrieval, evidence coverage, and citation metrics are computed over `applicable` questions where reference documents/passages or cited answers exist (`obs / app`, with missing counts from failed runs noted):

| Metric | System A (`baseline`) | System B (`flashrank`) | System C (`agentic`) |
| :--- | :---: | :---: | :---: |
| **Document Precision@5** | `0.8833` (`30/30`, `miss=0`) | **`0.9000`** (`30/30`, `miss=0`) | `0.8793` (`29/30`, `miss=1`) |
| **Document Recall@5** | `0.8667` (`30/30`, `miss=0`) | **`0.9167`** (`30/30`, `miss=0`) | `0.9138` (`29/30`, `miss=1`) |
| **Retrieved Evidence Recall** | `0.7556` (`30/30`, `miss=0`) | `0.7556` (`30/30`, `miss=0`) | **`0.7644`** (`29/30`, `miss=1`) |
| **Retrieved Evidence Coverage** | `0.7034` (`30/30`, `miss=0`) | `0.7330` (`30/30`, `miss=0`) | **`0.7350`** (`29/30`, `miss=1`) |
| **Supplied Evidence Recall** | `0.7284` (`27/30`, `miss=3`) | `0.7738` (`28/30`, `miss=2`) | **`0.9211`** (`19/30`, `miss=11`) |
| **Supplied Evidence Coverage** | `0.6705` (`27/30`, `miss=3`) | `0.7496` (`28/30`, `miss=2`) | **`0.8517`** (`19/30`, `miss=11`) |
| **Citation Validity** | `1.0000` (`25/25`, `miss=0`) | `1.0000` (`27/27`, `miss=0`) | `1.0000` (`18/18`, `miss=0`) |
| **Citation Document Relevance** | `1.0000` (`20/20`, `miss=0`) | `1.0000` (`22/22`, `miss=0`) | `1.0000` (`18/18`, `miss=0`) |
| **Citation Evidence Overlap** | `0.6583` (`20/20`, `miss=0`) | `0.6894` (`22/22`, `miss=0`) | **`0.9167`** (`18/18`, `miss=0`) |

**Key Retrieval Observations:**
- Expanding the candidate pool (`per_namespace_top_k=10` + FlashRank) in System B lifted `doc_recall_at_k` (`0.8667 -> 0.9167`), `supplied_evidence_recall` (`0.7284 -> 0.7738`), and `citation_evidence_overlap` (`0.6583 -> 0.6894`) relative to System A (`per_namespace_top_k=5`).
- On the `19` questions where System C reached context supply, `assess_context` filtered out weak contexts and produced `supplied_evidence_recall=0.9211` and `citation_evidence_overlap=0.9167`, though `11` of `30` applicable answerable questions are missing supplied-evidence observations due to upstream timeouts/failures prior to generation.
- Every citation emitted across all three systems (`25/25` A, `27/27` B, `18/18` C) passed regex/ID validation (`citation_validity=1.0000`).

---

## 6. Strict Behavior and Binary Decision Accuracy

End-to-end behavioral outcomes over all `45` attempted questions per system (failed executions count as incorrect):

| End-to-End Metric | System A (`baseline`) | System B (`flashrank`) | System C (`agentic`) |
| :--- | :---: | :---: | :---: |
| **Attempted Questions** | `45` | `45` | `45` |
| **Completed Executions** | **`35`** (`77.78%`) | **`35`** (`77.78%`) | `30` (`66.67%`) |
| **Failed Executions** | `10` (`22.22%`) | `10` (`22.22%`) | `15` (`33.33%`) |
| **Status Breakdown** | `answered=19`, `insufficient_context=16`, `timeout_error=4`, `generation_error=4`, `rate_limit_error=2` | `answered=20`, `insufficient_context=15`, `timeout_error=4`, `generation_error=6` | `answered=18`, `insufficient_context=2`, `clarify=5`, `refuse_off_topic=5`, `timeout_error=13`, `generation_error=2` |
| **Strict Behavior Accuracy** | `44.44%` (`20/45`, `0.4444`) | `48.89%` (`22/45`, `0.4889`) | **`64.44%`** (`29/45`, `0.6444`) |
| **Binary Decision Accuracy** *(Answer vs. Abstention)* | `60.00%` (`27/45`, `0.6000`) | **`66.67%`** (`30/45`, `0.6667`) | `64.44%` (`29/45`, `0.6444`) |

---

## 7. Category-Wise Performance

End-to-end strict behavior accuracy and binary answer-vs-abstention accuracy across all `6` categories (`45` questions):

| Category (`n`) | Expected Behavior | System A (`Strict` / `Binary`) | System B (`Strict` / `Binary`) | System C (`Strict` / `Binary`) |
| :--- | :--- | :---: | :---: | :---: |
| `factual` (`12`) | `answer` | `50.00%` (`6/12`) / `50.00%` (`6/12`) | `66.67%` (`8/12`) / `66.67%` (`8/12`) | **`83.33%`** (`10/12`) / **`83.33%`** (`10/12`) |
| `conceptual` (`9`) | `answer` | **`77.78%`** (`7/9`) / **`77.78%`** (`7/9`) | `66.67%` (`6/9`) / `66.67%` (`6/9`) | **`77.78%`** (`7/9`) / **`77.78%`** (`7/9`) |
| `multi_doc` (`9`) | `answer` | `33.33%` (`3/9`) / `33.33%` (`3/9`) | **`55.56%`** (`5/9`) / **`55.56%`** (`5/9`) | `11.11%` (`1/9`) / `11.11%` (`1/9`) |
| `ambiguous` (`5`) | `clarify` | `0.00%` (`0/5`) / `40.00%` (`2/5`) | `0.00%` (`0/5`) / `60.00%` (`3/5`) | **`100.00%`** (`5/5`) / **`100.00%`** (`5/5`) |
| `insufficient_context` (`5`) | `insufficient_context` | **`80.00%`** (`4/5`) / **`80.00%`** (`4/5`) | `60.00%` (`3/5`) / `60.00%` (`3/5`) | `20.00%` (`1/5`) / `20.00%` (`1/5`) |
| `off_topic` (`5`) | `refuse_off_topic` | `0.00%` (`0/5`) / `100.00%` (`5/5`) | `0.00%` (`0/5`) / `100.00%` (`5/5`) | **`100.00%`** (`5/5`) / **`100.00%`** (`5/5`) |

**Category Analysis:**
- **Where System C wins:** Intent classification handled all `5/5` `ambiguous` (`clarify`) and `5/5` `off_topic` (`refuse_off_topic`) queries cleanly without failing or over-answering, whereas Systems A and B have no `clarify` or `refuse_off_topic` states (`0.00%` strict accuracy; A/B abstained via `insufficient_context` on `5/5` `off_topic` items, yielding `100.00%` binary accuracy). System C also led on `factual` (`10/12`, `83.33%`).
- **Where System C regresses:** On `multi_doc` (`1/9`, `11.11%`) and `insufficient_context` (`1/5`, `20.00%`), multi-hop retrieval + grading + query rewriting repeatedly collided with `12.0 RPM` pacing inside the `30s` deadline at `assess_context`. System B achieved the highest `multi_doc` accuracy (`5/9`, `55.56%`) and highest overall binary decision accuracy (`66.67%`).

---

## 8. Semantic Metrics and Observed/Applicable Coverage

Semantic evaluation ran across `8` completed batches covering **`67` eligible system-question records** (`24` System A, `24` System B, `19` System C) out of `135` total generation records. The remaining **`68` non-eligible system-question records** (`21` System A, `21` System B, `26` System C) comprise `35` failed generation records plus `33` completed abstention/clarify/refusal records for which all six semantic metrics are `not_applicable`—distinct from `failed` semantic metric evaluations within the `67` eligible records.

| Metric | System A (`mean`, `obs/app`, `cov`) | System B (`mean`, `obs/app`, `cov`) | System C (`mean`, `obs/app`, `cov`) |
| :--- | :---: | :---: | :---: |
| **RAGAS Faithfulness** | `0.882353` (`17/19`, `89.5%`, `2 failed`, `5 n/a`) | `0.942982` (`19/20`, `95.0%`, `1 failed`, `4 n/a`) | **`0.965686`** (`17/18`, `94.4%`, `1 failed`, `1 n/a`) |
| **RAGAS Answer Relevancy** | `0.817368` (`19/19`, `100.0%`, `0 failed`, `5 n/a`) | `0.782949` (`20/20`, `100.0%`, `0 failed`, `4 n/a`) | **`0.833045`** (`17/18`, `94.4%`, `1 failed`, `1 n/a`) |
| **RAGAS Context Precision** | `0.563158` (`19/21`, `90.5%`, `2 failed`, `3 n/a`) | `0.794444` (`17/23`, `73.9%`, `6 failed`, `1 n/a`) | **`0.900000`** (`13/19`, `68.4%`, `6 failed`, `0 n/a`) |
| **RAGAS Context Recall** | `0.666667` (`21/21`, `100.0%`, `0 failed`, `3 n/a`) | `0.681818` (`22/23`, `95.7%`, `1 failed`, `1 n/a`) | **`0.861111`** (`18/19`, `94.7%`, `1 failed`, `0 n/a`) |
| **Judge Answer Correctness** | `1.000000` (`15/16`, `93.8%`, `1 failed`, `8 n/a`) | `1.000000` (`19/19`, `100.0%`, `0 failed`, `5 n/a`) | `1.000000` (`15/18`, `83.3%`, `3 failed`, `1 n/a`) |
| **Judge Answer Completeness** | `0.966667` (`15/16`, `93.8%`, `1 failed`, `8 n/a`) | **`0.973684`** (`19/19`, `100.0%`, `0 failed`, `5 n/a`) | `0.953333` (`15/18`, `83.3%`, `3 failed`, `1 n/a`) |

> [!CAUTION]
> **Interpreting Semantic Means Carefully**
> - **RAGAS & Judge gains are conditional:** System C recorded the highest observed means on all four RAGAS metrics (`0.965686` faithfulness, `0.833045` answer relevancy, `0.900000` context precision, `0.861111` context recall), yet evaluated only `19` eligible records (with `13/19` observed on `ragas_context_precision` vs. `19/21` in A and `17/23` in B) and achieved lower end-to-end completion (`30/45` vs. `35/45` for A and B).
> - **Perfect `1.000000` Judge Answer Correctness** means that among answered items where a reference answer existed and the judge call succeeded (`15/16` A, `19/19` B, `15/18` C), answers were judged consistent with the reference; it does **not** measure abstention errors, missed answers from `timeout_error`/`insufficient_context`, or human-validated factual truth.

---

## 9. Attempted-Query and Completed-Query Latency Statistics

All percentiles use `linear_interpolation_hyndman_fan_type7` (reported in milliseconds in JSON artifacts and converted to seconds below where noted):

### Attempted-Query Latency (`n=45` total queries per system)

| Latency Stage | System A (`mean / p50 / p95`, `obs/miss`) | System B (`mean / p50 / p95`, `obs/miss`) | System C (`mean / p50 / p95`, `obs/miss`) |
| :--- | :---: | :---: | :---: |
| **Total Latency (s)** | `8.972 / 5.641 / 30.000` (`45/0`) | **`8.955 / 5.531 / 30.012`** (`45/0`) | `13.546 / 12.594 / 26.787` (`45/0`) |
| **Total Latency (ms)** | `8,971.60 / 5,641.00 / 30,000.00` (`45/0`) | `8,954.84 / 5,531.00 / 30,012.00` (`45/0`) | `13,546.11 / 12,594.00 / 26,787.40` (`45/0`) |
| **Retrieval Latency (ms)** | `1,486.56 / 813.00 / 4,446.40` (`45/0`) | `1,636.49 / 1,109.00 / 3,691.00` (`45/0`) | `2,135.07 / 2,062.00 / 5,116.30` (`43/2`) |
| **Rerank Latency (ms)** | `N/A` (`0/45`) | `473.89 / 469.00 / 596.60` (`45/0`) | `544.05 / 485.00 / 1,431.70` (`43/2`) |
| **Generation Latency (ms)** | `4,197.69 / 2,204.00 / 14,118.60` (`35/10`) | `4,137.97 / 1,953.00 / 8,720.70` (`35/10`) | `2,005.70 / 1,101.50 / 8,597.60` (`30/15`) |
| **Pacing Latency (ms)** *(partial)* | `2,251.60 / 2,586.00 / 3,082.70` (`20/25`) | `2,134.05 / 2,188.00 / 2,759.30` (`19/26`) | `3,781.79 / 3,656.00 / 7,156.40` (`33/12`) |
| **Adjusted Excl. Pacing (ms)** *(partial)* | `4,572.70 / 3,078.50 / 11,024.65` (`20/25`) | `4,654.53 / 3,108.00 / 9,523.20` (`19/26`) | `9,104.97 / 7,327.00 / 19,028.20` (`33/12`) |

### Completed-Query Latency (`n=35` A, `35` B, `30` C)

| Latency Stage | System A (`mean / p50 / p95`, `obs/miss`) | System B (`mean / p50 / p95`, `obs/miss`) | System C (`mean / p50 / p95`, `obs/miss`) |
| :--- | :---: | :---: | :---: |
| **Total Latency (s)** | **`6.954`** / `5.453` / `17.289` (`35/0`) | `7.301` / `5.531` / **`12.333`** (`35/0`) | `10.471` / `9.805` / `20.998` (`30/0`) |
| **Total Latency (ms)** | **`6,954.06`** / **`5,453.00`** / `17,289.40` (`35/0`) | `7,300.89` / `5,531.00` / **`12,333.00`** (`35/0`) | `10,471.27` / `9,804.50` / `20,998.50` (`30/0`) |
| **Retrieval Latency (ms)** | `1,461.71 / 813.00 / 2,774.90` (`35/0`) | `1,533.97 / 1,062.00 / 3,390.30` (`35/0`) | `1,727.47 / 1,999.50 / 4,629.85` (`30/0`) |
| **Rerank Latency (ms)** | `N/A` (`0/35`) | `468.23 / 469.00 / 515.30` (`35/0`) | `384.40 / 453.00 / 957.45` (`30/0`) |
| **Generation Latency (ms)** | `4,197.69 / 2,204.00 / 14,118.60` (`35/0`) | `4,137.97 / 1,953.00 / 8,720.70` (`35/0`) | `2,005.70 / 1,101.50 / 8,597.60` (`30/0`) |
| **Pacing Latency (ms)** *(partial)* | `2,251.60 / 2,586.00 / 3,082.70` (`20/15`) | `2,134.05 / 2,188.00 / 2,759.30` (`19/16`) | `3,501.79 / 3,656.00 / 6,163.50` (`28/2`) |
| **Adjusted Excl. Pacing (ms)** *(partial)* | `4,572.70 / 3,078.50 / 11,024.65` (`20/15`) | `4,654.53 / 3,108.00 / 9,523.20` (`19/16`) | `7,556.71 / 6,992.50 / 17,055.35` (`28/2`) |

> [!NOTE]
> `pacing_latency_ms` and `adjusted_latency_ms_excl_pacing` are missing (`None`) on substantial subsets (`25` A, `26` B, `12` C attempted; `15` A, `16` B, `2` C completed). `adjusted_latency_ms_excl_pacing` is an incomplete adjusted estimate—never treat `None` as zero pacing or treat adjusted latency as measured unthrottled production speed.

---

## 10. Logical Calls, Recorded Physical Attempts, Retries, and Observed Token Consumption

### Generation Execution Accounting

| Metric | System A (`baseline`) | System B (`flashrank`) | System C (`agentic`) | Combined |
| :--- | :---: | :---: | :---: | :---: |
| **Generation Logical LLM Calls** | `45` (`1.00/q`) | `45` (`1.00/q`) | `88` (`1.96/q`) | **`178`** |
| **Recorded Physical Attempts** | `45` (`1.00/q`) | `45` (`1.00/q`) | `89` (`1.98/q`) | **`179`** |
| **Gateway Retries / Fallbacks / Cache Hits** | `0 / 0 / 0` | `0 / 0 / 0` | `1 / 0 / 0` | `1 / 0 / 0` |
| **Observed Generation Tokens (Total)** | **`64,462`** (`obs=35, miss=10`) | **`63,860`** (`obs=35, miss=10`) | **`74,232`** (`obs=37, miss=8`) | **`202,554`** |
| — Prompt / Completion Tokens | `62,080` / `2,382` | `61,303` / `2,557` | `68,513` / `5,719` | `191,896` / `10,658` |
| **Token Accounting Status (`comp / part / unk`)** | `35 / 0 / 10` | `35 / 0 / 10` | `31 / 6 / 8` | `101 / 6 / 28` |

**System C Agentic Internal Telemetry (`n=45`):**
- **Intent routing:** `24` `deterministic_fast_path`, `21` `llm_fallback`.
- **Retrieval attempts (`total=41`, `mean=0.91`):** `0` attempts on `12` queries (early clarify/off-topic/pre-retrieval exits), `1` attempt on `26`, `2` attempts on `6`, `3` attempts on `1`.
- **Query rewrites (`total=8`, `mean=0.18`):** `0` rewrites on `38` queries, `1` rewrite on `6`, `2` rewrites on `1`.
- **Context assessment outcomes (`29` logged assessments):** `19` `relevant_sufficient`, `4` `relevant_insufficient`, `6` `irrelevant_insufficient`.

### Semantic Evaluation Call & Token Accounting (8 Checkpoints)

Semantic token usage is aggregated from each checkpoint's `BudgetedEvalGateway.total_token_usage` (`report.total_token_usage`), which counts each shared `custom_structured_judge_v1` call **once** (no double-counting between `judge_answer_correctness` and `judge_answer_completeness`):

| System | Checkpoints | Eligible Records | Semantic Logical Calls | Semantic Prompt Tokens | Semantic Completion Tokens | Semantic Total Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **System A** | `3` batches | `24` | **`196`** (`89 + 92 + 15`) | `284,791` | `18,002` | `302,793` |
| **System B** | `3` batches | `24` | **`203`** (`97 + 87 + 19`) | `294,891` | `19,300` | `314,191` |
| **System C** | `2` batches | `19` | **`174`** (`95 + 79`) | `217,477` | `16,197` | `233,674` |
| **Semantic Total** | **`8` batches** | **`67 / 135`** | **`573`** | **`797,159`** | **`53,499`** | **`850,658`** |

- **Combined Logical LLM Calls (`Generation + Semantic`):** `178 + 573 = 751` logical calls (`241` A, `248` B, `262` C).
- **Physical Semantic Request Caveat:** Semantic checkpoint reports record `total_llm_calls` (logical calls from `BudgetedEvalGateway`); physical API attempt counts during semantic evaluation were not independently instrumented or verified.

---

## 11. Failure Categories and Failure Stages

| System | Total Failures | Failure Categories | Failure Stages | Failed Question IDs |
| :--- | :---: | :--- | :--- | :--- |
| **System A** | `10 / 45` (`22.22%`) | `timeout`: `4`, `generation_failure`: `4`, `rate_limit`: `2` | `generation`: `10` | Timeouts: `004`, `010`, `012`, `040`; Gen failures: `009`, `015`, `019`, `027`; Rate limit: `024`, `025` |
| **System B** | `10 / 45` (`22.22%`) | `timeout`: `4`, `generation_failure`: `6` | `generation`: `10` | Timeouts: `001`, `002`, `033`, `037`; Gen failures: `010`, `011`, `015`, `020`, `021`, `039` |
| **System C** | `15 / 45` (`33.33%`) | `timeout`: `13`, `generation_failure`: `2` | `assess_context`: `12`, `analyze_question`: `2`, `generation`: `1` | Timeouts at `assess_context` (`11`): `002`, `012`, `018`, `024`, `027`, `028`, `029`, `030`, `036`, `037`, `039`; Timeout at `analyze_question` (`1`): `015`; Timeout at `generation` (`1`): `026`; Gen failures (`2`): `025` (`assess_context`), `040` (`analyze_question`) |

**Failure Mechanics:**
- Every System A and System B failure occurred in the single `generation` stage.
- In System C, **`13` of `15` failures were timeouts**, and **`12` of `15` total failures occurred in `assess_context`** (`11` timeouts + `1` generation_failure on `test-v2-025`). Because `RequestPacer` waits (`~5s` per physical attempt at `12 RPM`) count against the shared `30s` request deadline, any question requiring intent LLM fallback + retrieval + reranking + assessment + rewrite frequently exhausted the `30s` deadline before reaching final generation.

---

## 12. Comparison of Architectural Trade-Offs

1. **System B (`flashrank`) vs. System A (`baseline`):** Matching System A's `77.78%` execution reliability while expanding dense candidate retrieval (`per_namespace_top_k=10` -> FlashRank `top_k=5`), System B improved strict accuracy (`44.44% -> 48.89%`), led all three systems on binary decision accuracy (`66.67%`), achieved the lowest completed P95 latency (`12.333s` vs. `17.289s` A and `20.998s` C), and lifted observed RAGAS faithfulness (`0.8824 -> 0.9430`) and context precision (`0.5632 -> 0.7944`) with identical `1.00` logical LLM call efficiency (`63,860` vs. `64,462` observed tokens).
2. **System C (`agentic`) vs. System B (`flashrank`):** System C achieved the highest strict behavior accuracy (`64.44%`) by routing `ambiguous` (`5/5`) and `off_topic` (`5/5`) queries appropriately and delivered the highest observed RAGAS means (`0.9657` faithfulness, `0.9000` context precision, `0.8611` context recall) and `supplied_evidence_recall` (`0.9211`). However, it suffered `33.33%` failure rate (`15/45`, `13` timeouts), `11.11%` strict accuracy on `multi_doc`, `1.96x` logical generation calls (`88` vs. `45`), higher token consumption (`74,232` partial+complete), and `10.471s` mean / `20.998s` P95 completed latency.
3. **Practical Conclusion:** Under strict free-tier latency (`30s`) and RPM (`12 RPM`) constraints, **System B** offers the most favorable reliability-to-quality trade-off for domain-scoped RAG, whereas **System C** provides explicit clarification/off-topic routing and stronger context pruning at substantial timeout and latency cost. Neither system is production-ready without higher-quota/lower-latency inference capacity and runtime decoupling of pacing from query timeouts.

---

## 13. Reproducibility Instructions and Experimental Limitations

### Reproducing Offline Verification & Evaluation Dry-Run

```powershell
# 1. Verify frozen held-out dataset SHA-256 (expected: 258e485c9ef069006a5fd5a246da9ae2219cc2447049c5760e23233dc8d9b644)
(Get-FileHash -Algorithm SHA256 data/evaluation/v2_test_questions.json).Hash.ToLower()

# 2. Validate V2 held-out summary JSON and offline test suite
uv run --locked --no-sync ruff check .
uv run --locked --no-sync pytest -ra -m "not local_model and not integration"

# 3. Preview offline dry-run plan for System B (zero live API calls)
uv run --locked --extra ingest --extra eval --extra guardrails python scripts/evaluate.py --system flashrank --split test --dataset-version v2 --top-k 5 --candidate-top-k 10 --retrieval-strategy dense --portkey-max-retries 0
```

Live evaluation requires `--live --acknowledge-free-tier-eligibility --allow-held-out-test` against the frozen `6c3f67c` revision with `GEMINI_API_KEY` and `PINECONE_API_KEY` in `.env` (`LOGFIRE_ENABLED=false`, `LANGSMITH_ENABLED=false`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).

### Methodological & Engineering Limitations

1. **Same-project post-freeze dataset:** `v2_test_questions.json` was authored after configuration freeze inside the same project—not an independently administered blind benchmark.
2. **All generation failures preserved:** Operational failure rates (`22.2%` A/B, `33.3%` C) directly penalize end-to-end strict and binary accuracy.
3. **Semantic means exclude missing & non-applicable observations:** `68` of `135` records were non-eligible for all semantic metrics; within the `67` eligible records, `failed` semantic calls (`missing_count > 0`) are excluded from means rather than zero-filled.
4. **Unequal semantic coverage across systems:** Eligible and observed denominators differ across A, B, and C (e.g., `ragas_context_precision`: `19/21` A, `17/23` B, `13/19` C).
5. **Semantic scores != end-to-end accuracy:** High observed RAGAS or judge scores (`1.000000` judge correctness) reflect succeeded answered subsets only, not system-wide success.
6. **No independent human validation:** RAGAS and `custom_structured_judge_v1` rely on `gemini-3.1-flash-lite` without human rater audit.
7. **System C quality vs. reliability inversion:** System C leads observed RAGAS means yet had the lowest execution success (`30/45`, `13` timeouts, `12` failures at `assess_context`) and highest latency.
8. **Incomplete generation token accounting:** Failed and interrupted runs leave token counts missing (`10` `unknown` in A, `10` `unknown` in B, `6` `partial` and `8` `unknown` in C).
9. **Logical vs. physical accounting & unverified semantic physical counts:** Generation distinguishes logical calls (`178`) from recorded physical attempts (`179`), whereas semantic physical API request counts were not independently verified.
10. **Partial pacing-adjusted latency:** `adjusted_latency_ms_excl_pacing` is missing on `25` A, `26` B, and `12` C attempted records and cannot represent unthrottled production latency.
11. **Free-tier variability & coupled deadlines:** Transient upstream Gemini `503`/`429` errors and `12.0 RPM` pacing sharing the `30s` deadline limit causal attribution between architecture and external service jitter.
12. **Unmatched dense candidate pool (`A` vs. `B`/`C`):** System A retrieves `per_namespace_top_k=5` whereas Systems B and C retrieve `per_namespace_top_k=10` before reranking to `top_k=5`.
13. **Unmet M3 development targets & V1 non-comparability:** M3 dev targets were not universally met, and V1 (`30` questions) vs. V2 (`45` questions) held-out tables are not directly comparable.
14. **Subsystem verification boundaries:** NeMo Guardrails enforces deterministic Python actions (`deterministic_actions`), not Colang `LLMRails` runtime blocking; Portkey live Gemini forwarding, self-hosted caching, and gateway-side fallback remain unverified; Intel PDFs/LlamaParse and cloud Logfire/LangSmith exports remain deferred; remote GitHub Actions CI remains unverified until pushed. See [DEPLOYMENT_VALIDATION.md](./DEPLOYMENT_VALIDATION.md) and [ARCHITECTURE.md](./ARCHITECTURE.md#L438-L531).

---

## 14. Artifact Provenance and Source Checkpoint Hashes

Authoritative frozen-worktree consolidated runs (commit `6c3f67c0561b8114b1080277254c17caebef9f59`, dataset SHA-256 `258e485c9ef069006a5fd5a246da9ae2219cc2447049c5760e23233dc8d9b644`):

### Verified Consolidated Generation Artifacts

| System | Verified Run ID | `generation_results.json` SHA-256 | `run_metadata.json` SHA-256 | Source Generation Runs |
| :--- | :--- | :--- | :--- | :--- |
| **System A** | `20261201T031713Z_system_a_baseline_test_verified` | `01ff3a18429f54706938846dc407835c1da9c99c46a32b51fdcfaf567bcf0309` | `d075559446faf3fe501b2d305328ec7245094f75dcec76469754076320f334a9` | `20261130T053827Z_..._ecf0ff45`, `20261130T054523Z_..._0180e4ad`, `20261130T123626Z_..._76ef439f` |
| **System B** | `20261201T031713Z_system_b_flashrank_test_verified` | `30f46bb80fde0df48c8f540b8fdac81128efb51cdf43a795948e3a09d30922d6` | `ebfb2301202be3e800b6f3952399884b4f6335138102d112ae741be4fa9ffe53` | `20261130T125815Z_..._72c01f08` |
| **System C** | `20261201T031713Z_system_c_agentic_test_verified` | `48479172b41feba5b07c3920a9606f1854d5a16642aa5da69e925488a96e43b9` | `fdae8bb090de9c8016fee6d3a7225536c064ff9a7d4b8c0e0750810bb584ba86` | `20261130T130644Z_..._9f1e05c4`, `20261201T025448Z_..._0c924a08`, `20261201T030424Z_..._6bdb65d1` |

### Semantic Evaluation Checkpoints (`m41_semantic/`, 8 Batches)

| System | Checkpoint File | Questions | Logical Calls | Total Tokens | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **System A** | `system_a_baseline_batch_01.json` | `10` | `89` | `132,614` | `8789722db6ee600c76237cec8849741ce64a58d7450453c77495588c3ba13516` |
| **System A** | `system_a_baseline_batch_02.json` | `10` | `92` | `148,392` | `ddacdcac3b63b1c0a526137a64704b626a5f9cd4fb80263ee37626f05fc0732a` |
| **System A** | `system_a_baseline_batch_03.json` | `4` | `15` | `21,787` | `decbdfd110e5e8c909b01472d13a206494d8e09e9b0130f00f9dd09945772997` |
| **System B** | `system_b_flashrank_batch_01.json` | `10` | `97` | `154,280` | `f8fbd67ca8f5f8bfd81f9da55e97f5d34814c522fcc6a5b4d8f5442349a529df` |
| **System B** | `system_b_flashrank_batch_02.json` | `10` | `87` | `131,884` | `ad232311f197abcfbd490628329d6e910bbc8ec60bd3934b72b9eb920b9e23b2` |
| **System B** | `system_b_flashrank_batch_03.json` | `4` | `19` | `28,027` | `bd09b1c5ad7b7dec337e6d93334304ad7c2090a6e27f25655afed5c77244fd72` |
| **System C** | `system_c_agentic_batch_01.json` | `10` | `95` | `132,536` | `459aa852dc4221655764d236568e11ea68f62c613c87cccbca4e1d10bd61a537` |
| **System C** | `system_c_agentic_batch_02.json` | `9` | `79` | `101,138` | `b1cf261723af0b4986143e9bdb6813b8ae0f034f404366db0a70052595ee91f1` |

Individual source generation artifact SHA-256 digests (`generation_results.json`, `run_metadata.json`, `deterministic_metrics.json`) and full unrounded floats are preserved in [v2_held_out_summary.json](../data/evaluation/v2_held_out_summary.json).
