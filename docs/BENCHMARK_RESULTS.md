# Benchmark Results — Development & Held-Out Evaluation

This document records the observed offline-aggregated benchmark results for **System A (Baseline Vector RAG)**, **System B (FlashRank Reranking RAG)**, and **System C (LangGraph Agentic RAG)** across both the **15-question development set** and the **30-question held-out test set**.

> [!IMPORTANT]
> **Methodology Note (Conditional vs. End-to-End Metrics)**
> - **End-to-end metrics** (`Strict Behavior Accuracy`, `Binary Answer/Abstention Accuracy`, `Completed / Failed` counts) are computed over **all attempted questions** (`15` for dev, `30` for held-out). Transient API failures (`generation_failure` / `timeout`) count against end-to-end accuracy.
> - **Conditional quality metrics** (retrieval precision/recall, evidence coverage, citation overlap, RAGAS, and LLM-as-a-judge) are computed over **observed / applicable questions** (`obs / applicable`). Missing semantic scores (`None`, e.g., due to judge/RAGAS API timeouts or `503` errors) are **never** converted to `0.0`.
> - **Held-out aggregation** was performed directly over the **30 individual question-level records** per system (3 batches of 10 questions each), never by averaging batch-level averages.

---

## 1. Datasets & Run Provenance

| Dataset Split | File | Questions | SHA-256 |
| :--- | :--- | :---: | :--- |
| Development (`dev`) | [dev_questions.json](file:///c:/Users/HP/Projects/enterprise-agentic-rag/data/evaluation/dev_questions.json) | 15 | `cbbca6584bc10537c008395df4f8be03ca7a5ea43f49e99e68542a0cd523cf39` |
| Held-Out (`test`) | [test_questions.json](file:///c:/Users/HP/Projects/enterprise-agentic-rag/data/evaluation/test_questions.json) | 30 | `9e30dbae40290f0b49e8f09c6120e9012adc86d964f155375c41de7ba41b0625` |

### Held-Out Run IDs (3 Batches × 10 Questions per System)

All 9 held-out runs executed on Git commit `8e444c8` (`dirty=False`) with generator model `gemini-3.1-flash-lite`, `top_k=5`, and `candidate_top_k=10` (`reranker_top_n=10` for Systems B and C), covering all 30 unique held-out questions per system (`attempted=30`, `unattempted=0`):

- **System A (Baseline)**:
  - `20261128T143715Z_system_a_baseline_test_17672505`
  - `20261128T144722Z_system_a_baseline_test_3911bb3b`
  - `20261128T145007Z_system_a_baseline_test_88710d69`
- **System B (FlashRank)**:
  - `20261129T081328Z_system_b_flashrank_test_989aa5ab`
  - `20261129T082859Z_system_b_flashrank_test_9a51cf79`
  - `20261129T083252Z_system_b_flashrank_test_59024674`
- **System C (Agentic)**:
  - `20261129T084044Z_system_c_agentic_test_dc192356`
  - `20261129T085119Z_system_c_agentic_test_29b6823e`
  - `20261129T085439Z_system_c_agentic_test_5f09c8ef`

### Matched Development Run IDs (15 Questions per System)

- **System A (Baseline, matched `candidate_top_k=10`, `top_k=5`)**: `20261128T105415Z_system_a_baseline_dev_d0871224`
- **System B (FlashRank, `candidate_top_k=10`, `top_k=5`)**: `20261128T104152Z_system_b_flashrank_dev_c00a3d02`
- **System C (Agentic, `candidate_top_k=10`, `top_k=5`)**: `20261128T141141Z_system_c_agentic_dev_97bba85a`

---

## 2. Held-Out Benchmark Comparison (30 Questions)

| Metric | System A (Baseline) | System B (FlashRank) | System C (Agentic) |
| :--- | :---: | :---: | :---: |
| **Completed / Attempted** | `27 / 30` (90.0%) | `24 / 30` (80.0%) | `20 / 30` (66.7%) |
| **Failures** | `3` (`2` gen_failure, `1` timeout) | `6` (`4` gen_failure, `2` timeout) | `10` (`4` gen_failure, `6` timeout) |
| **Strict Behavior Accuracy** | **0.6000** | 0.5000 | **0.6000** |
| **Binary Answer/Abstention Acc.** | **0.7333** | 0.6667 | 0.6667 |
| **Document Precision@5** | 0.8704 (`18/18`) | 0.8148 (`18/18`) | **0.9167** (`18/18`) |
| **Document Recall@5** | **0.9722** (`18/18`) | 0.9444 (`18/18`) | 0.9167 (`18/18`) |
| **Retrieved Evidence Recall** | 0.7500 (`18/18`) | **0.8056** (`18/18`) | **0.8056** (`18/18`) |
| **Retrieved Evidence Coverage** | 0.5683 (`18/18`) | **0.6614** (`18/18`) | 0.6568 (`18/18`) |
| **Supplied Evidence Recall** | 0.7941 (`17/18`) | 0.8214 (`14/18`) | **0.9545** (`11/18`) |
| **Supplied Evidence Coverage** | 0.6018 (`17/18`) | 0.6985 (`14/18`) | **0.8381** (`11/18`) |
| **Citation Validity** | 1.0000 (`22/22`) | 1.0000 (`21/21`) | 1.0000 (`11/11`) |
| **Citation Document Relevance** | 1.0000 (`17/17`) | 1.0000 (`14/14`) | 1.0000 (`11/11`) |
| **Citation Evidence Overlap** | 0.7304 (`17/17`) | 0.7857 (`14/14`) | **0.9394** (`11/11`) |
| **RAGAS Faithfulness** | 0.9364 (`11/16`) | 0.9286 (`7/16`) | **0.9444** (`9/11`) |
| **RAGAS Answer Relevancy** | **0.8480** (`15/16`) | 0.8383 (`10/16`) | 0.8448 (`10/11`) |
| **RAGAS Context Precision** | 0.5576 (`11/17`) | N/A (`0/14`) | **1.0000** (`10/11`) |
| **RAGAS Context Recall** | 0.7059 (`17/17`) | 0.8636 (`11/14`) | **0.9000** (`10/11`) |
| **Judge Answer Correctness** | 1.0000 (`13/14`) | 1.0000 (`8/13`) | 1.0000 (`8/11`) |
| **Judge Answer Completeness** | 0.9615 (`13/14`) | 0.9375 (`8/13`) | **1.0000** (`8/11`) |
| **Mean Total Latency** | **5,048.15 ms** (`obs=27`) | 7,125.71 ms (`obs=24`) | 8,944.75 ms (`obs=20`) |
| **p50 Total Latency** | **4,594.0 ms** | 5,031.5 ms | 9,797.0 ms |
| **p95 Total Latency** | **9,386.9 ms** | 15,516.6 ms | 18,852.35 ms |
| **Mean Retrieval / Rerank Latency** | 1,515.80 ms (`obs=30`) / N/A | 2,058.00 ms (`obs=30`) / 463.43 ms (`obs=30`) | 2,464.41 ms (`obs=29`) / 473.59 ms (`obs=29`) |
| **Mean Generation Latency** | 3,475.63 ms (`obs=27`) | 4,591.79 ms (`obs=24`) | **2,749.20 ms** (`obs=20`) |
| **Generation LLM Calls (Total / Mean)** | `30` / `1.00` | `30` / `1.00` | `78` / `2.60` |
| **Generation Tokens (Total / Mean)** | `50,276` / `1,862.07` | `43,731` / `1,822.13` | `36,043` / `1,802.15` |
| **Semantic Eval LLM Calls / Tokens** | `148` / `224,202` | `98` / `103,850` | `68` / `73,430` |
| **Query Rewrites / Mean Attempts (Completed Only)** | N/A | N/A | `0` total / `0.55` mean (`obs=20/30`; `None` on 10 failed runs) |

---

## 3. Held-Out Per-Category Breakdown (End-to-End over All 30 Questions)

| Category (`count`) | System A Strict / Binary | System B Strict / Binary | System C Strict / Binary |
| :--- | :---: | :---: | :---: |
| `ambiguous` (`3`) | 0.0000 / 0.0000 | 0.0000 / 0.0000 | **0.6667 / 0.6667** |
| `conceptual` (`6`) | 0.5000 / 0.5000 | **0.8333 / 0.8333** | 0.6667 / 0.6667 |
| `factual` (`8`) | **0.8750 / 0.8750** | 0.6250 / 0.6250 | 0.6250 / 0.6250 |
| `insufficient_context` (`4`) | **1.0000 / 1.0000** | 0.5000 / 0.5000 | 0.0000 / 0.5000 |
| `multi_doc` (`4`) | **1.0000 / 1.0000** | 0.7500 / 0.7500 | 0.5000 / 0.5000 |
| `off_topic` (`5`) | 0.0000 / 0.8000 | 0.0000 / **1.0000** | **1.0000 / 1.0000** |

### Interpretation of Category Trade-offs

1. **Off-topic and ambiguous handling**: System C's LangGraph routing classified off-topic queries directly (`off_topic` strict accuracy `1.0000` vs. `0.0000` for Systems A and B, because Systems A and B still ran vector retrieval and returned `insufficient_context` rather than `off_topic`), and achieved `0.6667` on `ambiguous` queries (vs. `0.0000` for A and B).
2. **Evidence quality vs. reliability**: When System C completed (`20/30`), it achieved the highest **document precision@5** (`0.9167`), **supplied evidence recall** (`0.9545`), **supplied evidence coverage** (`0.8381`), **citation evidence overlap** (`0.9394`), **RAGAS context precision** (`1.0000`, `10/11`), **RAGAS context recall** (`0.9000`, `10/11`), and **judge completeness** (`1.0000`, `8/11`). However, System C required `2.60` LLM calls per question on average (`78` calls across 30 questions), making it `3.33×` more vulnerable to upstream Gemini free-tier `503` errors and request timeouts (`10/30` failed vs. `3/30` for System A).
3. **Insufficient-context & multi-doc regression under failures**: System C scored `0.0000` strict (`0.5000` binary) on the 4 `insufficient_context` held-out questions because multi-step agentic calls timed out or failed before completing final response classification, whereas single-call System A completed and abstained (`1.0000`).

---

## 4. Development Benchmark Comparison (15 Questions, Matched Runs)

| Metric | System A (`d0871224`) | System B (`c00a3d02`) | System C (`97bba85a`) |
| :--- | :---: | :---: | :---: |
| **Completed / Attempted** | `13 / 15` (`2` gen_failure) | `13 / 15` (`2` timeout) | `12 / 15` (`1` gen_failure, `2` timeout) |
| **Strict Behavior Accuracy** | 0.4667 | 0.6000 | **0.6667** |
| **Binary Answer/Abstention Acc.** | 0.6000 | 0.6667 | **0.7333** |
| **Document Precision@5** | 0.7407 (`9/9`) | 0.7593 (`9/9`) | **0.9286** (`7/9`) |
| **Document Recall@5** | 0.9444 (`9/9`) | 0.9444 (`9/9`) | **1.0000** (`7/9`) |
| **Retrieved Evidence Recall** | 0.7778 (`9/9`) | 0.8889 (`9/9`) | **0.9286** (`7/9`) |
| **Supplied Evidence Recall** | 0.7143 (`7/9`) | **0.8750** (`8/9`) | 0.7500 (`6/9`) |
| **Citation Evidence Overlap** | 0.6190 (`7/7`) | **0.7083** (`8/8`) | 0.6667 (`5/5`) |
| **RAGAS Faithfulness** | **1.0000** (`5/7`) | 0.9345 (`6/9`) | 0.7500 (`4/5`) |
| **RAGAS Answer Relevancy** | 0.8505 (`7/7`) | 0.8605 (`8/9`) | **0.8719** (`4/5`) |
| **RAGAS Context Precision** | 0.5714 (`7/7`) | **0.8194** (`6/8`) | 0.8000 (`5/6`) |
| **RAGAS Context Recall** | 0.7857 (`7/7`) | 0.8571 (`7/8`) | **0.9167** (`6/6`) |
| **Judge Correctness** | 1.0000 (`4/5`) | 1.0000 (`7/7`) | 1.0000 (`5/5`) |
| **Mean / p95 Total Latency** | **4,114.38 ms** / **7,950.00 ms** | 8,045.62 ms / 13,896.60 ms | 9,472.50 ms / 23,780.15 ms |
| **Reranking Latency (Mean)** | N/A | 568.67 ms | 522.77 ms (`obs=13`) |
| **Generation Calls / Tokens** | `15` / `23,757` | `15` / `24,557` | `37` (`2.47` mean) / `31,907` |
| **Semantic Eval Calls / Tokens** | `68` / `105,380` | `76` / `111,980` | `36` / `46,768` |
| **Query Rewrites** | N/A | N/A | `4` |

---

## 5. Known Limitations & Experimental Caveats

1. **Free-Tier LLM Availability & Timeouts**: Live evaluations ran against Gemini free-tier rate/capacity limits. Transient `503` service-unavailable errors (`generation_failure`) and request deadline expirations (`timeout`) disproportionately affected System B (`6/30` failed) and System C (`10/30` failed), because multi-step agentic workflows execute `2.60×` as many LLM calls per question.
2. **System B `RAGAS Context Precision` (`0/14`, `N/A`) & Unequal Observation Counts**: Failed questions and semantic evaluator errors produce `None` rather than `0.0`. In held-out System B (`semantic_metrics.json`), `16` questions were `not_applicable` and all `14` applicable questions failed on `ragas_context_precision`: `8` timed out at the evaluator deadline (`GatewayTimeoutError`, `30.48s`–`61.84s` elapsed) and `6` failed with upstream `GatewayError` HTTP `503` during chunk-level calls.
3. **Missing Rewrite & Attempt Telemetry on Failed System C Requests**: In `AgenticSystemAdapter.consume_last_partial_telemetry` (`src/evaluation/runner.py`), failed `ask()` calls preserve partial chunks, latencies, and `llm_calls_used`, but leave `query_rewrite_count=None` and `retrieval_attempt_count=None`. Consequently, `reporting.py` computes `0` total rewrites and `0.55` mean retrieval attempts solely over the `20` completed questions (`11` single-attempt answers + `9` zero-attempt clarify/off-topic exits). The `10` failed System C held-out requests consumed up to `6` LLM calls (`test-003`: `6`, `test-009`: `6`, `test-025`: `5`, `test-023`: `4`), indicating additional retrieval/rewrite cycles occurred prior to timeout or HTTP `503` failure without being captured in `query_rewrite_count` or `retrieval_attempt_count`. (By contrast, the 15-question `dev` run recorded `4` completed rewrites.)
4. **Corpus Scope**: The knowledge base contains a focused sample of official Kubernetes, Intel, and networking documentation (`corpus_manifest.json`), so domain-specific questions outside those ingested pages are expected to abstain as `insufficient_context`.
