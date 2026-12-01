# V2 End-to-End Development Experiment Plan

> **Zero-Budget & Approval Gate:** Do **not** run `--live` commands until the project owner explicitly approves the experiment plan and confirms free-tier Gemini eligibility.

## 1. Configurations (Common: `top_k=5`, `ranked` context, `direct_gemini`, `cache=False`, `DEV_MAX_DAILY_USD=0.0`)

| ID | System | Retrieval Strategy | `candidate_top_k` | FlashRank | Agentic Routing |
| --- | --- | --- | ---: | --- | --- |
| `A` | `baseline` | `dense` | N/A | No | No |
| `B1` | `flashrank` | `dense` | 10 | Yes | No |
| `B2` | `flashrank` | `hybrid` | 20 | Yes | No |
| `C1` | `agentic` | `dense` | 10 | Yes | LLM (`fast=false`) |
| `C2` | `agentic` | `dense` | 10 | Yes | Fast (`fast=true`) |
| `C3` | `agentic` | `hybrid` | 20 | Yes | Fast (`fast=true`) |

*(Note: To isolate `dense` vs. `hybrid` from `candidate_top_k=10` vs. `20`, run optional matched `B1` / `C2` with `--candidate-top-k 20` if Stage 1 shows `B2`/`C3` gains.)*

## 2. Stage 1: Fixed 6-Question Category-Stratified Pilot Subset
Pre-selected before observing any model outputs:
`dev-v2-001` (`factual`), `dev-v2-009` (`conceptual`), `dev-v2-016` (`multi_doc`), `dev-v2-021` (`ambiguous`), `dev-v2-026` (`insufficient_context`), `dev-v2-028` (`off_topic`).

### Budget Upper Bounds (6 Pilot Questions, `--portkey-max-retries 0`, Deterministic Metrics Only)
- `A`, `B1`, `B2`: `logical_gen = 6`, `physical_gen_max = 6`, `est_min_runtime = 0.5 min` at `12 RPM`.
- `C1`, `C2`, `C3` (`max_llm_calls_per_query=8`, `max_physical_attempts_per_query=16`, `max_retrieval_retries=2`): `logical_gen_max = 48`, `physical_gen_max = 66` (`11/question` with `--portkey-max-retries 0` plus up to `1` retry per `assess_context` call across up to `3` retrieval attempts), `est_min_runtime = 5.5 min` at `12 RPM`.
- **Total Stage 1 upper bound (all 6 configs, deterministic):** `216` physical requests (`~18.0 min`).
- Optional `--semantic` (capped at `eval_max_calls_per_question=12` -> `72` calls per 6-question run): run only on surviving Stage 2 configurations if free-tier quota permits.

## 3. Exact Offline Dry-Run Commands (Stage 1 Pilot)

```powershell
$PILOT = "dev-v2-001,dev-v2-009,dev-v2-016,dev-v2-021,dev-v2-026,dev-v2-028"
uv run --locked --extra ingest --extra eval --extra guardrails python scripts/evaluate.py --system baseline --split dev --dataset-version v2 --question-id $PILOT --top-k 5 --retrieval-strategy dense --portkey-max-retries 0
uv run --locked --extra ingest --extra eval --extra guardrails python scripts/evaluate.py --system flashrank --split dev --dataset-version v2 --question-id $PILOT --top-k 5 --candidate-top-k 10 --retrieval-strategy dense --portkey-max-retries 0
uv run --locked --extra ingest --extra eval --extra guardrails python scripts/evaluate.py --system flashrank --split dev --dataset-version v2 --question-id $PILOT --top-k 5 --candidate-top-k 20 --retrieval-strategy hybrid --portkey-max-retries 0
uv run --locked --extra ingest --extra eval --extra guardrails python scripts/evaluate.py --system agentic --split dev --dataset-version v2 --question-id $PILOT --top-k 5 --candidate-top-k 10 --retrieval-strategy dense --no-fast-intent-routing --portkey-max-retries 0
uv run --locked --extra ingest --extra eval --extra guardrails python scripts/evaluate.py --system agentic --split dev --dataset-version v2 --question-id $PILOT --top-k 5 --candidate-top-k 10 --retrieval-strategy dense --fast-intent-routing --portkey-max-retries 0
uv run --locked --extra ingest --extra eval --extra guardrails python scripts/evaluate.py --system agentic --split dev --dataset-version v2 --question-id $PILOT --top-k 5 --candidate-top-k 20 --retrieval-strategy hybrid --fast-intent-routing --portkey-max-retries 0
```

## 4. Proposed Live Commands (Requires Explicit Approval)
Append `--live --acknowledge-free-tier-eligibility` to the Stage 1 commands above, then run Stage 2 on the remaining 24 `v2_dev_questions.json` questions (`--start-index 0 --max-questions 12` / batching or `--question-id` excluding the 6 pilot IDs) and aggregate non-overlapping batches with `aggregate_evaluation_batches()`.

## 5. Physical Pacing & Execution Notes
- **Shared Transport-Boundary Pacing:** `scripts/evaluate.py` attaches one process-local `RequestPacer` (`eval_requests_per_minute=12.0`, `5.0s` min interval) to both the generation gateway client and `BudgetedEvalGateway`, pacing every outbound HTTP attempt (including System C multi-step calls, retries, and fallbacks) without double-pacing at question/logical boundaries.
- **Sequential Execution Only:** Run the 6 pilot configurations sequentially (never concurrently in parallel terminals) because `RequestPacer` is process-local.
- **Per-Namespace Override Check:** Passing `--candidate-top-k 20` on `flashrank`/`agentic` automatically sets `per_namespace_top_k=max(5, 20)=20` without silently reducing the candidate pool.
- **Latency Interpretation:** Reports include both actual elapsed `total_latency` and `adjusted_latency_excl_pacing` (an adjusted estimate subtracting measured pacing waits, not measured unthrottled production latency). Pacing waits consume `request_timeout_seconds` (`30s`), which may increase timeouts on multi-call System C runs.

## 6. Post-Pilot Retrieval Metric & Assessment Policy Notes
- **Retrieval vs. Selection Metrics:** In System C, `retrieved_evidence_*` measures the final pre-assessment cumulative reranked/approved pool (`reranked_chunks`), matching System B's evaluation stage, while `supplied_evidence_*` measures only `assess_context`-approved chunks (`selected_chunks`) supplied to generation.
- **Bounded Assessment Timeout & Retry:** `assess_context` reserves `8s` (or `0.3 * total_budget` for shorter timeouts) for generation, caps each assessment HTTP attempt at `10s` and `256` output tokens, and permits at most `1` retry on explicitly retryable failures (never retrying ambiguous read timeouts).

## 7. M3 Consolidated Development Benchmark Results (`d707676`, `n=30`)

> [!IMPORTANT] **Milestone Complete vs. Performance Targets** — M3 implementation and full 30-question `v2_dev_questions.json` evaluation (SHA-256 `239c207658de537a7262e3376aed190072ec2110d8080f034345e527442f59f1`) at Git revision `d707676c7a9823a43cd03418e9a0153af4669fb3` (`git_dirty=False`) are complete. All V1 benchmark results and historical artifacts remain preserved.

### 7.1 M3 Performance Target Assessment
| Target | Threshold | System A | System B1 | System C2 | Status |
|---|---|---|---|---|---|
| Execution success rate | `>= 95%` | `80.0%` (`24/30`) | `86.7%` (`26/30`) | `63.3%` (`19/30`) | **Unmet by all systems** |
| Strict behavior accuracy | `>= 80%` | `0.6000` | `0.7333` | `0.6000` | **Unmet by all systems** |
| Completed mean latency | `<= 6000 ms` | `4948.50 ms` | `4896.62 ms` | `11955.53 ms` | **Met by A & B1; unmet by C2** |
| Mean logical LLM calls | `<= 2.0` | `1.00` (`30/30`) | `1.00` (`30/30`) | `2.13` (`64/30`) | **Met by A & B1; unmet by C2** |
| Cost / budget policy | `DEV_MAX_DAILY_USD=0` | Verified | Verified | Verified | App-side verified; actual provider billing is a separate verification |

### 7.2 Recomputed Question-Level Comparison (`A` vs `B1` vs Aggregated `C2`)
- **Runs:** A (`20261130T042732Z_system_a_baseline_dev_7fd3bbff`), B1 (`20261130T043945Z_system_b_flashrank_dev_48e37089`), C2 aggregated via `aggregate_evaluation_batches` from 3 non-overlapping batches (`20261130T044521Z_system_c_agentic_dev_1022e5e8`, `20261130T045001Z_system_c_agentic_dev_d62d7ee7`, `20261130T045858Z_system_c_agentic_dev_d973ddb7`).
- **Behavior & Outcomes:**
  - **A:** `answered=17`, `insufficient_context=7`, `timeout_error=3`, `generation_error=3`; Strict `0.6000`, Binary `0.7000`.
  - **B1:** `answered=20`, `insufficient_context=6`, `timeout_error=4`; Strict `0.7333`, Binary `0.8333`.
  - **C2:** `answered=16`, `insufficient_context=1`, `refuse_off_topic=2`, `timeout_error=9`, `generation_error=2`; Strict `0.6000`, Binary `0.6000`.
- **Category Strict / Binary Accuracy:**
  - `factual` (`8`): A `0.8750/0.8750`, B1 `1.0000/1.0000`, C2 `1.0000/1.0000`.
  - `conceptual` (`6`): A `0.6667/0.6667`, B1 `1.0000/1.0000`, C2 `0.8333/0.8333`.
  - `multi_doc` (`6`): A `0.6667/0.6667`, B1 `0.8333/0.8333`, C2 `0.5000/0.5000`.
  - `insufficient_context` (`4`): A `0.7500/0.7500`, B1 `0.7500/0.7500`, C2 `0.0000/0.0000`.
  - `ambiguous` (`3`): A `0.0000/0.0000`, B1 `0.0000/0.0000`, C2 `0.0000/0.0000`.
  - `off_topic` (`3`): A `0.0000/1.0000`, B1 `0.0000/1.0000`, C2 `0.6667/0.6667`.
- **Retrieval, Evidence & Citations (`obs/app`, `miss`):**
  - `doc_precision_at_k`: A `0.8750` (`20/20`, `0`), B1 `0.9000` (`20/20`, `0`), C2 `0.9000` (`20/20`, `0`).
  - `doc_recall_at_k`: A `0.9000` (`20/20`, `0`), B1 `0.9500` (`20/20`, `0`), C2 `0.9750` (`20/20`, `0`).
  - `retrieved_evidence_recall` / `coverage`: A `0.5500` / `0.5383` (`20/20`, `0`), B1 `0.7000` / `0.7101` (`20/20`, `0`), C2 `0.7500` / `0.7601` (`20/20`, `0`).
  - `supplied_evidence_recall` / `coverage`: A `0.5263` / `0.5140` (`19/20`, `1`), B1 `0.7368` / `0.7475` (`19/20`, `1`), C2 `0.7353` / `0.7367` (`17/20`, `3`).
  - `citation_validity` (`1.0000` all: A `20/20`, B1 `21/21`, C2 `16/16`), `citation_document_relevance` (`1.0000` all: A `16/16`, B1 `19/19`, C2 `16/16`), `citation_evidence_overlap`: A `0.3437` (`16/16`), B1 `0.5439` (`19/19`), C2 `0.6250` (`16/16`).
- **Latency, Pacing, Calls & Tokens:**
  - Attempted `total_latency_ms` (mean / p50 / p95, `n=30`): A `7699.40 / 5109.50 / 30000.00`, B1 `8244.77 / 4929.50 / 30008.25`, C2 `14651.57 / 12867.00 / 30016.00`.
  - Completed `total_latency_ms` (mean / p50 / p95): A `4948.50 / 4984.00 / 6951.90` (`n=24`), B1 `4896.62 / 4812.50 / 6293.25` (`n=26`), C2 `11955.53 / 10344.00 / 20595.60` (`n=19`).
  - `pacing_latency_ms` (mean / p50 / p95, `n`, `miss`): A `2337.94 / 2445.50 / 3175.75` (`16`, `miss=14`), B1 `2258.85 / 2367.50 / 2613.10` (`20`, `miss=10`), C2 `4676.95 / 4749.00 / 8736.00` (`21`, `miss=9`).
  - Attempted `adjusted_latency_ms_excl_pacing` (mean / p50 / p95, `n`, `miss`): A `2963.69 / 2523.00 / 5285.25` (`16`, `miss=14`), B1 `2722.40 / 2631.50 / 3281.25` (`20`, `miss=10`), C2 `9342.38 / 6954.00 / 20766.00` (`21`, `miss=9`). Completed `adjusted_latency_ms_excl_pacing`: A `2963.69` (`n=16`), B1 `2722.40` (`n=20`), C2 `7762.17` (`n=18`, `p50=6562.50`, `p95=15333.20`).
  - Calls / physical / retries / fallbacks / tokens (`prompt / comp / total`): A `30/30/0/0` (`43418/1682/45100`, acct `complete=24, unknown=6`); B1 `30/30/0/0` (`46822/2091/48913`, acct `complete=26, unknown=4`); C2 `64/65/1/0` (`58714/4360/63074`, acct `complete=19, partial=6, unknown=5`; `dev-v2-016` recovered via 1 assessment retry).

### 7.3 Failure-Stage Breakdown & Experimental Limitations
- **Failure breakdown:**
  - **A (`6`):** `3` submitted-request `GatewayTimeoutError`s in `generation` (`29.1–29.3s`); `3` provider `GatewayError`s in `generation` (`4.7–8.6s`).
  - **B1 (`4`):** `4` submitted-request `GatewayTimeoutError`s in `generation` (`28.8–28.9s`).
  - **C2 (`11`):** `2` provider `GatewayError`s in `analyze_question` (`3.6–6.4s`); `2` submitted-request `GatewayTimeoutError`s in `analyze_question` (`30.0s`); `1` submitted-request `GatewayTimeoutError` in `generate_answer` (`24.2s`); `5` submitted-request `GatewayTimeoutError`s in `assess_context` (`10.3–10.9s` hitting the `10s` per-attempt cap); `1` local deadline/generation-reserve rejection in `assess_context` on `dev-v2-018` (`failed_stage_latency_ms=0.0 ms`, `total=24,469 ms`, `pacing=7,702 ms`, after 2 completed assessments, 2 rewrites, and 3 retrieval attempts left `<8s` reserve).
- **Missing pacing telemetry discrepancy:** Missing `pacing_latency_ms` counts (`14` in A, `10` in B1, `9` in C2) exceed the number of failed and first-question records in A and B1 (several completed questions also recorded `None`). Do not assume every `None` represents zero pacing wait; `adjusted_latency_ms_excl_pacing` is therefore incomplete and biased toward observed records.
- **Other limitations:** System A used `per_ns_top_k=5` vs. `10` in B1/C2; sequential `12 RPM` pacing shared the `30s` request deadline; semantic evaluation (RAGAS/LLM-as-a-judge) was disabled, and deterministic behavior accuracy, citation validity, and evidence coverage do not independently establish semantic answer correctness.

### 7.4 Frozen M4 Held-Out Configurations
- **Benchmark execution revision:** `d707676c7a9823a43cd03418e9a0153af4669fb3`.
- **Preferred deployment candidate (from dev results, not a proven production winner):** `B1` (`flashrank`, `dense`, `top_k=5`, `per_ns_top_k=10`, `candidate_top_k=10`, `ms-marco-MiniLM-L-12-v2`).
- **Frozen M4 comparison set:** `A` (`baseline`, `dense`, `top_k=5`, `per_ns_top_k=5`), `B1`, and `C2` (`agentic`, `dense`, `fast_intent_routing=True`, `top_k=5`, `per_ns_top_k=10`, `candidate_top_k=10`), all with `direct_gemini`, `google/gemini-3.1-flash-lite`, `temp=0.0`, `portkey_max_retries=0`, `portkey_cache_enabled=False`, `request_timeout_seconds=30`, `eval_requests_per_minute=12.0`, `DEV_MAX_DAILY_USD=0.0`.

---

## 8. M4.1 Held-Out Evaluation Completion & Final Artifact Provenance

> [!NOTE]
> **M4.1 Evaluation Complete:** Held-out generation (`45` questions per system) and `8` semantic evaluation batches (`67/135` eligible records) completed in the isolated frozen evaluation worktree. Historical M3 development results and unmet targets in Section 7 remain preserved as recorded.

- **Frozen Held-Out Git Revision:** `6c3f67c0561b8114b1080277254c17caebef9f59` (`git_dirty=false`)
- **Held-Out Dataset (`45` Questions):** `data/evaluation/v2_test_questions.json` (SHA-256 `258e485c9ef069006a5fd5a246da9ae2219cc2447049c5760e23233dc8d9b644`)
- **Full Benchmark Report:** [docs/BENCHMARK_RESULTS_V2.md](../../docs/BENCHMARK_RESULTS_V2.md)
- **Sanitized Machine-Readable Release Evidence:** [v2_held_out_summary.json](v2_held_out_summary.json)

### Final Consolidated Held-Out Artifact Provenance

| System | Verified Consolidated Run ID | Source Runs | Semantic Checkpoints (`m41_semantic/`) |
| :--- | :--- | :--- | :--- |
| **System A (`baseline`)** | `20261201T031713Z_system_a_baseline_test_verified` | `ecf0ff45`, `0180e4ad`, `76ef439f` | `system_a_baseline_batch_01..03.json` (`24` eligible, `196` calls) |
| **System B (`flashrank`)** | `20261201T031713Z_system_b_flashrank_test_verified` | `72c01f08` | `system_b_flashrank_batch_01..03.json` (`24` eligible, `203` calls) |
| **System C (`agentic`)** | `20261201T031713Z_system_c_agentic_test_verified` | `9f1e05c4`, `0c924a08`, `6bdb65d1` | `system_c_agentic_batch_01..02.json` (`19` eligible, `174` calls) |

- **Held-Out Headline Summary (`n=45`):** Completion `35/45` (`A`), `35/45` (`B`), `30/45` (`C`); Strict accuracy `44.44%` (`A`), `48.89%` (`B`), `64.44%` (`C`); Binary accuracy `60.00%` (`A`), `66.67%` (`B`), `64.44%` (`C`); Combined logical LLM calls `751` (`178` generation + `573` semantic). Exact SHA-256 digests and unrounded metrics are recorded in [v2_held_out_summary.json](v2_held_out_summary.json) and [docs/BENCHMARK_RESULTS_V2.md](../../docs/BENCHMARK_RESULTS_V2.md).
