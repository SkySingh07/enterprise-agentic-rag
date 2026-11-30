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
