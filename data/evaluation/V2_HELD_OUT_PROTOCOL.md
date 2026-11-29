# V2 Fresh Held-Out Evaluation Protocol

## Purpose
This protocol defines the authoring, isolation, validation, and freeze rules for the fresh V2 held-out test dataset (`data/evaluation/v2_test_questions.json`, **45** questions) used after V2 development configurations are frozen.

## Target Distribution (45 Questions)

| Category | Expected Behavior | Count |
| --- | --- | ---: |
| `factual` | `answer` | 12 |
| `conceptual` | `answer` | 9 |
| `multi_doc` | `answer` | 9 |
| `ambiguous` | `clarify` | 5 |
| `insufficient_context` | `insufficient_context` | 5 |
| `off_topic` | `refuse_off_topic` | 5 |
| **Total** | | **45** |

## Isolation & Authoring Rules
1. **No Development Tuning:** Do not author, inspect, or run `v2_test_questions.json` until final V2 system configurations (`A`, `B*`, `C*`) are selected and frozen from `v2_dev_questions.json` results.
2. **Corpus Scope:** Author only against the 9 verified ingested documents (`k8s-pods`, `k8s-deployments`, `k8s-services`, `k8s-configmaps`, `k8s-network-policies`, `ietf-rfc-9293`, `ietf-rfc-791`, `ietf-rfc-7348`, `ietf-rfc-4271`). Do not require the 3 un-ingested Intel PDFs for answerable questions.
3. **Separate Session / Independent Authoring:** Prefer independent authoring or a separate isolated authoring session after configuration freeze. If authored by the same project owner/agent in a separate post-freeze session, document that as an evaluation limitation (not a blind third-party benchmark).
4. **Validation & Freeze Before Execution:**
   - Run `load_evaluation_dataset()`, `verify_dataset_evidence()`, `validate_category_distribution()`, `verify_cross_split_isolation()` (against `v2_dev_questions.json`, `dev_questions.json`, and `test_questions.json`), and `find_semantic_near_duplicates()` as a human-review signal.
   - Record the frozen SHA-256 checksum of `v2_test_questions.json` in `data/evaluation/README.md` before running `--allow-held-out-test`.
   - Do not modify `v2_test_questions.json` after freezing.
