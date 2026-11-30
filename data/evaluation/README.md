# Golden Evaluation Datasets (Phase 4A)

This directory contains the curated development and held-out evaluation splits for the 9-document text-based MVP corpus (`enterprise-agentic-rag-core-v1`: 5 Kubernetes Markdown docs and 4 IETF networking RFCs). Intel PDFs remain excluded until third-party processing permissions are resolved.

## Files

- `dev_questions.json` — **15** development questions (`dev-001` through `dev-015`) used for tuning prompts and retrieval thresholds.
- `test_questions.json` — **30** held-out evaluation questions (`test-001` through `test-030`), treated as a freeze candidate and isolated from tuning.

## Question Distribution

| Category | Expected Behavior | Development | Held-out |
|---|---|---:|---:|
| `factual` | `answer` | 4 | 8 |
| `conceptual` | `answer` | 3 | 6 |
| `multi_doc` | `answer` | 2 | 4 |
| `ambiguous` | `clarify` | 2 | 3 |
| `insufficient_context` | `insufficient_context` | 2 | 4 |
| `off_topic` | `refuse_off_topic` | 2 | 5 |
| **Total** | | **15** | **30** |

## Offset & Normalization Semantics

- `offset_semantics`: `utf8_lf_normalized_half_open`
- Source files are decoded as UTF-8 with `\r\n` and `\r` normalized to `\n` (matching `LocalTextParser`).
- `char_start` and `char_end` are half-open `[char_start, char_end)` indices into that normalized string (`normalized_text[char_start:char_end] == passage_text`).
- `source_hashes_sha256` records the raw-file SHA-256 digests of all 9 ingested documents.

## Checksums (SHA-256)

- `dev_questions.json`: `cbbca6584bc10537c008395df4f8be03ca7a5ea43f49e99e68542a0cd523cf39`
- `test_questions.json`: `9e30dbae40290f0b49e8f09c6120e9012adc86d964f155375c41de7ba41b0625`

## V2 Evaluation Datasets (Milestone 3)

- `v2_dev_questions.json` — **30** V2 development questions (`dev-v2-001` through `dev-v2-030`: `8` factual, `6` conceptual, `6` multi_doc, `3` ambiguous, `4` insufficient_context, `3` off_topic), SHA-256 `239c207658de537a7262e3376aed190072ec2110d8080f034345e527442f59f1`.
- `V2_HELD_OUT_PROTOCOL.md` — Isolation and post-freeze authoring protocol for the 45-question V2 held-out split (`v2_test_questions.json`).
- `V2_EXPERIMENT_PLAN.md` — Staged end-to-end development experiment plan, 6-question pilot subset, physical request budgets, and reproducible PowerShell commands.

### V2 Frozen Held-Out Test Split (M4.1)

- **Dataset Path:** `data/evaluation/v2_test_questions.json` (`test-v2-001` through `test-v2-045`)
- **Schema & Corpus:** `schema_version="2.0"`, `dataset_version="v2"`, `corpus_name="enterprise-agentic-rag-core-v1"`, `split="test"`
- **Frozen SHA-256:** `258e485c9ef069006a5fd5a246da9ae2219cc2447049c5760e23233dc8d9b644`
- **Category Distribution (45 Questions):** `factual`: 12 (`answer`), `conceptual`: 9 (`answer`), `multi_doc`: 9 (`answer`), `ambiguous`: 5 (`clarify`), `insufficient_context`: 5 (`insufficient_context`), `off_topic`: 5 (`refuse_off_topic`).
- **Offline Validation Results:** `load_evaluation_dataset()`, `verify_dataset_evidence()`, `validate_category_distribution()`, and `verify_cross_split_isolation()` (against `v2_dev_questions.json` and `dev_questions.json`, plus normalized uniqueness against `test_questions.json`) all passed.
- **Semantic Near-Duplicate Validation (`threshold=0.88`, `all-MiniLM-L6-v2`):** Six initially flagged cross-split near-duplicates (`test-v2-004`, `test-v2-008`, `test-v2-009`, `test-v2-010`, `test-v2-018`, `test-v2-032`) were replaced before freezing; final internal and cross-split (`v2_dev`, `v1_dev`, `v1_test`) checks returned zero flagged pairs (`[]`).
- **Reference Revisions:** Configuration freeze revision `67234d9`; benchmark implementation revision `d707676c7a9823a43cd03418e9a0153af4669fb3`.
- **Methodological Disclosure:** Authored within the same project after M3 configuration freeze (`same-project post-freeze held-out evaluation`, not an independent third-party blind benchmark).
- **Immutability Requirement:** `data/evaluation/v2_test_questions.json` is frozen as of M4.1 and must not be modified after recording this SHA-256.
