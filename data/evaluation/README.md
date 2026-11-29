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
- `V2_HELD_OUT_PROTOCOL.md` — Isolation and post-freeze authoring protocol for the 45-question V2 held-out split (`v2_test_questions.json`, not yet authored).
- `V2_EXPERIMENT_PLAN.md` — Staged end-to-end development experiment plan, 6-question pilot subset, physical request budgets, and reproducible PowerShell commands.
