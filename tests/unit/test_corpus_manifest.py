"""Offline unit tests for the Phase 2I corpus manifest and fetch helper."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.ingestion.discovery import _load_manifest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_PATH = _REPO_ROOT / "data" / "corpus_manifest.json"


def test_corpus_manifest_is_valid_and_balanced() -> None:
    """Validate data/corpus_manifest.json against CorpusManifest."""
    manifest = _load_manifest(_MANIFEST_PATH)

    assert manifest.schema_version == "1.0"
    assert len(manifest.documents) == 12

    domain_counts = Counter(entry.domain for entry in manifest.documents)
    assert domain_counts == {"kubernetes": 5, "intel": 3, "networking": 4}

    pdf_entries = [entry for entry in manifest.documents if entry.file_type == "pdf"]
    assert len(pdf_entries) == 3
    assert all(entry.parser_hint == "llamaparse" for entry in pdf_entries)

    text_entries = [
        entry for entry in manifest.documents if entry.file_type in {"md", "txt"}
    ]
    assert len(text_entries) == 9
    assert all(entry.parser_hint == "local" for entry in text_entries)
