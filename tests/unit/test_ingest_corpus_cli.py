"""Offline unit tests for scripts/ingest_corpus.py."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from scripts.ingest_corpus import run_ingestion, select_manifest_entries
from src.ingestion.discovery import _load_manifest
from src.ingestion.models import CorpusIngestionResult, DocumentIngestionResult

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_PATH = _REPO_ROOT / "data" / "corpus_manifest.json"


def _write_minimal_raw_corpus(raw_root: Path) -> None:
    manifest = _load_manifest(_MANIFEST_PATH)
    for entry in manifest.documents:
        if entry.domain in {"kubernetes", "networking"}:
            target = raw_root / entry.relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"# {entry.title}\nSample content.\n", encoding="utf-8")


def test_select_manifest_entries_defaults_and_filters() -> None:
    """Verify default selection, domain/id filters, and fail-closed rejections."""
    manifest = _load_manifest(_MANIFEST_PATH)

    default_entries = select_manifest_entries(manifest)
    assert len(default_entries) == 9
    assert {e.domain for e in default_entries} == {"kubernetes", "networking"}

    k8s_entries = select_manifest_entries(manifest, domains=["kubernetes"])
    assert len(k8s_entries) == 5

    single = select_manifest_entries(manifest, document_ids=["k8s-configmaps"])
    assert [e.document_id for e in single] == ["k8s-configmaps"]

    with pytest.raises(ValueError, match="Unknown document_id"):
        select_manifest_entries(manifest, document_ids=["does-not-exist"])

    with pytest.raises(ValueError, match="excluded in Phase 2J"):
        select_manifest_entries(manifest, domains=["intel"])

    with pytest.raises(ValueError, match="excluded in Phase 2J"):
        select_manifest_entries(manifest, document_ids=["intel-e810-spec-update"])

    with pytest.raises(ValueError, match="No manifest entries matched"):
        select_manifest_entries(
            manifest,
            domains=["kubernetes"],
            document_ids=["ietf-rfc-791"],
        )


def test_run_ingestion_offline_dry_run_makes_no_registry_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Offline mode validates discovery without invoking ingest_corpus."""
    raw_root = tmp_path / "raw"
    registry_dir = tmp_path / "processed"
    _write_minimal_raw_corpus(raw_root)

    constructed: list[dict[str, Any]] = []

    class FakePipeline:
        def __init__(self, **kwargs: Any) -> None:
            constructed.append(kwargs)

        def ingest_corpus(self, *args: Any, **kwargs: Any) -> CorpusIngestionResult:
            raise AssertionError("ingest_corpus must not run in offline mode")

    exit_code = run_ingestion(
        manifest_path=_MANIFEST_PATH,
        raw_root=raw_root,
        registry_dir=registry_dir,
        document_ids=["k8s-configmaps"],
        live=False,
        settings=Settings(_env_file=None),
        pipeline_cls=FakePipeline,  # type: ignore[arg-type]
    )

    assert exit_code == 0
    assert len(constructed) == 1
    assert constructed[0]["allow_live_api"] is False
    assert constructed[0]["allow_download"] is False
    assert constructed[0]["pdf_parser"]._allow_live_api is False
    assert not registry_dir.exists()
    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out
    assert "k8s-configmaps" in out


def test_run_ingestion_live_mode_passes_safe_flags_and_cleans_temp_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Live mode disables downloads/LlamaParse and cleans temp manifest files."""
    raw_root = tmp_path / "raw"
    registry_dir = tmp_path / "processed"
    _write_minimal_raw_corpus(raw_root)

    seen_manifest_paths: list[Path] = []
    init_kwargs: list[dict[str, Any]] = []

    class FakePipeline:
        def __init__(self, **kwargs: Any) -> None:
            init_kwargs.append(kwargs)

        def ingest_corpus(
            self, manifest_path: Path, raw_root_arg: Path, **kwargs: Any
        ) -> CorpusIngestionResult:
            seen_manifest_paths.append(manifest_path)
            assert manifest_path.exists()
            assert raw_root_arg == raw_root
            return CorpusIngestionResult(
                corpus_name="enterprise-agentic-rag-core-v1",
                manifest_schema_version="1.0",
                target_index_name="enterprise-agentic-rag",
                target_index_host="https://example.svc.pinecone.io",
                on_error="fail_fast",
                total_documents=1,
                ingested_count=1,
                updated_count=0,
                skipped_count=0,
                recovered_count=0,
                failed_count=0,
                outcomes=(
                    DocumentIngestionResult(
                        document_id="k8s-configmaps",
                        domain="kubernetes",
                        namespace="ns-kubernetes",
                        status="ingested",
                        state="COMPLETED",
                        active_vector_ids=("vec-1", "vec-2"),
                        duration_ms=12.5,
                        completed_at=datetime.now(UTC),
                    ),
                ),
                duration_ms=15.0,
                completed_at=datetime.now(UTC),
            )

    exit_code = run_ingestion(
        manifest_path=_MANIFEST_PATH,
        raw_root=raw_root,
        registry_dir=registry_dir,
        document_ids=["k8s-configmaps"],
        live=True,
        settings=Settings(_env_file=None, pinecone_api_key="pcsk_test_secret_123"),
        pipeline_cls=FakePipeline,  # type: ignore[arg-type]
    )

    assert exit_code == 0
    assert init_kwargs[0]["allow_live_api"] is True
    assert init_kwargs[0]["allow_download"] is False
    assert init_kwargs[0]["pdf_parser"]._allow_live_api is False
    assert len(seen_manifest_paths) == 1
    assert not seen_manifest_paths[0].exists()

    out = capsys.readouterr().out
    assert "[LIVE]" in out
    assert "active_vectors=2" in out
    assert "pcsk_test_secret_123" not in out
