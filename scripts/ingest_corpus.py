"""CLI wrapper for Phase 2J corpus ingestion via IngestionPipeline."""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import Settings, get_settings  # noqa: E402
from src.ingestion.discovery import _load_manifest, discover_documents  # noqa: E402
from src.ingestion.models import (  # noqa: E402
    CorpusManifest,
    Domain,
    ManifestEntry,
)
from src.ingestion.parser import LlamaCloudPdfParser  # noqa: E402
from src.ingestion.pipeline import IngestionPipeline  # noqa: E402
from src.ingestion.registry import DEFAULT_REGISTRY_DIR  # noqa: E402

_DEFAULT_MANIFEST = Path("data/corpus_manifest.json")
_DEFAULT_RAW_ROOT = Path("data/raw")
_ALLOWED_PHASE2J_DOMAINS: tuple[Domain, ...] = ("kubernetes", "networking")


def select_manifest_entries(
    manifest: CorpusManifest,
    *,
    domains: Sequence[Domain] | None = None,
    document_ids: Sequence[str] | None = None,
) -> tuple[ManifestEntry, ...]:
    """Filter manifest entries by domain and/or document_id for Phase 2J."""
    available_by_id = {entry.document_id: entry for entry in manifest.documents}

    if document_ids:
        unknown_ids = [
            doc_id for doc_id in document_ids if doc_id not in available_by_id
        ]
        if unknown_ids:
            raise ValueError(
                f"Unknown document_id(s) requested: {', '.join(unknown_ids)}"
            )

    if domains:
        for domain in domains:
            if domain not in _ALLOWED_PHASE2J_DOMAINS:
                raise ValueError(
                    f"Domain {domain!r} is excluded in Phase 2J "
                    "(Intel PDFs require separate third-party processing approval)."
                )
        allowed_domains = set(domains)
    elif document_ids:
        allowed_domains = {"kubernetes", "intel", "networking"}
    else:
        allowed_domains = set(_ALLOWED_PHASE2J_DOMAINS)

    requested_ids = set(document_ids) if document_ids else None
    selected = tuple(
        entry
        for entry in manifest.documents
        if entry.domain in allowed_domains
        and (requested_ids is None or entry.document_id in requested_ids)
    )

    if not selected:
        raise ValueError("No manifest entries matched the requested selection.")

    disallowed = [
        entry.document_id
        for entry in selected
        if entry.domain not in _ALLOWED_PHASE2J_DOMAINS or entry.file_type == "pdf"
    ]
    if disallowed:
        raise ValueError(
            f"Intel/PDF documents are excluded in Phase 2J: {', '.join(disallowed)}"
        )

    return selected


def run_ingestion(
    *,
    manifest_path: Path,
    raw_root: Path,
    registry_dir: Path,
    domains: Sequence[Domain] | None = None,
    document_ids: Sequence[str] | None = None,
    live: bool = False,
    force_reprocess: bool = False,
    settings: Settings | None = None,
    pipeline_cls: type[IngestionPipeline] = IngestionPipeline,
) -> int:
    """Validate selection and run either an offline dry-run or live ingestion."""
    manifest = _load_manifest(manifest_path)
    selected = select_manifest_entries(
        manifest,
        domains=domains,
        document_ids=document_ids,
    )
    filtered_manifest = CorpusManifest(
        schema_version=manifest.schema_version,
        corpus_name=manifest.corpus_name,
        description=manifest.description,
        documents=selected,
    )

    effective_settings = settings or get_settings()
    disabled_pdf_parser = LlamaCloudPdfParser(allow_live_api=False)

    with tempfile.TemporaryDirectory(prefix="corpus_manifest_") as tmp_dir:
        tmp_manifest_path = Path(tmp_dir) / "filtered_manifest.json"
        tmp_manifest_path.write_text(
            filtered_manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )

        if not live:
            discovery = discover_documents(tmp_manifest_path, raw_root)
            pipeline_cls(
                settings=effective_settings,
                registry_dir=registry_dir,
                pdf_parser=disabled_pdf_parser,
                allow_live_api=False,
                allow_download=False,
            )
            print(
                f"[DRY-RUN] Corpus={discovery.corpus_name} "
                f"selected={len(discovery.documents)} "
                f"index={effective_settings.pinecone_index_name} "
                "(offline only; no cloud calls or registry writes performed)"
            )
            for doc in discovery.documents:
                print(
                    f"  {doc.provenance.document_id} | {doc.provenance.domain} | "
                    f"{doc.file_type} | {doc.file_size_bytes:,} bytes"
                )
            return 0

        pipeline = pipeline_cls(
            settings=effective_settings,
            registry_dir=registry_dir,
            pdf_parser=disabled_pdf_parser,
            allow_live_api=True,
            allow_download=False,
        )
        result = pipeline.ingest_corpus(
            tmp_manifest_path,
            raw_root,
            on_error="fail_fast",
            recover_interrupted=True,
            force_reprocess=force_reprocess,
            verify_unchanged_remote=True,
            strict_reproducibility=True,
        )

    total_vectors = sum(len(outcome.active_vector_ids) for outcome in result.outcomes)
    print(
        f"[LIVE] index={result.target_index_name} "
        f"total={result.total_documents} ingested={result.ingested_count} "
        f"updated={result.updated_count} skipped={result.skipped_count} "
        f"recovered={result.recovered_count} failed={result.failed_count} "
        f"active_vectors={total_vectors} duration_ms={result.duration_ms:.2f}"
    )
    for outcome in result.outcomes:
        print(
            f"  {outcome.document_id} | {outcome.namespace} | "
            f"status={outcome.status} | state={outcome.state} | "
            f"vectors={len(outcome.active_vector_ids)} | "
            f"duration_ms={outcome.duration_ms:.2f}"
        )
    return 1 if result.failed_count > 0 else 0


def main() -> int:
    """CLI entrypoint for Phase 2J document ingestion."""
    parser = argparse.ArgumentParser(
        description=(
            "Ingest selected Kubernetes and networking documents via IngestionPipeline."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_DEFAULT_MANIFEST,
        help="Path to the corpus manifest JSON file.",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=_DEFAULT_RAW_ROOT,
        help="Root directory containing downloaded raw corpus files.",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=DEFAULT_REGISTRY_DIR,
        help="Directory for ingestion registry and staging files.",
    )
    parser.add_argument(
        "--domain",
        dest="domains",
        action="append",
        choices=["kubernetes", "intel", "networking"],
        help="Filter to one or more domains (default: kubernetes and networking).",
    )
    parser.add_argument(
        "--document-id",
        dest="document_ids",
        action="append",
        help="Filter to one or more specific document_id values.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live Pinecone ingestion (defaults to offline dry-run).",
    )
    parser.add_argument(
        "--force-reprocess",
        action="store_true",
        help="Force reprocessing of selected documents even if unchanged.",
    )
    args = parser.parse_args()

    try:
        return run_ingestion(
            manifest_path=args.manifest,
            raw_root=args.raw_root,
            registry_dir=args.registry_dir,
            domains=args.domains,
            document_ids=args.document_ids,
            live=args.live,
            force_reprocess=args.force_reprocess,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
