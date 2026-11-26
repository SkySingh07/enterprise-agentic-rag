"""Reproducible corpus download script driven by data/corpus_manifest.json."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import Settings  # noqa: E402
from src.ingestion.discovery import _load_manifest  # noqa: E402
from src.ingestion.models import CorpusManifest, ManifestEntry  # noqa: E402

_DEFAULT_MANIFEST = Path("data/corpus_manifest.json")
_DEFAULT_RAW_ROOT = Path("data/raw")
_DEFAULT_TIMEOUT_SECONDS = 30
_CHUNK_SIZE_BYTES = 65_536
_USER_AGENT = "enterprise-agentic-rag-corpus-fetcher/1.0"


def _resolve_target_path(raw_root: Path, entry: ManifestEntry) -> Path:
    """Resolve and verify target path containment under raw_root."""
    raw_root_resolved = raw_root.resolve()
    target = (raw_root_resolved / entry.relative_path).resolve()
    if not target.is_relative_to(raw_root_resolved):
        raise ValueError(
            f"Target path for {entry.document_id!r} escapes raw_root: {target}"
        )
    return target


def _download_entry(
    entry: ManifestEntry,
    *,
    raw_root: Path,
    max_bytes: int,
    timeout_seconds: int,
    overwrite: bool,
) -> tuple[str, int]:
    """Download one manifest entry atomically into raw_root.

    Returns:
        Tuple of ``(status, byte_count)`` where status is ``"downloaded"`` or
        ``"skipped"``.
    """
    target = _resolve_target_path(raw_root, entry)
    if target.exists() and not overwrite:
        return "skipped", target.stat().st_size

    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        str(entry.source_url),
        headers={"User-Agent": _USER_AGENT},
    )

    tmp_path: Path | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared_bytes = int(content_length)
                except ValueError:
                    declared_bytes = None
                if declared_bytes is not None and declared_bytes > max_bytes:
                    raise ValueError(
                        f"{entry.document_id}: Content-Length {declared_bytes} exceeds "
                        f"max_document_bytes ({max_bytes})"
                    )

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".part",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                total_bytes = 0
                while True:
                    chunk = response.read(_CHUNK_SIZE_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ValueError(
                            f"{entry.document_id}: download exceeded "
                            f"max_document_bytes ({max_bytes})"
                        )
                    tmp_file.write(chunk)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

        if total_bytes == 0:
            raise ValueError(f"{entry.document_id}: downloaded file is empty")

        os.replace(tmp_path, target)
        tmp_path = None
        return "downloaded", total_bytes
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def fetch_corpus(
    manifest_path: Path,
    raw_root: Path,
    *,
    max_bytes: int,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
    overwrite: bool = False,
) -> int:
    """Validate manifest and download all entries into raw_root."""
    manifest: CorpusManifest = _load_manifest(manifest_path)
    raw_root.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped = 0
    failures: list[str] = []

    for entry in manifest.documents:
        try:
            status, byte_count = _download_entry(
                entry,
                raw_root=raw_root,
                max_bytes=max_bytes,
                timeout_seconds=timeout_seconds,
                overwrite=overwrite,
            )
            if status == "downloaded":
                downloaded += 1
            else:
                skipped += 1
            print(
                f"[{status.upper()}] {entry.document_id} -> "
                f"{entry.relative_path} ({byte_count:,} bytes)"
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            failures.append(f"{entry.document_id}: {exc}")
            print(f"[FAILED] {entry.document_id}: {exc}", file=sys.stderr)

    print(
        f"Summary: {len(manifest.documents)} total, "
        f"{downloaded} downloaded, {skipped} skipped, {len(failures)} failed."
    )
    return 1 if failures else 0


def main() -> int:
    """CLI entrypoint for fetching the local raw corpus."""
    parser = argparse.ArgumentParser(
        description="Download corpus documents declared in data/corpus_manifest.json."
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
        help="Target root directory for downloaded raw documents.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=_DEFAULT_TIMEOUT_SECONDS,
        help="HTTP request timeout in seconds.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing local files instead of skipping them.",
    )
    args = parser.parse_args()

    settings = Settings()
    return fetch_corpus(
        args.manifest,
        args.raw_root,
        max_bytes=settings.max_document_bytes,
        timeout_seconds=args.timeout,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    raise SystemExit(main())
