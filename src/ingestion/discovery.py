"""Manifest-driven local document discovery, security containment, and hashing.

Security & Consistency Notes:
    - Symbolic links, Windows directory junctions, and other NTFS reparse-point
      redirections inside ``raw_root`` are rejected without following targets.
    - Metadata comparisons before and after streaming SHA-256 hashing are
      best-effort consistency checks against concurrent modifications and do not
      constitute cryptographic or race-proof guarantees against adversarial local
      filesystem writers.
    - When a filesystem reports an unavailable file identity (``st_ino == 0``),
      duplicate-target detection falls back to ``os.path.samefile``; hard-link
      alias detection cannot be guaranteed if the underlying OS or filesystem does
      not expose unique file identifiers.
"""

import hashlib
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from src.ingestion.models import (
    SUPPORTED_EXTENSION_TO_TYPE,
    CorpusManifest,
    DiscoveredDocument,
    DiscoveryError,
    DiscoveryResult,
    ManifestEntry,
    ManifestValidationError,
    PathSecurityError,
)
from src.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_HASH_CHUNK_SIZE = 65_536
_DEFAULT_MAX_DOCUMENT_BYTES = 26_214_400


def _validate_chunk_size(chunk_size: Any) -> int:
    """Validate that streaming chunk_size is a positive non-boolean integer."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("chunk_size must be a positive integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    return chunk_size


def _validate_max_bytes(max_bytes: Any) -> int:
    """Validate that max_bytes is a positive non-boolean integer."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    return max_bytes


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Fail fast if a JSON object contains duplicate keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ManifestValidationError(
                "Duplicate JSON object key detected in manifest"
            )
        result[key] = value
    return result


def _stat_no_follow(path: Path) -> os.stat_result:
    """Inspect path metadata without following symlinks or reparse points."""
    try:
        return os.lstat(path)
    except FileNotFoundError:
        raise DiscoveryError("Target path or parent directory does not exist") from None
    except OSError:
        raise DiscoveryError("Unable to inspect target path metadata") from None


def _is_reparse_from_stat(st: os.stat_result) -> bool:
    """Return True if stat metadata indicates a symlink, junction, or reparse point.

    Uses ``stat.S_ISLNK`` and ``stat.FILE_ATTRIBUTE_REPARSE_POINT`` for Python
    3.11 compatibility on Windows (where ``Path.is_junction()`` does not exist).
    """
    if stat.S_ISLNK(st.st_mode):
        return True

    attrs = getattr(st, "st_file_attributes", 0) or 0
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0) or 0
    return bool(reparse_flag and (attrs & reparse_flag))


def _verify_containment_and_no_links(
    raw_root_resolved: Path, relative_parts: tuple[str, ...]
) -> tuple[Path, os.stat_result]:
    """Walk components under raw_root_resolved, blocking links/junctions/escapes."""
    current = raw_root_resolved
    last_stat: os.stat_result | None = None
    for part in relative_parts:
        current = current / part
        last_stat = _stat_no_follow(current)
        if _is_reparse_from_stat(last_stat):
            raise PathSecurityError(
                "Symbolic links, junctions, and reparse points are not permitted "
                "inside raw_root"
            )

    assert last_stat is not None
    try:
        resolved = current.resolve(strict=True)
    except FileNotFoundError:
        raise DiscoveryError("Manifest target file does not exist") from None
    except OSError:
        raise DiscoveryError("Unable to resolve manifest target path") from None

    if not resolved.is_relative_to(raw_root_resolved):
        raise PathSecurityError("Resolved target escapes raw_root containment boundary")

    return resolved, last_stat


def _metadata_matches_pre_open(
    pre_stat: os.stat_result, stat_before: os.stat_result
) -> bool:
    """Return True if opened descriptor metadata matches pre-open lstat metadata."""
    if not stat.S_ISREG(stat_before.st_mode):
        return False
    if pre_stat.st_size != stat_before.st_size:
        return False
    if pre_stat.st_mtime_ns != stat_before.st_mtime_ns:
        return False
    pre_ino = getattr(pre_stat, "st_ino", 0)
    cur_ino = getattr(stat_before, "st_ino", 0)
    return not (
        pre_ino != 0
        and cur_ino != 0
        and (pre_stat.st_dev, pre_ino) != (stat_before.st_dev, cur_ino)
    )


def _stream_fd_with_consistency_checks(
    target: Path,
    *,
    pre_stat: os.stat_result,
    chunk_size: int = _DEFAULT_HASH_CHUNK_SIZE,
    max_bytes: int | None = None,
    capture_bytes: bool = False,
) -> tuple[str, int, tuple[int, int], bytes]:
    """Stream-hash (and optionally capture) a verified regular file descriptor.

    Returns ``(sha256_hex, bytes_read, (st_dev, st_ino), raw_bytes)``.
    When ``capture_bytes`` is False, ``raw_bytes`` is ``b""`` to keep discovery
    memory bounded.
    """
    if not stat.S_ISREG(pre_stat.st_mode):
        raise DiscoveryError("Target document is not a regular file")

    if max_bytes is not None and pre_stat.st_size > max_bytes:
        raise DiscoveryError("Target document exceeds maximum allowed byte size")

    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target, open_flags)
    except OSError:
        raise DiscoveryError("Unable to open target document for reading") from None

    try:
        stream = os.fdopen(fd, "rb")
    except OSError:
        os.close(fd)
        raise DiscoveryError("Unable to open stream for target document") from None
    except BaseException:
        os.close(fd)
        raise

    try:
        with stream:
            try:
                stat_before = os.fstat(stream.fileno())
            except OSError:
                raise DiscoveryError(
                    "Unable to stat opened document descriptor"
                ) from None

            if not stat.S_ISREG(stat_before.st_mode):
                raise DiscoveryError("Target document is not a regular file")

            if not _metadata_matches_pre_open(pre_stat, stat_before):
                raise DiscoveryError(
                    "Target document was modified or replaced during opening"
                )

            path_stat_before = _stat_no_follow(target)
            if _is_reparse_from_stat(path_stat_before):
                raise PathSecurityError(
                    "Target document became a symlink or reparse point"
                )
            if not _metadata_matches_pre_open(path_stat_before, stat_before):
                raise DiscoveryError("Target document changed identity during open")

            if stat_before.st_size <= 0:
                raise DiscoveryError("Target document file is empty")

            if max_bytes is not None and stat_before.st_size > max_bytes:
                raise DiscoveryError(
                    "Target document exceeds maximum allowed byte size"
                )

            hasher = hashlib.sha256()
            buffer = bytearray() if capture_bytes else None
            bytes_read = 0
            try:
                while chunk := stream.read(chunk_size):
                    next_total = bytes_read + len(chunk)
                    if max_bytes is not None and next_total > max_bytes:
                        raise DiscoveryError(
                            "Target document exceeds maximum allowed byte size"
                        )
                    bytes_read = next_total
                    hasher.update(chunk)
                    if buffer is not None:
                        buffer.extend(chunk)
            except DiscoveryError:
                raise
            except OSError:
                raise DiscoveryError("Error reading target document bytes") from None

            try:
                stat_after = os.fstat(stream.fileno())
            except OSError:
                raise DiscoveryError(
                    "Target document descriptor became unreadable during hashing"
                ) from None

            path_stat_after = _stat_no_follow(target)

            if bytes_read <= 0:
                raise DiscoveryError("Target document file is empty")

            if (
                bytes_read != stat_before.st_size
                or stat_after.st_size != stat_before.st_size
            ):
                raise DiscoveryError("Target document size changed during hashing")

            if stat_after.st_mtime_ns != stat_before.st_mtime_ns:
                raise DiscoveryError(
                    "Target document modification timestamp changed during hashing"
                )

            if (
                stat_before.st_ino != 0
                and stat_after.st_ino != 0
                and (stat_before.st_dev, stat_before.st_ino)
                != (stat_after.st_dev, stat_after.st_ino)
            ):
                raise DiscoveryError(
                    "Target document file identity changed during hashing"
                )

            if not _metadata_matches_pre_open(path_stat_after, stat_before):
                raise DiscoveryError("Target document was modified or replaced on disk")

            return (
                hasher.hexdigest(),
                bytes_read,
                (stat_before.st_dev, stat_before.st_ino),
                bytes(buffer) if buffer is not None else b"",
            )
    except (DiscoveryError, PathSecurityError):
        raise
    except OSError:
        raise DiscoveryError(
            "Filesystem failure while closing document stream"
        ) from None


def _hash_fd_with_consistency_checks(
    target: Path,
    *,
    pre_stat: os.stat_result,
    chunk_size: int = _DEFAULT_HASH_CHUNK_SIZE,
) -> tuple[str, int, tuple[int, int]]:
    """Stream-hash a verified regular file descriptor and detect mid-read changes.

    Returns ``(sha256_hex, bytes_read, (st_dev, st_ino))``.
    """
    digest, bytes_read, file_id, _ = _stream_fd_with_consistency_checks(
        target,
        pre_stat=pre_stat,
        chunk_size=chunk_size,
        max_bytes=None,
        capture_bytes=False,
    )
    return digest, bytes_read, file_id


def read_verified_document_bytes(
    document: DiscoveredDocument,
    *,
    raw_root: Path,
    max_bytes: int = _DEFAULT_MAX_DOCUMENT_BYTES,
) -> bytes:
    """Re-verify containment, byte limit, size, and SHA-256 before reading bytes.

    Args:
        document: Immutable discovery record returned by ``discover_documents``.
        raw_root: Expected corpus raw root boundary containing ``document``.
        max_bytes: Maximum allowed document payload size in bytes.

    Returns:
        Verified raw document bytes matching ``document.content_hash_sha256``.
    """
    if not isinstance(document, DiscoveredDocument):
        raise TypeError("document must be a DiscoveredDocument instance")
    if not isinstance(raw_root, Path):
        raise TypeError("raw_root must be a pathlib.Path instance")
    validated_max_bytes = _validate_max_bytes(max_bytes)

    raw_root_stat = _stat_no_follow(raw_root)
    if _is_reparse_from_stat(raw_root_stat):
        raise PathSecurityError(
            "raw_root cannot be a symbolic link, junction, or reparse point"
        )
    if not stat.S_ISDIR(raw_root_stat.st_mode):
        raise DiscoveryError("raw_root must be an existing directory")

    try:
        raw_root_resolved = raw_root.resolve(strict=True)
    except FileNotFoundError:
        raise DiscoveryError("raw_root directory does not exist") from None
    except OSError:
        raise DiscoveryError("Unable to resolve raw_root directory") from None

    if not document.resolved_path.is_relative_to(raw_root_resolved):
        raise PathSecurityError(
            "Document resolved_path is outside raw_root containment boundary"
        )

    relative_parts = PurePosixPath(document.provenance.relative_path).parts
    reconstructed, pre_stat = _verify_containment_and_no_links(
        raw_root_resolved, relative_parts
    )
    if reconstructed != document.resolved_path:
        raise PathSecurityError(
            "Document resolved_path does not match verified path under raw_root"
        )

    digest, bytes_read, _, payload = _stream_fd_with_consistency_checks(
        reconstructed,
        pre_stat=pre_stat,
        chunk_size=_DEFAULT_HASH_CHUNK_SIZE,
        max_bytes=validated_max_bytes,
        capture_bytes=True,
    )

    if bytes_read != document.file_size_bytes or digest != document.content_hash_sha256:
        raise DiscoveryError("Document content or size changed since discovery")

    return payload


def compute_sha256_streaming(
    file_path: Path,
    *,
    chunk_size: int = _DEFAULT_HASH_CHUNK_SIZE,
) -> tuple[str, int]:
    """Compute SHA-256 hex digest and byte count via bounded-memory streaming.

    Args:
        file_path: Path to a non-empty regular local file.
        chunk_size: Positive non-boolean integer read buffer size in bytes.

    Returns:
        Tuple of ``(sha256_hex_digest, byte_count)``.
    """
    validated_chunk_size = _validate_chunk_size(chunk_size)
    pre_stat = _stat_no_follow(file_path)
    if _is_reparse_from_stat(pre_stat):
        raise PathSecurityError(
            "Symbolic links, junctions, and reparse points are not permitted"
        )
    digest, bytes_read, _ = _hash_fd_with_consistency_checks(
        file_path, pre_stat=pre_stat, chunk_size=validated_chunk_size
    )
    return digest, bytes_read


def _load_manifest(manifest_path: Path) -> CorpusManifest:
    """Read, UTF-8 decode, and strictly validate the corpus manifest JSON."""
    if not manifest_path.exists():
        raise DiscoveryError("Corpus manifest file does not exist")
    if not manifest_path.is_file():
        raise DiscoveryError("Corpus manifest path is not a regular file")

    try:
        raw_bytes = manifest_path.read_bytes()
    except OSError:
        raise DiscoveryError("Unable to read corpus manifest file") from None

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise ManifestValidationError(
            "Unable to decode corpus manifest as UTF-8"
        ) from None

    try:
        parsed_payload = json.loads(
            raw_text, object_pairs_hook=_reject_duplicate_json_keys
        )
    except json.JSONDecodeError:
        raise ManifestValidationError("Corpus manifest contains invalid JSON") from None

    if not isinstance(parsed_payload, dict):
        raise ManifestValidationError("Corpus manifest root must be a JSON object")

    try:
        return CorpusManifest.model_validate(parsed_payload)
    except ValidationError as exc:
        for err in exc.errors():
            if err.get("type") == "path_security":
                raise PathSecurityError(
                    "Manifest entry contains an unsafe relative_path declaration"
                ) from None
        raise ManifestValidationError(
            "Corpus manifest failed schema validation"
        ) from None


def _scan_unlisted_files(
    raw_root_resolved: Path,
    manifest_resolved_paths: set[Path],
) -> tuple[str, ...]:
    """Scan raw_root safely without following linked directories or external targets.

    Policy for unsafe unlisted entries:
        - Symlinks, Windows directory junctions, and reparse points anywhere under
          ``raw_root`` fail discovery with ``PathSecurityError`` without traversing
          or accessing their external targets.
        - Directory containment and link checks are verified prior to descending.
        - Unexpected non-regular special files (not regular files or directories)
          fail discovery with ``DiscoveryError`` without opening them.
    """
    unlisted: list[str] = []
    pending_dirs: list[Path] = [raw_root_resolved]

    while pending_dirs:
        current_dir = pending_dirs.pop()
        try:
            with os.scandir(current_dir) as entries:
                sorted_entries = sorted(entries, key=lambda e: e.name)
        except OSError:
            raise DiscoveryError("Unable to scan raw corpus directory") from None

        for entry in sorted_entries:
            entry_path = Path(entry.path)
            st = _stat_no_follow(entry_path)
            if _is_reparse_from_stat(st):
                raise PathSecurityError(
                    "Unsafe symlink, junction, or reparse point detected inside "
                    "raw_root"
                )

            if stat.S_ISDIR(st.st_mode):
                try:
                    resolved_dir = entry_path.resolve(strict=True)
                except OSError:
                    raise DiscoveryError(
                        "Unable to resolve directory inside raw_root"
                    ) from None
                if not resolved_dir.is_relative_to(raw_root_resolved):
                    raise PathSecurityError(
                        "Directory resolves outside raw_root containment boundary"
                    )
                pending_dirs.append(resolved_dir)
                continue

            if not stat.S_ISREG(st.st_mode):
                raise DiscoveryError(
                    "Unexpected non-regular filesystem entry detected inside raw_root"
                )

            try:
                resolved_entry = entry_path.resolve(strict=True)
            except OSError:
                raise DiscoveryError("Unable to resolve file inside raw_root") from None

            if not resolved_entry.is_relative_to(raw_root_resolved):
                raise PathSecurityError(
                    "Filesystem entry resolves outside raw_root containment boundary"
                )

            if resolved_entry not in manifest_resolved_paths:
                rel_posix = resolved_entry.relative_to(raw_root_resolved).as_posix()
                unlisted.append(rel_posix)

    unlisted.sort()
    return tuple(unlisted)


def _check_samefile_alias(candidate: Path, existing: Path) -> None:
    """Raise PathSecurityError on alias match or DiscoveryError on OS error."""
    try:
        is_same = os.path.samefile(candidate, existing)
    except OSError:
        raise DiscoveryError(
            "Unable to compare filesystem identities for alias detection"
        ) from None
    if is_same:
        raise PathSecurityError(
            "Multiple manifest entries resolve to the same underlying file "
            "(hard-link alias)"
        )


def _discover_single_entry(
    entry: ManifestEntry,
    raw_root_resolved: Path,
    seen_resolved: dict[Path, str],
    reliable_file_ids: dict[tuple[int, int], Path],
    unreliable_identity_paths: list[Path],
    *,
    chunk_size: int,
) -> DiscoveredDocument:
    """Validate containment, regular-file status, and hash for one manifest entry."""
    posix_rel = PurePosixPath(entry.relative_path)
    resolved_target, pre_stat = _verify_containment_and_no_links(
        raw_root_resolved, posix_rel.parts
    )

    if resolved_target in seen_resolved:
        raise PathSecurityError(
            "Multiple manifest entries resolve to the same target file"
        )

    ext = posix_rel.suffix.lower()
    derived_type = SUPPORTED_EXTENSION_TO_TYPE.get(ext)
    if derived_type is None:
        raise DiscoveryError("Target file has an unsupported extension")

    digest, byte_count, file_identity = _hash_fd_with_consistency_checks(
        resolved_target, pre_stat=pre_stat, chunk_size=chunk_size
    )

    dev, ino = file_identity
    if ino != 0:
        if file_identity in reliable_file_ids:
            raise PathSecurityError(
                "Multiple manifest entries resolve to the same underlying file "
                "(hard-link alias)"
            )
        for prev_unreliable in unreliable_identity_paths:
            _check_samefile_alias(resolved_target, prev_unreliable)
        reliable_file_ids[file_identity] = resolved_target
    else:
        for prev_reliable in reliable_file_ids.values():
            _check_samefile_alias(resolved_target, prev_reliable)
        for prev_unreliable in unreliable_identity_paths:
            _check_samefile_alias(resolved_target, prev_unreliable)
        unreliable_identity_paths.append(resolved_target)

    seen_resolved[resolved_target] = entry.document_id

    return DiscoveredDocument(
        provenance=entry,
        resolved_path=resolved_target,
        portable_relative_path=posix_rel.as_posix(),
        file_type=derived_type,
        content_hash_sha256=digest,
        file_size_bytes=byte_count,
        discovered_at=datetime.now(UTC),
    )


def discover_documents(
    manifest_path: Path,
    raw_root: Path,
    *,
    chunk_size: int = _DEFAULT_HASH_CHUNK_SIZE,
) -> DiscoveryResult:
    """Discover and validate local corpus documents from a corpus manifest.

    Args:
        manifest_path: Path to the JSON corpus manifest file.
        raw_root: Root directory containing raw corpus files.
        chunk_size: Positive non-boolean integer streaming hash buffer size in bytes.

    Returns:
        Deterministic ``DiscoveryResult`` sorted by ``document_id``.
    """
    validated_chunk_size = _validate_chunk_size(chunk_size)

    raw_root_stat = _stat_no_follow(raw_root)
    if _is_reparse_from_stat(raw_root_stat):
        raise PathSecurityError("raw_root must not be a symlink or reparse point")
    if not stat.S_ISDIR(raw_root_stat.st_mode):
        raise DiscoveryError("raw_root path is not a directory")

    try:
        raw_root_resolved = raw_root.resolve(strict=True)
    except OSError:
        raise DiscoveryError("Unable to resolve raw_root directory") from None

    manifest = _load_manifest(manifest_path)

    sorted_entries = sorted(manifest.documents, key=lambda e: e.document_id)
    discovered: list[DiscoveredDocument] = []
    seen_resolved: dict[Path, str] = {}
    reliable_file_ids: dict[tuple[int, int], Path] = {}
    unreliable_identity_paths: list[Path] = []
    hash_to_doc_ids: dict[str, list[str]] = {}

    for entry in sorted_entries:
        doc = _discover_single_entry(
            entry,
            raw_root_resolved,
            seen_resolved,
            reliable_file_ids,
            unreliable_identity_paths,
            chunk_size=validated_chunk_size,
        )
        discovered.append(doc)
        hash_to_doc_ids.setdefault(doc.content_hash_sha256, []).append(
            entry.document_id
        )
        logger.info(
            "document_discovered",
            document_id=entry.document_id,
            domain=entry.domain,
            file_type=doc.file_type,
            file_size_bytes=doc.file_size_bytes,
            content_hash_prefix=doc.content_hash_sha256[:12],
        )

    unlisted_files = _scan_unlisted_files(raw_root_resolved, set(seen_resolved.keys()))
    if unlisted_files:
        logger.warning(
            "unlisted_corpus_files_detected",
            unlisted_count=len(unlisted_files),
        )

    duplicate_content_groups = [ids for ids in hash_to_doc_ids.values() if len(ids) > 1]
    if duplicate_content_groups:
        logger.info(
            "identical_content_across_distinct_documents",
            duplicate_group_count=len(duplicate_content_groups),
        )

    total_bytes = sum(doc.file_size_bytes for doc in discovered)
    logger.info(
        "corpus_discovery_completed",
        manifest_schema_version=manifest.schema_version,
        document_count=len(discovered),
        total_bytes=total_bytes,
        unlisted_count=len(unlisted_files),
    )

    return DiscoveryResult(
        manifest_schema_version=manifest.schema_version,
        corpus_name=manifest.corpus_name,
        raw_root=raw_root_resolved,
        documents=tuple(discovered),
        unlisted_files=unlisted_files,
    )
