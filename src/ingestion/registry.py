"""Phase 2H persistent ingestion registry, atomic staging, and single-writer locking.

Security, Concurrency & Durability Notes:
    - Trusted directory assumption: ``state_dir`` (default ``data/processed``) is
      assumed to sit under a locally controlled workspace directory. Every path
      operation validates against symbolic links, NTFS directory junctions /
      reparse points, special files, path traversal, and unexpected hard links.
    - Atomic replacement semantics: JSON artifacts are written with ``O_CREAT |
      O_EXCL`` into a temp file in the same directory, flushed and ``os.fsync``ed,
      and swapped via ``os.replace``. Directory ``fsync`` runs on POSIX when
      supported and is unavailable on standard Windows directory descriptors. Local
      atomic replacement does NOT provide a distributed transaction with Pinecone.
    - Single-writer locking: Uses OS kernel advisory non-blocking locks
      (``msvcrt.locking`` on Windows; ``fcntl.flock`` on POSIX) paired with crash
      state metadata inside ``ingestion.lock``. Malformed, partial, or un-released
      (``status="active"``) locks fail closed; stale-lock recovery requires
      explicit operator confirmation (``confirm_writer_quiescence=True``) while
      holding the OS advisory lock (guaranteeing no active local writer exists).
    - Staging privacy & integrity: ``staging/`` temporarily holds chunk text and
      embeddings for incomplete ingestion/retirement states only. ``.gitignore``
      is not an access control, POSIX ``0600`` mode does not enforce Windows
      ACLs, unlinking is not cryptographic/secure erasure, and the SHA-256 staging
      digest detects accidental corruption rather than malicious local tampering.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from config.settings import Settings
from src.ingestion.models import (
    _STAGING_FILENAME_PATTERN,
    IngestionLifecycleState,
    IngestionLockError,
    IngestionLockMetadata,
    IngestionPipelineError,
    IngestionRecoveryError,
    IngestionRegistryEntry,
    IngestionRegistryState,
    InvalidStateTransitionError,
    PathSecurityError,
    RegistryCorruptionError,
    RegistryNamespaceMap,
    RegistryPersistenceError,
    RegistryTargetScope,
    StagedPreparedVectors,
    TargetScopeMismatchError,
)
from src.ingestion.vector_store import (
    FINGERPRINT_SCHEMA_VERSION,
    PreparedDocumentVectors,
)
from src.logging import get_logger

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = get_logger(__name__)

DEFAULT_REGISTRY_DIR = Path("data/processed")
REGISTRY_FILENAME = "ingestion_registry.json"
LOCK_FILENAME = "ingestion.lock"
STAGING_SUBDIR = "staging"

_HASH_CHUNK_BYTES = 65_536
_MAX_REGISTRY_BYTES = 16 * 1024 * 1024
_MAX_STAGING_BYTES = 64 * 1024 * 1024
_MAX_LOCK_BYTES = 64 * 1024

_ALLOWED_TRANSITIONS: dict[
    IngestionLifecycleState | None, frozenset[IngestionLifecycleState]
] = {
    None: frozenset({"PENDING_UPSERT"}),
    "COMPLETED": frozenset({"PENDING_UPSERT"}),
    "PENDING_UPSERT": frozenset({"PENDING_UPSERT", "UPSERTED_UNVERIFIED"}),
    "UPSERTED_UNVERIFIED": frozenset(
        {"UPSERTED_UNVERIFIED", "VERIFIED_PENDING_RETIRE", "COMPLETED"}
    ),
    "VERIFIED_PENDING_RETIRE": frozenset({"VERIFIED_PENDING_RETIRE", "COMPLETED"}),
}


def _stat_no_follow(path: Path) -> os.stat_result | None:
    """Return lstat result or None when path does not exist."""
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError:
        raise PathSecurityError("Unable to inspect filesystem path metadata") from None


def _is_reparse_or_link(st: os.stat_result) -> bool:
    """Return True if stat metadata indicates symlink, junction, or reparse point."""
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0) or 0
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0) or 0
    return bool(reparse_flag and (attrs & reparse_flag))


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Fail closed when JSON contains duplicate object keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RegistryCorruptionError(
                "Duplicate JSON object key detected in persisted state"
            )
        result[key] = value
    return result


def _reject_non_finite_json_constant(token: str) -> Any:
    """Fail closed when JSON contains NaN, Infinity, or -Infinity."""
    raise RegistryCorruptionError(
        "Non-finite numeric JSON constant rejected in persisted state"
    )


def _validate_ancestor_components(state_dir: Path) -> None:
    """Walk all ancestor components from filesystem root to state_dir.parent.

    Reject any existing ancestor that is a symlink, junction, reparse point, or
    non-directory. Missing components are permitted (they will be created later).
    """
    anchor = state_dir.anchor
    for ancestor in reversed(state_dir.parents):
        if str(ancestor) in ("", ".", anchor):
            continue
        st = _stat_no_follow(ancestor)
        if st is None:
            continue  # Not yet created — allowed.
        if _is_reparse_or_link(st):
            raise PathSecurityError(
                f"Ancestor path component is a symlink or reparse point: {ancestor}"
            )
        if not stat.S_ISDIR(st.st_mode):
            raise PathSecurityError(
                f"Ancestor path component is not a directory: {ancestor}"
            )


def _validate_state_dir(state_dir: Path) -> Path:
    """Validate and resolve a trusted local state directory cleanly."""
    if not isinstance(state_dir, Path):
        raise TypeError("state_dir must be a pathlib.Path instance")
    if "\x00" in str(state_dir):
        raise PathSecurityError("state_dir contains NUL byte")

    _validate_ancestor_components(state_dir)

    st = _stat_no_follow(state_dir)
    if st is not None:
        if _is_reparse_or_link(st):
            raise PathSecurityError(
                "state_dir cannot be a symlink, junction, or reparse point"
            )
        if not stat.S_ISDIR(st.st_mode):
            raise PathSecurityError("state_dir path exists and is not a directory")
    else:
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise RegistryPersistenceError(
                "Failed creating registry state directory", replaced_target=False
            ) from None
        st = _stat_no_follow(state_dir)
        if st is None or _is_reparse_or_link(st) or not stat.S_ISDIR(st.st_mode):
            raise PathSecurityError("Created state_dir failed directory safety checks")

    try:
        resolved = state_dir.resolve(strict=True)
    except OSError:
        raise PathSecurityError("Unable to resolve registry state directory") from None
    return resolved


def _ensure_trusted_subdir(base_dir_resolved: Path, name: str) -> Path:
    """Validate or create a safe direct subdirectory inside base_dir_resolved."""
    if "/" in name or "\\" in name or ".." in name or not name:
        raise PathSecurityError("Invalid subdirectory name")
    target = base_dir_resolved / name
    st = _stat_no_follow(target)
    if st is not None:
        if _is_reparse_or_link(st):
            raise PathSecurityError(
                "Registry subdirectory cannot be a symlink or reparse point"
            )
        if not stat.S_ISDIR(st.st_mode):
            raise PathSecurityError(
                "Registry subdirectory path exists and is not a directory"
            )
    else:
        try:
            target.mkdir(mode=0o700, exist_ok=True)
        except OSError:
            raise RegistryPersistenceError(
                "Failed creating registry subdirectory", replaced_target=False
            ) from None
        st = _stat_no_follow(target)
        if st is None or _is_reparse_or_link(st) or not stat.S_ISDIR(st.st_mode):
            raise PathSecurityError(
                "Created registry subdirectory failed safety verification"
            )

    try:
        resolved = target.resolve(strict=True)
    except OSError:
        raise PathSecurityError("Unable to resolve registry subdirectory") from None
    if resolved.parent != base_dir_resolved:
        raise PathSecurityError("Subdirectory escaped base registry directory")
    return resolved


def _validate_target_file_safety(
    target_path: Path, *, root_resolved: Path
) -> os.stat_result | None:
    """Verify file path has no links, special files, escapes, or unexpected links."""
    if not target_path.parent.is_relative_to(root_resolved):
        raise PathSecurityError("Target file escapes trusted registry directory")
    st = _stat_no_follow(target_path)
    if st is None:
        return None
    if _is_reparse_or_link(st):
        raise PathSecurityError(
            "Target file cannot be a symlink, junction, or reparse point"
        )
    if not stat.S_ISREG(st.st_mode):
        raise PathSecurityError("Target path exists and is not a regular file")
    nlink = getattr(st, "st_nlink", 1)
    if isinstance(nlink, int) and nlink > 1:
        raise PathSecurityError("Target state file has unexpected multiple hard links")
    try:
        resolved = target_path.resolve(strict=True)
    except OSError:
        raise PathSecurityError("Unable to resolve target file path") from None
    if not resolved.is_relative_to(root_resolved):
        raise PathSecurityError("Resolved target file escapes trusted directory")
    return st


def _read_bounded_regular_bytes(
    target_path: Path,
    *,
    root_resolved: Path,
    max_bytes: int,
    missing_error_cls: type[Exception],
    corrupt_error_cls: type[Exception],
) -> bytes:
    """Safely open and bound-read a regular file without following links."""
    pre_stat = _validate_target_file_safety(target_path, root_resolved=root_resolved)
    if pre_stat is None:
        raise missing_error_cls("Expected persisted artifact does not exist")
    if pre_stat.st_size > max_bytes:
        raise corrupt_error_cls("Persisted artifact exceeds maximum safe byte limit")

    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target_path, open_flags)
    except FileNotFoundError:
        raise missing_error_cls(
            "Expected persisted artifact disappeared before open"
        ) from None
    except OSError:
        raise corrupt_error_cls("Unable to open persisted artifact safely") from None

    try:
        st_open = os.fstat(fd)
        if not stat.S_ISREG(st_open.st_mode):
            raise PathSecurityError("Opened descriptor is not a regular file")
        nlink = getattr(st_open, "st_nlink", 1)
        if isinstance(nlink, int) and nlink > 1:
            raise PathSecurityError("Opened state file has multiple hard links")
        pre_ino = getattr(pre_stat, "st_ino", 0)
        cur_ino = getattr(st_open, "st_ino", 0)
        if (
            pre_ino != 0
            and cur_ino != 0
            and (pre_stat.st_dev, pre_ino) != (st_open.st_dev, cur_ino)
        ):
            raise corrupt_error_cls("Persisted artifact changed identity during open")
        if st_open.st_size > max_bytes:
            raise corrupt_error_cls("Opened artifact exceeds maximum safe byte limit")

        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(_HASH_CHUNK_BYTES, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise corrupt_error_cls(
                    "Persisted artifact grew past maximum allowed read budget"
                )
            chunks.append(chunk)

        st_end = os.fstat(fd)
        if st_end.st_size != total:
            raise corrupt_error_cls(
                "Persisted artifact was modified concurrently during read"
            )
        return b"".join(chunks)
    finally:
        with suppress(OSError):
            os.close(fd)


def _parse_strict_json_bytes(raw_bytes: bytes, *, context: str) -> dict[str, Any]:
    """Decode UTF-8 and parse JSON object rejecting duplicate keys and NaN/Inf."""
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise RegistryCorruptionError(f"{context} contains invalid UTF-8") from None
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_non_finite_json_constant,
        )
    except RegistryCorruptionError:
        raise
    except (json.JSONDecodeError, ValueError):
        raise RegistryCorruptionError(f"{context} contains malformed JSON") from None
    if not isinstance(parsed, dict):
        raise RegistryCorruptionError(f"{context} root must be a JSON object")
    return parsed


def _fsync_directory_best_effort(directory: Path) -> None:
    """Sync parent directory on POSIX after os.replace; skip unsupported Windows."""
    if os.name != "posix":
        return
    o_directory = getattr(os, "O_DIRECTORY", 0)
    fd = os.open(directory, os.O_RDONLY | o_directory)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(
    target_path: Path,
    payload_bytes: bytes,
    *,
    root_resolved: Path,
) -> None:
    """Write bytes atomically in the same directory with flush/fsync/replace.

    Distinguishes pre-replacement failures (``replaced_target=False``, prior file
    intact) from post-replacement directory fsync failures (``replaced_target=True``).
    """
    _validate_target_file_safety(target_path, root_resolved=root_resolved)
    parent = target_path.parent
    tmp_name = f".{target_path.name}.{secrets.token_hex(12)}.tmp"
    tmp_path = parent / tmp_name

    open_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    replaced = False
    fd: int | None = None
    try:
        try:
            fd = os.open(tmp_path, open_flags, 0o600)
        except OSError:
            raise RegistryPersistenceError(
                "Failed creating temporary file for atomic persistence",
                replaced_target=False,
            ) from None

        try:
            view = memoryview(payload_bytes)
            written = 0
            while written < len(payload_bytes):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        except OSError:
            raise RegistryPersistenceError(
                "Failed writing or syncing temporary state file",
                replaced_target=False,
            ) from None
        finally:
            with suppress(OSError):
                os.close(fd)
            fd = None

        try:
            os.replace(tmp_path, target_path)
            replaced = True
        except OSError:
            raise RegistryPersistenceError(
                "Atomic os.replace failed preserving existing target file",
                replaced_target=False,
            ) from None

        try:
            _fsync_directory_best_effort(parent)
        except OSError:
            raise RegistryPersistenceError(
                "Directory synchronization failed after atomic file replacement",
                replaced_target=True,
            ) from None
    finally:
        if fd is not None:
            with suppress(OSError):
                os.close(fd)
        if not replaced:
            try:
                if _stat_no_follow(tmp_path) is not None:
                    os.unlink(tmp_path)
            except OSError:
                pass


def _acquire_os_advisory_lock(fd: int) -> None:
    """Acquire non-blocking exclusive OS lock on open file descriptor."""
    try:
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise IngestionLockError(
            "Ingestion lock is currently held by another active writer"
        ) from None


def _release_os_advisory_lock(fd: int) -> None:
    """Release OS advisory lock on open file descriptor cleanly."""
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _read_lock_fd_bounded(fd: int) -> bytes:
    """Read bounded bytes directly from already-locked file descriptor."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise PathSecurityError("Lock file descriptor is not a regular file")
    nlink = getattr(st, "st_nlink", 1)
    if isinstance(nlink, int) and nlink > 1:
        raise PathSecurityError("Lock file has multiple hard links")
    if st.st_size > _MAX_LOCK_BYTES:
        raise IngestionLockError("Lock file exceeds maximum allowed byte size")

    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(fd, min(_HASH_CHUNK_BYTES, _MAX_LOCK_BYTES - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > _MAX_LOCK_BYTES:
            raise IngestionLockError("Lock file exceeds maximum allowed byte size")
        chunks.append(chunk)
    return b"".join(chunks)


def _write_lock_fd(fd: int, metadata: IngestionLockMetadata) -> None:
    """Overwrite and fsync lock metadata while OS advisory lock is held."""
    encoded = json.dumps(
        metadata.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    view = memoryview(encoded)
    written = 0
    while written < len(encoded):
        written += os.write(fd, view[written:])
    os.fsync(fd)


class IngestionLockHandle:
    """Active single-writer OS-locked handle enforcing ownership-checked release."""

    def __init__(
        self,
        *,
        lock_path: Path,
        fd: int,
        metadata: IngestionLockMetadata,
    ) -> None:
        self._lock_path = lock_path
        self._fd: int | None = fd
        self._metadata = metadata
        self._released = False

    @property
    def metadata(self) -> IngestionLockMetadata:
        """Return immutable lock ownership metadata for this handle."""
        return self._metadata

    def release(self) -> None:
        """Verify ownership token inside the locked descriptor and mark released."""
        if self._released or self._fd is None:
            return
        fd = self._fd
        try:
            raw = _read_lock_fd_bounded(fd)
            if not raw:
                raise IngestionLockError(
                    "Lock file became empty while ownership was expected"
                )
            parsed = _parse_strict_json_bytes(raw, context="Lock file")
            current = IngestionLockMetadata.model_validate(parsed)
            if (
                current.status != "active"
                or current.lock_token != self._metadata.lock_token
            ):
                raise IngestionLockError(
                    "Lock ownership changed unexpectedly before release"
                )
            released_meta = IngestionLockMetadata(
                status="released",
                lock_token=self._metadata.lock_token,
                pid=self._metadata.pid,
                hostname=self._metadata.hostname,
                operation=self._metadata.operation,
                acquired_at=self._metadata.acquired_at,
                released_at=datetime.now(UTC),
            )
            _write_lock_fd(fd, released_meta)
        except IngestionLockError:
            raise
        except Exception:
            raise IngestionLockError(
                "Failed verifying or updating ingestion lock during release"
            ) from None
        finally:
            self._released = True
            self._fd = None
            with suppress(OSError):
                _release_os_advisory_lock(fd)
            with suppress(OSError):
                os.close(fd)


def build_target_scope(
    *,
    settings: Settings,
    index_host: str,
    embedding_model_revision: str | None,
    revision_verified: bool,
) -> RegistryTargetScope:
    """Construct immutable RegistryTargetScope from validated configuration."""
    return RegistryTargetScope(
        provider="pinecone",
        index_name=settings.pinecone_index_name,
        index_host=index_host,
        namespaces=RegistryNamespaceMap(
            kubernetes=settings.pinecone_namespace_kubernetes,
            intel=settings.pinecone_namespace_intel,
            networking=settings.pinecone_namespace_networking,
        ),
        embedding_model_name=settings.embedding_model_name,
        embedding_model_revision=embedding_model_revision,
        revision_verified=revision_verified,
        embedding_dimension=settings.embedding_dimension,
        metric=settings.pinecone_metric,
        device=settings.embedding_device,
        normalization="l2",
        fingerprint_schema_version=FINGERPRINT_SCHEMA_VERSION,
    )


def validate_target_scope_compatibility(
    existing: RegistryTargetScope,
    current: RegistryTargetScope,
) -> None:
    """Refuse incompatible storage target or embedding-space configuration."""
    if not isinstance(existing, RegistryTargetScope) or not isinstance(
        current, RegistryTargetScope
    ):
        raise TypeError("RegistryTargetScope instances required")
    mismatches: list[str] = []
    if existing.index_name != current.index_name:
        mismatches.append("index_name")
    if existing.index_host != current.index_host:
        mismatches.append("index_host")
    if existing.namespaces != current.namespaces:
        mismatches.append("namespaces")
    if existing.embedding_model_name != current.embedding_model_name:
        mismatches.append("embedding_model_name")
    if existing.embedding_model_revision != current.embedding_model_revision:
        mismatches.append("embedding_model_revision")
    if existing.revision_verified != current.revision_verified:
        mismatches.append("revision_verified")
    if existing.embedding_dimension != current.embedding_dimension:
        mismatches.append("embedding_dimension")
    if existing.metric != current.metric:
        mismatches.append("metric")
    if existing.device != current.device:
        mismatches.append("device")
    if existing.normalization != current.normalization:
        mismatches.append("normalization")
    if existing.fingerprint_schema_version != current.fingerprint_schema_version:
        mismatches.append("fingerprint_schema_version")
    if mismatches:
        raise TargetScopeMismatchError(
            "Persisted registry target/embedding scope is incompatible with active "
            f"configuration ({', '.join(mismatches)})"
        )


def validate_state_transition(
    current_state: IngestionLifecycleState | None,
    next_state: IngestionLifecycleState,
) -> None:
    """Enforce allowed lifecycle state transitions."""
    allowed = _ALLOWED_TRANSITIONS.get(current_state, frozenset())
    if next_state not in allowed:
        raise InvalidStateTransitionError(
            f"Invalid registry state transition from {current_state!r} to "
            f"{next_state!r}"
        )


class IngestionRegistry:
    """Local single-writer atomic JSON registry and transient staging store."""

    def __init__(self, state_dir: Path = DEFAULT_REGISTRY_DIR) -> None:
        self._state_dir_raw = state_dir
        self._state_dir: Path | None = None

    @property
    def state_dir_path(self) -> Path:
        """Return validated resolved state directory (creating safely if absent)."""
        if self._state_dir is None:
            self._state_dir = _validate_state_dir(self._state_dir_raw)
        return self._state_dir

    @property
    def registry_path(self) -> Path:
        """Return path to ``ingestion_registry.json``."""
        return self._state_dir_raw / REGISTRY_FILENAME

    @property
    def lock_path(self) -> Path:
        """Return path to ``ingestion.lock``."""
        return self._state_dir_raw / LOCK_FILENAME

    def _resolved_existing_dir(self) -> Path | None:
        """Inspect state_dir without creating it (used by read-only inspection)."""
        if not isinstance(self._state_dir_raw, Path):
            raise TypeError("state_dir must be a pathlib.Path instance")
        if "\x00" in str(self._state_dir_raw):
            raise PathSecurityError("state_dir contains NUL byte")
        _validate_ancestor_components(self._state_dir_raw)
        st = _stat_no_follow(self._state_dir_raw)
        if st is None:
            return None
        if _is_reparse_or_link(st):
            raise PathSecurityError(
                "state_dir cannot be a symlink, junction, or reparse point"
            )
        if not stat.S_ISDIR(st.st_mode):
            raise PathSecurityError("state_dir exists and is not a directory")
        try:
            return self._state_dir_raw.resolve(strict=True)
        except OSError:
            raise PathSecurityError("Unable to resolve existing state_dir") from None

    def inspect_lock_readonly(self) -> IngestionLockMetadata | None:
        """Inspect lock file cleanly without acquiring or breaking it."""
        resolved_dir = self._resolved_existing_dir()
        if resolved_dir is None:
            return None
        lock_file = resolved_dir / LOCK_FILENAME
        if _stat_no_follow(lock_file) is None:
            return None
        raw = _read_bounded_regular_bytes(
            lock_file,
            root_resolved=resolved_dir,
            max_bytes=_MAX_LOCK_BYTES,
            missing_error_cls=IngestionLockError,
            corrupt_error_cls=IngestionLockError,
        )
        if not raw:
            return None
        parsed = _parse_strict_json_bytes(raw, context="Lock file")
        try:
            return IngestionLockMetadata.model_validate(parsed)
        except Exception:
            raise RegistryCorruptionError(
                "Lock file failed schema validation"
            ) from None

    @contextmanager
    def acquire_lock(
        self, *, operation: str = "ingest"
    ) -> Iterator[IngestionLockHandle]:
        """Acquire exclusive OS-backed writer lock across ingestion lifecycle."""
        resolved_dir = self.state_dir_path
        lock_file = resolved_dir / LOCK_FILENAME
        _validate_target_file_safety(lock_file, root_resolved=resolved_dir)

        open_flags = (
            os.O_RDWR
            | os.O_CREAT
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            fd = os.open(lock_file, open_flags, 0o600)
        except OSError:
            raise IngestionLockError("Unable to open ingestion lock file") from None

        handle: IngestionLockHandle | None = None
        locked = False
        try:
            _acquire_os_advisory_lock(fd)
            locked = True
            _validate_target_file_safety(lock_file, root_resolved=resolved_dir)
            raw = _read_lock_fd_bounded(fd)
            if raw:
                try:
                    parsed = _parse_strict_json_bytes(raw, context="Lock file")
                    prior = IngestionLockMetadata.model_validate(parsed)
                except RegistryCorruptionError:
                    raise IngestionLockError(
                        "Malformed ingestion lock file; inspect state and run "
                        "explicit stale-lock recovery"
                    ) from None
                except Exception:
                    raise IngestionLockError(
                        "Invalid ingestion lock metadata; inspect state and run "
                        "explicit stale-lock recovery"
                    ) from None
                if prior.status != "released":
                    raise IngestionLockError(
                        "Unclean active ingestion lock left by prior interrupted "
                        "writer; verify writer quiescence and clear stale lock"
                    )

            metadata = IngestionLockMetadata(
                status="active",
                lock_token=secrets.token_hex(32),
                pid=os.getpid(),
                hostname=socket.gethostname() or "localhost",
                operation=operation,
                acquired_at=datetime.now(UTC),
            )
            _write_lock_fd(fd, metadata)
            handle = IngestionLockHandle(lock_path=lock_file, fd=fd, metadata=metadata)
        except Exception:
            if locked:
                with suppress(OSError):
                    _release_os_advisory_lock(fd)
            with suppress(OSError):
                os.close(fd)
            raise

        release_error: BaseException | None = None
        try:
            yield handle
        finally:
            try:
                handle.release()
            except IngestionLockError as exc:
                release_error = exc
        if release_error is not None:
            raise release_error

    def clear_stale_lock(
        self,
        *,
        confirm_writer_quiescence: bool = False,
        expected_lock_token: str | None = None,
    ) -> IngestionLockMetadata | None:
        """Explicitly clear an unclean/crashed lock under OS lock + confirmation.

        Refuses automatic age/PID-based takeover, refuses token-only proof without
        ``confirm_writer_quiescence=True``, and fails fast at OS advisory lock
        acquisition if any live local writer still holds ``ingestion.lock``.
        """
        if confirm_writer_quiescence is not True:
            raise IngestionLockError(
                "Clearing a stale lock requires explicit confirm_writer_quiescence=True"
            )
        resolved_dir = self._resolved_existing_dir()
        if resolved_dir is None:
            return None
        lock_file = resolved_dir / LOCK_FILENAME
        if _stat_no_follow(lock_file) is None:
            return None

        _validate_target_file_safety(lock_file, root_resolved=resolved_dir)
        open_flags = (
            os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            fd = os.open(lock_file, open_flags, 0o600)
        except FileNotFoundError:
            return None
        except OSError:
            raise IngestionLockError(
                "Unable to open ingestion lock file for stale-lock recovery"
            ) from None

        locked = False
        try:
            _acquire_os_advisory_lock(fd)
            locked = True
            raw = _read_lock_fd_bounded(fd)
            prior: IngestionLockMetadata | None = None
            if raw:
                try:
                    parsed = _parse_strict_json_bytes(raw, context="Lock file")
                    prior = IngestionLockMetadata.model_validate(parsed)
                except Exception:
                    if expected_lock_token is not None:
                        raise IngestionLockError(
                            "Corrupted lock file cannot satisfy expected_lock_token"
                        ) from None
            if expected_lock_token is not None and (
                prior is None or prior.lock_token != expected_lock_token
            ):
                raise IngestionLockError("Lock token did not match expected_lock_token")
            cleared = IngestionLockMetadata(
                status="released",
                lock_token=(
                    prior.lock_token if prior is not None else secrets.token_hex(32)
                ),
                pid=(prior.pid if prior is not None else os.getpid()),
                hostname=(
                    prior.hostname
                    if prior is not None
                    else (socket.gethostname() or "localhost")
                ),
                operation="stale_lock_cleared",
                acquired_at=(
                    prior.acquired_at if prior is not None else datetime.now(UTC)
                ),
                released_at=datetime.now(UTC),
            )
            _write_lock_fd(fd, cleared)
            logger.warning(
                "ingestion_stale_lock_cleared",
                prior_status=prior.status if prior else "malformed",
            )
            return prior
        finally:
            if locked:
                with suppress(OSError):
                    _release_os_advisory_lock(fd)
            with suppress(OSError):
                os.close(fd)

    def load_state_if_exists(
        self, *, readonly: bool = True
    ) -> IngestionRegistryState | None:
        """Load and strictly validate registry JSON, failing closed on corruption."""
        resolved_dir = (
            self._resolved_existing_dir() if readonly else self.state_dir_path
        )
        if resolved_dir is None:
            return None
        reg_file = resolved_dir / REGISTRY_FILENAME
        if _stat_no_follow(reg_file) is None:
            return None

        raw = _read_bounded_regular_bytes(
            reg_file,
            root_resolved=resolved_dir,
            max_bytes=_MAX_REGISTRY_BYTES,
            missing_error_cls=RegistryCorruptionError,
            corrupt_error_cls=RegistryCorruptionError,
        )
        if not raw:
            raise RegistryCorruptionError("Persisted ingestion registry file is empty")
        parsed = _parse_strict_json_bytes(raw, context="Ingestion registry")
        try:
            return IngestionRegistryState.model_validate(parsed)
        except Exception:
            raise RegistryCorruptionError(
                "Persisted ingestion registry failed schema validation"
            ) from None

    def load_or_initialize_state(
        self, *, target_scope: RegistryTargetScope
    ) -> IngestionRegistryState:
        """Load persisted state (verifying target scope) or initialize empty state."""
        existing = self.load_state_if_exists(readonly=False)
        if existing is not None:
            validate_target_scope_compatibility(existing.target_scope, target_scope)
            return existing
        now = datetime.now(UTC)
        return IngestionRegistryState(
            created_at=now,
            updated_at=now,
            target_scope=target_scope,
            entries=MappingProxyType({}),
        )

    def _require_active_lock(self, lock_handle: IngestionLockHandle) -> None:
        """Raise IngestionLockError when lock_handle is None, released, or foreign."""
        if lock_handle is None:
            raise IngestionLockError("Registry mutation requires an active lock handle")
        if not isinstance(lock_handle, IngestionLockHandle):
            raise IngestionLockError("lock_handle must be an IngestionLockHandle")
        if lock_handle._released or lock_handle._fd is None:
            raise IngestionLockError(
                "Cannot mutate registry with an already-released lock handle"
            )
        expected_lock_path = self.state_dir_path / LOCK_FILENAME
        if lock_handle._lock_path != expected_lock_path:
            raise IngestionLockError(
                "Lock handle does not belong to this registry directory"
            )

    def save_state(
        self,
        state: IngestionRegistryState,
        *,
        lock_handle: IngestionLockHandle,
    ) -> IngestionRegistryState:
        """Atomically persist validated registry state, updating ``updated_at``."""
        self._require_active_lock(lock_handle)
        if not isinstance(state, IngestionRegistryState):
            raise TypeError("state must be an IngestionRegistryState instance")
        resolved_dir = self.state_dir_path
        now = max(datetime.now(UTC), state.created_at)
        updated_state = IngestionRegistryState(
            schema_version=state.schema_version,
            created_at=state.created_at,
            updated_at=now,
            target_scope=state.target_scope,
            entries=state.entries,
        )
        try:
            serialized = json.dumps(
                updated_state.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError):
            raise RegistryPersistenceError(
                "Failed serializing registry state", replaced_target=False
            ) from None
        if len(serialized) > _MAX_REGISTRY_BYTES:
            raise RegistryPersistenceError(
                "Serialized registry exceeds maximum allowed byte size",
                replaced_target=False,
            )
        _atomic_write_bytes(
            resolved_dir / REGISTRY_FILENAME,
            serialized,
            root_resolved=resolved_dir,
        )
        return updated_state

    def with_updated_entry(
        self,
        state: IngestionRegistryState,
        entry: IngestionRegistryEntry,
    ) -> IngestionRegistryState:
        """Return new immutable registry state after validating entry transition."""
        if not isinstance(state, IngestionRegistryState):
            raise TypeError("state must be IngestionRegistryState")
        if not isinstance(entry, IngestionRegistryEntry):
            raise TypeError("entry must be IngestionRegistryEntry")
        prior = state.entries.get(entry.document_id)
        validate_state_transition(
            prior.state if prior is not None else None, entry.state
        )
        expected_ns = state.target_scope.namespaces.for_domain(entry.domain)
        if entry.namespace != expected_ns:
            raise IngestionPipelineError(
                "Entry namespace does not match registry target_scope"
            )
        new_map = dict(state.entries)
        new_map[entry.document_id] = entry
        return IngestionRegistryState(
            schema_version=state.schema_version,
            created_at=state.created_at,
            updated_at=max(datetime.now(UTC), state.created_at),
            target_scope=state.target_scope,
            entries=MappingProxyType({k: new_map[k] for k in sorted(new_map.keys())}),
        )

    def stage_prepared_vectors(
        self,
        prepared: PreparedDocumentVectors,
        *,
        target_scope: RegistryTargetScope,
        lock_handle: IngestionLockHandle,
    ) -> tuple[str, str]:
        """Atomically stage PreparedDocumentVectors and return (filename, sha256)."""
        self._require_active_lock(lock_handle)
        if not isinstance(prepared, PreparedDocumentVectors):
            raise TypeError("prepared must be PreparedDocumentVectors")
        resolved_dir = self.state_dir_path
        staging_dir = _ensure_trusted_subdir(resolved_dir, STAGING_SUBDIR)

        staged = StagedPreparedVectors(
            document_id=prepared.document_id,
            content_hash_sha256=prepared.content_hash_sha256,
            ingestion_fingerprint=prepared.ingestion_fingerprint,
            index_name=target_scope.index_name,
            index_host=target_scope.index_host,
            namespace=prepared.namespace,
            embedding_model_name=target_scope.embedding_model_name,
            embedding_model_revision=target_scope.embedding_model_revision,
            embedding_dimension=target_scope.embedding_dimension,
            metric=target_scope.metric,
            records=prepared.records,
            config_snapshot=prepared.config_snapshot,
            staged_at=datetime.now(UTC),
        )
        filename = (
            f"{prepared.document_id}__{prepared.ingestion_fingerprint}.staging.json"
        )
        if not _STAGING_FILENAME_PATTERN.fullmatch(filename):
            raise PathSecurityError("Generated staging filename failed validation")
        try:
            payload_bytes = json.dumps(
                staged.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError):
            raise RegistryPersistenceError(
                "Failed serializing staged prepared vectors", replaced_target=False
            ) from None
        if len(payload_bytes) > _MAX_STAGING_BYTES:
            raise RegistryPersistenceError(
                "Serialized staging payload exceeds maximum byte budget",
                replaced_target=False,
            )

        sha_hex = hashlib.sha256(payload_bytes).hexdigest()
        _atomic_write_bytes(
            staging_dir / filename,
            payload_bytes,
            root_resolved=staging_dir,
        )
        logger.info(
            "prepared_vectors_staged",
            document_id=prepared.document_id,
            namespace=prepared.namespace,
            record_count=len(prepared.records),
            staging_sha_prefix=sha_hex[:12],
        )
        return filename, sha_hex

    def load_staged_vectors(
        self,
        entry: IngestionRegistryEntry,
        *,
        target_scope: RegistryTargetScope,
    ) -> PreparedDocumentVectors:
        """Load, integrity-verify, and scope-check staged records for recovery."""
        if (
            entry.pending_staging_filename is None
            or entry.pending_staging_sha256 is None
        ):
            raise IngestionRecoveryError(
                "Registry entry references no staging artifact for recovery"
            )
        if not _STAGING_FILENAME_PATTERN.fullmatch(entry.pending_staging_filename):
            raise PathSecurityError("Entry staging filename is invalid")

        resolved_dir = self._resolved_existing_dir()
        if resolved_dir is None:
            raise IngestionRecoveryError(
                "Registry state directory does not exist for staging recovery"
            )
        staging_dir = _ensure_trusted_subdir(resolved_dir, STAGING_SUBDIR)
        staging_file = staging_dir / entry.pending_staging_filename

        try:
            raw = _read_bounded_regular_bytes(
                staging_file,
                root_resolved=staging_dir,
                max_bytes=_MAX_STAGING_BYTES,
                missing_error_cls=IngestionRecoveryError,
                corrupt_error_cls=RegistryCorruptionError,
            )
        except PathSecurityError:
            raise
        except RegistryCorruptionError:
            raise
        except IngestionRecoveryError:
            raise

        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != entry.pending_staging_sha256:
            raise IngestionRecoveryError(
                "Staging artifact SHA-256 digest disagreed with registry checksum"
            )

        parsed = _parse_strict_json_bytes(raw, context="Staging artifact")
        try:
            staged = StagedPreparedVectors.model_validate(parsed)
        except Exception:
            raise RegistryCorruptionError(
                "Staging artifact failed schema validation"
            ) from None

        expected_fp = (
            entry.active_ingestion_fingerprint
            if entry.state == "VERIFIED_PENDING_RETIRE"
            else entry.pending_ingestion_fingerprint
        )
        expected_ids = (
            entry.active_vector_ids
            if entry.state == "VERIFIED_PENDING_RETIRE"
            else entry.pending_vector_ids
        )
        expected_src_hash = (
            entry.active_source_hash_sha256
            if entry.state == "VERIFIED_PENDING_RETIRE"
            else entry.pending_source_hash_sha256
        )

        if staged.document_id != entry.document_id:
            raise IngestionRecoveryError("Staged document_id mismatched registry entry")
        if staged.ingestion_fingerprint != expected_fp:
            raise IngestionRecoveryError(
                "Staged ingestion_fingerprint mismatched registry entry"
            )
        if staged.content_hash_sha256 != expected_src_hash:
            raise IngestionRecoveryError(
                "Staged content_hash_sha256 mismatched registry entry"
            )
        if (
            staged.index_name != target_scope.index_name
            or staged.index_host != target_scope.index_host
            or staged.namespace != entry.namespace
            or staged.embedding_model_name != target_scope.embedding_model_name
            or staged.embedding_model_revision != target_scope.embedding_model_revision
            or staged.embedding_dimension != target_scope.embedding_dimension
            or staged.metric != target_scope.metric
        ):
            raise IngestionRecoveryError(
                "Staged artifact storage target or embedding config is incompatible"
            )
        staged_ids = tuple(rec.vector_id for rec in staged.records)
        if staged_ids != expected_ids:
            raise IngestionRecoveryError(
                "Staged vector_ids disagreed with registry entry expectations"
            )

        return PreparedDocumentVectors(
            document_id=staged.document_id,
            content_hash_sha256=staged.content_hash_sha256,
            ingestion_fingerprint=staged.ingestion_fingerprint,
            namespace=staged.namespace,
            records=staged.records,
            config_snapshot=staged.config_snapshot,
        )

    def remove_staging_file(
        self, filename: str, *, lock_handle: IngestionLockHandle
    ) -> bool:
        """Delete an explicit validated staging file inside staging directory."""
        self._require_active_lock(lock_handle)
        if not _STAGING_FILENAME_PATTERN.fullmatch(filename):
            raise PathSecurityError("Refusing to delete unsafe staging filename")
        resolved_dir = self._resolved_existing_dir()
        if resolved_dir is None:
            return False
        staging_dir = resolved_dir / STAGING_SUBDIR
        st_dir = _stat_no_follow(staging_dir)
        if st_dir is None:
            return False
        if _is_reparse_or_link(st_dir) or not stat.S_ISDIR(st_dir.st_mode):
            raise PathSecurityError("Unsafe staging directory during cleanup")
        staging_dir_resolved = staging_dir.resolve(strict=True)
        target = staging_dir_resolved / filename
        st = _validate_target_file_safety(target, root_resolved=staging_dir_resolved)
        if st is None:
            return False
        try:
            os.unlink(target)
        except FileNotFoundError:
            return False
        except OSError:
            raise RegistryPersistenceError(
                "Failed deleting completed staging artifact", replaced_target=False
            ) from None
        return True

    def list_orphaned_staging_files(
        self, *, state: IngestionRegistryState | None
    ) -> tuple[str, ...]:
        """List non-recursively any staging files unreferenced by incomplete entries."""
        resolved_dir = self._resolved_existing_dir()
        if resolved_dir is None:
            return ()
        staging_dir = resolved_dir / STAGING_SUBDIR
        st_dir = _stat_no_follow(staging_dir)
        if st_dir is None:
            return ()
        if _is_reparse_or_link(st_dir) or not stat.S_ISDIR(st_dir.st_mode):
            raise PathSecurityError("Unsafe staging directory detected during scan")
        staging_dir_resolved = staging_dir.resolve(strict=True)

        protected: set[str] = set()
        if state is not None:
            for entry in state.entries.values():
                if (
                    entry.state != "COMPLETED"
                    and entry.pending_staging_filename is not None
                ):
                    protected.add(entry.pending_staging_filename)

        orphans: list[str] = []
        with os.scandir(staging_dir_resolved) as it:
            for item in it:
                name = item.name
                if not _STAGING_FILENAME_PATTERN.fullmatch(name):
                    continue
                target = staging_dir_resolved / name
                _validate_target_file_safety(target, root_resolved=staging_dir_resolved)
                if name not in protected:
                    orphans.append(name)
        return tuple(sorted(orphans))

    def cleanup_orphaned_staging(
        self, *, lock_handle: IngestionLockHandle
    ) -> tuple[str, ...]:
        """Safely unlink orphaned staging files not needed by any incomplete entry.

        Always reloads current registry state from disk under the lock to avoid
        deleting staging files referenced by entries that were written since the
        caller's last save.
        """
        self._require_active_lock(lock_handle)
        # Reload current state so we never use a stale snapshot.
        current_state = self.load_state_if_exists(readonly=False)
        orphans = self.list_orphaned_staging_files(state=current_state)
        removed: list[str] = []
        for name in orphans:
            if self.remove_staging_file(name, lock_handle=lock_handle):
                removed.append(name)
        if removed:
            logger.info("orphaned_staging_cleaned", cleaned_count=len(removed))
        return tuple(removed)
