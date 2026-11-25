"""Offline unit tests for Phase 2C discovery, filesystem security, and hashing."""

import errno
import hashlib
import io
import json
import os
import socket
import stat
import subprocess
import sys
import traceback
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.ingestion.discovery import compute_sha256_streaming, discover_documents
from src.ingestion.models import (
    DiscoveryError,
    ManifestValidationError,
    PathSecurityError,
)
from src.logging import configure_logging


def _write_file(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _write_manifest(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _entry(
    doc_id: str,
    domain: str,
    rel_path: str,
    *,
    title: str = "Official Spec",
    url: str = "https://example.org/docs/spec",
) -> dict[str, Any]:
    return {
        "document_id": doc_id,
        "domain": domain,
        "title": title,
        "source_url": url,
        "relative_path": rel_path,
    }


def test_known_sha256_vector_and_multi_buffer_streaming(tmp_path: Path) -> None:
    """Streaming SHA-256 matches NIST vector and multi-chunk exact byte count."""
    vec_file = _write_file(tmp_path / "abc.txt", b"abc")
    digest, byte_count = compute_sha256_streaming(vec_file, chunk_size=2)
    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert byte_count == 3

    large_payload = b"0123456789abcdef" * 500  # 8,000 bytes
    large_file = _write_file(tmp_path / "large.md", large_payload)
    large_digest, large_bytes = compute_sha256_streaming(large_file, chunk_size=512)
    assert large_digest == hashlib.sha256(large_payload).hexdigest()
    assert large_bytes == len(large_payload)


def test_deterministic_ordering_and_stable_id_on_content_change(
    tmp_path: Path,
) -> None:
    """Discovery sorts deterministically by document_id and detects content updates."""
    raw_root = tmp_path / "raw"
    _write_file(raw_root / "networking/rfc9293.txt", b"TCP v1")
    _write_file(raw_root / "kubernetes/services.md", b"# Services\nInitial body")

    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        {
            "schema_version": "1.0",
            "corpus_name": "test-corpus",
            "documents": [
                _entry("rfc-9293", "networking", "networking/rfc9293.txt"),
                _entry("k8s-services", "kubernetes", "kubernetes/services.md"),
            ],
        },
    )

    first = discover_documents(manifest_path, raw_root)
    assert [d.provenance.document_id for d in first.documents] == [
        "k8s-services",
        "rfc-9293",
    ]
    assert first.documents[0].file_type == "md"
    assert first.documents[1].file_type == "txt"
    old_hash = first.documents[0].content_hash_sha256

    # Modify file content while keeping logical document_id constant
    _write_file(raw_root / "kubernetes/services.md", b"# Services\nUpdated body v2")
    second = discover_documents(manifest_path, raw_root)
    assert second.documents[0].provenance.document_id == "k8s-services"
    assert second.documents[0].content_hash_sha256 != old_hash
    assert second.documents[0].file_size_bytes == len(b"# Services\nUpdated body v2")


def test_identical_content_preserves_distinct_provenance(tmp_path: Path) -> None:
    """Identical file bytes across two sources remain separate discovered records."""
    raw_root = tmp_path / "raw"
    shared_bytes = b"Identical technical specification bytes"
    _write_file(raw_root / "intel/doc-one.md", shared_bytes)
    _write_file(raw_root / "networking/doc-two.md", shared_bytes)

    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        {
            "schema_version": "1.0",
            "corpus_name": "dup-bytes",
            "documents": [
                _entry(
                    "intel-doc",
                    "intel",
                    "intel/doc-one.md",
                    title="Intel Guide",
                    url="https://intel.example.com/guide",
                ),
                _entry(
                    "net-doc",
                    "networking",
                    "networking/doc-two.md",
                    title="Networking Guide",
                    url="https://ietf.example.org/guide",
                ),
            ],
        },
    )

    result = discover_documents(manifest_path, raw_root)
    assert len(result.documents) == 2
    assert (
        result.documents[0].content_hash_sha256
        == result.documents[1].content_hash_sha256
    )
    assert result.documents[0].provenance.title == "Intel Guide"
    assert result.documents[1].provenance.title == "Networking Guide"


def test_malformed_json_duplicate_keys_and_invalid_utf8_rejected(
    tmp_path: Path,
) -> None:
    """Malformed JSON, duplicate keys, and bad UTF-8 raise ManifestValidationError."""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ManifestValidationError):
        discover_documents(bad_json, raw_root)

    dup_keys = tmp_path / "dup.json"
    dup_keys.write_text(
        '{"schema_version": "1.0", "schema_version": "1.0", "corpus_name": "x"}',
        encoding="utf-8",
    )
    with pytest.raises(ManifestValidationError, match="Duplicate JSON"):
        discover_documents(dup_keys, raw_root)

    bad_utf8 = tmp_path / "utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ManifestValidationError):
        discover_documents(bad_utf8, raw_root)


def test_all_or_nothing_on_missing_empty_and_non_regular_files(
    tmp_path: Path,
) -> None:
    """Any missing, empty, or directory target fails entire discovery."""
    raw_root = tmp_path / "raw"
    _write_file(raw_root / "kubernetes/valid.md", b"# Valid")

    # Missing second file fails even though first file is valid
    missing_manifest = _write_manifest(
        tmp_path / "missing.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [
                _entry("doc-1", "kubernetes", "kubernetes/valid.md"),
                _entry("doc-2", "intel", "intel/missing.pdf"),
            ],
        },
    )
    with pytest.raises(DiscoveryError):
        discover_documents(missing_manifest, raw_root)

    # Empty 0-byte file
    _write_file(raw_root / "intel/empty.pdf", b"")
    empty_manifest = _write_manifest(
        tmp_path / "empty.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [_entry("doc-2", "intel", "intel/empty.pdf")],
        },
    )
    with pytest.raises(DiscoveryError, match="empty"):
        discover_documents(empty_manifest, raw_root)

    # Directory at target file path (non-regular)
    (raw_root / "intel/dir.md").mkdir(parents=True)
    dir_manifest = _write_manifest(
        tmp_path / "dir.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [_entry("doc-3", "intel", "intel/dir.md")],
        },
    )
    with pytest.raises(DiscoveryError, match="not a regular file"):
        discover_documents(dir_manifest, raw_root)


def test_unreadable_file_and_non_regular_stat_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permission/OSError during open and non-regular S_IFMT modes fail cleanly."""
    raw_root = tmp_path / "raw"
    target = _write_file(raw_root / "kubernetes/doc.md", b"data")
    manifest = _write_manifest(
        tmp_path / "m.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [_entry("doc-1", "kubernetes", "kubernetes/doc.md")],
        },
    )

    def _deny_open(*args: Any, **kwargs: Any) -> int:
        raise PermissionError("Access denied")

    monkeypatch.setattr(os, "open", _deny_open)
    with pytest.raises(DiscoveryError, match="Unable to open"):
        discover_documents(manifest, raw_root)
    monkeypatch.undo()

    real_fstat = os.fstat

    def _fifo_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        values = list(st)
        values[0] = stat.S_IFIFO | 0o600
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", _fifo_fstat)
    with pytest.raises(DiscoveryError, match="not a regular file"):
        compute_sha256_streaming(target)


def test_file_modification_during_hashing_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent size or mtime changes during streaming hash raise DiscoveryError."""
    target = _write_file(tmp_path / "changing.md", b"initial content bytes")
    real_fstat = os.fstat
    call_count = 0

    def _mutated_fstat(fd: int) -> os.stat_result:
        nonlocal call_count
        st = real_fstat(fd)
        call_count += 1
        if call_count == 2:
            values = list(st)
            values[stat.ST_SIZE] = st.st_size + 10
            return os.stat_result(values)
        return st

    monkeypatch.setattr(os, "fstat", _mutated_fstat)
    with pytest.raises(DiscoveryError, match="size changed"):
        compute_sha256_streaming(target)
    monkeypatch.undo()

    call_count = 0

    def _mutated_mtime_fstat(fd: int) -> os.stat_result:
        nonlocal call_count
        st = real_fstat(fd)
        call_count += 1
        if call_count == 2:
            values = list(st)
            values[stat.ST_MTIME] = st.st_mtime + 5
            return os.stat_result(values)
        return st

    monkeypatch.setattr(os, "fstat", _mutated_mtime_fstat)
    with pytest.raises(DiscoveryError, match="timestamp changed"):
        compute_sha256_streaming(target)


def test_hard_link_aliases_rejected(tmp_path: Path) -> None:
    """Two manifest entries referencing hard-linked aliases raise PathSecurityError."""
    raw_root = tmp_path / "raw"
    orig = _write_file(raw_root / "kubernetes/orig.md", b"# Hardlinked Doc")
    alias = raw_root / "kubernetes/alias.md"
    try:
        os.link(orig, alias)
    except OSError as exc:
        if (
            isinstance(exc, PermissionError)
            or getattr(exc, "winerror", None) in (1, 5, 1314)
            or exc.errno in (errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.EOPNOTSUPP)
        ):
            pytest.skip(f"Hard link creation unsupported or denied: {exc}")
        raise

    manifest = _write_manifest(
        tmp_path / "hardlink.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [
                _entry("doc-1", "kubernetes", "kubernetes/orig.md"),
                _entry("doc-2", "kubernetes", "kubernetes/alias.md"),
            ],
        },
    )
    with pytest.raises(PathSecurityError, match="same underlying file"):
        discover_documents(manifest, raw_root)


def test_hard_link_aliases_detected_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manifest entries sharing identical (st_dev, st_ino) raise PathSecurityError."""
    from types import SimpleNamespace

    raw_root = tmp_path / "raw"
    _write_file(raw_root / "kubernetes/orig.md", b"# Doc One")
    _write_file(raw_root / "kubernetes/alias.md", b"# Doc One")

    manifest = _write_manifest(
        tmp_path / "hardlink_mock.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [
                _entry("doc-1", "kubernetes", "kubernetes/orig.md"),
                _entry("doc-2", "kubernetes", "kubernetes/alias.md"),
            ],
        },
    )

    real_fstat = os.fstat
    real_lstat = os.lstat

    def _same_inode_fstat(fd: int) -> Any:
        st = real_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size,
            st_mtime_ns=st.st_mtime_ns,
            st_dev=99,
            st_ino=424242,
        )

    def _same_inode_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(path, *args, **kwargs)
        if Path(path).name in {"orig.md", "alias.md"}:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns,
                st_file_attributes=0,
                st_dev=99,
                st_ino=424242,
            )
        return st

    monkeypatch.setattr(os, "fstat", _same_inode_fstat)
    monkeypatch.setattr(os, "lstat", _same_inode_lstat)

    with pytest.raises(PathSecurityError, match="hard-link alias"):
        discover_documents(manifest, raw_root)


def test_deterministic_link_and_escape_containment_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministic checks reject reparse points and resolved path escapes."""
    from types import SimpleNamespace

    raw_root = tmp_path / "raw"
    _write_file(raw_root / "kubernetes/doc.md", b"# Doc")
    manifest = _write_manifest(
        tmp_path / "m.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [_entry("doc-1", "kubernetes", "kubernetes/doc.md")],
        },
    )

    # 1. Simulate Windows reparse point / junction flag directly in os.lstat
    real_lstat = os.lstat
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

    def _reparse_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(path, *args, **kwargs)
        if Path(path).name == "doc.md":
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_file_attributes=reparse_flag,
            )
        return st

    monkeypatch.setattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, raising=False
    )
    monkeypatch.setattr(os, "lstat", _reparse_lstat)
    with pytest.raises(PathSecurityError):
        discover_documents(manifest, raw_root)
    monkeypatch.undo()

    # 2. Simulate resolved path escaping raw_root
    outside = _write_file(tmp_path / "outside/secret.md", b"outside")
    real_resolve = Path.resolve

    def _escaped_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "doc.md":
            return outside
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _escaped_resolve)
    with pytest.raises(PathSecurityError, match="escapes raw_root"):
        discover_documents(manifest, raw_root)


def test_real_os_symlinks_rejected_inside_and_outside_raw_root(
    tmp_path: Path,
) -> None:
    """Real OS symlinks (inside or escaping raw_root) are rejected."""
    raw_root = tmp_path / "raw"
    inside_target = _write_file(raw_root / "kubernetes/real.md", b"# Real")
    outside_target = _write_file(tmp_path / "outside.md", b"# Outside")

    inside_link = raw_root / "kubernetes/link_inside.md"
    outside_link = raw_root / "kubernetes/link_outside.md"
    try:
        inside_link.symlink_to(inside_target)
        outside_link.symlink_to(outside_target)
    except OSError as exc:
        if (
            isinstance(exc, PermissionError)
            or getattr(exc, "winerror", None) in (1, 5, 1314)
            or exc.errno in (errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.EOPNOTSUPP)
        ):
            pytest.skip(f"OS symlink creation unavailable without privileges: {exc}")
        raise

    for rel in ("kubernetes/link_inside.md", "kubernetes/link_outside.md"):
        manifest = _write_manifest(
            tmp_path / "sym.json",
            {
                "schema_version": "1.0",
                "corpus_name": "c",
                "documents": [_entry("doc-sym", "kubernetes", rel)],
            },
        )
        with pytest.raises(PathSecurityError):
            discover_documents(manifest, raw_root)


def test_windows_directory_junction_blocked_during_discovery_and_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Directory junctions are blocked without accessing external target files."""
    if sys.platform != "win32":
        pytest.skip("Windows directory junction test applies to Windows only")

    raw_root = tmp_path / "raw"
    _write_file(raw_root / "kubernetes/valid.md", b"# Valid")
    external_dir = tmp_path / "external_secrets"
    _write_file(external_dir / "secret.txt", b"do not read")

    junction_path = raw_root / "kubernetes/linked_dir"
    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction_path), str(external_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_text = f"{proc.stderr} {proc.stdout}".lower()
        if "access is denied" in err_text or "privilege" in err_text:
            pytest.skip(f"Windows mklink /J unavailable: {proc.stderr.strip()}")
        pytest.fail(f"Unexpected mklink /J failure: {proc.stderr.strip()}")

    manifest = _write_manifest(
        tmp_path / "junc.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [_entry("doc-1", "kubernetes", "kubernetes/valid.md")],
        },
    )

    scanned_dirs: list[Path] = []
    real_scandir = os.scandir

    def _tracking_scandir(path: Any) -> Any:
        scanned_dirs.append(Path(path).resolve())
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _tracking_scandir)
    with pytest.raises(PathSecurityError):
        discover_documents(manifest, raw_root)

    assert external_dir.resolve() not in scanned_dirs


def test_unlisted_linked_directory_not_traversed_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reparse-point directory in raw_root aborts scan without entering it."""
    from types import SimpleNamespace

    raw_root = tmp_path / "raw"
    _write_file(raw_root / "kubernetes/valid.md", b"# Valid")
    linked_dir = raw_root / "kubernetes/linked_dir"
    _write_file(linked_dir / "should_never_scan.txt", b"secret")

    manifest = _write_manifest(
        tmp_path / "junc_mock.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [_entry("doc-1", "kubernetes", "kubernetes/valid.md")],
        },
    )

    real_lstat = os.lstat
    real_scandir = os.scandir
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    scanned_dirs: list[Path] = []

    def _junction_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(path, *args, **kwargs)
        if Path(path).name == "linked_dir":
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_file_attributes=reparse_flag,
            )
        return st

    def _tracking_scandir(path: Any) -> Any:
        scanned_dirs.append(Path(path).resolve())
        return real_scandir(path)

    monkeypatch.setattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, raising=False
    )
    monkeypatch.setattr(os, "lstat", _junction_lstat)
    monkeypatch.setattr(os, "scandir", _tracking_scandir)

    with pytest.raises(PathSecurityError):
        discover_documents(manifest, raw_root)

    assert linked_dir.resolve() not in scanned_dirs


def test_unlisted_files_reported_without_individual_logging_and_privacy_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Logs omit raw text, absolute paths, URLs, and individual unlisted filenames."""
    raw_root = tmp_path / "raw"
    secret_body = b"SENSITIVE_RAW_DOC_BODY_MARKER"
    _write_file(raw_root / "kubernetes/listed.md", secret_body)
    _write_file(raw_root / "kubernetes/unlisted_secret_name.md", b"unlisted")

    secret_url = "https://docs.example.org/private-path-marker"
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        {
            "schema_version": "1.0",
            "corpus_name": "privacy-test",
            "documents": [
                _entry(
                    "k8s-listed",
                    "kubernetes",
                    "kubernetes/listed.md",
                    url=secret_url,
                )
            ],
        },
    )

    # Ensure zero network activity occurs during discovery
    def _block_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Discovery must never perform network operations")

    monkeypatch.setattr(socket, "create_connection", _block_network)
    monkeypatch.setattr(urllib.request, "urlopen", _block_network)

    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)

    result = discover_documents(manifest_path, raw_root)
    assert result.unlisted_files == ("kubernetes/unlisted_secret_name.md",)

    raw_logs = stream.getvalue()
    assert "SENSITIVE_RAW_DOC_BODY_MARKER" not in raw_logs
    assert str(raw_root) not in raw_logs
    assert "unlisted_secret_name.md" not in raw_logs
    assert secret_url not in raw_logs
    assert "k8s-listed" in raw_logs


def test_unavailable_inode_fallback_orders_and_samefile_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-inode fallback handles all orders, distinct files, and samefile errors."""
    raw_root = tmp_path / "raw"
    _write_file(raw_root / "kubernetes/first.md", b"# First")
    _write_file(raw_root / "kubernetes/second.md", b"# Second")

    manifest = _write_manifest(
        tmp_path / "zero_ino.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [
                _entry("doc-a", "kubernetes", "kubernetes/first.md"),
                _entry("doc-b", "kubernetes", "kubernetes/second.md"),
            ],
        },
    )

    real_fstat = os.fstat
    real_lstat = os.lstat

    def _patch_inodes(zero_names: set[str], samefile_result: bool | Exception) -> None:
        def _fake_fstat(fd: int) -> Any:
            st = real_fstat(fd)
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns,
                st_dev=1,
                st_ino=0 if current_name[0] in zero_names else st.st_ino,
            )

        def _fake_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
            st = real_lstat(path, *args, **kwargs)
            p = Path(path)
            if p.name in {"first.md", "second.md"}:
                current_name[0] = p.name
                return SimpleNamespace(
                    st_mode=st.st_mode,
                    st_size=st.st_size,
                    st_mtime_ns=st.st_mtime_ns,
                    st_file_attributes=0,
                    st_dev=1,
                    st_ino=0 if p.name in zero_names else st.st_ino,
                )
            return st

        def _fake_samefile(a: Any, b: Any) -> bool:
            if isinstance(samefile_result, Exception):
                raise samefile_result
            return samefile_result

        monkeypatch.setattr(os, "fstat", _fake_fstat)
        monkeypatch.setattr(os, "lstat", _fake_lstat)
        monkeypatch.setattr(os.path, "samefile", _fake_samefile)

    current_name = [""]

    # 1. Both st_ino == 0, distinct files (samefile=False) -> succeeds
    _patch_inodes({"first.md", "second.md"}, False)
    res = discover_documents(manifest, raw_root)
    assert len(res.documents) == 2

    # 2. Both st_ino == 0, alias (samefile=True) -> PathSecurityError
    _patch_inodes({"first.md", "second.md"}, True)
    with pytest.raises(PathSecurityError, match="hard-link alias"):
        discover_documents(manifest, raw_root)

    # 3. Unavailable (first.md) followed by reliable (second.md) -> PathSecurityError
    _patch_inodes({"first.md"}, True)
    with pytest.raises(PathSecurityError, match="hard-link alias"):
        discover_documents(manifest, raw_root)

    # 4. Reliable (first.md) followed by unavailable (second.md) -> PathSecurityError
    _patch_inodes({"second.md"}, True)
    with pytest.raises(PathSecurityError, match="hard-link alias"):
        discover_documents(manifest, raw_root)

    # 5. Unexpected OSError in samefile -> DiscoveryError (never ignored)
    _patch_inodes({"first.md", "second.md"}, OSError("stat failed"))
    with pytest.raises(DiscoveryError, match="Unable to compare"):
        discover_documents(manifest, raw_root)


@pytest.mark.parametrize("bad_size", [0, -5, True, False, 1.5, "64"])
def test_invalid_chunk_size_rejected_before_filesystem_access(
    tmp_path: Path, bad_size: Any
) -> None:
    """Invalid chunk_size fails fast with ValueError before any filesystem I/O."""
    nonexistent = tmp_path / "does_not_exist.md"
    with pytest.raises(ValueError, match="chunk_size"):
        compute_sha256_streaming(nonexistent, chunk_size=bad_size)

    with pytest.raises(ValueError, match="chunk_size"):
        discover_documents(tmp_path / "m.json", tmp_path / "raw", chunk_size=bad_size)


def test_fdopen_failure_closes_file_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If os.fdopen fails after os.open, the opened file descriptor is closed."""
    target = _write_file(tmp_path / "doc.md", b"hello")
    closed_fds: list[int] = []

    def _fail_fdopen(*args: Any, **kwargs: Any) -> Any:
        raise OSError("fdopen failed")

    monkeypatch.setattr(os, "open", lambda *args, **kwargs: 999)
    monkeypatch.setattr(os, "fdopen", _fail_fdopen)
    monkeypatch.setattr(os, "close", lambda fd: closed_fds.append(fd))

    with pytest.raises(DiscoveryError, match="Unable to open stream"):
        compute_sha256_streaming(target)

    assert closed_fds == [999]


def test_file_replacement_between_pre_open_and_fstat_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Descriptor metadata differing from pre-open lstat triggers DiscoveryError."""
    target = _write_file(tmp_path / "swap.md", b"original bytes")
    real_fstat = os.fstat

    def _swapped_fstat(fd: int) -> Any:
        st = real_fstat(fd)
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_size=st.st_size + 50,
            st_mtime_ns=st.st_mtime_ns,
            st_dev=st.st_dev,
            st_ino=st.st_ino,
        )

    monkeypatch.setattr(os, "fstat", _swapped_fstat)
    with pytest.raises(DiscoveryError, match="during opening"):
        compute_sha256_streaming(target)


def test_lstat_failure_and_directory_escape_before_descent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """lstat OSError fails explicitly and escaping dir is blocked before descent."""
    raw_root = tmp_path / "raw"
    _write_file(raw_root / "kubernetes/valid.md", b"# Valid")
    escaping_dir = raw_root / "kubernetes/escape_sub"
    _write_file(escaping_dir / "hidden.md", b"hidden")
    outside_dir = tmp_path / "outside_target"
    outside_dir.mkdir()

    manifest = _write_manifest(
        tmp_path / "m.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [_entry("doc-1", "kubernetes", "kubernetes/valid.md")],
        },
    )

    # 1. lstat OSError on unlisted entry raises DiscoveryError (never returns False)
    real_lstat = os.lstat

    def _failing_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(path).name == "escape_sub":
            raise PermissionError("Cannot lstat")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _failing_lstat)
    with pytest.raises(DiscoveryError, match="Unable to inspect"):
        discover_documents(manifest, raw_root)
    monkeypatch.undo()

    # 2. Directory resolving outside raw_root fails BEFORE os.scandir descends into it
    real_resolve = Path.resolve
    real_scandir = os.scandir
    scanned_dirs: list[Path] = []

    def _escaped_dir_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "escape_sub":
            return outside_dir.resolve()
        return real_resolve(self, strict=strict)

    def _tracking_scandir(path: Any) -> Any:
        scanned_dirs.append(Path(path).resolve())
        return real_scandir(path)

    monkeypatch.setattr(Path, "resolve", _escaped_dir_resolve)
    monkeypatch.setattr(os, "scandir", _tracking_scandir)

    with pytest.raises(PathSecurityError, match="outside raw_root"):
        discover_documents(manifest, raw_root)

    assert outside_dir.resolve() not in scanned_dirs


def test_manifest_read_vs_decode_errors_and_traceback_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exceptions distinguish read vs decode and omit sensitive data in tracebacks."""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    # 1. Manifest OSError on read -> DiscoveryError (no path leaked in traceback)
    unreadable_manifest = _write_manifest(
        tmp_path / "unreadable_secret_dir_marker.json",
        {"schema_version": "1.0", "corpus_name": "c", "documents": []},
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (_ for _ in ()).throw(PermissionError(f"Denied {self}")),
    )
    with pytest.raises(DiscoveryError) as read_exc:
        discover_documents(unreadable_manifest, raw_root)
    tb_read = "".join(
        traceback.format_exception(
            type(read_exc.value), read_exc.value, read_exc.value.__traceback__
        )
    )
    assert "unreadable_secret_dir_marker.json" not in tb_read
    assert str(tmp_path) not in tb_read
    monkeypatch.undo()

    # 2. Invalid UTF-8 -> ManifestValidationError (no raw path/bytes in traceback)
    bad_utf8 = tmp_path / "bad_utf8_marker.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ManifestValidationError) as utf_exc:
        discover_documents(bad_utf8, raw_root)
    tb_utf = "".join(
        traceback.format_exception(
            type(utf_exc.value), utf_exc.value, utf_exc.value.__traceback__
        )
    )
    assert "bad_utf8_marker.json" not in tb_utf
    assert str(tmp_path) not in tb_utf

    # 3. Malformed JSON with secret marker -> no secret or path in traceback
    bad_json = tmp_path / "bad_json.json"
    bad_json.write_text('{"secret": "SUPER_SECRET_JSON_PAYLOAD_999"', encoding="utf-8")
    with pytest.raises(ManifestValidationError) as json_exc:
        discover_documents(bad_json, raw_root)
    tb_json = "".join(
        traceback.format_exception(
            type(json_exc.value), json_exc.value, json_exc.value.__traceback__
        )
    )
    assert "SUPER_SECRET_JSON_PAYLOAD_999" not in tb_json
    assert str(tmp_path) not in tb_json

    # 4. Unsupported extension & bad segment do not echo raw substrings
    bad_ext = _write_manifest(
        tmp_path / "bad_ext.json",
        {
            "schema_version": "1.0",
            "corpus_name": "c",
            "documents": [
                _entry(
                    "doc-1",
                    "kubernetes",
                    "kubernetes/secret_bad_segment.secret_ext_xyz",
                )
            ],
        },
    )
    with pytest.raises(ManifestValidationError) as ext_exc:
        discover_documents(bad_ext, raw_root)
    tb_ext = "".join(
        traceback.format_exception(
            type(ext_exc.value), ext_exc.value, ext_exc.value.__traceback__
        )
    )
    assert "secret_ext_xyz" not in tb_ext
    assert "secret_bad_segment" not in tb_ext
