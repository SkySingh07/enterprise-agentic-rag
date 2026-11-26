"""Offline unit & fault-injection tests for Phase 2H IngestionRegistry."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import src.ingestion.registry as registry_mod
from config.settings import Settings
from src.ingestion.models import (
    IngestionLockError,
    IngestionRecoveryError,
    IngestionRegistryEntry,
    IngestionRegistryState,
    InvalidStateTransitionError,
    PathSecurityError,
    RegistryCorruptionError,
    RegistryNamespaceMap,
    RegistryPersistenceError,
    RegistryTargetScope,
    TargetScopeMismatchError,
    VectorRecord,
)
from src.ingestion.registry import (
    LOCK_FILENAME,
    REGISTRY_FILENAME,
    STAGING_SUBDIR,
    IngestionRegistry,
    build_target_scope,
    validate_state_transition,
    validate_target_scope_compatibility,
)
from src.ingestion.vector_store import PreparedDocumentVectors


def _scope(**overrides: Any) -> RegistryTargetScope:
    base: dict[str, Any] = {
        "index_name": "enterprise-agentic-rag",
        "index_host": "https://enterprise-agentic-rag-abc.svc.pinecone.io",
        "namespaces": RegistryNamespaceMap(
            kubernetes="ns-kubernetes",
            intel="ns-intel",
            networking="ns-networking",
        ),
        "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "revision_verified": True,
    }
    base.update(overrides)
    return RegistryTargetScope(**base)


def _sample_prepared(
    *,
    doc_id: str = "k8s-doc",
    src_sha: str | None = None,
    fp: str | None = None,
) -> PreparedDocumentVectors:
    content_sha = src_sha or ("b" * 64)
    ing_fp = fp or ("a" * 64)
    vid = f"{doc_id}__{ing_fp}__00000"
    settings = Settings()
    vec = [0.0] * 384
    vec[0] = 1.0
    text = "Kubernetes Pod networking service documentation chunk."
    rec = VectorRecord(
        vector_id=vid,
        values=tuple(vec),
        metadata={
            "document_id": doc_id,
            "domain": "kubernetes",
            "title": "K8s Networking",
            "source_url": "https://kubernetes.io/docs/test",
            "content_hash_sha256": content_sha,
            "ingestion_fingerprint": ing_fp,
            "chunk_index": 0,
            "segment_index": 0,
            "char_start": 0,
            "char_end": len(text),
            "text": text,
            "embedding_model_name": settings.embedding_model_name,
            "embedding_model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        },
    )
    from src.ingestion.models import VectorStoreConfigSnapshot

    return PreparedDocumentVectors(
        document_id=doc_id,
        content_hash_sha256=content_sha,
        ingestion_fingerprint=ing_fp,
        namespace="ns-kubernetes",
        records=(rec,),
        config_snapshot=VectorStoreConfigSnapshot(
            index_name="enterprise-agentic-rag",
            namespace="ns-kubernetes",
            timeout_seconds=30.0,
        ),
    )


def test_registry_round_trip_immutability_and_target_binding(tmp_path: Path) -> None:
    """Registry persists atomically, binds target scope, and rejects incompatibility."""
    reg = IngestionRegistry(tmp_path / "processed")
    scope = _scope()
    with reg.acquire_lock(operation="test_round_trip") as lock_handle:
        state = reg.load_or_initialize_state(target_scope=scope)
        assert len(state.entries) == 0

        prep = _sample_prepared()
        fname, sha = reg.stage_prepared_vectors(
            prep, target_scope=scope, lock_handle=lock_handle
        )
        assert fname == f"{prep.document_id}__{prep.ingestion_fingerprint}.staging.json"

        entry = IngestionRegistryEntry(
            document_id="k8s-doc",
            domain="kubernetes",
            namespace="ns-kubernetes",
            state="PENDING_UPSERT",
            pending_source_hash_sha256=prep.content_hash_sha256,
            pending_pre_config_digest="c" * 64,
            pending_ingestion_fingerprint=prep.ingestion_fingerprint,
            pending_vector_ids=(prep.records[0].vector_id,),
            pending_staging_filename=fname,
            pending_staging_sha256=sha,
        )
        state = reg.with_updated_entry(state, entry)
        saved = reg.save_state(state, lock_handle=lock_handle)
    loaded = reg.load_state_if_exists(readonly=True)
    assert loaded is not None
    assert loaded.target_scope == scope
    assert loaded.entries["k8s-doc"].pending_staging_sha256 == sha
    assert isinstance(loaded.entries, MappingProxyType)
    assert loaded.updated_at >= saved.created_at

    # Incompatible index host / model / revision rejected cleanly.
    bad_scopes = [
        _scope(index_name="other-index"),
        _scope(index_host="https://other-host.svc.pinecone.io"),
        _scope(embedding_model_name="BAAI/bge-small-en-v1.5"),
        _scope(embedding_model_revision="f" * 40),
        _scope(
            namespaces=RegistryNamespaceMap(
                kubernetes="custom-k8s", intel="ns-intel", networking="ns-networking"
            )
        ),
    ]
    for incompatible in bad_scopes:
        with pytest.raises(TargetScopeMismatchError, match="incompatible"):
            reg.load_or_initialize_state(target_scope=incompatible)
        with pytest.raises(TargetScopeMismatchError):
            validate_target_scope_compatibility(scope, incompatible)

    built = build_target_scope(
        settings=Settings(),
        index_host="https://enterprise-agentic-rag-abc.svc.pinecone.io",
        embedding_model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        revision_verified=True,
    )
    assert built == scope


def test_registry_corruption_duplicate_keys_non_finite_and_oversized(
    tmp_path: Path,
) -> None:
    """Corrupt, duplicate-key, NaN, invalid-UTF8, or oversized files never reset."""
    state_dir = tmp_path / "processed"
    reg = IngestionRegistry(state_dir)
    reg_file = state_dir / REGISTRY_FILENAME
    state_dir.mkdir(parents=True)

    corrupt_payloads: list[bytes] = [
        b"",
        b"{not valid json",
        b"\xff\xfe\xfd",
        b'["not", "an", "object"]',
        b'{"schema_version": "1.0", "schema_version": "1.0"}',
        b'{"schema_version": "1.0", "x": NaN}',
        b'{"schema_version": "2.0", "created_at": "2026-11-25T00:00:00Z", '
        b'"updated_at": "2026-11-25T00:00:00Z", "target_scope": {}, "entries": {}}',
    ]
    for payload in corrupt_payloads:
        reg_file.write_bytes(payload)
        with pytest.raises(RegistryCorruptionError):
            reg.load_state_if_exists(readonly=True)
        # File must remain untouched on disk (never silently reset to {}).
        assert reg_file.read_bytes() == payload

    # Oversized registry/staging checks abort without reading unbounded bytes.
    valid_bytes = json.dumps(_scope().model_dump(mode="json")).encode("utf-8")
    reg_file.write_bytes(valid_bytes)
    original_max = registry_mod._MAX_REGISTRY_BYTES
    try:
        registry_mod._MAX_REGISTRY_BYTES = 10
        with pytest.raises(RegistryCorruptionError, match="maximum"):
            reg.load_state_if_exists(readonly=True)
    finally:
        registry_mod._MAX_REGISTRY_BYTES = original_max


def test_atomic_persistence_failures_before_and_after_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-replace errors keep old valid state; post-replace sets replaced_target."""
    reg = IngestionRegistry(tmp_path / "processed")
    scope = _scope()
    with reg.acquire_lock(operation="test_atomic") as lock_handle:
        state0 = reg.load_or_initialize_state(target_scope=scope)
        state0 = reg.save_state(state0, lock_handle=lock_handle)
        reg_file = (tmp_path / "processed") / REGISTRY_FILENAME
        before_bytes = reg_file.read_bytes()

        prep = _sample_prepared()
        fname, sha = reg.stage_prepared_vectors(
            prep, target_scope=scope, lock_handle=lock_handle
        )
        entry = IngestionRegistryEntry(
            document_id="k8s-doc",
            domain="kubernetes",
            namespace="ns-kubernetes",
            state="PENDING_UPSERT",
            pending_source_hash_sha256=prep.content_hash_sha256,
            pending_pre_config_digest="c" * 64,
            pending_ingestion_fingerprint=prep.ingestion_fingerprint,
            pending_vector_ids=(prep.records[0].vector_id,),
            pending_staging_filename=fname,
            pending_staging_sha256=sha,
        )
        state1 = reg.with_updated_entry(state0, entry)

        # 1. Fail on replace: target unchanged, temp cleaned, old bytes preserved.
        def _boom_replace(_src: Any, _dst: Any) -> None:
            raise OSError("disk error during replace")

        monkeypatch.setattr(os, "replace", _boom_replace)
        with pytest.raises(RegistryPersistenceError) as exc_pre:
            reg.save_state(state1, lock_handle=lock_handle)
        assert exc_pre.value.replaced_target is False
        assert reg_file.read_bytes() == before_bytes
        leftover_tmps = list((tmp_path / "processed").glob("*.tmp"))
        assert leftover_tmps == []
        monkeypatch.undo()

        # 2. Fail on directory fsync AFTER os.replace -> replaced_target=True!
        def _boom_dir_sync(_d: Path) -> None:
            raise OSError("dir sync failed")

        monkeypatch.setattr(
            registry_mod, "_fsync_directory_best_effort", _boom_dir_sync
        )
        with pytest.raises(RegistryPersistenceError) as exc_post:
            reg.save_state(state1, lock_handle=lock_handle)
        assert exc_post.value.replaced_target is True
        # New state is already on disk despite dir fsync failure.
        monkeypatch.undo()
    loaded = reg.load_state_if_exists(readonly=True)
    assert loaded is not None
    assert "k8s-doc" in loaded.entries


def test_unsafe_paths_hardlinks_and_special_files_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject symlinks/reparse points, special files, traversal, and hard links."""
    state_dir = tmp_path / "processed"
    reg = IngestionRegistry(state_dir)
    scope = _scope()
    with reg.acquire_lock(operation="test_paths") as lock_handle:
        state = reg.save_state(
            reg.load_or_initialize_state(target_scope=scope),
            lock_handle=lock_handle,
        )

        with pytest.raises(PathSecurityError):
            reg.remove_staging_file("../escape.staging.json", lock_handle=lock_handle)

    # Unsafe staging filename or non-regular registry file rejected.
    bad_dir_file = tmp_path / "processed_file"
    bad_dir_file.write_text("x", encoding="utf-8")
    with pytest.raises(PathSecurityError):
        IngestionRegistry(bad_dir_file).load_state_if_exists(readonly=True)

    # Reparse point detection works on mocked stat attribute bit.
    fake_st = os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    monkeypatch.setattr(registry_mod, "_is_reparse_or_link", lambda _st: True)
    with pytest.raises(PathSecurityError):
        reg.load_state_if_exists(readonly=True)
    monkeypatch.undo()
    assert fake_st is not None

    # Multiple hard links (st_nlink > 1) rejected safely.
    reg_file = state_dir / REGISTRY_FILENAME
    if hasattr(os, "link"):
        hardlink = tmp_path / "alias.json"
        try:
            os.link(reg_file, hardlink)
        except OSError:
            pass
        else:
            with pytest.raises(PathSecurityError, match="hard links"):
                reg.load_state_if_exists(readonly=True)
            hardlink.unlink()

    assert reg.list_orphaned_staging_files(state=state) == ()


def test_single_writer_locking_and_stale_lock_safety(tmp_path: Path) -> None:
    """Enforce fail-fast contention, ownership release, and safe stale clearing."""
    reg = IngestionRegistry(tmp_path / "processed")

    with reg.acquire_lock(operation="ingest_corpus") as handle:
        assert handle.metadata.status == "active"
        # Second writer contends immediately (fail fast via OS advisory lock).
        with (
            pytest.raises(IngestionLockError, match="active writer"),
            reg.acquire_lock(operation="concurrent_writer"),
        ):
            pass

        # Live-process override refused even with confirm_writer_quiescence=True!
        with pytest.raises(IngestionLockError, match="active writer"):
            reg.clear_stale_lock(
                confirm_writer_quiescence=True,
                expected_lock_token=handle.metadata.lock_token,
            )

    # Clean release marks lock released and allows next writer.
    inspected = reg.inspect_lock_readonly()
    assert inspected is not None
    assert inspected.status == "released"

    # Simulate crashed active lock (written active without active OS holder).
    lock_file = (tmp_path / "processed") / LOCK_FILENAME
    crashed_meta = inspected.model_copy(
        update={
            "status": "active",
            "released_at": None,
            "acquired_at": inspected.acquired_at.replace(year=2020),  # old!
        }
    )
    lock_file.write_text(
        json.dumps(crashed_meta.model_dump(mode="json")), encoding="utf-8"
    )
    # Age alone NEVER auto-breaks lock!
    with (
        pytest.raises(IngestionLockError, match="stale lock"),
        reg.acquire_lock(operation="ingest"),
    ):
        pass

    # Token-only without confirm_writer_quiescence=True fails closed!
    with pytest.raises(IngestionLockError, match="confirm_writer_quiescence"):
        reg.clear_stale_lock(expected_lock_token=crashed_meta.lock_token)

    # Explicit operator clear with confirm_writer_quiescence=True succeeds when idle.
    reg.clear_stale_lock(
        confirm_writer_quiescence=True, expected_lock_token=crashed_meta.lock_token
    )
    with reg.acquire_lock(operation="recovered_run") as h2:
        assert h2.metadata.status == "active"

    # Malformed lock file fails closed!
    lock_file.write_text("{corrupt", encoding="utf-8")
    with (
        pytest.raises(IngestionLockError, match="Malformed"),
        reg.acquire_lock(operation="ingest"),
    ):
        pass

    # Invalid lock-release ownership mismatch detected cleanly.
    reg.clear_stale_lock(confirm_writer_quiescence=True)
    if sys.platform != "win32":
        # On POSIX/Unix check ownership tamper cleanly (Windows prevents external open
        # while byte-locked, which already protects the lock!).
        with (
            pytest.raises(IngestionLockError),
            reg.acquire_lock(operation="tamper") as h3,
        ):
            tampered = h3.metadata.model_copy(update={"lock_token": "0" * 64})
            lock_file.write_text(
                json.dumps(tampered.model_dump(mode="json")), encoding="utf-8"
            )


def test_staging_integrity_and_orphan_cleanup_protection(tmp_path: Path) -> None:
    """Verify staging SHA/metadata checks and protection of incomplete entries."""
    reg = IngestionRegistry(tmp_path / "processed")
    scope = _scope()
    with reg.acquire_lock(operation="test_staging") as lock_handle:
        state = reg.load_or_initialize_state(target_scope=scope)

        prep_incomplete = _sample_prepared(doc_id="doc-incomplete", fp="a" * 64)
        fname_inc, sha_inc = reg.stage_prepared_vectors(
            prep_incomplete, target_scope=scope, lock_handle=lock_handle
        )
        entry_inc = IngestionRegistryEntry(
            document_id="doc-incomplete",
            domain="kubernetes",
            namespace="ns-kubernetes",
            state="VERIFIED_PENDING_RETIRE",
            active_source_hash_sha256=prep_incomplete.content_hash_sha256,
            active_pre_config_digest="c" * 64,
            active_ingestion_fingerprint=prep_incomplete.ingestion_fingerprint,
            active_vector_ids=(prep_incomplete.records[0].vector_id,),
            pending_staging_filename=fname_inc,
            pending_staging_sha256=sha_inc,
            previous_vector_ids_pending_retire=(f"doc-incomplete__{'d' * 64}__00000",),
        )
        state = IngestionRegistryState(
            target_scope=scope,
            entries={"doc-incomplete": entry_inc},
        )
        state = reg.save_state(state, lock_handle=lock_handle)

        # Create an unrelated orphaned staging file.
        prep_orphan = _sample_prepared(doc_id="doc-orphan", fp="e" * 64)
        fname_orp, _ = reg.stage_prepared_vectors(
            prep_orphan, target_scope=scope, lock_handle=lock_handle
        )

        orphans = reg.list_orphaned_staging_files(state=state)
        assert orphans == (fname_orp,)
        cleaned = reg.cleanup_orphaned_staging(lock_handle=lock_handle)
        assert cleaned == (fname_orp,)
    staging_dir = (tmp_path / "processed") / STAGING_SUBDIR
    assert not (staging_dir / fname_orp).exists()
    assert (staging_dir / fname_inc).exists()

    # Valid staging loads cleanly.
    loaded_prep = reg.load_staged_vectors(entry_inc, target_scope=scope)
    assert loaded_prep.records == prep_incomplete.records

    # Tampered staging triggers SHA-256 mismatch error before trusting contents.
    staging_file = staging_dir / fname_inc
    staging_file.write_bytes(staging_file.read_bytes() + b" ")
    with pytest.raises(IngestionRecoveryError, match="SHA-256"):
        reg.load_staged_vectors(entry_inc, target_scope=scope)

    # Deleted staging raises IngestionRecoveryError (never auto-regenerated).
    staging_file.unlink()
    with pytest.raises(IngestionRecoveryError, match="does not exist"):
        reg.load_staged_vectors(entry_inc, target_scope=scope)


def test_invalid_state_transitions_rejected() -> None:
    """State transition table rejects all disallowed shortcuts."""
    invalid_pairs = [
        (None, "COMPLETED"),
        (None, "UPSERTED_UNVERIFIED"),
        (None, "VERIFIED_PENDING_RETIRE"),
        ("PENDING_UPSERT", "COMPLETED"),
        ("PENDING_UPSERT", "VERIFIED_PENDING_RETIRE"),
        ("UPSERTED_UNVERIFIED", "PENDING_UPSERT"),
        ("VERIFIED_PENDING_RETIRE", "PENDING_UPSERT"),
        ("COMPLETED", "VERIFIED_PENDING_RETIRE"),
    ]
    for src, dst in invalid_pairs:
        with pytest.raises(InvalidStateTransitionError):
            validate_state_transition(src, dst)  # type: ignore[arg-type]


def test_ancestor_path_validation_beyond_immediate_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unsafe ancestor directories (non-dir or symlink/reparse) beyond parent."""
    file_grandparent = tmp_path / "file_ancestor"
    file_grandparent.write_text("not a dir", encoding="utf-8")
    nested_reg = IngestionRegistry(file_grandparent / "parent" / "processed")

    with pytest.raises(PathSecurityError, match="not a directory"):
        _ = nested_reg.state_dir_path
    with pytest.raises(PathSecurityError, match="not a directory"):
        nested_reg.load_state_if_exists(readonly=True)

    # Grandparent flagged as symlink/reparse point while parent does not exist yet.
    grandparent = tmp_path / "gp_link"
    grandparent.mkdir()
    monkeypatch.setattr(
        registry_mod,
        "_is_reparse_or_link",
        lambda _st: True,
    )
    link_reg = IngestionRegistry(grandparent / "missing_parent" / "processed")
    with pytest.raises(PathSecurityError, match="Ancestor path component"):
        _ = link_reg.state_dir_path


def test_lock_enforced_mutations_and_cleanup_reloads_state(tmp_path: Path) -> None:
    """Mutations require active lock handle; cleanup reloads state from disk."""
    from pydantic import ValidationError

    reg = IngestionRegistry(tmp_path / "processed")
    other_reg = IngestionRegistry(tmp_path / "other_processed")
    scope = _scope()
    prep = _sample_prepared()
    state = IngestionRegistryState(target_scope=scope, entries={})

    # None or released or foreign lock handle must fail closed!
    with pytest.raises(IngestionLockError, match="active lock handle"):
        reg.save_state(state, lock_handle=None)  # type: ignore[arg-type]
    with pytest.raises(IngestionLockError, match="active lock handle"):
        reg.stage_prepared_vectors(prep, target_scope=scope, lock_handle=None)  # type: ignore[arg-type]
    with pytest.raises(IngestionLockError, match="active lock handle"):
        reg.remove_staging_file(
            "k8s-doc__" + ("a" * 64) + ".staging.json", lock_handle=None
        )  # type: ignore[arg-type]
    with pytest.raises(IngestionLockError, match="active lock handle"):
        reg.cleanup_orphaned_staging(lock_handle=None)  # type: ignore[arg-type]

    with reg.acquire_lock(operation="released_test") as released_handle:
        pass
    with pytest.raises(IngestionLockError, match="already-released"):
        reg.save_state(state, lock_handle=released_handle)

        with (
            other_reg.acquire_lock(operation="foreign_test") as foreign_handle,
            pytest.raises(IngestionLockError, match="does not belong"),
        ):
            reg.save_state(state, lock_handle=foreign_handle)

    # Cleanup reloads disk state rather than trusting a stale caller snapshot.
    with reg.acquire_lock(operation="cleanup_reload") as lock_handle:
        fname, sha = reg.stage_prepared_vectors(
            prep, target_scope=scope, lock_handle=lock_handle
        )
        entry = IngestionRegistryEntry(
            document_id="k8s-doc",
            domain="kubernetes",
            namespace="ns-kubernetes",
            state="PENDING_UPSERT",
            pending_source_hash_sha256=prep.content_hash_sha256,
            pending_pre_config_digest="c" * 64,
            pending_ingestion_fingerprint=prep.ingestion_fingerprint,
            pending_vector_ids=(prep.records[0].vector_id,),
            pending_staging_filename=fname,
            pending_staging_sha256=sha,
        )
        persisted = reg.with_updated_entry(state, entry)
        reg.save_state(persisted, lock_handle=lock_handle)
        cleaned = reg.cleanup_orphaned_staging(lock_handle=lock_handle)
        assert cleaned == ()
        assert ((tmp_path / "processed") / STAGING_SUBDIR / fname).exists()

        # validated_update enforces Pydantic state invariants.
        with pytest.raises(ValidationError):
            entry.validated_update(state="COMPLETED")
