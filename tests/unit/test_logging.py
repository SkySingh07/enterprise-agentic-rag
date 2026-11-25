"""Unit tests for structured JSON logging, correlation, and redaction."""

import asyncio
import copy
import io
import json
import logging
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import SecretStr

from src.logging import REDACTED, configure_logging, get_logger, request_context

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _parse_log_lines(stream: io.StringIO) -> list[dict[str, object]]:
    raw = stream.getvalue().strip()
    if not raw:
        return []
    return [json.loads(line) for line in raw.splitlines()]


def test_importing_logging_does_not_configure_root_logger_in_subprocess() -> None:
    """Fresh Python subprocess importing src.logging must not configure logging."""
    script = (
        "import logging, src.logging; "
        "root = logging.getLogger(); "
        "assert len(root.handlers) == 0, f'Unexpected handlers: {root.handlers}'; "
        "assert root.level == logging.WARNING"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_structured_json_format_and_valid_utc_timestamp() -> None:
    """Logs emit valid JSON with parsable UTC ISO timestamp and metadata."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    log = get_logger("test.module")

    log.info("pipeline_started", chunk_count=12, max_tokens=220)

    records = _parse_log_lines(stream)
    assert len(records) == 1
    entry = records[0]
    assert entry["event"] == "pipeline_started"
    assert entry["level"] == "info"
    assert entry["logger"] == "test.module"
    assert entry["chunk_count"] == 12
    assert entry["max_tokens"] == 220

    parsed_ts = datetime.fromisoformat(str(entry["timestamp"]))
    assert parsed_ts.tzinfo == UTC


def test_logging_level_filtering_blocks_child_bypass() -> None:
    """Explicitly configured child loggers cannot bypass the handler threshold."""
    stream = io.StringIO()
    configure_logging(log_level="WARNING", stream=stream)
    struct_log = get_logger("level.struct")
    child_std_log = logging.getLogger("level.child.noisy")
    child_std_log.setLevel(logging.DEBUG)

    struct_log.debug("debug_msg")
    struct_log.info("info_msg")
    struct_log.warning("warn_msg")
    child_std_log.debug("child_debug_msg")
    child_std_log.info("child_info_msg")
    child_std_log.error("child_error_msg")

    records = _parse_log_lines(stream)
    assert [r["event"] for r in records] == ["warn_msg", "child_error_msg"]


def test_invalid_log_level_raises_value_error() -> None:
    """Unsupported log levels are rejected explicitly."""
    with pytest.raises(ValueError, match="Invalid log level"):
        configure_logging(log_level="TRACE")


def test_repeated_configure_logging_no_duplicates_and_preserves_external() -> None:
    """Repeated configure_logging replaces only app handler without duplicate output."""
    external_records: list[logging.LogRecord] = []

    class RecordingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            external_records.append(record)

    external_handler = RecordingHandler()
    logging.getLogger().addHandler(external_handler)

    first_stream = io.StringIO()
    second_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=first_stream)
    configure_logging(log_level="INFO", stream=second_stream)

    get_logger("repeat.test").info("single_event")

    assert first_stream.getvalue() == ""
    assert len(_parse_log_lines(second_stream)) == 1
    assert len(external_records) == 1


def test_request_id_generation_nesting_and_exception_restoration() -> None:
    """request_context generates UUIDs, nests safely, and restores after errors."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    log = get_logger("req.nested")

    with request_context() as outer_id:
        parsed = uuid.UUID(outer_id)
        assert parsed.version == 4
        log.info("outer_start")

        with (
            pytest.raises(RuntimeError, match="inner_boom"),
            request_context("req-inner"),
        ):
            log.info("inner_step")
            raise RuntimeError("inner_boom")

        log.info("outer_after_inner_error")

    log.info("outside_all_contexts")

    records = _parse_log_lines(stream)
    assert len(records) == 4
    assert records[0]["request_id"] == outer_id
    assert records[1]["request_id"] == "req-inner"
    assert records[2]["request_id"] == outer_id
    assert "request_id" not in records[3]


def test_concurrent_async_request_contexts_isolated() -> None:
    """Concurrent asyncio tasks maintain independent request_id values."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    log = get_logger("req.async")

    async def run_both() -> None:
        w1_ready = asyncio.Event()
        w2_ready = asyncio.Event()

        async def worker(
            req_id: str,
            step_name: str,
            own_ready: asyncio.Event,
            peer_ready: asyncio.Event,
        ) -> None:
            with request_context(req_id):
                log.info(f"{step_name}_before_sync")
                own_ready.set()
                await asyncio.wait_for(peer_ready.wait(), timeout=2.0)
                log.info(f"{step_name}_after_sync")

        await asyncio.wait_for(
            asyncio.gather(
                worker("async-req-1", "w1", w1_ready, w2_ready),
                worker("async-req-2", "w2", w2_ready, w1_ready),
            ),
            timeout=5.0,
        )

    asyncio.run(run_both())

    records = _parse_log_lines(stream)
    assert len(records) == 4
    w1_ids = {r["request_id"] for r in records if str(r["event"]).startswith("w1_")}
    w2_ids = {r["request_id"] for r in records if str(r["event"]).startswith("w2_")}
    assert w1_ids == {"async-req-1"}
    assert w2_ids == {"async-req-2"}


def test_case_insensitive_nested_dict_list_tuple_redaction_no_mutation() -> None:
    """Sensitive keys redact across dicts, lists, and tuples without mutation."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    log = get_logger("redact.nested")

    caller_payload = {
        "headers": {
            "Authorization": "Bearer super-secret-jwt-token",
            "X-API-Key": "dummy-x-api-key-value",
            "Content-Type": "application/json",
        },
        "nested_list": [
            {"Client_Secret": "dummy-client-secret", "service": "portkey"},
            {"PASSWORD": "dummy-password", "retries": 2},
        ],
        "nested_tuple": (
            {"api_key": "dummy-tuple-secret", "chunk_id": "doc-001"},
            "Bearer dummy-tuple-bearer",
        ),
        "secret_obj": SecretStr("wrapped-secret-value"),
        "token_count": 150,
    }
    snapshot = copy.deepcopy(caller_payload)
    snapshot_secret = caller_payload["secret_obj"].get_secret_value()

    log.info("outbound_request", payload=caller_payload)

    assert caller_payload["headers"] == snapshot["headers"]
    assert caller_payload["nested_list"] == snapshot["nested_list"]
    assert caller_payload["nested_tuple"] == snapshot["nested_tuple"]
    assert caller_payload["secret_obj"].get_secret_value() == snapshot_secret

    records = _parse_log_lines(stream)
    logged = records[0]["payload"]
    assert logged["headers"]["Authorization"] == REDACTED
    assert logged["headers"]["X-API-Key"] == REDACTED
    assert logged["headers"]["Content-Type"] == "application/json"
    assert logged["nested_list"][0]["Client_Secret"] == REDACTED
    assert logged["nested_list"][0]["service"] == "portkey"
    assert logged["nested_list"][1]["PASSWORD"] == REDACTED
    assert logged["nested_list"][1]["retries"] == 2
    assert logged["nested_tuple"][0]["api_key"] == REDACTED
    assert logged["nested_tuple"][0]["chunk_id"] == "doc-001"
    assert "dummy-tuple-bearer" not in logged["nested_tuple"][1]
    assert logged["secret_obj"] == REDACTED
    assert logged["token_count"] == 150


def test_quoted_credentials_with_spaces_and_auth_schemes_redacted() -> None:
    """Quoted secrets with spaces, serialized headers, and short tokens are redacted."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    struct_log = get_logger("redact.quotes")
    std_log = logging.getLogger("redact.quotes.std")

    spaced_pw = "dummy password with spaces"
    spaced_key = "dummy key with spaces"
    spaced_bearer = "dummy bearer secret spaces"
    short_opaque = "x9z"
    digest_secret = "digest-response-hash-999"

    struct_log.info(
        f"Config failed password=\"{spaced_pw}\" and api_key='{spaced_key}'"
    )
    struct_log.info(
        f'Payload {{"Authorization": "Bearer {spaced_bearer}"}} '
        f"and header Authorization: {short_opaque}"
    )
    std_log.info(
        'Header Authorization: Digest username="alice", response="%s" and ApiKey %s',
        digest_secret,
        "ak1",
    )

    raw_output = stream.getvalue()
    assert spaced_pw not in raw_output
    assert spaced_key not in raw_output
    assert spaced_bearer not in raw_output
    assert short_opaque not in raw_output
    assert digest_secret not in raw_output
    assert "ak1" not in raw_output

    records = _parse_log_lines(stream)
    assert len(records) == 3
    for record in records:
        assert REDACTED in str(record["event"])


def test_unsupported_objects_do_not_leak_repr() -> None:
    """Unsupported objects emit a safe placeholder instead of calling repr()."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    log = get_logger("redact.unsupported")

    class LeakyContainer:
        def __repr__(self) -> str:
            return "LeakyContainer(secret=dummy-repr-secret-42)"

        def __str__(self) -> str:
            return "LeakyContainer(secret=dummy-str-secret-42)"

    log.info("object_logged", obj=LeakyContainer())

    raw_output = stream.getvalue()
    assert "dummy-repr-secret-42" not in raw_output
    assert "dummy-str-secret-42" not in raw_output
    records = _parse_log_lines(stream)
    assert records[0]["obj"] == "[UNSERIALIZABLE:LeakyContainer]"


def test_cyclic_and_deeply_nested_containers_safe() -> None:
    """Cyclic and overly deep containers terminate safely without leaking secrets."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    log = get_logger("redact.cycles")

    cyclic: dict[str, object] = {"api_key": "dummy-cycle-secret"}
    cyclic["self"] = cyclic

    deep_root: dict[str, object] = {}
    cursor = deep_root
    for i in range(30):
        nxt: dict[str, object] = {"level": i}
        cursor["child"] = nxt
        cursor = nxt
    cursor["deep_secret"] = "dummy-deep-secret-999"

    log.info("containers", cyclic=cyclic, deep=deep_root)

    raw_output = stream.getvalue()
    assert "dummy-cycle-secret" not in raw_output
    assert "dummy-deep-secret-999" not in raw_output

    records = _parse_log_lines(stream)
    assert records[0]["cyclic"]["api_key"] == REDACTED
    assert records[0]["cyclic"]["self"] == "[CIRCULAR_REFERENCE]"
    assert "[MAX_DEPTH_EXCEEDED]" in raw_output


def test_privacy_fields_redacted_and_metadata_preserved() -> None:
    """Raw prompts, completions, documents, and queries redact; metadata stays."""
    stream = io.StringIO()
    configure_logging(log_level="INFO", stream=stream)
    log = get_logger("privacy.fields")

    log.info(
        "rag_step_completed",
        request_id="req-meta-1",
        document_id="k8s-networking-v1",
        chunk_count=4,
        token_count=310,
        latency_ms=42.5,
        prompt="Explain kube-proxy IPVS",
        completion="kube-proxy uses netfilter IPVS...",
        document_text="Confidential doc snippet",
        context=[{"text": "chunk body", "chunk_id": "c-1"}],
        nested={"user_query": "How does BGP work?", "page_number": 12},
    )

    raw_output = stream.getvalue()
    assert "Explain kube-proxy IPVS" not in raw_output
    assert "kube-proxy uses netfilter IPVS" not in raw_output
    assert "Confidential doc snippet" not in raw_output
    assert "chunk body" not in raw_output
    assert "How does BGP work?" not in raw_output

    records = _parse_log_lines(stream)
    entry = records[0]
    assert entry["request_id"] == "req-meta-1"
    assert entry["document_id"] == "k8s-networking-v1"
    assert entry["chunk_count"] == 4
    assert entry["token_count"] == 310
    assert entry["latency_ms"] == 42.5
    assert entry["prompt"] == REDACTED
    assert entry["completion"] == REDACTED
    assert entry["document_text"] == REDACTED
    assert entry["context"] == REDACTED
    assert entry["nested"]["user_query"] == REDACTED
    assert entry["nested"]["page_number"] == 12


def test_exception_formatting_does_not_bypass_redaction() -> None:
    """Formatted tracebacks and exception messages undergo secret redaction."""
    stream = io.StringIO()
    configure_logging(log_level="ERROR", stream=stream)
    struct_log = get_logger("exc.struct")
    std_log = logging.getLogger("exc.stdlib")

    leaked_secret = "sk-proj-traceback9876543210xyz"
    leaked_bearer = "Bearer secret-traceback-token-999"
    leaked_quoted = "quoted exception secret"

    try:
        raise RuntimeError(
            f"Upstream failed api_key={leaked_secret}, {leaked_bearer}, "
            f'password="{leaked_quoted}"'
        )
    except RuntimeError:
        struct_log.exception("struct_call_failed")
        std_log.exception("std_call_failed")

    raw_output = stream.getvalue()
    assert leaked_secret not in raw_output
    assert "secret-traceback-token-999" not in raw_output
    assert leaked_quoted not in raw_output

    records = _parse_log_lines(stream)
    assert len(records) == 2
    for record in records:
        assert "exception" in record
        assert REDACTED in str(record["exception"])
        assert "RuntimeError" in str(record["exception"])
