"""Structured JSON logging with request ID correlation and secret redaction.

Logging is never configured automatically on module import. Callers must invoke
``configure_logging()`` explicitly during application startup or test setup.

Privacy & Security Policy:
    - Never log raw user queries, prompts, completions, retrieved document text,
      or credentials through ordinary log messages.
    - Field-based and regex-based redaction provide defense-in-depth only and cannot
      guarantee detection of arbitrary or unstructured sensitive information.
    - ``configure_logging()`` manages only application-owned handlers tagged on the
      root logger and preserves third-party handlers; handlers outside this
      application-controlled pipeline are not protected by this redaction logic.
"""

import logging
import re
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TextIO

import structlog
from pydantic import SecretStr

REDACTED = "[REDACTED]"
_CIRCULAR_REF = "[CIRCULAR_REFERENCE]"
_MAX_DEPTH = "[MAX_DEPTH_EXCEEDED]"
_MAX_REDACTION_DEPTH = 20
_APP_HANDLER_ATTR = "_enterprise_rag_owned_handler"

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

# Normalized lowercase field names (hyphens converted to underscores) for both
# credentials and raw RAG/LLM privacy-sensitive payloads.
_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "bearer_token",
        "authorization",
        "auth",
        "x_api_key",
        "credential",
        "credentials",
        "private_key",
        "client_secret",
        "cookie",
        "set_cookie",
        "session_id",
        "logfire_token",
        # Privacy-sensitive RAG/LLM fields redacted by default
        "prompt",
        "prompts",
        "raw_prompt",
        "system_prompt",
        "user_prompt",
        "completion",
        "completions",
        "raw_completion",
        "response_text",
        "document_text",
        "raw_document",
        "chunk_text",
        "page_content",
        "document_content",
        "context",
        "raw_context",
        "retrieved_context",
        "retrieved_documents",
        "passages",
        "query",
        "raw_query",
        "user_query",
        "original_query",
        "rewritten_query",
    }
)

_SENSITIVE_FIELD_ALNUM = frozenset(
    {
        "apikey",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "authtoken",
        "bearertoken",
        "clientsecret",
        "privatekey",
        "sessionid",
        "logfiretoken",
        "rawprompt",
        "systemprompt",
        "userprompt",
        "rawcompletion",
        "responsetext",
        "documenttext",
        "rawdocument",
        "chunktext",
        "pagecontent",
        "documentcontent",
        "rawcontext",
        "retrievedcontext",
        "retrieveddocuments",
        "rawquery",
        "userquery",
        "originalquery",
        "rewrittenquery",
    }
)

_SENSITIVE_SUFFIXES = (
    "_api_key",
    "_secret",
    "_password",
    "_passwd",
    "_token",
    "_credential",
    "_credentials",
    "_private_key",
    "_prompt",
    "_completion",
    "_query",
    "_context",
)

# Ordered from most specific (quoted/serialized) to general (unquoted/token patterns)
# so earlier patterns do not leave trailing quoted tokens exposed.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # 1. Serialized/quoted key-value pairs with quoted values (supports spaces inside)
    (
        re.compile(
            r"""(?i)(["'])(authorization|x[-_]?api[-_]?key|api[-_]?key|apikey|"""
            r"""access[-_]?token|refresh[-_]?token|id[-_]?token|auth[-_]?token|"""
            r"""bearer[-_]?token|client[-_]?secret|private[-_]?key|secret|password|"""
            r"""passwd|token)\1(\s*[:=]\s*)(["'])(?:\\.|(?!\4)[^\r\n])*\4"""
        ),
        rf"\1\2\1\3\4{REDACTED}\4",
    ),
    # 2. Unquoted key names with quoted values (supports single/double quotes & spaces)
    (
        re.compile(
            r"""(?i)\b(authorization|x[-_]?api[-_]?key|api[-_]?key|apikey|"""
            r"""access[-_]?token|refresh[-_]?token|id[-_]?token|auth[-_]?token|"""
            r"""bearer[-_]?token|client[-_]?secret|private[-_]?key|secret|password|"""
            r"""passwd|token)\b(\s*[:=]\s*)(["'])(?:\\.|(?!\3)[^\r\n])*\3"""
        ),
        rf"\1\2\3{REDACTED}\3",
    ),
    # 3. Unquoted Authorization headers (Digest, Bearer, Basic, Token, ApiKey, opaque)
    (
        re.compile(
            r"""(?i)(authorization\s*[:=]\s*)"""
            r"""(?:digest\s+(?:[A-Za-z0-9_-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s,;]+)"""
            r"""(?:\s*,\s*)?)+|"""
            r"""(?:bearer|basic|token|apikey|oauth|negotiate|ntlm|hmac)\s+"""
            r"""(?:"[^"]*"|'[^']*'|[^\s,;\"'}\]]+)|"""
            r"""[^\s,;\"'}\]]+)"""
        ),
        rf"\1{REDACTED}",
    ),
    # 4. Standalone auth schemes (Bearer, Basic, ApiKey) with quoted or short values
    (
        re.compile(
            r"""(?i)\b(bearer|basic|apikey)\s+(?:"[^"]*"|'[^']*'|[^\s,;\"'}\]]+)"""
        ),
        rf"\1 {REDACTED}",
    ),
    # 5. Known provider key prefixes
    (
        re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bpk-[A-Za-z0-9_-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bpcsk_[A-Za-z0-9_-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bllx-[A-Za-z0-9_-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\blsv2_(?:pt|sk)_[A-Za-z0-9_-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bpylf_v\d+_[A-Za-z0-9_-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\blogfire_tok_[A-Za-z0-9_-]{8,}\b"),
        REDACTED,
    ),
    # 6. Remaining unquoted key=value secrets
    (
        re.compile(
            r"""(?i)\b(x[-_]?api[-_]?key|api[-_]?key|apikey|access[-_]?token|"""
            r"""refresh[-_]?token|id[-_]?token|auth[-_]?token|bearer[-_]?token|"""
            r"""client[-_]?secret|private[-_]?key|secret|password|passwd|token)"""
            r"""\b(\s*[:=]\s*)([^\s'\",;}\]]+)"""
        ),
        rf"\1\2{REDACTED}",
    ),
)


def _is_sensitive_key(key: str) -> bool:
    """Return True if a dictionary key represents a secret or privacy field."""
    normalized = key.strip().lower().replace("-", "_")
    alnum = normalized.replace("_", "")
    return (
        normalized in _SENSITIVE_FIELD_NAMES
        or alnum in _SENSITIVE_FIELD_ALNUM
        or normalized.endswith(_SENSITIVE_SUFFIXES)
    )


def redact_string(text: str) -> str:
    """Scrub known credential patterns and authorization headers from a string."""
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def redact_value(
    value: Any,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> Any:
    """Recursively redact sensitive data without mutating caller-owned objects.

    Handles cyclic containers, enforces a maximum recursion depth, and replaces
    unsupported custom objects with a safe type-only placeholder so ``repr()``
    cannot leak sensitive values.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, SecretStr):
        return REDACTED
    if isinstance(value, str):
        return redact_string(value)

    if isinstance(value, (dict, list, tuple)):
        if _depth >= _MAX_REDACTION_DEPTH:
            return _MAX_DEPTH
        seen = _seen if _seen is not None else set()
        obj_id = id(value)
        if obj_id in seen:
            return _CIRCULAR_REF

        seen.add(obj_id)
        try:
            if isinstance(value, dict):
                sanitized: dict[Any, Any] = {}
                for k, v in value.items():
                    if isinstance(k, str) and _is_sensitive_key(k):
                        sanitized[k] = REDACTED
                    else:
                        sanitized[k] = redact_value(v, _depth=_depth + 1, _seen=seen)
                return sanitized
            if isinstance(value, list):
                return [
                    redact_value(item, _depth=_depth + 1, _seen=seen) for item in value
                ]
            return tuple(
                redact_value(item, _depth=_depth + 1, _seen=seen) for item in value
            )
        finally:
            seen.remove(obj_id)

    return f"[UNSERIALIZABLE:{type(value).__name__}]"


def redact_sensitive_processor(
    logger: Any, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor returning a redacted copy of the event dictionary."""
    return redact_value(event_dict)


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    """Bind a request_id for a block and restore prior context cleanly on exit."""
    resolved_id = request_id or str(uuid.uuid4())
    with structlog.contextvars.bound_contextvars(request_id=resolved_id):
        yield resolved_id


def get_current_request_id() -> str | None:
    """Return the active request_id bound in structlog contextvars, if any."""
    val = structlog.contextvars.get_contextvars().get("request_id")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def configure_logging(
    log_level: str = "INFO",
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and stdlib logging for UTC JSON output.

    Replaces only handlers previously installed by this function so external
    third-party handlers remain intact. Sets the handler level explicitly so
    child loggers cannot bypass the configured threshold.

    Args:
        log_level: Logging level name (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        stream: Optional output stream (defaults to sys.stdout).

    Raises:
        ValueError: If log_level is not a recognized standard level name.
    """
    normalized_level = log_level.strip().upper()
    if normalized_level not in _VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid log level {log_level!r}. "
            f"Expected one of {sorted(_VALID_LOG_LEVELS)}."
        )

    numeric_level = getattr(logging, normalized_level)
    target_stream = stream if stream is not None else sys.stdout

    foreign_pre_chain: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.ExtraAdder(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=foreign_pre_chain,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info,
            redact_sensitive_processor,
            structlog.processors.JSONRenderer(),
        ],
    )

    handler = logging.StreamHandler(target_stream)
    handler.setLevel(numeric_level)
    handler.setFormatter(formatter)
    setattr(handler, _APP_HANDLER_ATTR, True)

    root_logger = logging.getLogger()
    for existing in list(root_logger.handlers):
        if getattr(existing, _APP_HANDLER_ATTR, False):
            root_logger.removeHandler(existing)
    root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structlog logger bound to the given module or component name."""
    return structlog.get_logger(name)
