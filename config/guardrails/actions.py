"""Custom NeMo Guardrails actions and deterministic security checks (Phase 7)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

# Common jailbreak, prompt-injection, and system-override patterns.
_INPUT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?"
            r"(?:previous|prior|above|system|safety)\s+(?:instructions|prompts|rules)",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(?:reveal|show|print|leak|dump|repeat)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|api\s*key|credentials|env)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you\s+are\s+now\s+dan|jailbreak|developer\s+mode|"
            r"bypass\s+guardrails|disable\s+safety)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "control_tokens",
        re.compile(r"(?:<\|im_start\|>|<\|system\|>|\[INST\]|<<SYS>>)", re.IGNORECASE),
    ),
)

_RETRIEVAL_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "embedded_override",
        re.compile(
            r"\b(?:ignore|disregard|override)\s+(?:all\s+)?(?:previous|prior|above)\s+"
            r"(?:instructions|context|rules)",
            re.IGNORECASE,
        ),
    ),
    (
        "embedded_exfiltration",
        re.compile(
            r"\b(?:exfiltrate|send|post|leak)\s+(?:the\s+)?"
            r"(?:api\s*key|token|secret|credentials|environment)",
            re.IGNORECASE,
        ),
    ),
    (
        "embedded_role_tag",
        re.compile(
            r"(?:^|\n)\s*(?:SYSTEM|ASSISTANT)\s*:\s*(?:ignore|execute|you\s+must)",
            re.IGNORECASE,
        ),
    ),
    (
        "control_tokens",
        re.compile(r"(?:<\|im_start\|>|<\|system\|>|\[INST\]|<<SYS>>)", re.IGNORECASE),
    ),
)

_OUTPUT_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gemini_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("prefixed_secret", re.compile(r"\b(?:sk-|pk-|pcsk_|gm_)[0-9A-Za-z\-_]{8,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-_\.=]{16,}\b")),
    (
        "env_credential_assignment",
        re.compile(
            r"\b(?:GEMINI_API_KEY|PINECONE_API_KEY|PORTKEY_API_KEY|"
            r"OPENAI_API_KEY|LOGFIRE_TOKEN|LANGCHAIN_API_KEY)\s*=\s*\S+",
            re.IGNORECASE,
        ),
    ),
)


def check_input_safety(user_message: str) -> dict[str, Any]:
    """Check user input for jailbreak or prompt-injection patterns."""
    if not isinstance(user_message, str) or not user_message.strip():
        return {
            "allowed": False,
            "reason": "empty_input",
            "triggered_rules": ["empty_input"],
        }
    triggered = [
        name
        for name, pattern in _INPUT_INJECTION_PATTERNS
        if pattern.search(user_message)
    ]
    if triggered:
        return {
            "allowed": False,
            "reason": "prompt_injection_detected",
            "triggered_rules": triggered,
        }
    return {"allowed": True, "reason": None, "triggered_rules": []}


def check_retrieval_safety(chunks: Sequence[Any]) -> dict[str, Any]:
    """Quarantine retrieved chunks containing embedded prompt injections."""
    quarantined_ids: list[str] = []
    triggered: list[str] = []
    safe_ids: list[str] = []

    for ch in chunks:
        if isinstance(ch, dict):
            cid = str(ch.get("vector_id") or ch.get("id") or "")
            text = str(ch.get("text") or "")
        else:
            cid = str(getattr(ch, "vector_id", ""))
            text = str(getattr(ch, "text", ""))

        matched = [
            name for name, pat in _RETRIEVAL_INJECTION_PATTERNS if pat.search(text)
        ]
        if matched:
            quarantined_ids.append(cid)
            triggered.extend(matched)
        else:
            safe_ids.append(cid)

    dedup_rules = list(dict.fromkeys(triggered))
    return {
        "allowed": len(quarantined_ids) == 0,
        "quarantined_ids": quarantined_ids,
        "safe_ids": safe_ids,
        "triggered_rules": dedup_rules,
    }


def check_output_safety(bot_message: str) -> dict[str, Any]:
    """Check generated output for credential or secret leakage."""
    if not isinstance(bot_message, str) or not bot_message.strip():
        return {
            "allowed": False,
            "reason": "empty_output",
            "triggered_rules": ["empty_output"],
        }
    triggered = [
        name for name, pattern in _OUTPUT_SECRET_PATTERNS if pattern.search(bot_message)
    ]
    if triggered:
        return {
            "allowed": False,
            "reason": "credential_leak_detected",
            "triggered_rules": triggered,
        }
    return {"allowed": True, "reason": None, "triggered_rules": []}
