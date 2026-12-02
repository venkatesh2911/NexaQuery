"""
Centralized security, configuration validation, and secret/path redaction
utilities for NexaQuery local and Streamlit runtime boundaries (Task 12).
"""

from __future__ import annotations

import os
import re
from typing import Optional, Tuple

VALID_EXECUTION_MODES: frozenset[str] = frozenset({"LOCAL", "AWS"})
DEFAULT_EXECUTION_MODE = "LOCAL"

MAX_QUERY_LENGTH = 2000
MAX_SESSION_ID_LENGTH = 100

_REDACTION_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (
        re.compile(
            r"(?i)(aws_secret_access_key|aws_session_token|x-amz-security-token|"
            r"password|secret|api_key|token)\s*[:=]\s*\S+"
        ),
        r"\1=[REDACTED_SECRET]",
    ),
    (
        re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
        r"\1[REDACTED_TOKEN]",
    ),
    (
        re.compile(r"(arn:aws:[a-z0-9-]+:[a-z0-9-]*:)\d{12}(:)"),
        r"\1[REDACTED_ACCOUNT]\2",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # Redact Windows and POSIX filesystem paths to avoid leaking host layout
    (re.compile(r"[A-Za-z]:\\(?:[^\s\"'<>|]+\\)*[^\s\"'<>|]*"), "[REDACTED_PATH]"),
    (re.compile(r"(?:/(?:home|Users|var|etc|opt|tmp|app)/[^\s\"'<>|]+)"), "[REDACTED_PATH]"),
)


def redact_error_details(text: object, max_chars: int = 300) -> str:
    """Redact credentials, tokens, ARNs, and filesystem paths from logs/messages."""
    cleaned = str(text if text is not None else "").strip()
    for pattern, repl in _REDACTION_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned[:max_chars]


def get_validated_execution_mode(env_value: Optional[str] = None) -> str:
    """
    Validate and return the execution mode ('LOCAL' or 'AWS').
    Defaults to 'LOCAL' when unset or blank. Raises ValueError on invalid modes.
    """
    raw = (
        os.environ.get("NEXAQUERY_EXECUTION_MODE", DEFAULT_EXECUTION_MODE)
        if env_value is None
        else env_value
    )
    if not isinstance(raw, str):
        raise ValueError("Unsupported NEXAQUERY_EXECUTION_MODE. Must be 'LOCAL' or 'AWS'.")
    mode = raw.strip().upper() or DEFAULT_EXECUTION_MODE
    if mode not in VALID_EXECUTION_MODES:
        raise ValueError(
            f"Unsupported NEXAQUERY_EXECUTION_MODE '{mode}'. Must be 'LOCAL' or 'AWS'."
        )
    return mode


_AWS_REGION_RE = re.compile(r"^[a-z]{2,4}(?:-[a-z]+)+-\d+$")


def validate_aws_runtime_config() -> Tuple[bool, Optional[str]]:
    """
    Validate required configuration before attempting AWS-mode execution.
    Does NOT make network calls or expose secret values.
    """
    region = os.environ.get("AWS_REGION") or os.environ.get("REGION_NAME") or os.environ.get("AWS_DEFAULT_REGION")
    if not isinstance(region, str) or not region.strip():
        return False, "AWS execution mode requires AWS_REGION or REGION_NAME to be configured."
    cleaned_region = region.strip()
    if not _AWS_REGION_RE.match(cleaned_region):
        return False, f"Invalid AWS region format '{cleaned_region}'."
    return True, None

