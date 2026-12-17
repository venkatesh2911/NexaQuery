"""
Centralized security, configuration validation, and secret/path redaction
utilities for NexaQuery local and Streamlit runtime boundaries (Task 12).
"""

from __future__ import annotations

import os
import re
from typing import Optional, Tuple

VALID_EXECUTION_MODES: frozenset[str] = frozenset({"LOCAL", "AWS"})
VALID_OPERATING_PROFILES: frozenset[str] = frozenset({"LOCAL_AWS_COMPATIBLE", "AWS"})
DEFAULT_EXECUTION_MODE = "LOCAL"
PROFILE_LOCAL_AWS_COMPATIBLE = "LOCAL_AWS_COMPATIBLE"
PROFILE_AWS = "AWS"

PROFILE_BANNERS: dict[str, str] = {
    PROFILE_LOCAL_AWS_COMPATIBLE: (
        "LOCAL COMPATIBILITY MODE — AWS services are represented by local adapters."
    ),
    PROFILE_AWS: (
        "AWS MODE — Real AWS services are used only when configured and verified."
    ),
}

MAX_QUERY_LENGTH = 2000
MAX_SESSION_ID_LENGTH = 100

_REDACTION_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(postgres(?:ql)?://)([^:@/\s]+):([^@/\s]+)@", re.IGNORECASE),
        r"\1[REDACTED_USER]:[REDACTED_PASSWORD]@",
    ),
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
    Accepts 'LOCAL_AWS_COMPATIBLE' as an alias for 'LOCAL'.
    Defaults to 'LOCAL' when unset or blank. Raises ValueError on invalid modes.
    """
    raw = (
        os.environ.get("NEXAQUERY_EXECUTION_MODE", DEFAULT_EXECUTION_MODE)
        if env_value is None
        else env_value
    )
    if not isinstance(raw, str):
        raise ValueError(
            "Unsupported NEXAQUERY_EXECUTION_MODE. Must be 'LOCAL', 'LOCAL_AWS_COMPATIBLE', or 'AWS'."
        )
    mode = raw.strip().upper() or DEFAULT_EXECUTION_MODE
    if mode == PROFILE_LOCAL_AWS_COMPATIBLE:
        mode = "LOCAL"
    if mode not in VALID_EXECUTION_MODES:
        raise ValueError(
            f"Unsupported NEXAQUERY_EXECUTION_MODE '{mode}'. Must be 'LOCAL', 'LOCAL_AWS_COMPATIBLE', or 'AWS'."
        )
    # Fail closed if explicit NEXAQUERY_PROFILE conflicts with NEXAQUERY_EXECUTION_MODE
    if env_value is None:
        raw_prof = (os.environ.get("NEXAQUERY_PROFILE") or "").strip().upper()
        if raw_prof:
            if raw_prof == "LOCAL":
                raw_prof = PROFILE_LOCAL_AWS_COMPATIBLE
            if raw_prof not in VALID_OPERATING_PROFILES:
                raise ValueError(
                    f"Unsupported NEXAQUERY_PROFILE '{raw_prof}'. Must be 'LOCAL_AWS_COMPATIBLE' or 'AWS'."
                )
            if (mode == "AWS" and raw_prof != PROFILE_AWS) or (
                mode == "LOCAL" and raw_prof != PROFILE_LOCAL_AWS_COMPATIBLE
            ):
                raise ValueError(
                    f"Conflicting configuration: NEXAQUERY_EXECUTION_MODE='{mode}' conflicts with NEXAQUERY_PROFILE='{raw_prof}'."
                )
    return mode


def get_operating_profile(env_value: Optional[str] = None) -> str:
    """
    Return the active operating profile: 'LOCAL_AWS_COMPATIBLE' or 'AWS'.
    """
    if env_value is not None:
        if not isinstance(env_value, str):
            raise ValueError("Unsupported operating profile. Must be 'LOCAL_AWS_COMPATIBLE' or 'AWS'.")
        prof = env_value.strip().upper() or PROFILE_LOCAL_AWS_COMPATIBLE
        if prof == "LOCAL":
            return PROFILE_LOCAL_AWS_COMPATIBLE
        if prof not in VALID_OPERATING_PROFILES:
            raise ValueError(
                f"Unsupported operating profile '{prof}'. Must be 'LOCAL_AWS_COMPATIBLE' or 'AWS'."
            )
        return prof
    mode = get_validated_execution_mode()
    return PROFILE_AWS if mode == "AWS" else PROFILE_LOCAL_AWS_COMPATIBLE


def get_profile_banner(profile: Optional[str] = None) -> str:
    """Return the exact user-visible transparency banner for the active operating profile."""
    resolved = get_operating_profile(profile)
    return PROFILE_BANNERS[resolved]


def inspect_aws_runtime_status() -> dict[str, object]:
    """
    Inspect non-secret AWS configuration and credential availability without making
    network calls. Never falls back silently to local adapters.
    """
    ok_region, region_err = validate_aws_runtime_config()
    region = (
        os.environ.get("AWS_REGION")
        or os.environ.get("REGION_NAME")
        or os.environ.get("AWS_DEFAULT_REGION")
        or ""
    ).strip()
    lambda_name = (os.environ.get("LAMBDA_FUNCTION_NAME") or "").strip()
    kb_id = (os.environ.get("KNOWLEDGEBASE_ID") or "").strip()
    bedrock_model = (os.environ.get("BEDROCK_MODEL_ID") or os.environ.get("NEXAQUERY_BEDROCK_MODEL_ID") or "").strip()
    s3_bucket = (os.environ.get("NEXAQUERY_S3_BUCKET") or os.environ.get("ATHENA_BUCKET_NAME") or "").strip()
    glue_db = (os.environ.get("GLUE_DATABASE_NAME") or os.environ.get("TEXT2SQL_DATABASE") or "").strip()
    athena_wg = (os.environ.get("ATHENA_WORKGROUP") or "").strip()
    creds_present = False
    creds_method = "none"
    env_key = bool((os.environ.get("AWS_ACCESS_KEY_ID") or "").strip() and (os.environ.get("AWS_SECRET_ACCESS_KEY") or "").strip())
    if env_key:
        creds_present = True
        creds_method = "env"
    else:
        try:
            import botocore.session

            creds = botocore.session.get_session().get_credentials()
            if creds is not None and bool(getattr(creds, "access_key", None)):
                creds_present = True
                creds_method = str(getattr(creds, "method", "botocore") or "botocore")
        except Exception:
            creds_present = False

    configured = bool(ok_region and creds_present)
    if configured:
        status = "CONFIGURED"
        reason = "AWS region and local credential chain detected (live connectivity unverified without invoke)."
    else:
        status = "NOT CONFIGURED"
        if not ok_region:
            reason = region_err or "AWS region is not configured."
        else:
            reason = "AWS credentials not configured (set AWS credentials / IAM role before using AWS mode)."

    return {
        "profile": PROFILE_AWS,
        "status": status,
        "configured": configured,
        "region": region or "NOT SET",
        "aws_credentials_present": creds_present,
        "credential_source": creds_method,
        "lambda_configured": bool(lambda_name),
        "knowledgebase_configured": bool(kb_id),
        "bedrock_model_configured": bool(bedrock_model),
        "bedrock_model_id": bedrock_model or "NOT SET",
        "s3_bucket_configured": bool(s3_bucket),
        "glue_database_configured": bool(glue_db),
        "athena_workgroup_configured": bool(athena_wg),
        "reason": reason,
    }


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

