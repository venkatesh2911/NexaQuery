"""
Normalized evidence model, structured SQL execution validation, and trace
extraction helpers for invoke-lambda.

This module uses only the Python standard library so it runs in invoke-lambda
without additional Lambda layers and can be unit-tested locally without AWS
credentials.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple


class EvidenceType(str, Enum):
    DOCUMENT = "document"
    DATABASE = "database"


class ValidationStatus(str, Enum):
    VALID = "valid"
    PARTIAL = "partial"
    INVALID = "invalid"


class FreshnessStatus(str, Enum):
    CURRENT = "current"
    HISTORICAL = "historical"
    STALE = "stale"
    UNKNOWN = "unknown"


DEFAULT_FRESHNESS_MAX_AGE_DAYS = 30


def get_freshness_max_age_days() -> int:
    """Return configurable freshness threshold in days (default 30)."""
    raw = os.environ.get(
        "NEXAQUERY_FRESHNESS_MAX_AGE_DAYS", str(DEFAULT_FRESHNESS_MAX_AGE_DAYS)
    )
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_FRESHNESS_MAX_AGE_DAYS


def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def evaluate_freshness(
    published_at: Optional[str],
    retrieved_at: Optional[str] = None,
    source_type: Optional[str] = None,
    max_age_days: Optional[int] = None,
    now: Optional[datetime] = None,
) -> str:
    """
    Deterministically classify freshness as CURRENT, HISTORICAL, STALE, or UNKNOWN.

    Rules:
    - Unknown publication dates always remain UNKNOWN (never substituted with retrieved_at).
    - Static bundled snapshots (source_type == 'static_snapshot') are HISTORICAL when
      published_at is known, or UNKNOWN when missing—never CURRENT.
    - Live/periodically updated sources are CURRENT if age <= max_age_days, else STALE.
    """
    pub_dt = _parse_iso_datetime(published_at)
    if pub_dt is None:
        return FreshnessStatus.UNKNOWN.value

    if source_type == "static_snapshot":
        return FreshnessStatus.HISTORICAL.value

    ref_now = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
    threshold_days = (
        max_age_days if max_age_days is not None else get_freshness_max_age_days()
    )
    age_days = (ref_now - pub_dt).total_seconds() / 86400.0
    if age_days <= threshold_days:
        return FreshnessStatus.CURRENT.value
    return FreshnessStatus.STALE.value


class ExecutionStatus(str, Enum):
    SUCCESS = "success"
    BLOCKED = "blocked"
    FAILED = "failed"


@dataclass
class EvidenceItem:
    """Normalized representation of a single retrieved document or database observation."""

    evidence_id: str
    evidence_type: str
    source_name: Optional[str] = None
    publisher: Optional[str] = None
    source_url: Optional[str] = None
    source_version: Optional[str] = None
    published_at: Optional[str] = None
    retrieved_at: Optional[str] = None
    document_id: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    dataset_id: Optional[str] = None
    record_id: Optional[str] = None
    sql_query_reference: Optional[str] = None
    content: Optional[str] = None
    value: Optional[Any] = None
    freshness_status: str = FreshnessStatus.UNKNOWN.value
    validation_status: str = ValidationStatus.VALID.value
    validation_notes: Optional[str] = None
    source_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_VALID_EXECUTION_STATUSES: frozenset[str] = frozenset(
    {s.value for s in ExecutionStatus}
)

_FAILURE_TEXT_PATTERNS: Tuple[str, ...] = (
    "i could not execute that database query safely",
    "i encountered an error while querying the database",
    "sql_validation_error",
    "sql_syntax_error",
    "athena_permission_error",
    "athena_resource_error",
    "athena_timeout",
    "athena_execution_error",
    "unknown_error",
    "accessdenied",
    "access denied",
    "syntax_error",
    "table_not_found",
    "column_not_found",
    "operationalerror",
    "programmingerror",
    "notimplementederror",
)


def _make_evidence_id(prefix: str, index: int, seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8", errors="replace")).hexdigest()[:10]
    return f"{prefix}-{index}-{digest}"


def _looks_like_valid_select_sql(sql_candidate: str) -> Tuple[bool, str]:
    """
    Fail-closed structural check for a SQL SELECT statement.
    Rejects prose, comments, multiple statements, and non-SELECT keywords.
    """
    stripped = sql_candidate.strip()
    if not re.match(r"^SELECT\b", stripped, re.IGNORECASE):
        return False, "SQL reference must begin with SELECT."

    if not re.search(
        r"\bFROM\b\s+[A-Za-z_\"`][A-Za-z0-9_.\"`]*", stripped, re.IGNORECASE
    ):
        return False, "SQL reference must include a valid FROM table clause."

    if "--" in stripped or "/*" in stripped or "*/" in stripped:
        return False, "SQL comments are not permitted in SQL reference."

    without_trailing = stripped[:-1].strip() if stripped.endswith(";") else stripped
    if ";" in without_trailing:
        return False, "Multiple SQL statements are not permitted in SQL reference."

    if re.search(
        r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|GRANT|MERGE)\b",
        without_trailing,
        re.IGNORECASE,
    ):
        return False, "Disallowed SQL keyword detected in SQL reference."

    return True, "Valid SELECT SQL structure."


def parse_structured_action_output(
    observation_text: Optional[str],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Parse structured JSON output from action-lambda.

    Returns:
        (payload_dict, parse_kind) where parse_kind is:
        - "structured": valid JSON dict
        - "malformed_json": starts like JSON object or failed JSON parse with braces
        - "legacy_text": non-JSON text observation
        - "empty": empty or non-string input
    """
    if not isinstance(observation_text, str) or not observation_text.strip():
        return None, "empty"

    stripped = observation_text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return None, "malformed_json"
        if isinstance(parsed, dict):
            return parsed, "structured"
        return None, "malformed_json"

    return None, "legacy_text"


def extract_sql_query(input_string: Optional[str]) -> Optional[str]:
    """
    Extract the executed SQL SELECT query ONLY from a structured Action Group
    payload with `execution_status == "success"`.
    Returns None for blocked, failed, missing-status, malformed, or legacy text.
    """
    payload, parse_kind = parse_structured_action_output(input_string)
    if parse_kind != "structured" or payload is None:
        return None

    status = payload.get("execution_status")
    if status != ExecutionStatus.SUCCESS.value:
        return None

    sql_query = payload.get("sql_query")
    if not isinstance(sql_query, str) or not sql_query.strip():
        return None

    is_sql, _ = _looks_like_valid_select_sql(sql_query)
    if not is_sql:
        return None

    return sql_query.strip()


def validate_sql_observation(
    sql_query: Optional[str], observation_text: Optional[str]
) -> Tuple[bool, str]:
    """
    Verify that a SQL observation represents a confirmed successful execution:
    1. Observation is valid structured JSON from the Action Group.
    2. `execution_status` is explicitly `"success"` (blocked/failed/missing/unknown fail closed).
    3. `sql_query` matches `payload["sql_query"]` and passes SELECT structural checks.
    4. `returned_information` is a string (empty string allowed for 0-row results) and
       no `error_code` / `error_message` or defensive failure marker is present.
    """
    payload, parse_kind = parse_structured_action_output(observation_text)
    if parse_kind == "empty":
        return False, "Missing action group observation text."
    if parse_kind == "malformed_json":
        return False, "Malformed structured metadata in action group observation."
    if parse_kind == "legacy_text" or payload is None:
        return (
            False,
            "Legacy text-only SQL observation lacks structured execution_status proof.",
        )

    status = payload.get("execution_status")
    if not isinstance(status, str) or status not in _VALID_EXECUTION_STATUSES:
        return False, "Missing or unknown execution_status; failing closed."

    if status == ExecutionStatus.BLOCKED.value:
        return False, "SQL execution was blocked by AthenaGuard."

    if status == ExecutionStatus.FAILED.value:
        return False, "SQL execution failed."

    # status == "success"
    if payload.get("error_code") is not None or payload.get("error_message") is not None:
        return False, "Successful execution cannot carry an error_code or error_message."

    payload_sql = payload.get("sql_query")
    if not isinstance(payload_sql, str) or not payload_sql.strip():
        return False, "Missing sql_query in successful execution payload."

    if not isinstance(sql_query, str) or sql_query.strip() != payload_sql.strip():
        return False, "SQL reference does not match structured payload sql_query."

    is_sql, sql_note = _looks_like_valid_select_sql(sql_query)
    if not is_sql:
        return False, sql_note

    returned_info = payload.get("returned_information")
    if not isinstance(returned_info, str):
        return False, "Missing or non-string returned_information in payload."

    # Defensive check only (not primary proof)
    lowered_returned = returned_info.lower()
    for pattern in _FAILURE_TEXT_PATTERNS:
        if pattern in lowered_returned:
            return False, "Observation returned_information indicates an execution failure."

    return True, "Confirmed structured SQL execution success."


def validate_document_reference(
    s3_uri: Optional[str],
    source_url: Optional[str],
    topic: Optional[str],
) -> Tuple[ValidationStatus, str]:
    """
    Validate a document reference without fabricating missing URLs or titles.
    """
    has_s3 = isinstance(s3_uri, str) and s3_uri.startswith("s3://") and len(s3_uri) > 5
    has_http = isinstance(source_url, str) and source_url.startswith(
        ("http://", "https://")
    )

    if has_s3 and has_http:
        return ValidationStatus.VALID, "Verified S3 URI and source URL."
    if has_s3 and not has_http:
        return (
            ValidationStatus.PARTIAL,
            "S3 reference present, but external source URL is missing.",
        )
    if has_http and not has_s3:
        return ValidationStatus.PARTIAL, "External URL present without S3 URI."
    return ValidationStatus.INVALID, "Missing valid document S3 URI or source URL."


def extract_trace_observations(
    trace_list: Optional[List[Any]],
    resolve_kb_metadata_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Tuple[List[EvidenceItem], Dict[str, Any]]:
    """
    Safely extract and normalize all SQL and Knowledge Base observations from
    Bedrock Agent trace events, preserving order and preventing overwrites.
    """
    evidence_items: List[EvidenceItem] = []
    seen_sql_identities: set[Tuple[str, str]] = set()
    seen_doc_identities: set[Tuple[str, str]] = set()

    sql_count = 0
    kb_count = 0
    invalid_count = 0
    sql_invoked = False
    kb_invoked = False
    empty_sql_count = 0
    empty_kb_count = 0

    if not isinstance(trace_list, list):
        return evidence_items, {
            "sql_observations": 0,
            "kb_observations": 0,
            "invalid_observations": 0,
            "sql_invoked": False,
            "kb_invoked": False,
            "empty_sql_observations": 0,
            "empty_kb_observations": 0,
        }

    for trace_event in trace_list:
        if not isinstance(trace_event, dict):
            continue

        inner_trace = (
            trace_event.get("trace")
            if isinstance(trace_event.get("trace"), dict)
            else trace_event
        )
        if not isinstance(inner_trace, dict):
            continue

        orch = inner_trace.get("orchestrationTrace")
        if not isinstance(orch, dict):
            continue

        inv_input = orch.get("invocationInput")
        if isinstance(inv_input, dict):
            if inv_input.get("knowledgeBaseLookupInput") is not None:
                kb_invoked = True
            if inv_input.get("actionGroupInvocationInput") is not None:
                sql_invoked = True

        obs = orch.get("observation")
        if not isinstance(obs, dict):
            continue

        obs_type = obs.get("type")
        if obs_type == "ACTION_GROUP" or obs.get("actionGroupInvocationOutput") is not None:
            sql_invoked = True
        if obs_type == "KNOWLEDGE_BASE" or obs.get("knowledgeBaseLookupOutput") is not None:
            kb_invoked = True

        # 1. Action Group / SQL observations
        if obs_type == "ACTION_GROUP":
            ag_output = obs.get("actionGroupInvocationOutput")
            obs_text = (
                ag_output.get("text") if isinstance(ag_output, dict) else None
            )
            payload, parse_kind = parse_structured_action_output(obs_text)
            sql_query = extract_sql_query(obs_text)
            is_valid, note = validate_sql_observation(sql_query, obs_text)

            if is_valid and sql_query is not None and payload is not None:
                returned_info = payload.get("returned_information", "")
                identity = (sql_query.strip(), returned_info.strip())
                if identity in seen_sql_identities:
                    continue
                seen_sql_identities.add(identity)
                sql_count += 1
                retrieved_ts = datetime.now(timezone.utc).isoformat()
                if not returned_info.strip():
                    empty_sql_count += 1
                evidence_items.append(
                    EvidenceItem(
                        evidence_id=_make_evidence_id("sql", sql_count, sql_query),
                        evidence_type=EvidenceType.DATABASE.value,
                        source_name="AthenaActionGroup",
                        sql_query_reference=sql_query,
                        content=returned_info,
                        retrieved_at=retrieved_ts,
                        freshness_status=FreshnessStatus.UNKNOWN.value,
                        validation_status=ValidationStatus.VALID.value,
                        validation_notes=note,
                        source_type="static_snapshot",
                    )
                )
            elif parse_kind != "empty" and isinstance(obs_text, str):
                diag_content = (
                    payload.get("returned_information")
                    or payload.get("error_message")
                    or obs_text.strip()
                    if isinstance(payload, dict)
                    else obs_text.strip()
                )
                invalid_count += 1
                evidence_items.append(
                    EvidenceItem(
                        evidence_id=_make_evidence_id(
                            "sql-invalid", invalid_count, obs_text
                        ),
                        evidence_type=EvidenceType.DATABASE.value,
                        source_name="AthenaActionGroup",
                        sql_query_reference=None,
                        content=str(diag_content) if diag_content is not None else "",
                        freshness_status=FreshnessStatus.UNKNOWN.value,
                        validation_status=ValidationStatus.INVALID.value,
                        validation_notes=note,
                    )
                )

        # 2. Knowledge Base lookup observations (may appear alongside ACTION_GROUP)
        kb_output = obs.get("knowledgeBaseLookupOutput")
        if isinstance(kb_output, dict):
            refs = kb_output.get("retrievedReferences")
            if not isinstance(refs, list):
                continue
            if len(refs) == 0:
                empty_kb_count += 1
                continue

            for ref in refs:
                if not isinstance(ref, dict):
                    continue

                location = ref.get("location")
                s3_loc = (
                    location.get("s3Location") if isinstance(location, dict) else None
                )
                s3_uri = (
                    s3_loc.get("uri") if isinstance(s3_loc, dict) else None
                )

                content_dict = ref.get("content")
                chunk_text = (
                    content_dict.get("text")
                    if isinstance(content_dict, dict)
                    else None
                )

                meta: Dict[str, Any] = {}
                if (
                    resolve_kb_metadata_fn is not None
                    and isinstance(s3_uri, str)
                    and s3_uri.strip()
                ):
                    try:
                        resolved = resolve_kb_metadata_fn(s3_uri)
                        if isinstance(resolved, dict):
                            meta = resolved
                    except Exception as exc:
                        meta = {"_resolve_error": str(exc)}

                source_url = (
                    meta.get("Url") if isinstance(meta.get("Url"), str) else None
                )
                topic = (
                    meta.get("Topic") if isinstance(meta.get("Topic"), str) else None
                )

                identity_uri = s3_uri or ""
                identity_text = (chunk_text or "").strip()
                if identity_uri and (identity_uri, identity_text) in seen_doc_identities:
                    continue
                if identity_uri:
                    seen_doc_identities.add((identity_uri, identity_text))

                val_status, val_note = validate_document_reference(
                    s3_uri, source_url, topic
                )
                if "_resolve_error" in meta:
                    val_note = f"{val_note} Metadata lookup failed."

                kb_count += 1
                if val_status == ValidationStatus.INVALID:
                    invalid_count += 1

                retrieved_ts = datetime.now(timezone.utc).isoformat()
                evidence_items.append(
                    EvidenceItem(
                        evidence_id=_make_evidence_id(
                            "doc", kb_count, f"{identity_uri}:{identity_text[:80]}"
                        ),
                        evidence_type=EvidenceType.DOCUMENT.value,
                        source_name=topic or "KnowledgeBaseDocument",
                        source_url=source_url,
                        document_id=s3_uri,
                        content=chunk_text,
                        retrieved_at=retrieved_ts,
                        freshness_status=FreshnessStatus.UNKNOWN.value,
                        validation_status=val_status.value,
                        validation_notes=val_note,
                        source_type="static_snapshot",
                    )
                )

    summary = {
        "sql_observations": sql_count,
        "kb_observations": kb_count,
        "invalid_observations": invalid_count,
        "sql_invoked": sql_invoked,
        "kb_invoked": kb_invoked,
        "empty_sql_observations": empty_sql_count,
        "empty_kb_observations": empty_kb_count,
    }
    return evidence_items, summary


def format_legacy_source_string(evidence_items: List[EvidenceItem]) -> str:
    """
    Format normalized EvidenceItems into the backward-compatible `source` string
    expected by existing consumers (e.g. Streamlit UI).
    Preserves both SQL queries and KB citations when both are present.
    """
    sql_queries: List[str] = []
    doc_links: List[str] = []
    seen_doc_links: set[Tuple[str, str]] = set()

    for item in evidence_items:
        if item.validation_status == ValidationStatus.INVALID.value:
            continue

        if item.evidence_type == EvidenceType.DATABASE.value:
            if item.sql_query_reference and item.sql_query_reference not in sql_queries:
                sql_queries.append(item.sql_query_reference)

        elif item.evidence_type == EvidenceType.DOCUMENT.value:
            title = item.source_name or item.document_id or "Document"
            if item.source_url:
                key = (title, item.source_url)
                if key not in seen_doc_links:
                    seen_doc_links.add(key)
                    doc_links.append(f"[{title}]({item.source_url})")
            elif item.document_id:
                key = (title, item.document_id)
                if key not in seen_doc_links:
                    seen_doc_links.add(key)
                    doc_links.append(f"{title} (`{item.document_id}`)")

    sections: List[str] = []
    if sql_queries:
        sections.append("\n\n".join(sql_queries))
    if doc_links:
        numbered = "\n\n".join(
            f"{idx}. {link}" for idx, link in enumerate(doc_links, start=1)
        )
        sections.append(numbered)

    return "\n\n".join(sections)
