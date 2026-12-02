"""
Genuine local execution engine for NexaQuery (Task 09).

Orchestrates Flow routing, stateless clarification, genuine local document
retrieval (ec2_dg.zip), guarded local SQLite execution (ec2_pricing_762.csv),
evidence fusion, claim-level grounding, and honest extractive answers.

NEVER imports boto3 or instantiates any AWS client.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
LOCAL_RUNTIME_DIR = Path(__file__).resolve().parent

for p in (str(INVOKE_LAMBDA_DIR), str(LOCAL_RUNTIME_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from approved_examples import (  # noqa: E402
    is_approved_sql_applicable,
    retrieve_approved_examples_with_diagnostics,
    validate_approved_sql,
)
from auth import (  # noqa: E402
    Permission,
    get_auth_service,
    is_auth_required,
)
from document_retriever import LocalDocumentHit, LocalDocumentRetriever  # noqa: E402
from evidence import (  # noqa: E402
    EvidenceItem,
    EvidenceType,
    FreshnessStatus,
    ValidationStatus,
    format_legacy_source_string,
)
from evidence_engine import (  # noqa: E402
    build_grounded_answer,
    fuse_evidence,
    verify_answer_claims,
    verify_claim_grounding,
)
from flow_router import (  # noqa: E402
    RouteOutcome,
    build_clarification_state,
    classify_query,
    validate_clarification_state,
    validate_user_query,
)
from local_db import LocalEC2Database, LocalSQLResult, generate_local_sql  # noqa: E402
from observability import (  # noqa: E402
    correlation_scope,
    get_audit_log_path,
    get_metrics_registry,
    get_structured_logger,
)
from security import redact_error_details  # noqa: E402

logger = get_structured_logger("local_engine")

_RETRIEVER: Optional[LocalDocumentRetriever] = None
_LOCAL_DB: Optional[LocalEC2Database] = None
_SOURCE_PROVENANCE: Optional[Dict[str, Dict[str, Any]]] = None
_SINGLETON_LOCK = threading.Lock()


def get_local_source_provenance() -> Dict[str, Dict[str, Any]]:
    """Return cached source-provenance records for bundled local datasets."""
    global _SOURCE_PROVENANCE
    if _SOURCE_PROVENANCE is None:
        with _SINGLETON_LOCK:
            if _SOURCE_PROVENANCE is None:
                eval_dir = str(ROOT_DIR / "evaluation")
                if eval_dir not in sys.path:
                    sys.path.insert(0, eval_dir)
                from dataset_validator import build_local_source_provenance  # noqa: E402
                from document_retriever import DEFAULT_KB_ZIP_PATH  # noqa: E402
                from local_db import DEFAULT_PRICING_CSV_PATH  # noqa: E402

                prov_map = build_local_source_provenance(
                    csv_path=DEFAULT_PRICING_CSV_PATH,
                    zip_path=DEFAULT_KB_ZIP_PATH,
                )
                _SOURCE_PROVENANCE = {k: v.to_dict() for k, v in prov_map.items()}
    return _SOURCE_PROVENANCE


def get_local_retriever() -> LocalDocumentRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        with _SINGLETON_LOCK:
            if _RETRIEVER is None:
                _RETRIEVER = LocalDocumentRetriever()
    return _RETRIEVER


def get_local_database() -> LocalEC2Database:
    global _LOCAL_DB
    if _LOCAL_DB is None:
        with _SINGLETON_LOCK:
            if _LOCAL_DB is None:
                _LOCAL_DB = LocalEC2Database()
    return _LOCAL_DB


def _build_extractive_answer(
    doc_hits: List[LocalDocumentHit],
    sql_res: Optional[LocalSQLResult],
    exec_summary: Dict[str, Any],
) -> str:
    """Build an honest extractive/evidence-based answer without an LLM."""
    sections: List[str] = [
        "**[Local Extractive Mode — Static Snapshots, No LLM]**"
    ]

    if sql_res is not None:
        if sql_res.execution_status == "success":
            if sql_res.rows:
                header_label = (
                    f"**Database Facts (`LOCAL_SQLITE` over `ec2_pricing_762.csv` — static bundled snapshot, NOT live/current AWS pricing, "
                    f"TRUNCATED to {sql_res.returned_row_count} rows — additional matching rows exist):**\n"
                    if sql_res.truncated
                    else "**Database Facts (`LOCAL_SQLITE` over `ec2_pricing_762.csv` — static bundled snapshot, NOT live/current AWS pricing):**\n"
                )
                sections.append(
                    header_label
                    + "\n".join(f"- {line}" for line in sql_res.returned_information.splitlines())
                )
            else:
                sections.append(
                    "**Database Result (`LOCAL_SQLITE`):** Query executed successfully and returned 0 matching rows."
                )
        else:
            sections.append(
                f"**Database Status (`{sql_res.execution_status}`):** {sql_res.error_message or sql_res.returned_information}"
            )

    if doc_hits:
        doc_lines = [
            f"- **{hit.topic}** (`{hit.document_id}`, score={hit.score}): {hit.excerpt}"
            for hit in doc_hits
        ]
        sections.append(
            "**Document Excerpts (Lexical retrieval from `ec2_dg.zip`):**\n"
            + "\n".join(doc_lines)
        )
    elif exec_summary["source_execution_details"]["knowledge_base"]["requested"]:
        if exec_summary["source_execution_details"]["knowledge_base"]["returned_empty_result"]:
            sections.append(
                "**Document Retrieval:** Lexical search executed on `ec2_dg.zip` and returned 0 matching documents."
            )

    failed = exec_summary.get("failed_sources") or []
    if failed:
        sections.append(
            f"**Incomplete Evidence Warning:** The following requested source(s) could not provide validated evidence: {', '.join(failed)}."
        )

    if len(sections) == 1:
        sections.append(
            "Insufficient verified local evidence was retrieved to answer this question."
        )

    return "\n\n".join(sections)


def _probe_writable_storage(target: Path) -> bool:
    """
    Perform a safe, bounded, non-destructive writability probe without relying
    solely on os.access() and without modifying or truncating existing data.
    """
    try:
        if not target.parent.is_dir():
            return False
        if target.exists():
            if not target.is_file():
                return False
            with target.open("ab"):
                pass
        probe = target.parent / f".nexaquery_probe_{os.getpid()}_{threading.get_ident()}"
        fd = os.open(str(probe), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.close(fd)
        finally:
            try:
                probe.unlink()
            except OSError:
                pass
        return True
    except (OSError, ValueError):
        return False


def get_local_health_status(
    retriever: Optional[LocalDocumentRetriever] = None,
    local_db: Optional[LocalEC2Database] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Check actual local runtime readiness beyond process HTTP 200.
    Distinguishes process running, request acceptance, and individual source availability.
    """
    if auth_service is not None or is_auth_required():
        svc = auth_service or get_auth_service()
        svc.authorize(auth_token, Permission.DIAGNOSTICS_VIEW)
    kb_available = False
    kb_docs = 0
    try:
        ret = retriever or get_local_retriever()
        kb_docs = len(getattr(ret, "documents", []) or [])
        kb_available = kb_docs > 0
    except Exception:  # noqa: BLE001
        kb_available = False

    db_available = False
    db_rows = 0
    try:
        db = local_db or get_local_database()
        db_rows = int(getattr(db, "row_count", 0) or 0)
        db_available = db_rows > 0 and getattr(db, "_conn", None) is not None
    except Exception:  # noqa: BLE001
        db_available = False

    if kb_available and db_available:
        overall = "ready"
        health_state = "HEALTHY"
    elif kb_available or db_available:
        overall = "degraded"
        health_state = "DEGRADED"
    else:
        overall = "unavailable"
        health_state = "UNAVAILABLE"

    # Non-expensive persistence & auth checks (no raw paths or secrets exposed)
    from auth import AuthError, get_security_mode  # noqa: E402

    try:
        sec_mode = get_security_mode().value
        auth_ok = sec_mode != "cloud_fail_closed"
    except AuthError:
        sec_mode = "invalid"
        auth_ok = False
        if health_state == "HEALTHY":
            health_state = "DEGRADED"

    audit_path = get_audit_log_path()
    audit_storage_writable = _probe_writable_storage(audit_path)
    from observability import get_audit_trail  # noqa: E402

    trail = get_audit_trail()
    pending_audits = trail.pending_audit_count(audit_path)
    unresolved_recovery = trail.unresolved_recovery_count(audit_path)
    audit_ok = audit_storage_writable and pending_audits == 0 and unresolved_recovery == 0

    fb_env = os.environ.get("NEXAQUERY_FEEDBACK_PATH")
    fb_path = Path(fb_env.strip()) if fb_env and fb_env.strip() else (ROOT_DIR / "code" / "streamlit-app" / "feedback_log.jsonl")
    fb_ok = _probe_writable_storage(fb_path)
    if (not auth_ok or not audit_ok or not fb_ok) and health_state == "HEALTHY":
        health_state = "DEGRADED"
        overall = "degraded"

    return {
        "status": overall,
        "health_state": health_state,
        "process_running": True,
        "can_accept_requests": kb_available or db_available,
        "sources": {
            "knowledge_base": {"available": kb_available, "document_count": kb_docs},
            "local_database": {"available": db_available, "row_count": db_rows},
        },
        "checks": {
            "knowledge_base": {"healthy": kb_available, "document_count": kb_docs},
            "local_database": {"healthy": db_available, "row_count": db_rows},
            "feedback_storage": {"healthy": fb_ok},
            "audit_storage": {
                "healthy": audit_ok,
                "writable": audit_storage_writable,
                "pending_audit_count": pending_audits,
                "unresolved_recovery_count": unresolved_recovery,
            },
            "authentication": {"healthy": auth_ok, "security_mode": sec_mode},
        },
        "recovery": {
            "pending_audit_count": pending_audits,
            "unresolved_recovery_count": unresolved_recovery,
        },
    }


def reconcile_local_recovery(
    audit_path: Optional[Path] = None,
    feedback_log_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Application-level recovery workflow:
    1. Flush pending audit events without duplication.
    2. Invoke genuine domain-specific feedback and auth recovery verifiers.
    3. Resolve only verified incidents; leave unverified incidents unresolved
    Authorized operator recovery workflow:
    1. Enforce Permission.USER_ADMIN when authentication is active.
    2. Flush pending audit events without duplication.
    3. Invoke genuine domain-specific feedback and auth recovery verifiers.
    4. Resolve only verified incidents; leave unverified incidents unresolved
       so health remains DEGRADED with safe diagnostics.
    """
    import importlib.util

    from auth import get_auth_service, is_auth_required  # noqa: E402
    from auth import Permission, get_auth_service, is_auth_required  # noqa: E402
    from observability import get_audit_log_path, get_audit_trail  # noqa: E402

    svc = auth_service
    if svc is not None or is_auth_required():
        svc = svc or get_auth_service()
        svc.authorize(auth_token, Permission.USER_ADMIN)

    target_audit = audit_path or get_audit_log_path()
    fb_env = os.environ.get("NEXAQUERY_FEEDBACK_PATH")
    target_fb = feedback_log_path or (
        Path(fb_env.strip())
        if fb_env and fb_env.strip()
        else (ROOT_DIR / "code" / "streamlit-app" / "feedback_log.jsonl")
    )

    fb_mod = sys.modules.get("nexaquery_feedback_recovery")
    if fb_mod is None:
        fb_file = ROOT_DIR / "code" / "streamlit-app" / "feedback.py"
        spec = importlib.util.spec_from_file_location("nexaquery_feedback_recovery", fb_file)
        if spec is None or spec.loader is None:
            raise RuntimeError("Unable to load feedback recovery verifier.")
        fb_mod = importlib.util.module_from_spec(spec)
        sys.modules["nexaquery_feedback_recovery"] = fb_mod
        spec.loader.exec_module(fb_mod)

    trail = get_audit_trail()
    flushed = trail.flush_pending_events(target_audit)

    svc = auth_service
    if svc is None and is_auth_required():
        try:
            svc = get_auth_service()
        except Exception:  # noqa: BLE001
            svc = None

    fb_verifier = lambda inc: fb_mod.verify_feedback_recovery_incident(inc, log_path=target_fb)
    auth_verifier = (lambda inc: svc.verify_auth_recovery_incident(inc)) if svc is not None else None

    res = trail.resolve_recovery_incidents(
        audit_path=target_audit,
        feedback_verifier=fb_verifier,
        auth_verifier=auth_verifier,
    )
    health_state = "DEGRADED" if (res["remaining_unresolved"] > 0 or trail.pending_audit_count(target_audit) > 0) else "HEALTHY"
    return {
        "flushed_pending": flushed,
        "resolved_ids": res["resolved_ids"],
        "unresolved_ids": res["unresolved_ids"],
        "remaining_unresolved": res["remaining_unresolved"],
        "health_state": health_state,
    }


def process_local_query(
    query: str,
    session_id: str = "local-session",
    clarification_state: Optional[Dict[str, Any]] = None,
    retriever: Optional[LocalDocumentRetriever] = None,
    local_db: Optional[LocalEC2Database] = None,
    correlation_id: Optional[str] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute a user question end-to-end using genuine local adapters."""
    if auth_service is not None or is_auth_required():
        svc = auth_service or get_auth_service()
        auth_sess = svc.authorize(auth_token, Permission.QUERY_SUBMIT)
        svc.authorize(auth_token, Permission.DATA_ACCESS)
        session_id = f"{auth_sess.username}:{auth_sess.session_id[:12]}"

    t0 = time.monotonic()
    with correlation_scope(correlation_id) as req_id:
        metrics = get_metrics_registry()
        metrics.increment("requests_total")
        return _process_local_query_scoped(
            query=query,
            session_id=session_id,
            clarification_state=clarification_state,
            retriever=retriever,
            local_db=local_db,
            req_id=req_id,
            t0=t0,
        )


def _process_local_query_scoped(
    query: str,
    session_id: str,
    clarification_state: Optional[Dict[str, Any]],
    retriever: Optional[LocalDocumentRetriever],
    local_db: Optional[LocalEC2Database],
    req_id: str,
    t0: float,
) -> Dict[str, Any]:
    metrics = get_metrics_registry()
    def _early_diagnostics(stage_timings: Optional[Dict[str, float]] = None) -> tuple[float, Dict[str, Any]]:
        dur_ms = round((time.monotonic() - t0) * 1000.0, 3)
        metrics.record_timing("request_duration_ms", dur_ms)
        return dur_ms, {
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "stage_timings_ms": stage_timings or {},
            "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
            "failed_sources": [],
            "timeout_count": 0,
            "retry_count": 0,
            "resource_limit_failures": 0,
        }

    cleaned_query, query_err = validate_user_query(query, session_id=session_id)
    if query_err is not None or cleaned_query is None:
        is_empty = query_err == "Please enter a non-empty question."
        dur_ms, early_diag = _early_diagnostics()
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": query_err or "Invalid request.",
            "source": "",
            "evidence": [],
            "route": {"route": RouteOutcome.CLARIFICATION.value} if is_empty else None,
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "source_execution_details": {
                    "knowledge_base": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                    "athena_sql": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                },
                "failed_sources": [],
            },
            "clarification_state": clarification_state if is_empty else None,
        }
    query = cleaned_query

    validated_state, state_err = validate_clarification_state(clarification_state)
    if state_err is not None:
        dur_ms, early_diag = _early_diagnostics()
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": f"Invalid clarification state rejected: {state_err}",
            "source": "",
            "evidence": [],
            "route": None,
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "failed_sources": [],
            },
            "clarification_state": None,
        }

    t_route0 = time.monotonic()
    decision = classify_query(query, session_context=validated_state)
    routing_ms = round((time.monotonic() - t_route0) * 1000.0, 3)
    metrics.record_timing("routing_duration_ms", routing_ms)

    if decision.route == RouteOutcome.CLARIFICATION.value:
        new_clar = build_clarification_state(decision, query, existing_state=validated_state)
        dur_ms, early_diag = _early_diagnostics({"routing_duration_ms": routing_ms})
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": decision.clarification_question or "Could you please clarify your question?",
            "source": "",
            "evidence": [],
            "route": decision.to_dict(),
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "source_execution_details": {
                    "knowledge_base": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                    "athena_sql": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                },
                "failed_sources": [],
            },
            "clarification_state": new_clar,
        }

    if decision.route == RouteOutcome.UNSUPPORTED.value:
        dur_ms, early_diag = _early_diagnostics({"routing_duration_ms": routing_ms})
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": (
                "I cannot answer that request with the currently configured local data sources. "
                f"Reason: {decision.reason}"
            ),
            "source": "",
            "evidence": [],
            "route": decision.to_dict(),
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "source_execution_details": {
                    "knowledge_base": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                    "athena_sql": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                },
                "failed_sources": [],
            },
            "clarification_state": None,
        }

    effective_query = decision.routing_metadata.get("merged_query") or query.strip()
    approved_matches, ae_diag = retrieve_approved_examples_with_diagnostics(
        effective_query, top_k=2
    )
    approved_provenance = [
        {
            "example_id": m["example_id"],
            "source_feedback_id": m["source_feedback_id"],
            "approved_by": m["approved_by"],
            "approved_at": m["approved_at"],
            "match_score": m["match_score"],
        }
        for m in approved_matches
    ]
    approved_examples_diagnostics = {
        **ae_diag,
        "retrieved": approved_provenance,
    }
    kb_requested = "knowledge_base" in decision.requested_sources
    sql_requested = "athena_sql" in decision.requested_sources

    now_ts = datetime.now(timezone.utc).isoformat()
    evidence_items: List[EvidenceItem] = []
    timeout_count = 0
    resource_limit_failures = 0

    # 1. Local Document Retrieval
    doc_hits: List[LocalDocumentHit] = []
    kb_invoked = False
    kb_failed = False
    kb_empty = False
    if kb_requested:
        kb_invoked = True
        t_kb0 = time.monotonic()
        try:
            doc_hits = (retriever or get_local_retriever()).retrieve(effective_query, top_k=3)
            if not doc_hits:
                kb_empty = True
            for idx, hit in enumerate(doc_hits, start=1):
                evidence_items.append(
                    EvidenceItem(
                        evidence_id=f"local-doc-{idx}",
                        evidence_type=EvidenceType.DOCUMENT.value,
                        source_name=hit.topic,
                        source_url=hit.url,
                        document_id=hit.document_id,
                        content=hit.excerpt,
                        retrieved_at=now_ts,
                        freshness_status=FreshnessStatus.UNKNOWN.value,
                        validation_status=ValidationStatus.VALID.value,
                        validation_notes="Lexical retrieval from static ec2_dg.zip (license/capture: UNKNOWN).",
                        source_type="static_snapshot",
                    )
                )
        except TimeoutError:
            kb_failed = True
            timeout_count += 1
            resource_limit_failures += 1
            metrics.increment("timeout_count")
            metrics.increment("resource_limit_violations")
            logger.warning(
                "Local document retrieval timed out",
                extra={"correlation_id": req_id, "error_code": "KB_TIMEOUT"},
            )
            evidence_items.append(
                EvidenceItem(
                    evidence_id="local-doc-err",
                    evidence_type=EvidenceType.DOCUMENT.value,
                    source_name="LocalDocumentRetriever",
                    content="Local document retrieval exceeded time budget.",
                    retrieved_at=now_ts,
                    freshness_status=FreshnessStatus.UNKNOWN.value,
                    validation_status=ValidationStatus.INVALID.value,
                    validation_notes="Local document retrieval exceeded time budget.",
                    source_type="static_snapshot",
                )
            )
        except Exception as exc:  # noqa: BLE001
            kb_failed = True
            logger.warning(
                "Local document retrieval failed: %s",
                redact_error_details(exc),
                extra={"correlation_id": req_id, "error_code": "KB_ERROR"},
            )
            evidence_items.append(
                EvidenceItem(
                    evidence_id="local-doc-err",
                    evidence_type=EvidenceType.DOCUMENT.value,
                    source_name="LocalDocumentRetriever",
                    content="Local document retrieval failed due to an internal error.",
                    retrieved_at=now_ts,
                    freshness_status=FreshnessStatus.UNKNOWN.value,
                    validation_status=ValidationStatus.INVALID.value,
                    validation_notes="Local document retrieval failed due to an internal error.",
                    source_type="static_snapshot",
                )
            )

    # 2. Local Guarded SQLite Execution
    sql_res: Optional[LocalSQLResult] = None
    sql_invoked = False
    sql_failed = False
    sql_empty = False
    sql_usable = False
    sql_ms: Optional[float] = None
    if sql_requested:
        candidate_sql = generate_local_sql(effective_query)
        if candidate_sql is None:
            for m in approved_matches:
                if m.get("sql_query"):
                    applicable, _app_reason = is_approved_sql_applicable(effective_query, m)
                    if not applicable:
                        continue
                    ok_sql, norm_sql, _err = validate_approved_sql(m["sql_query"])
                    if ok_sql and norm_sql:
                        candidate_sql = norm_sql
                        break
        if candidate_sql is None:
            sql_failed = True
            sql_res = LocalSQLResult(
                execution_status="failed",
                error_code="UNSUPPORTED_LOCAL_SQL_PATTERN",
                error_message="Could not map question to a verified local SQLite query.",
                returned_information="No verified local SQL pattern matched.",
            )
        else:
            sql_invoked = True
            t_sql0 = time.monotonic()
            try:
                sql_res = (local_db or get_local_database()).execute_sql(candidate_sql)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Local database unavailable: %s",
                    redact_error_details(exc),
                    extra={"correlation_id": req_id, "error_code": "LOCAL_DB_UNAVAILABLE"},
                )
                sql_res = LocalSQLResult(
                    execution_status="failed",
                    error_code="LOCAL_DB_UNAVAILABLE",
                    error_message="Local database is currently unavailable.",
                    returned_information="LOCAL_SQLITE is currently unavailable.",
                )
            finally:
                sql_ms = round((time.monotonic() - t_sql0) * 1000.0, 3)
                metrics.record_timing("sql_duration_ms", sql_ms)
            if sql_res.error_code == "ATHENA_TIMEOUT":
                timeout_count += 1
                resource_limit_failures += 1
            if sql_res.execution_status == "success":
                sql_empty = len(sql_res.rows) == 0
                sql_usable = len(sql_res.rows) > 0
                if sql_usable:
                    evidence_items.append(
                        EvidenceItem(
                            evidence_id="local-sql-1",
                            evidence_type=EvidenceType.DATABASE.value,
                            source_name="LOCAL_SQLITE",
                            dataset_id="ec2_pricing_762.csv",
                            sql_query_reference=sql_res.sql_query,
                            content=sql_res.returned_information,
                            retrieved_at=now_ts,
                            freshness_status=FreshnessStatus.UNKNOWN.value,
                            validation_status=ValidationStatus.VALID.value,
                            validation_notes=(
                                f"Executed on LOCAL_SQLITE over static ec2_pricing_762.csv "
                                f"(Spot column excluded; result truncated to {sql_res.returned_row_count} rows, additional rows exist)."
                                if sql_res.truncated
                                else "Executed on LOCAL_SQLITE over static ec2_pricing_762.csv (Spot column excluded)."
                            ),
                            source_type="static_snapshot",
                        )
                    )
            else:
                sql_failed = True
                evidence_items.append(
                    EvidenceItem(
                        evidence_id="local-sql-err",
                        evidence_type=EvidenceType.DATABASE.value,
                        source_name="LOCAL_SQLITE",
                        dataset_id="ec2_pricing_762.csv",
                        sql_query_reference=sql_res.sql_query,
                        content=sql_res.returned_information,
                        retrieved_at=now_ts,
                        freshness_status=FreshnessStatus.UNKNOWN.value,
                        validation_status=ValidationStatus.INVALID.value,
                        validation_notes=sql_res.error_message,
                        source_type="static_snapshot",
                    )
                )

    if kb_requested:
        # t_kb0 already captured above
        pass
    kb_ms: Optional[float] = None
    kb_usable = len(doc_hits) > 0
    if kb_invoked:
        kb_ms = round((time.monotonic() - t_kb0) * 1000.0, 3)
        metrics.record_timing("retrieval_duration_ms", kb_ms)
    source_statuses = {
        "knowledge_base": (
            "not_requested"
            if not kb_requested
            else ("failed" if kb_failed else "complete")
        ),
        "athena_sql": (
            "not_requested"
            if not sql_requested
            else ("failed" if sql_failed else "complete")
        ),
    }
    failed_sources = [
        src for src in decision.requested_sources if source_statuses.get(src) == "failed"
    ]
    exec_summary = {
        "requested_sources": list(decision.requested_sources),
        "invoked_sources": [
            s
            for s, flag in (("knowledge_base", kb_invoked), ("athena_sql", sql_invoked))
            if flag
        ],
        "returned_sources": [
            s
            for s, flag in (
                ("knowledge_base", kb_requested and not kb_failed),
                ("athena_sql", sql_requested and not sql_failed),
            )
            if flag
        ],
        "source_statuses": source_statuses,
        "source_execution_details": {
            "knowledge_base": {
                "requested": kb_requested,
                "invocation_attempted": kb_invoked,
                "executed_successfully": kb_requested and not kb_failed,
                "returned_usable_evidence": kb_usable,
                "failed": kb_failed,
                "returned_empty_result": kb_empty,
            },
            "athena_sql": {
                "requested": sql_requested,
                "invocation_attempted": sql_invoked,
                "executed_successfully": sql_requested and not sql_failed,
                "returned_usable_evidence": sql_usable,
                "failed": sql_failed,
                "returned_empty_result": sql_empty,
                "truncated": bool(sql_res.truncated) if sql_res is not None else False,
                "returned_row_count": sql_res.returned_row_count if sql_res is not None else 0,
            },
        },
        "failed_sources": failed_sources,
    }

    legacy_source = format_legacy_source_string(evidence_items)
    t_fus0 = time.monotonic()
    fusion_report = fuse_evidence(evidence_items)
    fusion_ms = round((time.monotonic() - t_fus0) * 1000.0, 3)
    metrics.record_timing("fusion_duration_ms", fusion_ms)

    raw_answer = _build_extractive_answer(doc_hits, sql_res, exec_summary)
    grounded = build_grounded_answer(
        raw_answer_text=raw_answer,
        evidence_items=evidence_items,
        fusion_report=fusion_report,
        execution_summary=exec_summary,
    )
    refs_ok, bad_refs = verify_claim_grounding(grounded.claims, evidence_items)
    verification_report = verify_answer_claims(
        grounded.claims, evidence_items, fusion_report=fusion_report
    )

    duration_ms = round((time.monotonic() - t0) * 1000.0, 3)
    metrics.record_timing("request_duration_ms", duration_ms)
    if decision.route == RouteOutcome.HYBRID.value:
        metrics.record_timing("hybrid_duration_ms", duration_ms)
    if failed_sources:
        metrics.increment("failed_source_count", len(failed_sources))
        if len(failed_sources) < len(decision.requested_sources):
            metrics.increment("partial_response_count")

    stage_timings: Dict[str, float] = {
        "routing_duration_ms": routing_ms,
        "fusion_duration_ms": fusion_ms,
    }
    if kb_ms is not None:
        stage_timings["retrieval_duration_ms"] = kb_ms
    if sql_ms is not None:
        stage_timings["sql_duration_ms"] = sql_ms

    diagnostics = {
        "correlation_id": req_id,
        "duration_ms": duration_ms,
        "stage_timings_ms": stage_timings,
        "source_statuses": source_statuses,
        "failed_sources": failed_sources,
        "timeout_count": timeout_count,
        "retry_count": 0,
        "resource_limit_failures": resource_limit_failures,
        "approved_examples_used": approved_provenance,
        "approved_examples_diagnostics": approved_examples_diagnostics,
    }
    logger.info(
        "local_query_completed",
        extra={
            "event": "local_query_completed",
            "correlation_id": req_id,
            "route": decision.route,
            **diagnostics,
        },
    )

    return {
        "execution_mode": "LOCAL",
        "answer_mode": "extractive_local_evidence",
        "sql_backend": "LOCAL_SQLITE" if sql_requested else None,
        "correlation_id": req_id,
        "duration_ms": duration_ms,
        "diagnostics": diagnostics,
        "source_provenance": get_local_source_provenance(),
        "answer": raw_answer,
        "source": legacy_source,
        "evidence": [item.to_dict() for item in evidence_items],
        "route": decision.to_dict(),
        "execution_summary": exec_summary,
        "fusion": fusion_report.to_dict(),
        "approved_examples": approved_provenance,
        "approved_examples_diagnostics": approved_examples_diagnostics,
        "grounding": {
            **grounded.to_dict(),
            "references_verified": refs_ok,
            "invalid_refs": bad_refs,
            "verification": verification_report,
        },
        "clarification_state": None,
    }

