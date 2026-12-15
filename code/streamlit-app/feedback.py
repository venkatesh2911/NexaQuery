"""
User feedback capture and human-review persistence for NexaQuery Verify (Task 03 / 03.2).

Stores feedback locally in JSONL format with zero cloud or paid dependencies,
cross-process + multi-thread file locking, secret/PII redaction across all text
fields, length caps, duplicate suppression, malformed-line recovery, and atomic
review updates.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
import uuid

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

VALID_RATINGS: frozenset[str] = frozenset({"helpful", "not_helpful"})
VALID_REVIEW_STATUSES: frozenset[str] = frozenset(
    {"pending_review", "reviewed_approved", "reviewed_flagged"}
)
DEFAULT_APPROVED_EXAMPLES_PATH = Path(__file__).resolve().parent / "approved_examples.jsonl"

MAX_QUESTION_CHARS = 500
MAX_ANSWER_CHARS = 1000
MAX_COMMENT_CHARS = 1000
MAX_SESSION_ID_CHARS = 100
MAX_ROUTE_CHARS = 64

_THREAD_LOCK = threading.Lock()

_SECRET_AND_PII_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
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
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
)


def redact_sensitive_text(text: Any, max_chars: int) -> str:
    """Redact common credentials/PII and truncate to prevent full-conversation bloat."""
    cleaned = str(text if text is not None else "").strip()
    for pattern, repl in _SECRET_AND_PII_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned[:max_chars]


@contextmanager
def _locked_feedback_file(target: Path, timeout_seconds: float = 10.0) -> Iterator[None]:
    """Acquire both an in-process thread lock and an OS-level lock on a stable .lock file."""
    resolved = target.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{resolved}.lock")
    with _THREAD_LOCK:
        with lock_path.open("a+b") as lock_fh:
            if os.name == "nt":
                deadline = time.monotonic() + timeout_seconds
                while True:
                    try:
                        lock_fh.seek(0)
                        msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for lock on {lock_path.name}"
                            )
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def get_feedback_log_path() -> Path:
    configured = os.environ.get("NEXAQUERY_FEEDBACK_PATH")
    if configured and configured.strip():
        return Path(configured.strip())
    return Path(__file__).resolve().parent / "feedback_log.jsonl"


@dataclass
class FeedbackRecord:
    feedback_id: str
    timestamp: str
    session_id: str
    question: str
    answer: str
    route: str
    rating: str
    comment: str = ""
    review_status: str = "pending_review"
    reviewer_notes: str = ""
    sql_query: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _load_feedback_unlocked(target: Path) -> Tuple[List[FeedbackRecord], int]:
    if not target.exists() or not target.is_file():
        return [], 0
    records: List[FeedbackRecord] = []
    malformed_count = 0
    with target.open("rb") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            try:
                stripped = raw_line.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                malformed_count += 1
                logger.warning("Skipping non-UTF-8 feedback line %d: %s", line_num, exc)
                continue
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                if not isinstance(data, dict):
                    raise TypeError("JSONL line is not an object")
                rec = FeedbackRecord(**data)
                if rec.rating not in VALID_RATINGS:
                    raise ValueError(f"Invalid rating '{rec.rating}'")
                if rec.review_status not in VALID_REVIEW_STATUSES:
                    raise ValueError(f"Invalid review_status '{rec.review_status}'")
                records.append(rec)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                malformed_count += 1
                logger.warning("Skipping malformed feedback line %d: %s", line_num, exc)
    return records, malformed_count


def load_feedback_with_diagnostics(
    log_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Tuple[List[FeedbackRecord], int]:
    """Load persisted feedback records and return (records, malformed_line_count)."""
    _authorize_feedback_op("feedback_review", auth_token, auth_service)
    target = log_path or get_feedback_log_path()
    with _locked_feedback_file(target):
        return _load_feedback_unlocked(target)


def load_feedback(
    log_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> List[FeedbackRecord]:
    """Load all valid persisted feedback records from the JSONL log."""
    records, _ = load_feedback_with_diagnostics(
        log_path, auth_token=auth_token, auth_service=auth_service
    )
    return records


def _authorize_feedback_op(
    permission_value: str,
    auth_token: Optional[str],
    auth_service: Optional[Any],
) -> Optional[Any]:
    local_rt = str(Path(__file__).resolve().parent.parent / "local_runtime")
    import sys

    if local_rt not in sys.path:
        sys.path.insert(0, local_rt)
    from auth import (
        AuthenticationError,
        Permission,
        SecurityMode,
        get_auth_service,
        get_security_mode,
        verify_cloud_identity,
    )

    if auth_service is not None:
        return auth_service.authorize(auth_token, Permission(permission_value))

    sec_mode = get_security_mode()
    if sec_mode == SecurityMode.DEVELOPMENT_DEMO:
        return None
    if sec_mode == SecurityMode.CLOUD_FAIL_CLOSED:
        raise AuthenticationError("Cloud authentication required (fail closed).")
    if sec_mode == SecurityMode.CLOUD_PROTECTED:
        ok, _principal, err = verify_cloud_identity()
        if not ok:
            raise AuthenticationError(err or "Cloud identity verification failed.")
        return None
    return get_auth_service().authorize(auth_token, Permission(permission_value))


def _compute_unrelated_feedback_hash(
    records: List[FeedbackRecord], exclude_feedback_id: str
) -> str:
    """Compute a deterministic hash of unrelated records' IDs and review statuses (no PII)."""
    import hashlib

    items = sorted(
        (r.feedback_id, r.review_status)
        for r in records
        if r.feedback_id != exclude_feedback_id
    )
    return hashlib.sha256(json.dumps(items).encode("utf-8")).hexdigest()[:24]


def verify_feedback_recovery_incident(
    incident: Dict[str, Any],
    log_path: Optional[Path] = None,
) -> bool:
    """
    Genuine application-level verifier for feedback_rollback incidents.
    Inspects the actual feedback log under file lock and verifies:
    - Target feedback record matches expected restored or reconciled state.
    - No unrelated feedback records were modified.
    - Feedback log parses cleanly without new malformed lines.
    """
    if not isinstance(incident, dict) or incident.get("incident_type") != "feedback_rollback":
        return False
    op = str(incident.get("operation") or "")
    expected = incident.get("expected_state")
    target_id = incident.get("target_ref")
    if not isinstance(expected, dict) or not isinstance(target_id, str) or not target_id:
        return False
    if op not in {"feedback.save.rollback", "feedback.review.rollback"}:
        return False

    target = log_path or get_feedback_log_path()
    try:
        with _locked_feedback_file(target):
            records, malformed = _load_feedback_unlocked(target)
    except OSError:
        return False

    if malformed > 0:
        return False

    expected_unrelated = expected.get("unrelated_digest")
    if isinstance(expected_unrelated, str):
        if _compute_unrelated_feedback_hash(records, target_id) != expected_unrelated:
            return False

    matching = [r for r in records if r.feedback_id == target_id]
    if op == "feedback.save.rollback":
        return len(matching) == 0
    if op == "feedback.review.rollback":
        if len(matching) != 1:
            return False
        allowed_statuses = {
            s
            for s in (expected.get("prev_review_status"), expected.get("intended_review_status"))
            if isinstance(s, str) and s in VALID_REVIEW_STATUSES
        }
        return matching[0].review_status in allowed_statuses
    return False


def save_feedback(
    session_id: str,
    question: str,
    answer: str,
    route: str,
    rating: str,
    comment: str = "",
    log_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
    sql_query: Optional[str] = None,
) -> FeedbackRecord:
    """Validate, redact, deduplicate, and append a user feedback record."""
    t_fb0 = time.monotonic()
    auth_sess = _authorize_feedback_op("feedback_submit", auth_token, auth_service)
    if auth_sess is not None:
        session_id = f"{auth_sess.username}:{auth_sess.session_id[:12]}"
    if rating not in VALID_RATINGS:
        raise ValueError(
            f"Invalid rating '{rating}'. Must be one of {sorted(VALID_RATINGS)}."
        )
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    norm_session = redact_sensitive_text(
        session_id or "anonymous", MAX_SESSION_ID_CHARS
    )
    norm_question = redact_sensitive_text(question, MAX_QUESTION_CHARS)
    norm_answer = redact_sensitive_text(answer, MAX_ANSWER_CHARS)
    norm_route = redact_sensitive_text(route or "UNKNOWN", MAX_ROUTE_CHARS)
    norm_comment = redact_sensitive_text(comment, MAX_COMMENT_CHARS)
    norm_sql: Optional[str] = None
    if isinstance(sql_query, str) and sql_query.strip():
        norm_sql = redact_sensitive_text(sql_query, MAX_ANSWER_CHARS)

    target = log_path or get_feedback_log_path()
    with _locked_feedback_file(target):
        existing, _ = _load_feedback_unlocked(target)
        for prev in existing:
            if (
                prev.session_id == norm_session
                and prev.question == norm_question
                and prev.answer == norm_answer
                and prev.rating == rating
            ):
                return prev

        record = FeedbackRecord(
            feedback_id=f"fb-{uuid.uuid4().hex[:12]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            session_id=norm_session,
            question=norm_question,
            answer=norm_answer,
            route=norm_route,
            rating=rating,
            comment=norm_comment,
            review_status="pending_review",
            reviewer_notes="",
            sql_query=norm_sql,
        )
        existed = target.exists()
        prev_size = target.stat().st_size if existed else 0
        unrelated_hash = _compute_unrelated_feedback_hash(existing, record.feedback_id)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict()) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if auth_sess is not None:
            local_rt = str(Path(__file__).resolve().parent.parent / "local_runtime")
            import sys
            if local_rt not in sys.path:
                sys.path.insert(0, local_rt)
            from observability import (
                ConsistencyRecoveryError,
                get_audit_trail,
                get_metrics_registry,
            )

            try:
                get_audit_trail().record_event(
                    "feedback.submitted",
                    "success",
                    actor=auth_sess.username,
                    role=auth_sess.role.value,
                    details={"feedback_id": record.feedback_id, "rating": rating},
                )
            except Exception as orig_exc:
                try:
                    if not existed:
                        target.unlink(missing_ok=True)
                    else:
                        with target.open("r+b") as rbfh:
                            rbfh.truncate(prev_size)
                            rbfh.flush()
                            os.fsync(rbfh.fileno())
                except Exception as rb_exc:
                    get_audit_trail().record_recovery_incident(
                        "feedback.save.rollback",
                        type(orig_exc).__name__,
                        type(rb_exc).__name__,
                        incident_type="feedback_rollback",
                        target_ref=record.feedback_id,
                        expected_state={
                            "action": "absent",
                            "feedback_id": record.feedback_id,
                            "unrelated_digest": unrelated_hash,
                        },
                    )
                    raise ConsistencyRecoveryError(
                        "feedback.save", type(orig_exc).__name__, type(rb_exc).__name__
                    ) from rb_exc
                raise
            get_metrics_registry().increment("feedback_submitted_total")
            get_metrics_registry().record_timing(
                "feedback_duration_ms", round((time.monotonic() - t_fb0) * 1000.0, 3)
            )
        return record


def _atomic_replace(tmp_path: Path, target: Path, retries: int = 20) -> None:
    """Atomically replace target with tmp_path, retrying transient Windows WinError 5."""
    for attempt in range(retries):
        try:
            os.replace(tmp_path, target)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.015)


def update_review_status(
    feedback_id: str,
    review_status: str,
    reviewer_notes: str = "",
    log_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> bool:
    """Atomically update the human-review status of a feedback record."""
    auth_sess = _authorize_feedback_op("feedback_review", auth_token, auth_service)
    if review_status not in VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review_status '{review_status}'. "
            f"Must be one of {sorted(VALID_REVIEW_STATUSES)}."
        )
    target = log_path or get_feedback_log_path()
    with _locked_feedback_file(target):
        records, _ = _load_feedback_unlocked(target)
        updated = False
        prev_review_status: Optional[str] = None
        for rec in records:
            if rec.feedback_id == feedback_id:
                prev_review_status = rec.review_status
                rec.review_status = review_status
                rec.reviewer_notes = redact_sensitive_text(
                    reviewer_notes, MAX_COMMENT_CHARS
                )
                updated = True
                break
        if updated:
            unrelated_hash = _compute_unrelated_feedback_hash(records, feedback_id)
            backup_bytes = target.read_bytes() if target.exists() else None
            tmp_path = target.with_suffix(f".tmp.{uuid.uuid4().hex[:8]}")
            try:
                with tmp_path.open("w", encoding="utf-8") as fh:
                    for rec in records:
                        fh.write(json.dumps(rec.to_dict()) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                _atomic_replace(tmp_path, target)
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
            if auth_sess is not None:
                local_rt = str(Path(__file__).resolve().parent.parent / "local_runtime")
                import sys
                if local_rt not in sys.path:
                    sys.path.insert(0, local_rt)
                from observability import ConsistencyRecoveryError, get_audit_trail

                try:
                    get_audit_trail().record_event(
                        "feedback.reviewed",
                        "success",
                        actor=auth_sess.username,
                        role=auth_sess.role.value,
                        details={"feedback_id": feedback_id, "review_status": review_status},
                    )
                except Exception as orig_exc:
                    if backup_bytes is not None:
                        rb_tmp = target.with_suffix(f".rb.{uuid.uuid4().hex[:8]}")
                        try:
                            with rb_tmp.open("wb") as rbfh:
                                rbfh.write(backup_bytes)
                                rbfh.flush()
                                os.fsync(rbfh.fileno())
                            _atomic_replace(rb_tmp, target)
                        except Exception as rb_exc:
                            get_audit_trail().record_recovery_incident(
                                "feedback.review.rollback",
                                type(orig_exc).__name__,
                                type(rb_exc).__name__,
                                incident_type="feedback_rollback",
                                target_ref=feedback_id,
                                expected_state={
                                    "action": "review_status",
                                    "feedback_id": feedback_id,
                                    "prev_review_status": prev_review_status,
                                    "intended_review_status": review_status,
                                    "unrelated_digest": unrelated_hash,
                                },
                            )
                            raise ConsistencyRecoveryError(
                                "feedback.review", type(orig_exc).__name__, type(rb_exc).__name__
                            ) from rb_exc
                        finally:
                            if rb_tmp.exists():
                                try:
                                    rb_tmp.unlink()
                                except OSError:
                                    pass
                    raise
        return updated


def summarize_feedback(
    log_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute counts by rating and human-review status."""
    records, malformed_count = load_feedback_with_diagnostics(
        log_path, auth_token=auth_token, auth_service=auth_service
    )
    return {
        "total": len(records),
        "helpful": sum(1 for r in records if r.rating == "helpful"),
        "not_helpful": sum(1 for r in records if r.rating == "not_helpful"),
        "pending_review": sum(1 for r in records if r.review_status == "pending_review"),
        "reviewed_approved": sum(
            1 for r in records if r.review_status == "reviewed_approved"
        ),
        "reviewed_flagged": sum(
            1 for r in records if r.review_status == "reviewed_flagged"
        ),
        "malformed_lines_skipped": malformed_count,
    }


def get_approved_examples_path() -> Path:
    """Resolve approved-examples path, supporting NEXAQUERY_APPROVED_EXAMPLES_PATH override."""
    override = os.environ.get("NEXAQUERY_APPROVED_EXAMPLES_PATH")
    if override and override.strip():
        return Path(override.strip())
    return DEFAULT_APPROVED_EXAMPLES_PATH


def load_approved_examples(
    approved_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Load promoted reviewed_approved examples (requires feedback_review permission)."""
    _authorize_feedback_op("feedback_review", auth_token, auth_service)
    target = approved_path or get_approved_examples_path()
    with _locked_feedback_file(target):
        if not target.exists() or not target.is_file():
            return []
        examples: List[Dict[str, Any]] = []
        with target.open("rb") as fh:
            for raw_line in fh:
                try:
                    stripped = raw_line.decode("utf-8").strip()
                except UnicodeDecodeError:
                    continue
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict) and obj.get("source_feedback_id"):
                        examples.append(obj)
                except json.JSONDecodeError:
                    continue
        return examples


def promote_approved_example(
    feedback_id: str,
    log_path: Optional[Path] = None,
    approved_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
    sql_query: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Safely promote an explicitly 'reviewed_approved' feedback record into
    approved_examples.jsonl. Rejects unreviewed/flagged/malformed/unsafe-SQL
    records and prevents duplicate promotion. Never modifies eval_dataset.json.
    """
    auth_sess = _authorize_feedback_op("feedback_review", auth_token, auth_service)
    if not isinstance(feedback_id, str) or not feedback_id.strip():
        raise ValueError("feedback_id must be a non-empty string.")

    fb_target = log_path or get_feedback_log_path()
    app_target = approved_path or get_approved_examples_path()

    with _locked_feedback_file(fb_target):
        records, _ = _load_feedback_unlocked(fb_target)
        match = next((r for r in records if r.feedback_id == feedback_id), None)
    if match is None:
        raise ValueError(f"Feedback record '{feedback_id}' not found.")
    if match.review_status != "reviewed_approved":
        raise ValueError(
            f"Only 'reviewed_approved' feedback may be promoted (got '{match.review_status}')."
        )
    clean_q = redact_sensitive_text(match.question, MAX_QUESTION_CHARS)
    clean_a = redact_sensitive_text(match.answer, MAX_ANSWER_CHARS)
    if not clean_q or not clean_a or "\x00" in clean_q or "\x00" in clean_a:
        raise ValueError("Feedback content is empty or malformed and cannot be promoted.")

    candidate_sql = sql_query if sql_query is not None else match.sql_query
    normalized_sql: Optional[str] = None
    if candidate_sql is not None:
        invoke_dir = str(Path(__file__).resolve().parent.parent / "lambdas" / "invoke-lambda")
        import sys
        if invoke_dir not in sys.path:
            sys.path.insert(0, invoke_dir)
        from approved_examples import validate_approved_sql

        ok_sql, norm_sql, sql_err = validate_approved_sql(candidate_sql)
        if not ok_sql or not norm_sql:
            raise ValueError(f"Approved example SQL rejected by AthenaGuard: {sql_err}")
        normalized_sql = norm_sql

    with _locked_feedback_file(app_target):
        existing: List[Dict[str, Any]] = []
        if app_target.exists() and app_target.is_file():
            with app_target.open("rb") as fh:
                for raw_line in fh:
                    try:
                        s = raw_line.decode("utf-8").strip()
                    except UnicodeDecodeError:
                        continue
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            existing.append(obj)
                    except json.JSONDecodeError:
                        continue
        for prev in existing:
            if prev.get("source_feedback_id") == match.feedback_id or (
                prev.get("question") == clean_q and prev.get("answer") == clean_a
            ):
                raise ValueError(
                    f"Feedback '{match.feedback_id}' or identical example is already promoted."
                )

        promoted = {
            "example_id": f"ex-{uuid.uuid4().hex[:12]}",
            "source_feedback_id": match.feedback_id,
            "route": redact_sensitive_text(match.route, MAX_ROUTE_CHARS),
            "question": clean_q,
            "answer": clean_a,
            "sql_query": normalized_sql,
            "review_status": match.review_status,
            "approved_by": auth_sess.username if auth_sess is not None else "local_operator",
            "approved_at": datetime.now(timezone.utc).isoformat(),
        }
        existed = app_target.exists()
        prev_size = app_target.stat().st_size if existed else 0
        with app_target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(promoted) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        if auth_sess is not None:
            local_rt = str(Path(__file__).resolve().parent.parent / "local_runtime")
            import sys
            if local_rt not in sys.path:
                sys.path.insert(0, local_rt)
            from observability import ConsistencyRecoveryError, get_audit_trail

            try:
                get_audit_trail().record_event(
                    "feedback.example_promoted",
                    "success",
                    actor=auth_sess.username,
                    role=auth_sess.role.value,
                    details={
                        "source_feedback_id": match.feedback_id,
                        "example_id": promoted["example_id"],
                    },
                )
            except Exception as orig_exc:
                try:
                    if not existed:
                        app_target.unlink(missing_ok=True)
                    else:
                        with app_target.open("r+b") as rbfh:
                            rbfh.truncate(prev_size)
                            rbfh.flush()
                            os.fsync(rbfh.fileno())
                except Exception as rb_exc:
                    get_audit_trail().record_recovery_incident(
                        "feedback.promote.rollback",
                        type(orig_exc).__name__,
                        type(rb_exc).__name__,
                        incident_type="feedback_rollback",
                        target_ref=match.feedback_id,
                    )
                    raise ConsistencyRecoveryError(
                        "feedback.promote", type(orig_exc).__name__, type(rb_exc).__name__
                    ) from rb_exc
                raise
        return promoted
