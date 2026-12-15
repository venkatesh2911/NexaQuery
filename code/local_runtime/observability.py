"""
Production Observability, Security Audit Trails, and Bounded Metrics (Task 16).

Provides:
- Consistent JSON-compatible structured logging with correlation ID propagation
  and secret/path/PII redaction (no duplicate handlers).
- Tamper-evident (SHA-256 hash-chained) JSONL security audit trail with
  explicit AuditWriteError on persistence failure.
- Bounded in-memory operational metrics registry (deque maxlen=500).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Deque, Dict, Iterator, List, Optional
import uuid

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

from security import redact_error_details

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_AUDIT_LOG_PATH = ROOT_DIR / "code" / "local_runtime" / "audit_log.jsonl"

_CORRELATION_ID: ContextVar[str] = ContextVar("nexaquery_correlation_id", default="")
_VALID_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_SENSITIVE_KEY_SUBSTRINGS = (
    "password",
    "secret",
    "token",
    "hash",
    "private_key",
    "api_key",
    "credential",
    "authorization",
    "cookie",
    "session",
)


class AuditWriteError(OSError):
    """Raised when a security audit record cannot be persisted."""


class ConsistencyRecoveryError(RuntimeError):
    """
    Raised when a compensating rollback fails after an audit or persistence error,
    leaving potential state divergence that requires operator attention.
    """

    def __init__(
        self,
        operation: str,
        original_error_type: str,
        recovery_error_type: str,
    ) -> None:
        self.operation = operation
        self.original_error_type = original_error_type
        self.recovery_error_type = recovery_error_type
        super().__init__(
            f"Consistency recovery failed for '{operation}' "
            f"(original={original_error_type}, recovery={recovery_error_type})."
        )


def get_correlation_id() -> str:
    """Return the active correlation ID for the current execution context."""
    return _CORRELATION_ID.get()


def set_correlation_id(correlation_id: str) -> Any:
    """Set the correlation ID in ContextVar and return the reset token."""
    return _CORRELATION_ID.set(correlation_id)


def sanitize_correlation_id(correlation_id: Optional[str]) -> Optional[str]:
    """Return a validated, injection-safe correlation ID or None if invalid/missing."""
    if not isinstance(correlation_id, str):
        return None
    cleaned = correlation_id.strip()
    if not cleaned or not _VALID_CORRELATION_ID_RE.match(cleaned):
        return None
    return cleaned


@contextmanager
def correlation_scope(correlation_id: Optional[str] = None) -> Iterator[str]:
    """Bind a validated correlation ID for the duration of a request/operation."""
    cid = sanitize_correlation_id(correlation_id) or f"req-{uuid.uuid4().hex[:12]}"
    tok = _CORRELATION_ID.set(cid)
    try:
        yield cid
    finally:
        _CORRELATION_ID.reset(tok)


def _sanitize_value(key: str, val: Any) -> Any:
    lowered = key.lower()
    if any(s in lowered for s in _SENSITIVE_KEY_SUBSTRINGS):
        return "[REDACTED]"
    if isinstance(val, str):
        return redact_error_details(val, max_chars=240)
    if isinstance(val, dict):
        return {str(k): _sanitize_value(str(k), v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(key, item) for item in val[:20]]
    return val


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON with secret/path redaction."""

    def __init__(self, component: str) -> None:
        super().__init__()
        self.component = component

    def format(self, record: logging.LogRecord) -> str:
        raw_cid = getattr(record, "correlation_id", None) or get_correlation_id() or None
        cid = sanitize_correlation_id(raw_cid) if isinstance(raw_cid, str) else None
        try:
            raw_msg = record.getMessage()
        except Exception as exc:  # noqa: BLE001
            raw_msg = f"<unformattable log message: {type(exc).__name__}>"
        event_name = getattr(record, "event", None) or raw_msg
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "severity": record.levelname,
            "event": redact_error_details(event_name, max_chars=200),
            "component": getattr(record, "component", None) or self.component,
            "correlation_id": cid,
            "message": redact_error_details(raw_msg, max_chars=300),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__
            if record.exc_info[1] is not None:
                payload["exc_message"] = redact_error_details(record.exc_info[1], max_chars=240)
        std_attrs = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()) | {
            "message",
            "asctime",
            "event",
            "component",
            "correlation_id",
        }
        for k, v in record.__dict__.items():
            if k not in std_attrs and not k.startswith("_"):
                try:
                    payload[k] = _sanitize_value(k, v)
                except Exception as exc:  # noqa: BLE001
                    payload[k] = f"<redacted_unserializable:{type(exc).__name__}>"

        def _safe_default(obj: Any) -> str:
            try:
                return redact_error_details(str(obj), max_chars=240)
            except Exception as exc:  # noqa: BLE001
                return f"<unserializable:{type(exc).__name__}>"

        return json.dumps(payload, default=_safe_default)


def get_structured_logger(component: str, level: int = logging.INFO) -> logging.Logger:
    """
    Return a logger configured with a single StructuredJsonFormatter handler.
    Prevents uncontrolled duplicate handlers.
    """
    logger = logging.getLogger(f"nexaquery.{component}")
    logger.setLevel(level)
    logger.propagate = False
    if not any(getattr(h, "_nexaquery_json_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter(component))
        handler._nexaquery_json_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger


def get_audit_log_path() -> Path:
    configured = os.environ.get("NEXAQUERY_AUDIT_LOG_PATH")
    if configured and configured.strip():
        return Path(configured.strip())
    return DEFAULT_AUDIT_LOG_PATH


@contextmanager
def _locked_audit_file(target: Path) -> Iterator[None]:
    """Acquire an inter-process advisory file lock for audit JSONL operations."""
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f"{target.name}.lock")
    fh = lock_path.open("a+b")
    try:
        if os.name == "nt" and msvcrt is not None:
            fh.seek(0)
            if lock_path.stat().st_size == 0:
                fh.write(b"\0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        elif fcntl is not None:  # pragma: no cover - POSIX
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt" and msvcrt is not None:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            elif fcntl is not None:  # pragma: no cover - POSIX
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


class SecurityAuditTrail:
    """
    Thread-safe and process-locked, hash-chained JSONL security audit logger.

    Note on Tamper Detection vs Tamper-Proof Storage:
    Unkeyed SHA-256 hash chaining on local disk detects in-place record edits,
    middle deletions, and reordering, but cannot prevent a local attacker with
    direct write access from truncating tail records or rewriting the entire
    chain from GENESIS. True tamper-proof guarantees require external WORM or
    append-only remote logging (e.g., CloudWatch Logs / S3 Object Lock).
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending_memory: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._unresolved_incidents: Dict[str, List[Dict[str, Any]]] = {}

    @staticmethod
    def _pending_path(target: Path) -> Path:
        return target.with_name(f"{target.name}.pending.jsonl")

    @staticmethod
    def _recovery_path(target: Path) -> Path:
        return target.with_name(f"{target.name}.recovery.jsonl")

    @staticmethod
    def _existing_event_ids(target: Path) -> set[str]:
        ids: set[str] = set()
        if not target.exists():
            return ids
        with target.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict) and isinstance(obj.get("event_id"), str):
                        ids.add(obj["event_id"])
                except json.JSONDecodeError:
                    continue
        return ids

    def _build_record_body(
        self,
        event_type: str,
        outcome: str,
        actor: Optional[str],
        role: Optional[str],
        cid: str,
        safe_details: Dict[str, Any],
        prev_hash: str,
        event_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "event_id": event_id or f"aud-{uuid.uuid4().hex[:12]}",
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "event_type": str(event_type),
            "outcome": str(outcome),
            "actor": str(actor) if actor else None,
            "role": str(role) if role else None,
            "correlation_id": cid,
            "details": safe_details,
            "prev_hash": prev_hash,
        }

    def _append_record_unlocked(self, target: Path, body: Dict[str, Any]) -> Dict[str, Any]:
        needs_leading_newline = False
        if target.exists() and target.stat().st_size > 0:
            with target.open("rb") as rfh:
                rfh.seek(-1, os.SEEK_END)
                needs_leading_newline = rfh.read(1) != b"\n"
        canonical = json.dumps(body, sort_keys=True)
        entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        record = {**body, "entry_hash": entry_hash}
        with target.open("a", encoding="utf-8") as fh:
            if needs_leading_newline:
                fh.write("\n")
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":  # pragma: no cover - POSIX
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
        return record

    def _load_pending_unlocked(self, target: Path) -> Dict[str, Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        p_path = self._pending_path(target)
        if p_path.exists():
            try:
                with p_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            obj = json.loads(stripped)
                            if isinstance(obj, dict) and isinstance(obj.get("event_id"), str):
                                merged[obj["event_id"]] = obj
                        except json.JSONDecodeError:
                            continue
            except OSError:
                pass
        key = str(target.resolve())
        for eid, obj in self._pending_memory.get(key, {}).items():
            merged.setdefault(eid, obj)
        return merged

    def _rewrite_pending_unlocked(self, target: Path, remaining: Dict[str, Dict[str, Any]]) -> None:
        p_path = self._pending_path(target)
        key = str(target.resolve())
        if not remaining:
            self._pending_memory.pop(key, None)
            if p_path.exists():
                try:
                    p_path.unlink()
                except OSError:
                    pass
            return
        self._pending_memory[key] = dict(remaining)
        tmp_path = p_path.with_suffix(f".tmp.{uuid.uuid4().hex[:8]}")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                for obj in remaining.values():
                    fh.write(json.dumps(obj) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, p_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def enqueue_pending_event(
        self,
        event_type: str,
        outcome: str,
        actor: Optional[str] = None,
        role: Optional[str] = None,
        correlation_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        audit_path: Optional[Path] = None,
    ) -> tuple[str, bool]:
        """
        Persist a pending audit event for deferred recovery when the main audit
        log cannot be written (e.g. during mandatory session revocation/expiry).
        Returns (event_id, persisted_to_pending_file).
        """
        target = audit_path or get_audit_log_path()
        safe_details = {
            str(k): _sanitize_value(str(k), v) for k, v in (details or {}).items()
        }
        cid = sanitize_correlation_id(correlation_id) or get_correlation_id() or f"audit-{uuid.uuid4().hex[:10]}"
        event_id = f"aud-{uuid.uuid4().hex[:12]}"
        pending_entry = {
            "event_id": event_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": str(event_type),
            "outcome": str(outcome),
            "actor": str(actor) if actor else None,
            "role": str(role) if role else None,
            "correlation_id": cid,
            "details": safe_details,
        }
        key = str(target.resolve())
        with self._lock:
            self._pending_memory.setdefault(key, {})[event_id] = pending_entry
            try:
                p_path = self._pending_path(target)
                with _locked_audit_file(p_path):
                    with p_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(pending_entry) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                return event_id, True
            except OSError:
                return event_id, False

    def flush_pending_events(self, audit_path: Optional[Path] = None) -> int:
        """
        Attempt to flush pending audit events into the main hash-chained log
        without duplicating any event_id already present. Returns count flushed.
        """
        target = audit_path or get_audit_log_path()
        flushed = 0
        with self._lock:
            pending = self._load_pending_unlocked(target)
            if not pending:
                return 0
            try:
                with _locked_audit_file(target):
                    existing_ids = self._existing_event_ids(target)
                    prev_hash = self._read_last_hash(target)
                    remaining: Dict[str, Dict[str, Any]] = {}
                    for eid, item in pending.items():
                        if eid in existing_ids:
                            continue
                        try:
                            body = self._build_record_body(
                                event_type=item["event_type"],
                                outcome=item["outcome"],
                                actor=item.get("actor"),
                                role=item.get("role"),
                                cid=item.get("correlation_id") or f"audit-{uuid.uuid4().hex[:10]}",
                                safe_details=item.get("details") or {},
                                prev_hash=prev_hash,
                                event_id=eid,
                                timestamp=item.get("timestamp"),
                            )
                            rec = self._append_record_unlocked(target, body)
                            prev_hash = rec["entry_hash"]
                            existing_ids.add(eid)
                            flushed += 1
                        except OSError:
                            remaining[eid] = item
                    key = str(target.resolve())
                    if remaining:
                        self._pending_memory[key] = dict(remaining)
                    else:
                        self._pending_memory.pop(key, None)
                    try:
                        self._rewrite_pending_unlocked(target, remaining)
                    except OSError as rw_exc:
                        self.record_recovery_incident(
                            "audit.pending_rewrite",
                            "PendingRewriteFailed",
                            type(rw_exc).__name__,
                            audit_path=target,
                            incident_type="audit_persistence",
                        )
            except OSError:
                return 0
        return flushed

    def pending_audit_count(self, audit_path: Optional[Path] = None) -> int:
        target = audit_path or get_audit_log_path()
        with self._lock:
            return len(self._load_pending_unlocked(target))

    @staticmethod
    def _infer_incident_type(operation: str, explicit_type: Optional[str]) -> str:
        if explicit_type in {"audit_persistence", "feedback_rollback", "auth_consistency"}:
            return explicit_type
        lowered = (operation or "").lower()
        if "feedback" in lowered:
            return "feedback_rollback"
        if "register_user" in lowered or "update_user_role" in lowered:
            return "auth_consistency"
        return "audit_persistence"

    def _load_incidents_unlocked(self, target: Path) -> Dict[str, Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        r_path = self._recovery_path(target)
        if r_path.exists():
            try:
                with r_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            obj = json.loads(stripped)
                            if isinstance(obj, dict) and isinstance(obj.get("incident_id"), str):
                                obj.setdefault("status", "unresolved")
                                obj.setdefault(
                                    "incident_type",
                                    self._infer_incident_type(str(obj.get("operation", "")), None),
                                )
                                merged[obj["incident_id"]] = obj
                        except json.JSONDecodeError:
                            continue
            except OSError:
                pass
        key = str(target.resolve())
        for inc in self._unresolved_incidents.get(key, []):
            iid = inc.get("incident_id")
            if isinstance(iid, str):
                merged[iid] = dict(inc)
        return merged

    def _rewrite_incidents_unlocked(self, target: Path, incidents: Dict[str, Dict[str, Any]]) -> None:
        r_path = self._recovery_path(target)
        tmp_path = r_path.with_suffix(f".tmp.{uuid.uuid4().hex[:8]}")
        try:
            with _locked_audit_file(r_path):
                with tmp_path.open("w", encoding="utf-8") as fh:
                    for inc in incidents.values():
                        fh.write(json.dumps(inc) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, r_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def record_recovery_incident(
        self,
        operation: str,
        original_error_type: str,
        recovery_error_type: str,
        audit_path: Optional[Path] = None,
        incident_type: Optional[str] = None,
        target_ref: Optional[str] = None,
        expected_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record a safe, redacted unresolved recovery incident (no secrets/PII)."""
        target = audit_path or get_audit_log_path()
        resolved_type = self._infer_incident_type(operation, incident_type)
        now_iso = datetime.now(timezone.utc).isoformat()
        safe_expected = (
            {str(k): _sanitize_value(str(k), v) for k, v in expected_state.items()}
            if isinstance(expected_state, dict)
            else None
        )
        incident: Dict[str, Any] = {
            "incident_id": f"rec-{uuid.uuid4().hex[:12]}",
            "incident_type": resolved_type,
            "timestamp": now_iso,
            "created_at": now_iso,
            "status": "unresolved",
            "operation": redact_error_details(operation, max_chars=80),
            "target_ref": redact_error_details(target_ref, max_chars=64) if target_ref else None,
            "expected_state": safe_expected,
            "original_error_type": redact_error_details(original_error_type, max_chars=64),
            "recovery_error_type": redact_error_details(recovery_error_type, max_chars=64),
            "resolved_at": None,
            "resolution_note": None,
        }
        key = str(target.resolve())
        persisted = False
        with self._lock:
            self._unresolved_incidents.setdefault(key, []).append(incident)
            try:
                r_path = self._recovery_path(target)
                with _locked_audit_file(r_path):
                    with r_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({**incident, "persisted_to_disk": True}) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())
                persisted = True
            except OSError:
                persisted = False
        incident["persisted_to_disk"] = persisted
        return incident

    def list_recovery_incidents(
        self,
        audit_path: Optional[Path] = None,
        unresolved_only: bool = True,
    ) -> List[Dict[str, Any]]:
        target = audit_path or get_audit_log_path()
        with self._lock:
            all_inc = list(self._load_incidents_unlocked(target).values())
        if unresolved_only:
            return [inc for inc in all_inc if inc.get("status") != "resolved"]
        return all_inc

    def resolve_recovery_incident(
        self,
        incident_id: str,
        audit_path: Optional[Path] = None,
        verifier: Optional[Any] = None,
        resolution_note: Optional[str] = None,
    ) -> tuple[bool, str]:
        """
        Verify incident-specific recovery conditions and mark ONLY the verified
        incident resolved. Raises AuditWriteError if resolution cannot be durably persisted.
        """
        target = audit_path or get_audit_log_path()
        with self._lock:
            incidents = self._load_incidents_unlocked(target)
            inc = incidents.get(incident_id)
            if inc is None:
                return False, "Incident not found."
            if inc.get("status") == "resolved":
                return True, "Already resolved."

            itype = inc.get("incident_type") or self._infer_incident_type(str(inc.get("operation", "")), None)
            if itype == "audit_persistence":
                chain_ok, _cnt, _errs = self.verify_chain(target)
                if not chain_ok:
                    return False, "Primary audit chain verification failed."
                if self.pending_audit_count(target) > 0:
                    return False, "Pending audit events still remain."
                t_ref = inc.get("target_ref")
                if isinstance(t_ref, str) and t_ref.startswith("aud-"):
                    if t_ref not in self._existing_event_ids(target):
                        return False, "Referenced pending audit event is not committed in primary log."
                if verifier is not None and not bool(verifier(dict(inc))):
                    return False, "Custom audit verifier rejected resolution."
            elif itype in {"feedback_rollback", "auth_consistency"}:
                if not callable(verifier):
                    return False, f"Explicit verifier required for '{itype}' incident."
                if not bool(verifier(dict(inc))):
                    return False, f"Verification failed for '{itype}' incident."
            else:
                return False, f"Unsupported incident type '{itype}'."

            updated = dict(inc)
            updated["status"] = "resolved"
            updated["resolved_at"] = datetime.now(timezone.utc).isoformat()
            updated["resolution_note"] = redact_error_details(
                resolution_note or f"verified:{itype}", max_chars=120
            )
            updated["persisted_to_disk"] = True

            next_incidents = dict(incidents)
            next_incidents[incident_id] = updated
            try:
                self._rewrite_incidents_unlocked(target, next_incidents)
            except OSError as exc:
                raise AuditWriteError(
                    f"Failed to durably persist incident resolution ({type(exc).__name__})."
                ) from exc

            key = str(target.resolve())
            self._unresolved_incidents[key] = [
                updated if x.get("incident_id") == incident_id else x
                for x in self._unresolved_incidents.get(key, [])
            ]
            return True, "Resolved."

    def resolve_recovery_incidents(
        self,
        audit_path: Optional[Path] = None,
        feedback_verifier: Optional[Any] = None,
        auth_verifier: Optional[Any] = None,
        audit_verifier: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Attempt incident-specific resolution for each unresolved incident.
        Resolves ONLY those incidents whose own verification condition passes.
        """
        target = audit_path or get_audit_log_path()
        resolved_ids: List[str] = []
        unresolved_ids: List[str] = []
        for inc in self.list_recovery_incidents(target, unresolved_only=True):
            iid = inc["incident_id"]
            itype = inc.get("incident_type")
            v = (
                feedback_verifier
                if itype == "feedback_rollback"
                else (auth_verifier if itype == "auth_consistency" else audit_verifier)
            )
            ok, _reason = self.resolve_recovery_incident(iid, audit_path=target, verifier=v)
            if ok:
                resolved_ids.append(iid)
            else:
                unresolved_ids.append(iid)
        return {
            "resolved_ids": resolved_ids,
            "unresolved_ids": unresolved_ids,
            "remaining_unresolved": len(unresolved_ids),
        }

    def unresolved_recovery_count(self, audit_path: Optional[Path] = None) -> int:
        target = audit_path or get_audit_log_path()
        with self._lock:
            incidents = self._load_incidents_unlocked(target)
            return sum(1 for inc in incidents.values() if inc.get("status") != "resolved")

    def _read_last_hash(self, target: Path) -> str:
        if not target.exists():
            return "GENESIS"
        last_hash = "GENESIS"
        with target.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict) and isinstance(obj.get("entry_hash"), str):
                        last_hash = obj["entry_hash"]
                except json.JSONDecodeError:
                    continue
        return last_hash

    def record_event(
        self,
        event_type: str,
        outcome: str,
        actor: Optional[str] = None,
        role: Optional[str] = None,
        correlation_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        audit_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Persist a security audit event atomically with SHA-256 hash chaining.
        Raises AuditWriteError explicitly if persistence fails.
        """
        target = audit_path or get_audit_log_path()
        safe_details = {
            str(k): _sanitize_value(str(k), v) for k, v in (details or {}).items()
        }
        cid = sanitize_correlation_id(correlation_id) or get_correlation_id() or f"audit-{uuid.uuid4().hex[:10]}"

        with self._lock:
            try:
                with _locked_audit_file(target):
                    # Flush any pending deferred events first without duplicating IDs
                    pending = self._load_pending_unlocked(target)
                    if pending:
                        existing_ids = self._existing_event_ids(target)
                        prev_hash = self._read_last_hash(target)
                        remaining: Dict[str, Dict[str, Any]] = {}
                        for eid, item in pending.items():
                            if eid in existing_ids:
                                continue
                            try:
                                p_body = self._build_record_body(
                                    event_type=item["event_type"],
                                    outcome=item["outcome"],
                                    actor=item.get("actor"),
                                    role=item.get("role"),
                                    cid=item.get("correlation_id") or cid,
                                    safe_details=item.get("details") or {},
                                    prev_hash=prev_hash,
                                    event_id=eid,
                                    timestamp=item.get("timestamp"),
                                )
                                p_rec = self._append_record_unlocked(target, p_body)
                                prev_hash = p_rec["entry_hash"]
                                existing_ids.add(eid)
                            except OSError:
                                remaining[eid] = item
                        try:
                            self._rewrite_pending_unlocked(target, remaining)
                        except OSError:
                            pass
                    prev_hash = self._read_last_hash(target)
                    record_body = self._build_record_body(
                        event_type=event_type,
                        outcome=outcome,
                        actor=actor,
                        role=role,
                        cid=cid,
                        safe_details=safe_details,
                        prev_hash=prev_hash,
                    )
                    return self._append_record_unlocked(target, record_body)
            except OSError as exc:
                raise AuditWriteError(
                    f"Failed to persist security audit event ({type(exc).__name__})."
                ) from exc

    def verify_chain(self, audit_path: Optional[Path] = None) -> tuple[bool, int, List[str]]:
        """Verify SHA-256 hash chain integrity of an audit JSONL file."""
        target = audit_path or get_audit_log_path()
        if not target.exists():
            return True, 0, []
        errors: List[str] = []
        expected_prev = "GENESIS"
        count = 0
        with self._lock:
            with _locked_audit_file(target):
                with target.open("r", encoding="utf-8") as fh:
                    for line_no, line in enumerate(fh, start=1):
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            obj = json.loads(stripped)
                            if not isinstance(obj, dict):
                                raise TypeError("Not a JSON object")
                            recorded_hash = obj.get("entry_hash")
                            body = {k: v for k, v in obj.items() if k != "entry_hash"}
                            if body.get("prev_hash") != expected_prev:
                                errors.append(f"Line {line_no}: prev_hash mismatch.")
                            recomputed = hashlib.sha256(
                                json.dumps(body, sort_keys=True).encode("utf-8")
                            ).hexdigest()
                            if recorded_hash != recomputed:
                                errors.append(f"Line {line_no}: entry_hash mismatch.")
                            expected_prev = str(recorded_hash or expected_prev)
                            count += 1
                        except (json.JSONDecodeError, TypeError, ValueError) as exc:
                            errors.append(f"Line {line_no}: malformed audit record ({type(exc).__name__}).")
        return len(errors) == 0, count, errors


class BoundedMetricsRegistry:
    """Thread-safe bounded in-memory metrics collector (maxlen=500 per series)."""

    def __init__(self, max_samples: int = 500) -> None:
        self._max_samples = max(10, int(max_samples))
        self._lock = threading.Lock()
        self._timings: Dict[str, Deque[float]] = {}
        self._counters: Dict[str, int] = {
            "requests_total": 0,
            "timeout_count": 0,
            "failed_source_count": 0,
            "partial_response_count": 0,
            "resource_limit_violations": 0,
            "result_truncation_count": 0,
        }

    def record_timing(self, name: str, duration_ms: float) -> None:
        with self._lock:
            buf = self._timings.get(name)
            if buf is None:
                buf = deque(maxlen=self._max_samples)
                self._timings[name] = buf
            buf.append(max(0.0, float(duration_ms)))

    def increment(self, counter_name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[counter_name] = self._counters.get(counter_name, 0) + int(amount)

    def reset(self) -> None:
        with self._lock:
            self._timings.clear()
            for k in list(self._counters.keys()):
                self._counters[k] = 0

    @staticmethod
    def _percentile(sorted_vals: List[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = max(0, min(len(sorted_vals) - 1, math.ceil(pct * len(sorted_vals)) - 1))
        return round(sorted_vals[idx], 3)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            timing_summary: Dict[str, Dict[str, Any]] = {}
            for name, buf in self._timings.items():
                vals = sorted(buf)
                timing_summary[name] = {
                    "count": len(vals),
                    "p50_ms": self._percentile(vals, 0.50),
                    "p95_ms": self._percentile(vals, 0.95),
                    "max_ms": round(vals[-1], 3) if vals else 0.0,
                }
            return {
                "max_samples_per_metric": self._max_samples,
                "timings": timing_summary,
                "counters": dict(self._counters),
            }


_AUDIT_TRAIL = SecurityAuditTrail()
_METRICS = BoundedMetricsRegistry(max_samples=500)


def get_audit_trail() -> SecurityAuditTrail:
    return _AUDIT_TRAIL


def get_metrics_registry() -> BoundedMetricsRegistry:
    return _METRICS


def get_readiness_status(
    *,
    shared_store: Optional[Any] = None,
    backup_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Production readiness check (distinct from basic liveness).
    Never reports ready=True when mandatory shared persistence or pricing data is unavailable.
    """
    from secrets_manager import get_secrets_health_summary
    from shared_store import create_shared_store_from_env, is_shared_persistence_required

    checks: Dict[str, Any] = {}
    ready = True

    # 1. Database / shared persistence check
    db_required = is_shared_persistence_required()
    if shared_store is not None:
        db_status = shared_store.check_readiness()
    else:
        try:
            store = create_shared_store_from_env()
            db_status = (
                store.check_readiness()
                if store is not None
                else {"ready": not db_required, "backend": "local_single_process", "required": db_required}
            )
            if store is not None:
                store.close()
        except Exception as exc:
            db_status = {"ready": False, "backend": "postgresql", "error": type(exc).__name__, "required": db_required}
    checks["persistence"] = db_status
    if db_required and not db_status.get("ready"):
        ready = False

    # 2. Pricing dataset freshness check
    active_man = ROOT_DIR / "assets" / "data_query_data_source" / "ec2_pricing" / "active_manifest.json"
    if active_man.is_file():
        try:
            man = json.loads(active_man.read_text(encoding="utf-8"))
            checks["pricing"] = {
                "ready": True,
                "region": man.get("region"),
                "publication_date": man.get("publication_or_effective_date"),
                "is_live_data": bool(man.get("is_live_data", False)),
                "record_count": man.get("record_count"),
            }
        except Exception as exc:
            checks["pricing"] = {"ready": False, "error": type(exc).__name__}
            ready = False
    else:
        checks["pricing"] = {"ready": False, "error": "active_manifest_missing"}
        ready = False

    # 3. AI provider & NLI runtime availability
    try:
        from answer_generator import inspect_local_llm_runtime

        llm = inspect_local_llm_runtime()
        checks["ai_provider"] = {
            "configured_provider": llm.get("configured_provider"),
            "available": bool(llm.get("available", True)),
        }
    except Exception as exc:
        checks["ai_provider"] = {"configured_provider": "unknown", "available": False, "error": type(exc).__name__}

    # 4. Secrets & backup status (metadata only, zero secret values)
    checks["secrets"] = get_secrets_health_summary()
    b_root = backup_root or (ROOT_DIR / "backups")
    latest_bkp = None
    if b_root.is_dir():
        dirs = sorted([d for d in b_root.iterdir() if d.is_dir() and d.name.startswith("nexaquery_backup_")])
        if dirs:
            latest_bkp = dirs[-1].name
    checks["backups"] = {"latest_backup": latest_bkp, "backup_present": latest_bkp is not None}

    return {
        "live": True,
        "ready": ready,
        "checks": checks,
    }

