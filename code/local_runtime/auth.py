"""
Local Authentication, Signed Session Management, and Role-Based Access Control (Task 15).

Implements:
- scrypt password hashing with per-user random salt and constant-time verification.
- Server-side session store + HMAC-SHA256 signed session tokens keyed by
  NEXAQUERY_SESSION_SECRET (fails safely when missing or too short).
- Explicit RBAC model (student, lecturer, admin) enforced at execution boundaries.
- Zero default administrator credentials and zero plaintext password storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Dict, FrozenSet, Optional

from observability import (
    AuditWriteError,
    ConsistencyRecoveryError,
    get_audit_trail,
    get_structured_logger,
)

_auth_logger = get_structured_logger("auth")


class AuthError(Exception):
    """Base authentication/authorization error (never exposes credentials)."""


class AuthConfigError(AuthError):
    """Raised when required authentication/session configuration is missing or invalid."""


class AuthenticationError(AuthError):
    """Raised when credentials are invalid, missing, expired, or logged out."""


class AuthorizationError(AuthError):
    """Raised when an authenticated principal lacks required permission."""


class Role(str, Enum):
    STUDENT = "student"
    LECTURER = "lecturer"
    ADMIN = "admin"


class Permission(str, Enum):
    QUERY_SUBMIT = "query_submit"
    DATA_ACCESS = "data_access"
    FEEDBACK_SUBMIT = "feedback_submit"
    EVAL_VIEW = "eval_view"
    FEEDBACK_REVIEW = "feedback_review"
    DIAGNOSTICS_VIEW = "diagnostics_view"
    USER_ADMIN = "user_admin"


ROLE_PERMISSIONS: Dict[Role, FrozenSet[Permission]] = {
    Role.STUDENT: frozenset(
        {
            Permission.QUERY_SUBMIT,
            Permission.DATA_ACCESS,
            Permission.FEEDBACK_SUBMIT,
        }
    ),
    Role.LECTURER: frozenset(
        {
            Permission.QUERY_SUBMIT,
            Permission.DATA_ACCESS,
            Permission.FEEDBACK_SUBMIT,
            Permission.EVAL_VIEW,
            Permission.FEEDBACK_REVIEW,
            Permission.DIAGNOSTICS_VIEW,
        }
    ),
    Role.ADMIN: frozenset(
        {
            Permission.QUERY_SUBMIT,
            Permission.DATA_ACCESS,
            Permission.FEEDBACK_SUBMIT,
            Permission.EVAL_VIEW,
            Permission.FEEDBACK_REVIEW,
            Permission.DIAGNOSTICS_VIEW,
            Permission.USER_ADMIN,
        }
    ),
}

MIN_SECRET_LENGTH = 32
MAX_PASSWORD_LENGTH = 128
DEFAULT_SESSION_TTL_SECONDS = 3600
MAX_FAILED_LOGIN_ATTEMPTS = 5
LOGIN_LOCKOUT_SECONDS = 60
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1

_WEAK_SECRET_SUBSTRINGS = (
    "changeme",
    "replace-me",
    "placeholder",
    "default-secret",
    "password",
    "12345678",
    "aaaaaaaa",
)


class SecurityMode(str, Enum):
    DEVELOPMENT_DEMO = "development_demo"
    PROTECTED_LOCAL = "protected_local"
    CLOUD_PROTECTED = "cloud_protected"
    CLOUD_FAIL_CLOSED = "cloud_fail_closed"


def is_auth_required() -> bool:
    """
    Return True when NEXAQUERY_AUTH_REQUIRED is enabled.
    Fails closed (raises AuthConfigError) on invalid non-boolean values.
    """
    raw = os.environ.get("NEXAQUERY_AUTH_REQUIRED")
    if raw is None or not raw.strip():
        return False
    val = raw.strip().lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    raise AuthConfigError(
        "Unsupported NEXAQUERY_AUTH_REQUIRED value. Must be 'true' or 'false'."
    )


def get_security_mode() -> SecurityMode:
    """
    Return the explicit active security mode without exposing secrets.
    AWS/cloud mode ALWAYS fails closed unless both NEXAQUERY_AUTH_REQUIRED=true
    and NEXAQUERY_CLOUD_IDP_CONFIGURED=true are explicitly set.
    """
    exec_mode = (os.environ.get("NEXAQUERY_EXECUTION_MODE") or "LOCAL").strip().upper()
    auth_req = is_auth_required()
    if exec_mode == "AWS":
        idp_raw = (os.environ.get("NEXAQUERY_CLOUD_IDP_CONFIGURED") or "false").strip().lower()
        if idp_raw not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
            raise AuthConfigError("Invalid NEXAQUERY_CLOUD_IDP_CONFIGURED value.")
        idp_ok = idp_raw in ("true", "1", "yes", "on")
        if auth_req and idp_ok:
            return SecurityMode.CLOUD_PROTECTED
        return SecurityMode.CLOUD_FAIL_CLOSED
    if exec_mode == "LOCAL":
        return SecurityMode.PROTECTED_LOCAL if auth_req else SecurityMode.DEVELOPMENT_DEMO
    raise AuthConfigError(f"Unsupported execution mode '{exec_mode}' in security check.")


def _validate_secret_bytes(secret: bytes) -> bytes:
    if len(secret) < MIN_SECRET_LENGTH:
        raise AuthConfigError(
            f"Session secret must be configured with at least {MIN_SECRET_LENGTH} characters."
        )
    lowered = secret.decode("utf-8", errors="ignore").lower()
    if any(marker in lowered for marker in _WEAK_SECRET_SUBSTRINGS) or len(set(secret)) < 8:
        raise AuthConfigError(
            "Session secret is weak or uses a placeholder pattern. Generate a random secret via `python -c \"import secrets; print(secrets.token_urlsafe(48))\"`."
        )
    return secret


def verify_cloud_identity(id_token: Optional[str] = None) -> tuple[bool, Optional[str], str]:
    """
    Verify cloud IdP (OIDC / AWS Cognito) identity when configured.
    Always fails closed when OIDC is unconfigured, token is missing, or validation fails.
    """
    idp_raw = (os.environ.get("NEXAQUERY_CLOUD_IDP_CONFIGURED") or "false").strip().lower()
    oidc_issuer = (os.environ.get("NEXAQUERY_OIDC_ISSUER") or "").strip()
    oidc_client = (os.environ.get("NEXAQUERY_OIDC_CLIENT_ID") or "").strip()
    if idp_raw not in ("true", "1", "yes", "on") or not oidc_issuer or not oidc_client:
        return (
            False,
            None,
            "Cloud identity-provider verification is not implemented in this environment (failing closed).",
        )
    if not id_token or not str(id_token).strip():
        return (
            False,
            None,
            "Cloud identity token is missing (failing closed).",
        )
    try:
        from oidc_auth import OIDCClient, OIDCConfig, OIDCError

        cfg = OIDCConfig.from_env()
        client = OIDCClient(cfg)
        ident = client.validate_id_token(str(id_token).strip(), expected_nonce=None)
        return True, f"{ident.subject}:{ident.role.value}", "Cloud OIDC identity verified."
    except OIDCError as exc:
        return False, None, f"Cloud OIDC verification failed ({type(exc).__name__})."


def get_session_secret_from_env() -> bytes:
    """Load and validate NEXAQUERY_SESSION_SECRET or NEXAQUERY_SESSION_SECRET_FILE."""
    secret = os.environ.get("NEXAQUERY_SESSION_SECRET")
    if isinstance(secret, str) and secret.strip():
        return _validate_secret_bytes(secret.strip().encode("utf-8"))

    secret_file = os.environ.get("NEXAQUERY_SESSION_SECRET_FILE")
    if isinstance(secret_file, str) and secret_file.strip():
        path = Path(secret_file.strip())
        try:
            if not path.is_file():
                raise AuthConfigError(
                    "Configured NEXAQUERY_SESSION_SECRET_FILE does not exist or is not a file."
                )
            file_secret = path.read_text(encoding="utf-8").strip()
        except AuthConfigError:
            raise
        except OSError as exc:
            raise AuthConfigError(
                f"Unable to read NEXAQUERY_SESSION_SECRET_FILE ({type(exc).__name__})."
            ) from exc
        return _validate_secret_bytes(file_secret.encode("utf-8"))

    raise AuthConfigError(
        f"NEXAQUERY_SESSION_SECRET must be configured with at least {MIN_SECRET_LENGTH} characters."
    )


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a 16-byte cryptographic random salt."""
    if not isinstance(password, str) or len(password) < 8 or len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be a string between 8 and {MAX_PASSWORD_LENGTH} characters."
        )
    salt = os.urandom(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=32,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    if (
        not isinstance(password, str)
        or not password
        or len(password) > MAX_PASSWORD_LENGTH
        or not isinstance(stored_hash, str)
    ):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
    except ValueError:
        return False
    if (
        n < 1024
        or n > 65536
        or (n & (n - 1)) != 0
        or r < 1
        or r > 16
        or p < 1
        or p > 4
        or len(salt) < 16
        or len(expected) != 32
    ):
        return False
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        dklen=len(expected),
    )
    return hmac.compare_digest(derived, expected)


@dataclass(frozen=True)
class UserRecord:
    username: str
    password_hash: str
    role: Role
    active: bool = True


@dataclass(frozen=True)
class AuthSession:
    session_id: str
    username: str
    role: Role
    issued_at: float
    expires_at: float


@dataclass(frozen=True)
class LogoutResult:
    """Explicit outcome distinguishing session revocation from audit persistence."""

    revoked: bool
    audited: bool
    pending_audit_id: Optional[str] = None
    pending_durable: bool = False
    audit_error: Optional[str] = None


class AuthService:
    """
    Thread-safe local authentication, HMAC-signed session tokens, and RBAC enforcement.
    Contains NO default administrator credentials.
    """

    def __init__(
        self,
        session_secret: Optional[bytes] = None,
        session_ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        users_file: Optional[Path] = None,
        shared_store: Optional[Any] = None,
    ) -> None:
        workers_raw = os.environ.get("NEXAQUERY_WORKERS") or os.environ.get("WEB_CONCURRENCY") or "1"
        try:
            workers = int(workers_raw)
        except ValueError:
            raise AuthConfigError("Invalid worker count configuration.")
        if workers > 1 and shared_store is None:
            raise AuthConfigError(
                "In-memory process-local session store supports single-process deployment only (workers=1)."
            )

        secret = session_secret if session_secret is not None else get_session_secret_from_env()
        if not isinstance(secret, (bytes, bytearray)):
            raise AuthConfigError("Session secret must be bytes.")
        self._secret = _validate_secret_bytes(bytes(secret))
        self._ttl = max(1, int(session_ttl_seconds))
        self._lock = threading.RLock()
        self._users_file: Optional[Path] = Path(users_file) if users_file is not None else None
        self._shared_store = shared_store
        self._users: Dict[str, UserRecord] = {}
        self._users_file_sig: Optional[tuple[int, int]] = None
        self._sessions: Dict[str, AuthSession] = {}
        self._failed_attempts: Dict[str, list[float]] = {}
        self._locked_until: Dict[str, float] = {}
        if users_file is not None:
            self._load_users_file(users_file)

    def _load_users_file(self, users_file: Path) -> None:
        try:
            if not users_file.exists():
                raise AuthConfigError(f"Configured auth users file not found: {users_file.name}")
            st_res = users_file.stat()
            sig = (int(st_res.st_mtime_ns), int(st_res.st_size))
            data = json.loads(users_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AuthConfigError(
                f"Unable to load auth users file ({type(exc).__name__})."
            ) from exc
        if not isinstance(data, list):
            raise AuthConfigError("Auth users file must contain a JSON list.")
        loaded_users: Dict[str, UserRecord] = {}
        for entry in data:
            if not isinstance(entry, dict):
                raise AuthConfigError("Invalid user record in auth users file.")
            uname = str(entry.get("username") or "").strip()
            phash = str(entry.get("password_hash") or "").strip()
            try:
                role = Role(str(entry.get("role") or "").strip().lower())
            except ValueError as exc:
                raise AuthConfigError("Invalid role in auth users file.") from exc
            active = bool(entry.get("active", True))
            if not uname or len(uname) > 64 or not phash.startswith("scrypt$"):
                raise AuthConfigError("Invalid user record in auth users file.")
            if uname in loaded_users:
                raise AuthConfigError(f"Duplicate username '{uname}' in auth users file.")
            loaded_users[uname] = UserRecord(
                username=uname, password_hash=phash, role=role, active=active
            )
        self._users = loaded_users
        self._users_file_sig = sig

    def _refresh_users_file_if_changed(self) -> None:
        if self._users_file is None or not self._users_file.exists():
            return
        try:
            st_res = self._users_file.stat()
            sig = (int(st_res.st_mtime_ns), int(st_res.st_size))
        except OSError:
            return
        if sig != self._users_file_sig:
            self._load_users_file(self._users_file)

    def _lookup_user_locked(self, clean_name: str) -> Optional[UserRecord]:
        if not clean_name:
            return None
        exact = self._users.get(clean_name)
        if exact is not None:
            return exact
        lowered = clean_name.lower()
        ci_matches = [rec for k, rec in self._users.items() if k.lower() == lowered]
        if len(ci_matches) == 1:
            return ci_matches[0]
        return None

    def register_user(
        self,
        username: str,
        password: str,
        role: Role,
        actor_token: Optional[str] = None,
        bootstrap: bool = False,
    ) -> UserRecord:
        """
        Create a user with scrypt-hashed password.
        Requires Permission.USER_ADMIN unless `bootstrap=True` on an empty store.
        Lock order: AuthService._lock -> SecurityAuditTrail._lock.
        Rolls back user insertion if audit persistence fails.
        """
        clean_name = (username or "").strip()
        if not clean_name or len(clean_name) > 64:
            raise ValueError("Invalid username.")
        parsed_role = Role(role)
        phash = hash_password(password)

        with self._lock:
            actor_sess = None
            if not bootstrap or self._users:
                if actor_token is None:
                    raise AuthorizationError("Administrator authorization required to create users.")
                actor_sess = self.authorize(actor_token, Permission.USER_ADMIN)
            if clean_name in self._users:
                raise ValueError("Username already exists.")
            rec = UserRecord(username=clean_name, password_hash=phash, role=parsed_role)
            self._users[clean_name] = rec
            try:
                get_audit_trail().record_event(
                    "auth.user_registered",
                    "success",
                    actor=(
                        clean_name
                        if bootstrap and actor_sess is None
                        else (actor_sess.username if actor_sess else None)
                    ),
                    role=rec.role.value,
                    details={"target_user": clean_name, "bootstrap": bootstrap},
                )
            except Exception as orig_exc:
                try:
                    self._users.pop(clean_name, None)
                except Exception as rb_exc:
                    get_audit_trail().record_recovery_incident(
                        "auth.register_user.rollback",
                        type(orig_exc).__name__,
                        type(rb_exc).__name__,
                        incident_type="auth_consistency",
                        target_ref=clean_name,
                        expected_state={"action": "user_absent", "username": clean_name},
                    )
                    raise ConsistencyRecoveryError(
                        "auth.register_user", type(orig_exc).__name__, type(rb_exc).__name__
                    ) from rb_exc
                raise
        _auth_logger.info("user_registered", extra={"event": "auth.user_registered", "role": rec.role.value})
        return rec

    def update_user_role(
        self,
        username: str,
        new_role: Role,
        actor_token: Optional[str],
    ) -> UserRecord:
        """
        Change a user's role; requires Permission.USER_ADMIN.
        Lock order: AuthService._lock -> SecurityAuditTrail._lock.
        Rolls back role change and session revocations if audit persistence fails.
        """
        parsed_role = Role(new_role)
        with self._lock:
            actor_sess = self.authorize(actor_token, Permission.USER_ADMIN)
            existing = self._users.get(username)
            if existing is None:
                raise ValueError("User not found.")
            updated = UserRecord(
                username=existing.username,
                password_hash=existing.password_hash,
                role=parsed_role,
                active=existing.active,
            )
            stale_sessions = {
                sid: s for sid, s in self._sessions.items() if s.username == username
            }
            self._users[username] = updated
            for sid in stale_sessions:
                self._sessions.pop(sid, None)
            try:
                get_audit_trail().record_event(
                    "auth.role_updated",
                    "success",
                    actor=actor_sess.username,
                    role=actor_sess.role.value,
                    details={"target_user": username, "new_role": updated.role.value},
                )
            except Exception as orig_exc:
                try:
                    self._users[username] = existing
                    self._sessions.update(stale_sessions)
                except Exception as rb_exc:
                    get_audit_trail().record_recovery_incident(
                        "auth.update_user_role.rollback",
                        type(orig_exc).__name__,
                        type(rb_exc).__name__,
                        incident_type="auth_consistency",
                        target_ref=username,
                        expected_state={
                            "action": "role_restored",
                            "username": username,
                            "expected_role": existing.role.value,
                        },
                    )
                    raise ConsistencyRecoveryError(
                        "auth.update_user_role", type(orig_exc).__name__, type(rb_exc).__name__
                    ) from rb_exc
                raise
        _auth_logger.info("role_updated", extra={"event": "auth.role_updated", "new_role": updated.role.value})
        return updated

    def _sign_session_id(self, session_id: str) -> str:
        sig = hmac.new(self._secret, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{session_id}.{sig}"

    def _verify_token_signature(self, token: Optional[str]) -> Optional[str]:
        if not isinstance(token, str) or "." not in token:
            return None
        sid, sig = token.split(".", 1)
        if not sid or not sig:
            return None
        expected_sig = hmac.new(self._secret, sid.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        return sid

    def authenticate(self, username: str, password: str) -> str:
        """Authenticate credentials with bounded lockout and return an HMAC-signed token."""
        clean_name = (username or "").strip()
        now = time.time()
        with self._lock:
            self._refresh_users_file_if_changed()
            rate_key = clean_name.lower()
            locked_until = self._locked_until.get(rate_key, 0.0)
            if now < locked_until:
                get_audit_trail().record_event("auth.login", "denied", details={"reason": "rate_limited"})
                raise AuthenticationError(
                    "Authentication failed or temporarily rate-limited. Please try again later."
                )
            user = self._lookup_user_locked(clean_name)

        if user is None or not user.active or not verify_password(password, user.password_hash):
            with self._lock:
                rate_key = clean_name.lower()
                if len(self._failed_attempts) >= 10000:
                    self._failed_attempts = {
                        u: [t for t in ts_list if now - t <= LOGIN_LOCKOUT_SECONDS]
                        for u, ts_list in self._failed_attempts.items()
                        if any(now - t <= LOGIN_LOCKOUT_SECONDS for t in ts_list)
                    }
                    self._locked_until = {
                        u: until for u, until in self._locked_until.items() if now < until
                    }
                recent = [
                    ts
                    for ts in self._failed_attempts.get(rate_key, [])
                    if now - ts <= LOGIN_LOCKOUT_SECONDS
                ]
                recent.append(now)
                self._failed_attempts[rate_key] = recent
                if len(recent) >= MAX_FAILED_LOGIN_ATTEMPTS:
                    self._locked_until[rate_key] = now + LOGIN_LOCKOUT_SECONDS
            get_audit_trail().record_event("auth.login", "failure", details={"reason": "invalid_credentials"})
            _auth_logger.warning("login_failed", extra={"event": "auth.login_failed"})
            raise AuthenticationError("Invalid username or password.")

        sid = secrets.token_urlsafe(32)
        sess = AuthSession(
            session_id=sid,
            username=user.username,
            role=user.role,
            issued_at=now,
            expires_at=now + self._ttl,
        )
        with self._lock:
            rate_key = clean_name.lower()
            prev_failed = self._failed_attempts.pop(rate_key, None)
            prev_locked = self._locked_until.pop(rate_key, None)
            self._sessions[sid] = sess
            if self._shared_store is not None:
                self._shared_store.save_session(
                    session_id=sid,
                    username=user.username,
                    role=user.role.value,
                    issued_at=sess.issued_at,
                    expires_at=sess.expires_at,
                )
            try:
                get_audit_trail().record_event(
                    "auth.login", "success", actor=user.username, role=user.role.value
                )
            except Exception:
                self._sessions.pop(sid, None)
                if prev_failed is not None:
                    self._failed_attempts[rate_key] = prev_failed
                if prev_locked is not None:
                    self._locked_until[rate_key] = prev_locked
                raise
        _auth_logger.info("login_success", extra={"event": "auth.login_success", "role": user.role.value})
        return self._sign_session_id(sid)

    def issue_external_session(self, username: str, role: Role) -> str:
        """Issue a server-side signed session after external OIDC verification."""
        clean_name = str(username or "").strip()
        if not clean_name:
            raise AuthenticationError("External identity subject is empty.")
        now = time.time()
        sid = secrets.token_urlsafe(32)
        sess = AuthSession(
            session_id=sid,
            username=clean_name,
            role=role,
            issued_at=now,
            expires_at=now + self._ttl,
        )
        with self._lock:
            self._sessions[sid] = sess
            if self._shared_store is not None:
                self._shared_store.save_session(
                    session_id=sid,
                    username=clean_name,
                    role=role.value,
                    issued_at=sess.issued_at,
                    expires_at=sess.expires_at,
                )
        return self._sign_session_id(sid)

    def validate_session(self, token: Optional[str]) -> AuthSession:
        """
        Verify token signature, server-side session presence, and expiration.
        An expired session is ALWAYS revoked even if audit persistence fails;
        failed audit writes are queued in the pending-audit recovery log.
        """
        sid = self._verify_token_signature(token)
        if sid is None:
            raise AuthenticationError("Authentication required: invalid or missing session token.")
        with self._lock:
            if self._shared_store is not None:
                rec = self._shared_store.get_session(sid)
                if rec is None or rec.get("revoked"):
                    self._sessions.pop(sid, None)
                    raise AuthenticationError("Session not found or logged out.")
                sess = AuthSession(
                    session_id=rec["session_id"],
                    username=rec["username"],
                    role=Role(rec["role"]),
                    issued_at=rec["issued_at"],
                    expires_at=rec["expires_at"],
                )
            else:
                sess = self._sessions.get(sid)
                if sess is None:
                    raise AuthenticationError("Session not found or logged out.")
            if time.time() >= sess.expires_at:
                self._sessions.pop(sid, None)
                if self._shared_store is not None:
                    self._shared_store.revoke_session(sid)
                trail = get_audit_trail()
                try:
                    trail.record_event(
                        "auth.session_expired", "expired", actor=sess.username, role=sess.role.value
                    )
                except (AuditWriteError, OSError) as exc:
                    _eid, persisted = trail.enqueue_pending_event(
                        "auth.session_expired", "expired", actor=sess.username, role=sess.role.value
                    )
                    if not persisted:
                        trail.record_recovery_incident(
                            "auth.session_expired.pending_audit",
                            type(exc).__name__,
                            "PendingAuditWriteFailed",
                            incident_type="audit_persistence",
                            target_ref=_eid,
                        )
                raise AuthenticationError("Session expired. Please log in again.")
            return sess

    def logout(self, token: Optional[str]) -> LogoutResult:
        """
        Invalidate a session token server-side.
        Revocation is NEVER undone if audit persistence fails; instead, a pending
        audit record is queued and LogoutResult(revoked=True, audited=False) is returned.
        """
        sid = self._verify_token_signature(token)
        if sid is None:
            return LogoutResult(revoked=False, audited=True)
        with self._lock:
            removed = self._sessions.pop(sid, None)
            revoked_shared = (
                self._shared_store.revoke_session(sid) if self._shared_store is not None else False
            )
            if removed is None and not revoked_shared:
                return LogoutResult(revoked=False, audited=True)
            if removed is None:
                removed = AuthSession(
                    session_id=sid,
                    username="shared_session",
                    role=Role.STUDENT,
                    issued_at=0.0,
                    expires_at=0.0,
                )
            trail = get_audit_trail()
            try:
                trail.record_event(
                    "auth.logout", "revoked", actor=removed.username, role=removed.role.value
                )
                return LogoutResult(revoked=True, audited=True)
            except (AuditWriteError, OSError) as exc:
                eid, persisted = trail.enqueue_pending_event(
                    "auth.logout", "revoked", actor=removed.username, role=removed.role.value
                )
                if not persisted:
                    trail.record_recovery_incident(
                        "auth.logout.pending_audit",
                        type(exc).__name__,
                        "PendingAuditWriteFailed",
                        incident_type="audit_persistence",
                        target_ref=eid,
                    )
                return LogoutResult(
                    revoked=True,
                    audited=False,
                    pending_audit_id=eid,
                    pending_durable=persisted,
                    audit_error=type(exc).__name__,
                )

    def authorize(self, token: Optional[str], permission: Permission) -> AuthSession:
        """Enforce authentication AND RBAC permission at the operation boundary."""
        sess = self.validate_session(token)
        allowed = ROLE_PERMISSIONS.get(sess.role, frozenset())
        if permission not in allowed:
            get_audit_trail().record_event(
                "auth.authorize",
                "denied",
                actor=sess.username,
                role=sess.role.value,
                details={"permission": permission.value},
            )
            _auth_logger.warning(
                "authorization_denied",
                extra={"event": "auth.authorize_denied", "permission": permission.value, "role": sess.role.value},
            )
            raise AuthorizationError(
                f"Access denied: role '{sess.role.value}' lacks permission '{permission.value}'."
            )
        return sess

    def _load_persisted_user_roles(self) -> Optional[Dict[str, str]]:
        """
        Safely read roles from the persisted users JSON file.
        Returns None (fail closed) if missing, unreadable, invalid UTF-8,
        malformed JSON, or containing invalid user/role entries.
        """
        if self._users_file is None:
            return None
        try:
            if not self._users_file.is_file():
                return None
            raw_text = self._users_file.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None
        if not isinstance(data, list):
            return None
        roles: Dict[str, str] = {}
        for entry in data:
            if not isinstance(entry, dict):
                return None
            uname = str(entry.get("username") or "").strip()
            phash = str(entry.get("password_hash") or "").strip()
            if not uname or len(uname) > 64 or not phash.startswith("scrypt$"):
                return None
            try:
                role = Role(str(entry.get("role") or "").strip().lower())
            except ValueError:
                return None
            if uname in roles:
                return None
            roles[uname] = role.value
        return roles

    def verify_auth_recovery_incident(self, incident: Dict[str, Any]) -> bool:
        """
        Genuine application-level verifier for auth_consistency incidents.
        Verifies both in-memory user/role/session state AND persisted users_file
        (when configured) without exposing secrets. Fails closed on missing,
        malformed, unreadable, or invalid-UTF-8 user files.
        """
        if not isinstance(incident, dict) or incident.get("incident_type") != "auth_consistency":
            return False
        op = str(incident.get("operation") or "")
        expected = incident.get("expected_state")
        target_user = incident.get("target_ref")
        if not isinstance(expected, dict) or not isinstance(target_user, str) or not target_user:
            return False

        now = time.time()
        with self._lock:
            persisted_roles: Optional[Dict[str, str]] = None
            if self._users_file is not None:
                persisted_roles = self._load_persisted_user_roles()
                if persisted_roles is None:
                    return False

            user_sessions = [s for s in self._sessions.values() if s.username == target_user]
            if op == "auth.register_user.rollback":
                if target_user in self._users or len(user_sessions) != 0:
                    return False
                if persisted_roles is not None and target_user in persisted_roles:
                    return False
                return True
            if op == "auth.update_user_role.rollback":
                expected_role = expected.get("expected_role")
                rec = self._users.get(target_user)
                if rec is None or rec.role.value != expected_role:
                    return False
                if persisted_roles is not None and persisted_roles.get(target_user) != expected_role:
                    return False
                # No active (unexpired) session may hold an outdated/mismatched role
                for s in user_sessions:
                    if now < s.expires_at and s.role.value != expected_role:
                        return False
                return True
        return False


_AUTH_SERVICE: Optional[AuthService] = None
_AUTH_LOCK = threading.Lock()


def get_auth_service() -> AuthService:
    """Return configured AuthService singleton; fails safely if secret is missing."""
    global _AUTH_SERVICE
    if _AUTH_SERVICE is None:
        with _AUTH_LOCK:
            if _AUTH_SERVICE is None:
                users_env = os.environ.get("NEXAQUERY_AUTH_USERS_FILE")
                users_path = Path(users_env.strip()) if users_env and users_env.strip() else None
                from shared_store import create_shared_store_from_env

                shared = create_shared_store_from_env()
                _AUTH_SERVICE = AuthService(users_file=users_path, shared_store=shared)
    return _AUTH_SERVICE


def get_active_shared_store() -> Any:
    """Return the active PostgresSharedStore instance if initialized or configured via env."""
    global _AUTH_SERVICE
    if _AUTH_SERVICE is not None and getattr(_AUTH_SERVICE, "_shared_store", None) is not None:
        return _AUTH_SERVICE._shared_store
    try:
        return get_auth_service()._shared_store
    except AuthError:
        from shared_store import create_shared_store_from_env

        return create_shared_store_from_env()


def reset_auth_service_for_tests() -> None:
    """Clear cached AuthService singleton (for isolated test fixtures)."""
    global _AUTH_SERVICE
    with _AUTH_LOCK:
        _AUTH_SERVICE = None


_USERS_FILE_LOCK = threading.Lock()


def provision_user_to_file(
    users_file: Path,
    username: str,
    password: str,
    role: Role,
) -> UserRecord:
    """
    Safely provision a user (e.g., initial administrator) into a JSON users file
    without storing plaintext passwords or creating default credentials.
    Uses thread lock + atomic write with fsync and cleans up temp files on error.
    """
    clean_name = (username or "").strip()
    if not clean_name or len(clean_name) > 64:
        raise ValueError("Username must be 1..64 characters.")
    phash = hash_password(password)
    parsed_role = Role(role)

    with _USERS_FILE_LOCK:
        existing: list[dict] = []
        if users_file.exists():
            try:
                raw = json.loads(users_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise AuthConfigError(
                    f"Unable to read auth users file ({type(exc).__name__})."
                ) from exc
            if not isinstance(raw, list):
                raise AuthConfigError("Auth users file must contain a JSON list.")
            for entry in raw:
                if str(entry.get("username") or "").strip() == clean_name:
                    raise ValueError(f"User '{clean_name}' already exists.")
            existing = raw

        existing.append(
            {
                "username": clean_name,
                "password_hash": phash,
                "role": parsed_role.value,
                "active": True,
            }
        )
        users_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = users_file.with_suffix(f".tmp.{secrets.token_hex(6)}")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(existing, indent=2))
                fh.flush()
                os.fsync(fh.fileno())
            for attempt in range(10):
                try:
                    os.replace(tmp_path, users_file)
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.015)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return UserRecord(username=clean_name, password_hash=phash, role=parsed_role, active=True)
