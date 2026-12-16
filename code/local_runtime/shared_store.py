"""
Shared PostgreSQL Persistence Backend for Multi-Instance NexaQuery (Part 3).

Provides:
- Versioned schema migrations (`schema_migrations`)
- Thread-safe connection pooling with connect/statement timeouts
- Transactional session, OIDC state (atomic single-use consume), feedback,
  approved-example, and hash-chained audit event persistence
- Fail-closed readiness checks and credential-redacted diagnostics
- Explicit startup failure when shared persistence is required but unavailable
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import psycopg


class PersistenceError(RuntimeError):
    """Base error for shared persistence failures."""


class PersistenceConfigError(PersistenceError):
    """Raised when required persistence configuration or credentials are missing/invalid."""


class PersistenceUnavailableError(PersistenceError):
    """Raised when the PostgreSQL backend cannot be reached or fails readiness."""


_DSN_PASSWORD_RE = re.compile(r"(://[^:/@]+:)([^@]+)(@)")


def redact_db_dsn(dsn: str) -> str:
    return _DSN_PASSWORD_RE.sub(r"\1[REDACTED]\3", dsn or "")


def get_database_dsn_from_env() -> Optional[str]:
    raw = os.environ.get("NEXAQUERY_DATABASE_URL")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    dsn_file = os.environ.get("NEXAQUERY_DATABASE_URL_FILE")
    if isinstance(dsn_file, str) and dsn_file.strip():
        p = Path(dsn_file.strip())
        try:
            if not p.is_file():
                raise PersistenceConfigError("Configured NEXAQUERY_DATABASE_URL_FILE does not exist.")
            val = p.read_text(encoding="utf-8").strip()
        except PersistenceConfigError:
            raise
        except OSError as exc:
            raise PersistenceConfigError(
                f"Unable to read NEXAQUERY_DATABASE_URL_FILE ({type(exc).__name__})."
            ) from exc
        if not val:
            raise PersistenceConfigError("Configured NEXAQUERY_DATABASE_URL_FILE is empty.")
        return val
    return None


def is_shared_persistence_required() -> bool:
    backend = (os.environ.get("NEXAQUERY_PERSISTENCE_BACKEND") or "").strip().lower()
    req = (os.environ.get("NEXAQUERY_REQUIRE_SHARED_PERSISTENCE") or "false").strip().lower()
    return backend == "postgres" or req in ("true", "1", "yes", "on")


MIGRATIONS: List[Tuple[int, str, str]] = [
    (
        1,
        "initial_shared_state",
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS shared_sessions (
            session_id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            role TEXT NOT NULL,
            issued_at DOUBLE PRECISION NOT NULL,
            expires_at DOUBLE PRECISION NOT NULL,
            revoked BOOLEAN NOT NULL DEFAULT FALSE,
            revoked_at DOUBLE PRECISION NULL
        );

        CREATE TABLE IF NOT EXISTS oidc_auth_states (
            state TEXT PRIMARY KEY,
            nonce TEXT NOT NULL,
            code_verifier TEXT NOT NULL,
            redirect_uri TEXT NOT NULL,
            created_at DOUBLE PRECISION NOT NULL,
            expires_at DOUBLE PRECISION NOT NULL
        );

        CREATE TABLE IF NOT EXISTS shared_feedback (
            feedback_id TEXT PRIMARY KEY,
            payload_json JSONB NOT NULL,
            review_status TEXT NOT NULL DEFAULT 'pending_review',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS shared_approved_examples (
            example_id TEXT PRIMARY KEY,
            source_feedback_id TEXT NOT NULL UNIQUE,
            payload_json JSONB NOT NULL,
            approved_by TEXT NOT NULL,
            approved_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS shared_audit_events (
            seq BIGSERIAL PRIMARY KEY,
            event_id TEXT NOT NULL UNIQUE,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL,
            payload_json JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
    ),
    (
        2,
        "multi_user_workspaces_and_conversations",
        """
        CREATE TABLE IF NOT EXISTS workspaces (
            workspace_id TEXT PRIMARY KEY,
            owner_user_id TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_workspaces_owner ON workspaces (owner_user_id);

        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
            owner_user_id TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_conversations_ws_owner ON conversations (workspace_id, owner_user_id, updated_at DESC);

        CREATE TABLE IF NOT EXISTS conversation_messages (
            message_id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
            workspace_id TEXT NOT NULL,
            owner_user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            route TEXT,
            citations_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            sql_executed TEXT,
            verification_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_messages_conv ON conversation_messages (conversation_id, created_at ASC);

        CREATE TABLE IF NOT EXISTS user_settings (
            user_id TEXT PRIMARY KEY,
            settings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS workspace_documents (
            doc_id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
            owner_user_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'indexed',
            raw_text TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_ws_docs_ws ON workspace_documents (workspace_id, owner_user_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_ws_docs_dedup ON workspace_documents (workspace_id, sha256);

        CREATE TABLE IF NOT EXISTS workspace_doc_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL REFERENCES workspace_documents(doc_id) ON DELETE CASCADE,
            workspace_id TEXT NOT NULL,
            owner_user_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
        );
        CREATE INDEX IF NOT EXISTS idx_ws_chunks_ws ON workspace_doc_chunks (workspace_id, owner_user_id);

        CREATE TABLE IF NOT EXISTS workspace_db_connections (
            conn_id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
            owner_user_id TEXT NOT NULL,
            name TEXT NOT NULL,
            db_type TEXT NOT NULL,
            encrypted_dsn TEXT NOT NULL,
            allowed_tables_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            allowed_columns_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE INDEX IF NOT EXISTS idx_ws_db_ws ON workspace_db_connections (workspace_id, owner_user_id);
        """,
    ),
]


class PostgresSharedStore:
    """Thread-safe, pooled PostgreSQL shared persistence for multi-worker NexaQuery."""

    def __init__(
        self,
        dsn: str,
        *,
        min_pool_size: int = 1,
        max_pool_size: int = 5,
        connect_timeout_seconds: int = 5,
        statement_timeout_ms: int = 5000,
    ) -> None:
        if not dsn or not dsn.strip():
            raise PersistenceConfigError("PostgreSQL DSN must not be empty.")
        parsed = urlparse(dsn.strip())
        if parsed.scheme not in ("postgresql", "postgres"):
            raise PersistenceConfigError("Database URL must use postgresql:// scheme.")
        self._dsn = dsn.strip()
        self._max_pool = max(1, int(max_pool_size))
        self._min_pool = max(1, min(int(min_pool_size), self._max_pool))
        self._connect_timeout = max(1, int(connect_timeout_seconds))
        self._statement_timeout_ms = max(500, int(statement_timeout_ms))
        self._pool: queue.LifoQueue[psycopg.Connection[Any]] = queue.LifoQueue(maxsize=self._max_pool)
        self._lock = threading.Lock()
        self._closed = False

        # Verify connectivity and apply migrations on startup (fail closed on failure)
        self.apply_migrations()

    def _new_connection(self) -> psycopg.Connection[Any]:
        try:
            return psycopg.connect(
                self._dsn,
                connect_timeout=self._connect_timeout,
                options=f"-c statement_timeout={self._statement_timeout_ms}",
                autocommit=False,
            )
        except psycopg.Error as exc:
            raise PersistenceUnavailableError(
                f"Unable to connect to PostgreSQL ({type(exc).__name__})."
            ) from exc

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection[Any]]:
        if self._closed:
            raise PersistenceUnavailableError("Shared store is closed.")
        conn: Optional[psycopg.Connection[Any]] = None
        try:
            conn = self._pool.get_nowait()
            if conn.closed:
                conn = None
        except queue.Empty:
            conn = None
        if conn is None:
            conn = self._new_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            if not conn.closed and not self._closed:
                try:
                    self._pool.put_nowait(conn)
                except queue.Full:
                    conn.close()
            else:
                try:
                    conn.close()
                except Exception:
                    pass

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                conn = self._pool.get_nowait()
                conn.close()
            except queue.Empty:
                break

    def apply_migrations(self) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        name TEXT NOT NULL,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations;")
                current = int(cur.fetchone()[0])
                for ver, name, sql in MIGRATIONS:
                    if ver > current:
                        cur.execute(sql)
                        cur.execute(
                            "INSERT INTO schema_migrations (version, name) VALUES (%s, %s) ON CONFLICT (version) DO NOTHING;",
                            (ver, name),
                        )
                        current = ver
                return current

    def check_readiness(self) -> Dict[str, Any]:
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations;")
                    ver = int(cur.fetchone()[0])
            return {
                "ready": ver >= 1,
                "backend": "postgresql",
                "schema_version": ver,
                "dsn_redacted": redact_db_dsn(self._dsn),
            }
        except Exception as exc:
            return {
                "ready": False,
                "backend": "postgresql",
                "error": type(exc).__name__,
                "dsn_redacted": redact_db_dsn(self._dsn),
            }

    # --- Shared Sessions ---
    def save_session(
        self,
        *,
        session_id: str,
        username: str,
        role: str,
        issued_at: float,
        expires_at: float,
    ) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO shared_sessions (session_id, username, role, issued_at, expires_at, revoked, revoked_at)
                    VALUES (%s, %s, %s, %s, %s, FALSE, NULL)
                    ON CONFLICT (session_id) DO UPDATE SET
                        username = EXCLUDED.username,
                        role = EXCLUDED.role,
                        issued_at = EXCLUDED.issued_at,
                        expires_at = EXCLUDED.expires_at,
                        revoked = FALSE,
                        revoked_at = NULL;
                    """,
                    (session_id, username, role, issued_at, expires_at),
                )

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, username, role, issued_at, expires_at, revoked, revoked_at
                    FROM shared_sessions WHERE session_id = %s;
                    """,
                    (session_id,),
                )
                row = cur.fetchone()
        if row is None:
            return None
        return {
            "session_id": row[0],
            "username": row[1],
            "role": row[2],
            "issued_at": float(row[3]),
            "expires_at": float(row[4]),
            "revoked": bool(row[5]),
            "revoked_at": float(row[6]) if row[6] is not None else None,
        }

    def revoke_session(self, session_id: str) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE shared_sessions
                    SET revoked = TRUE, revoked_at = %s
                    WHERE session_id = %s AND revoked = FALSE;
                    """,
                    (time.time(), session_id),
                )
                return cur.rowcount > 0

    # --- Atomic OIDC State ---
    def save_oidc_state(self, req_state: Any) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM oidc_auth_states WHERE expires_at <= %s;", (time.time(),))
                cur.execute(
                    """
                    INSERT INTO oidc_auth_states (state, nonce, code_verifier, redirect_uri, created_at, expires_at)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (
                        req_state.state,
                        req_state.nonce,
                        req_state.code_verifier,
                        req_state.redirect_uri,
                        req_state.created_at,
                        req_state.expires_at,
                    ),
                )

    def consume_oidc_state(self, state: str) -> Optional[Any]:
        from oidc_auth import OIDCAuthRequestState

        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM oidc_auth_states
                    WHERE state = %s AND expires_at > %s
                    RETURNING state, nonce, code_verifier, redirect_uri, created_at, expires_at;
                    """,
                    (state, time.time()),
                )
                row = cur.fetchone()
        if row is None:
            return None
        return OIDCAuthRequestState(
            state=row[0],
            nonce=row[1],
            code_verifier=row[2],
            redirect_uri=row[3],
            created_at=float(row[4]),
            expires_at=float(row[5]),
        )

    # --- Shared Feedback & Approved Examples ---
    def save_feedback(self, feedback_id: str, payload: Dict[str, Any]) -> None:
        status = str(payload.get("review_status") or "pending_review")
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO shared_feedback (feedback_id, payload_json, review_status)
                    VALUES (%s, %s::jsonb, %s)
                    ON CONFLICT (feedback_id) DO NOTHING;
                    """,
                    (feedback_id, json.dumps(payload), status),
                )

    def update_feedback_review_status(
        self, feedback_id: str, review_status: str, reviewer: str
    ) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT payload_json FROM shared_feedback WHERE feedback_id = %s FOR UPDATE;",
                    (feedback_id,),
                )
                row = cur.fetchone()
                if row is None:
                    return False
                payload = dict(row[0])
                payload["review_status"] = review_status
                payload["reviewed_by"] = reviewer
                cur.execute(
                    """
                    UPDATE shared_feedback
                    SET payload_json = %s::jsonb, review_status = %s, updated_at = NOW()
                    WHERE feedback_id = %s;
                    """,
                    (json.dumps(payload), review_status, feedback_id),
                )
                return True

    def list_feedback(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT payload_json FROM shared_feedback ORDER BY created_at ASC;")
                return [dict(r[0]) for r in cur.fetchall()]

    def save_approved_example(
        self, example_id: str, source_feedback_id: str, approved_by: str, payload: Dict[str, Any]
    ) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO shared_approved_examples (example_id, source_feedback_id, payload_json, approved_by)
                    VALUES (%s, %s, %s::jsonb, %s)
                    ON CONFLICT (source_feedback_id) DO UPDATE SET
                        payload_json = EXCLUDED.payload_json,
                        approved_by = EXCLUDED.approved_by,
                        approved_at = NOW();
                    """,
                    (example_id, source_feedback_id, json.dumps(payload), approved_by),
                )

    def list_approved_examples(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT payload_json FROM shared_approved_examples ORDER BY approved_at ASC;"
                )
                return [dict(r[0]) for r in cur.fetchall()]

    # --- Shared Hash-Chained Audit Log ---
    def append_audit_event(self, event_id: str, payload: Dict[str, Any]) -> str:
        with self._connection() as conn:
            with conn.cursor() as cur:
                # Transaction-scoped advisory lock guarantees strict hash-chain serialization across workers
                cur.execute("SELECT pg_advisory_xact_lock(9021042);")
                cur.execute("SELECT entry_hash FROM shared_audit_events ORDER BY seq DESC LIMIT 1;")
                row = cur.fetchone()
                prev_hash = str(row[0]) if row is not None else ("0" * 64)
                canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
                entry_hash = hashlib.sha256(f"{prev_hash}:{canonical}".encode("utf-8")).hexdigest()
                cur.execute(
                    """
                    INSERT INTO shared_audit_events (event_id, prev_hash, entry_hash, payload_json)
                    VALUES (%s, %s, %s, %s::jsonb);
                    """,
                    (event_id, prev_hash, entry_hash, canonical),
                )
                return entry_hash

    def verify_audit_chain(self) -> Tuple[bool, int]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT prev_hash, entry_hash, payload_json FROM shared_audit_events ORDER BY seq ASC;"
                )
                rows = cur.fetchall()
        expected_prev = "0" * 64
        for prev_hash, entry_hash, payload in rows:
            if prev_hash != expected_prev:
                return False, len(rows)
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            recomputed = hashlib.sha256(f"{prev_hash}:{canonical}".encode("utf-8")).hexdigest()
            if recomputed != entry_hash:
                return False, len(rows)
            expected_prev = entry_hash
        return True, len(rows)


def create_shared_store_from_env() -> Optional[PostgresSharedStore]:
    dsn = get_database_dsn_from_env()
    required = is_shared_persistence_required()
    if dsn is None:
        if required:
            raise PersistenceConfigError(
                "Shared PostgreSQL persistence is required but NEXAQUERY_DATABASE_URL(_FILE) is not configured."
            )
        return None
    return PostgresSharedStore(dsn)
