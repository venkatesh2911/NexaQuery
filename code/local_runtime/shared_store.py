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
from urllib.parse import unquote, urlparse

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
    (
        3,
        "ec2_pricing_snapshot",
        """
        CREATE TABLE IF NOT EXISTS ec2_pricing_metadata (
            dataset_key TEXT PRIMARY KEY,
            source_publisher TEXT NOT NULL,
            source_name TEXT NOT NULL,
            offer_url TEXT NOT NULL,
            offer_version TEXT NOT NULL,
            publication_or_effective_date TEXT NOT NULL,
            fetch_timestamp TEXT NOT NULL,
            activated_at TEXT NOT NULL,
            region TEXT NOT NULL,
            pricing_location TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'USD',
            checksum TEXT NOT NULL,
            record_count INTEGER NOT NULL,
            missing_reserved_count INTEGER NOT NULL DEFAULT 0,
            unpopulated_spot_count INTEGER NOT NULL DEFAULT 0,
            spot_pricing_available BOOLEAN NOT NULL DEFAULT FALSE,
            spot_status_note TEXT NOT NULL DEFAULT 'AWS EC2 Spot pricing unavailable without authenticated AWS ec2:DescribeSpotPriceHistory.',
            validation_status TEXT NOT NULL,
            license_terms TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        CREATE TABLE IF NOT EXISTS ec2_pricing_records (
            id BIGSERIAL PRIMARY KEY,
            instance_name_alias TEXT NOT NULL,
            instance_name TEXT NOT NULL,
            instance_memory_gib DOUBLE PRECISION NOT NULL,
            number_vcpus INTEGER NOT NULL,
            instance_storage_type_and_capacity TEXT NOT NULL,
            network_performance TEXT NOT NULL,
            on_demand_hourly_price DOUBLE PRECISION NOT NULL,
            linux_reserved_cost_1_year_hourly DOUBLE PRECISION,
            region TEXT NOT NULL DEFAULT 'us-east-1',
            pricing_location TEXT NOT NULL DEFAULT 'US East (N. Virginia)',
            operating_system TEXT NOT NULL DEFAULT 'Linux',
            currency TEXT NOT NULL DEFAULT 'USD',
            is_active BOOLEAN NOT NULL DEFAULT TRUE
        );
        CREATE INDEX IF NOT EXISTS idx_ec2_pricing_rec_lower_name
            ON ec2_pricing_records (LOWER(instance_name));
        CREATE OR REPLACE VIEW ec2_pricing AS
            SELECT
                instance_name_alias,
                instance_name,
                instance_memory_gib,
                number_vcpus,
                instance_storage_type_and_capacity,
                network_performance,
                on_demand_hourly_price,
                linux_reserved_cost_1_year_hourly
            FROM ec2_pricing_records
            WHERE is_active = TRUE;
        """,
    ),
    (
        4,
        "workspace_document_storage_metadata",
        """
        ALTER TABLE workspace_documents ADD COLUMN IF NOT EXISTS storage_backend TEXT NOT NULL DEFAULT 'database';
        ALTER TABLE workspace_documents ADD COLUMN IF NOT EXISTS storage_object_key TEXT NOT NULL DEFAULT '';
        ALTER TABLE workspace_documents ADD COLUMN IF NOT EXISTS processing_status TEXT NOT NULL DEFAULT 'indexed';
        ALTER TABLE workspace_documents ADD COLUMN IF NOT EXISTS indexing_status TEXT NOT NULL DEFAULT 'indexed';
        ALTER TABLE workspace_documents ADD COLUMN IF NOT EXISTS error_details TEXT NOT NULL DEFAULT '';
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
        connect_timeout_seconds: int = 10,
        statement_timeout_ms: int = 5000,
        max_idle_seconds: float = 45.0,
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
        self._max_idle_seconds = max(1.0, float(max_idle_seconds))
        self._pool: queue.LifoQueue[Any] = queue.LifoQueue(maxsize=self._max_pool)
        self._lock = threading.Lock()
        self._closed = False

        # Verify connectivity and apply migrations on startup (fail closed on failure)
        self.apply_migrations()

    @staticmethod
    def _normalize_postgres_dsn(dsn: str) -> str:
        from urllib.parse import parse_qsl, urlencode, urlunparse

        raw = str(dsn or "").strip()
        if not raw.lower().startswith(("postgres://", "postgresql://")):
            return raw
        parsed = urlparse(raw)
        host = (parsed.hostname or "").strip().lower()
        params = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if host and host not in {"localhost", "127.0.0.1", "::1"} and "sslmode" not in {
            k.lower() for k in params
        }:
            params["sslmode"] = "require"
            parsed = parsed._replace(query=urlencode(params))
            return urlunparse(parsed)
        return raw

    @staticmethod
    def redact_postgres_error(exc: BaseException, dsn: str = "") -> str:
        msg = str(exc or "").strip()
        if dsn:
            msg = msg.replace(dsn, redact_db_dsn(dsn))
        msg = re.sub(
            r"(postgres(?:ql)?://)([^:@/\s]+):([^@/\s]+)@",
            r"\1[REDACTED_USER]:[REDACTED_PASSWORD]@",
            msg,
            flags=re.IGNORECASE,
        )
        msg = re.sub(r"(?i)(password|secret|token)\s*[:=]\s*\S+", r"\1=[REDACTED]", msg)
        first_line = msg.splitlines()[0].strip() if msg else ""
        return first_line[:180]

    def _raise_unavailable(self, exc: Exception) -> None:
        detail = self.redact_postgres_error(exc, self._dsn)
        parsed = urlparse(self._dsn)
        for secret_part in (parsed.password, unquote(parsed.password or "")):
            if secret_part and len(secret_part) >= 3:
                detail = detail.replace(secret_part, "[REDACTED]")
        suffix = f": {detail}" if detail else ""
        raise PersistenceUnavailableError(
            f"Unable to connect to PostgreSQL ({type(exc).__name__}){suffix}."
        ) from exc

    def _new_connection(self) -> psycopg.Connection[Any]:
        normalized_dsn = self._normalize_postgres_dsn(self._dsn)
        parsed = urlparse(normalized_dsn)
        host = (parsed.hostname or "").lower()
        # Never pass PgBouncer-rejected startup options (-c statement_timeout=...) in connect();
        # apply statement_timeout safely per transaction via SET LOCAL inside _connection().
        connect_kwargs: Dict[str, Any] = {
            "connect_timeout": self._connect_timeout,
            "autocommit": False,
        }
        # Neon -pooler endpoints route through PgBouncer transaction pooling, where
        # server-side prepared statements can collide across backend sessions.
        if "-pooler" in host:
            connect_kwargs["prepare_threshold"] = None

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                return psycopg.connect(normalized_dsn, **connect_kwargs)
            except psycopg.OperationalError as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.3)
                    continue
                self._raise_unavailable(exc)
            except psycopg.Error as exc:
                self._raise_unavailable(exc)
        if last_exc is not None:  # pragma: no cover - defensive
            self._raise_unavailable(last_exc)
        raise PersistenceUnavailableError("Unable to connect to PostgreSQL.")

    def _is_connection_usable(
        self, conn: Any, *, pooled_at: Optional[float] = None
    ) -> bool:
        if conn is None:
            return False
        if getattr(conn, "closed", False) or getattr(conn, "broken", False):
            return False
        if pooled_at is not None and (time.monotonic() - pooled_at) > self._max_idle_seconds:
            return False
        info = getattr(conn, "info", None)
        tx_status = getattr(info, "transaction_status", None) if info is not None else None
        pq_mod = getattr(psycopg, "pq", None)
        tx_enum = getattr(pq_mod, "TransactionStatus", None) if pq_mod is not None else None
        if tx_enum is not None and tx_status == getattr(tx_enum, "INERROR", None):
            return False
        return True

    def _close_quietly(self, conn: Any) -> None:
        if conn is None:
            return
        try:
            conn.close()
        except Exception:
            pass

    def _begin_statement_timeout_tx(self, conn: Any) -> None:
        # SET LOCAL only applies inside a transaction block; ensure autocommit is off.
        if getattr(conn, "autocommit", False):
            conn.autocommit = False
        with conn.cursor() as _cur:
            _cur.execute(
                f"SET LOCAL statement_timeout = {int(self._statement_timeout_ms)};"
            )

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection[Any]]:
        if self._closed:
            raise PersistenceUnavailableError("Shared store is closed.")
        conn: Optional[psycopg.Connection[Any]] = None
        from_pool = False
        while True:
            try:
                item = self._pool.get_nowait()
            except queue.Empty:
                break
            cand, pooled_at = item if isinstance(item, tuple) else (item, None)
            if self._is_connection_usable(cand, pooled_at=pooled_at):
                conn = cand
                from_pool = True
                break
            self._close_quietly(cand)

        if conn is None:
            conn = self._new_connection()
            from_pool = False

        try:
            self._begin_statement_timeout_tx(conn)
        except (psycopg.OperationalError, psycopg.InterfaceError, OSError) as exc:
            self._close_quietly(conn)
            if not from_pool:
                self._raise_unavailable(exc)
            # Evict stale pooled socket (e.g., Neon scale-to-zero / PgBouncer idle close)
            # and retry once on a fresh connection.
            conn = self._new_connection()
            try:
                self._begin_statement_timeout_tx(conn)
            except (psycopg.Error, OSError) as retry_exc:
                self._close_quietly(conn)
                self._raise_unavailable(retry_exc)
        except (psycopg.Error, OSError) as exc:
            self._close_quietly(conn)
            self._raise_unavailable(exc)

        conn_failed = False
        try:
            yield conn
            conn.commit()
        except (psycopg.Error, OSError) as exc:
            conn_failed = True
            try:
                conn.rollback()
            except Exception:
                pass
            self._raise_unavailable(exc)
        except Exception:
            conn_failed = True
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            if not conn_failed and not self._closed and self._is_connection_usable(conn):
                try:
                    self._pool.put_nowait((conn, time.monotonic()))
                except queue.Full:
                    self._close_quietly(conn)
            else:
                self._close_quietly(conn)

    def ensure_schema(self) -> None:
        """Compatibility alias for WorkspaceStore schema initialization."""
        self.apply_migrations()

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection[Any]]:
        """Yield a pooled dict_row connection for WorkspaceStore SQL queries."""
        from psycopg.rows import dict_row

        with self._connection() as conn:
            prev_row_factory = getattr(conn, "row_factory", None)
            conn.row_factory = dict_row
            try:
                yield conn
            finally:
                try:
                    conn.row_factory = prev_row_factory
                except Exception:
                    pass

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                item = self._pool.get_nowait()
                conn = item[0] if isinstance(item, tuple) else item
                self._close_quietly(conn)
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

    # --- Synced EC2 Pricing Snapshot & Read-Only PostgreSQL Queries ---
    def sync_ec2_pricing_snapshot(
        self, rows: List[Dict[str, Any]], manifest: Dict[str, Any]
    ) -> int:
        if not rows:
            raise ValueError("Cannot sync empty EC2 pricing rows.")
        region = str(manifest.get("region") or "us-east-1").strip()
        pricing_location = str(
            manifest.get("pricing_location") or "US East (N. Virginia)"
        ).strip()
        src_urls = (
            manifest.get("source_urls")
            if isinstance(manifest.get("source_urls"), dict)
            else {}
        )
        quality = (
            manifest.get("quality") if isinstance(manifest.get("quality"), dict) else {}
        )
        offer_url = str(src_urls.get("offer_json") or "")
        spot_available = bool(manifest.get("spot_pricing_available", False))
        spot_note = str(
            manifest.get("spot_pricing_note")
            or "AWS EC2 Spot pricing requires authenticated AWS ec2:DescribeSpotPriceHistory; Spot values are excluded and never invented."
        )
        params = []
        for row in rows:
            raw_res = row.get("Linux_Reserved_Cost_1_Year_Hourly")
            res_val = (
                float(raw_res)
                if raw_res is not None and str(raw_res).strip() != ""
                else None
            )
            params.append(
                (
                    str(row["Instance_Name_Alias"]).strip(),
                    str(row["Instance_Name"]).strip(),
                    float(str(row["Instance_Memory_GiB"]).strip()),
                    int(float(str(row["Number_vCPUs"]).strip())),
                    str(row["Instance_Storage_Type_and_Capacity"]).strip(),
                    str(row["Network_Performance"]).strip(),
                    float(str(row["On_Demand_hourly_price"]).strip()),
                    res_val,
                    region,
                    pricing_location,
                    "Linux",
                    "USD",
                    True,
                )
            )
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM ec2_pricing_records;")
                cur.executemany(
                    """
                    INSERT INTO ec2_pricing_records (
                        instance_name_alias,
                        instance_name,
                        instance_memory_gib,
                        number_vcpus,
                        instance_storage_type_and_capacity,
                        network_performance,
                        on_demand_hourly_price,
                        linux_reserved_cost_1_year_hourly,
                        region,
                        pricing_location,
                        operating_system,
                        currency,
                        is_active
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    params,
                )
                cur.execute(
                    """
                    INSERT INTO ec2_pricing_metadata (
                        dataset_key,
                        source_publisher,
                        source_name,
                        offer_url,
                        offer_version,
                        publication_or_effective_date,
                        fetch_timestamp,
                        activated_at,
                        region,
                        pricing_location,
                        currency,
                        checksum,
                        record_count,
                        missing_reserved_count,
                        unpopulated_spot_count,
                        spot_pricing_available,
                        spot_status_note,
                        validation_status,
                        license_terms,
                        updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (dataset_key) DO UPDATE SET
                        source_publisher = EXCLUDED.source_publisher,
                        source_name = EXCLUDED.source_name,
                        offer_url = EXCLUDED.offer_url,
                        offer_version = EXCLUDED.offer_version,
                        publication_or_effective_date = EXCLUDED.publication_or_effective_date,
                        fetch_timestamp = EXCLUDED.fetch_timestamp,
                        activated_at = EXCLUDED.activated_at,
                        region = EXCLUDED.region,
                        pricing_location = EXCLUDED.pricing_location,
                        currency = EXCLUDED.currency,
                        checksum = EXCLUDED.checksum,
                        record_count = EXCLUDED.record_count,
                        missing_reserved_count = EXCLUDED.missing_reserved_count,
                        unpopulated_spot_count = EXCLUDED.unpopulated_spot_count,
                        spot_pricing_available = EXCLUDED.spot_pricing_available,
                        spot_status_note = EXCLUDED.spot_status_note,
                        validation_status = EXCLUDED.validation_status,
                        license_terms = EXCLUDED.license_terms,
                        updated_at = NOW();
                    """,
                    (
                        "active",
                        str(manifest.get("source_publisher") or "Amazon Web Services"),
                        str(manifest.get("source_name") or "AWS Price List Bulk API - AmazonEC2"),
                        offer_url,
                        str(manifest.get("offer_version") or "UNKNOWN"),
                        str(manifest.get("publication_or_effective_date") or "UNKNOWN"),
                        str(manifest.get("fetch_timestamp") or "UNKNOWN"),
                        str(manifest.get("activated_at") or manifest.get("fetch_timestamp") or "UNKNOWN"),
                        region,
                        pricing_location,
                        "USD",
                        str(manifest.get("checksum") or ""),
                        len(params),
                        int(quality.get("missing_reserved_count") or 0),
                        int(quality.get("unpopulated_spot_count") or len(params)),
                        spot_available,
                        spot_note,
                        str(manifest.get("validation_status") or "VALID_WITH_WARNINGS"),
                        str(
                            manifest.get("license_terms")
                            or "AWS Price List Bulk API public pricing terms (Amazon Web Services)"
                        ),
                    ),
                )
        return len(params)

    def get_active_ec2_pricing_metadata(self) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT source_publisher, source_name, offer_url, offer_version,
                           publication_or_effective_date, fetch_timestamp, activated_at,
                           region, pricing_location, currency, checksum, record_count,
                           missing_reserved_count, unpopulated_spot_count,
                           spot_pricing_available, spot_status_note, validation_status,
                           license_terms
                    FROM ec2_pricing_metadata
                    WHERE dataset_key = 'active'
                    LIMIT 1;
                    """
                )
                row = cur.fetchone()
        if row is None:
            return None
        return {
            "schema_version": "1.0.0",
            "source_publisher": row[0],
            "source_name": row[1],
            "source_urls": {"offer_json": row[2]},
            "offer_version": row[3],
            "publication_or_effective_date": row[4],
            "fetch_timestamp": row[5],
            "activated_at": row[6],
            "region": row[7],
            "pricing_location": row[8],
            "currency": row[9],
            "checksum": row[10],
            "record_count": int(row[11]),
            "quality": {
                "missing_reserved_count": int(row[12]),
                "unpopulated_spot_count": int(row[13]),
                "duplicate_count": 0,
            },
            "spot_pricing_available": bool(row[14]),
            "spot_pricing_note": row[15],
            "validation_status": row[16],
            "license_terms": row[17],
            "storage_backend": "POSTGRESQL",
        }

    def execute_readonly_ec2_sql(
        self, sql: str, max_rows: int = 100
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Execute an AthenaGuard-validated SELECT strictly inside a read-only PostgreSQL transaction."""
        limit = max(1, min(int(max_rows), 100))
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY;")
                cur.execute(sql)
                cols = [desc.name for desc in (cur.description or [])]
                fetched = cur.fetchmany(limit + 1)
        truncated = len(fetched) > limit
        rows = [dict(zip(cols, row)) for row in fetched[:limit]]
        return rows, truncated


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
