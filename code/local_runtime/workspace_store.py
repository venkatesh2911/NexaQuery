"""Multi-user workspace, conversation, document, DB-connection, and settings store.

Supports both:
- Local SQLite persistence (default `.nexaquery_workspace.db` in project root or
  `NEXAQUERY_WORKSPACE_DB_PATH`).
- Shared PostgreSQL persistence via `PostgresSharedStore` (Migration v2 schema).

Every workspace, conversation, message, document, and DB connection enforces
strict server-side `owner_user_id` isolation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

try:
    from auth import AuthConfigError, get_session_secret_from_env
except ImportError:  # pragma: no cover
    from code.local_runtime.auth import AuthConfigError, get_session_secret_from_env  # type: ignore

try:
    from shared_store import PostgresSharedStore, create_shared_store_from_env
except ImportError:  # pragma: no cover
    from code.local_runtime.shared_store import (  # type: ignore
        PostgresSharedStore,
        create_shared_store_from_env,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKSPACE_DB_PATH = PROJECT_ROOT / ".nexaquery_workspace.db"
DEFAULT_WORKSPACE_NAME = "Default EC2 & Research Workspace"

DEFAULT_USER_SETTINGS: Dict[str, Any] = {
    "preferred_provider": "",  # "" (runtime env default) | auto | extractive | ollama
    "preferred_model": "qwen3.5:0.8b",
    "enable_nli": True,
    "temperature": 0.2,
    "max_history_turns": 6,
    "stream_responses": True,
}


class WorkspaceAccessError(PermissionError):
    """Raised when a user attempts to access or mutate another user's resource."""


class WorkspaceValidationError(ValueError):
    """Raised when workspace, conversation, or settings input is invalid."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _json_loads(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw))
    except (ValueError, TypeError):
        return default


def _derive_encryption_key(secret: Optional[str] = None) -> bytes:
    """Derive a 32-byte AES-256-GCM key from the configured session secret."""
    raw_secret = (secret or "").strip()
    if not raw_secret:
        try:
            raw_secret = (get_session_secret_from_env() or "").strip()
        except AuthConfigError:
            raw_secret = ""
    if not raw_secret:
        # Local development fallback when auth/secret is disabled; protected/cloud mode
        # always configures NEXAQUERY_SESSION_SECRET.
        raw_secret = "nexaquery-local-dev-workspace-key"
    return hashlib.sha256(f"nexaquery-ws-enc-v1:{raw_secret}".encode("utf-8")).digest()


def encrypt_dsn(dsn: str, secret: Optional[str] = None) -> str:
    """Encrypt a database connection string with AES-256-GCM."""
    if not dsn or not isinstance(dsn, str):
        raise WorkspaceValidationError("Connection string cannot be empty.")
    key = _derive_encryption_key(secret)
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, dsn.encode("utf-8"), b"nexaquery-db-dsn-v1")
    return "v1:" + base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")


def decrypt_dsn(token: str, secret: Optional[str] = None) -> str:
    """Decrypt an AES-256-GCM encrypted database connection string."""
    if not token or not isinstance(token, str) or not token.startswith("v1:"):
        raise WorkspaceValidationError("Invalid encrypted connection token.")
    try:
        blob = base64.urlsafe_b64decode(token[3:].encode("ascii"))
        nonce, ciphertext = blob[:12], blob[12:]
        key = _derive_encryption_key(secret)
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, b"nexaquery-db-dsn-v1")
        return plaintext.decode("utf-8")
    except Exception as exc:
        raise WorkspaceAccessError(
            "Unable to decrypt stored database connection with the active session key."
        ) from exc


class WorkspaceStore:
    """Persistent multi-user workspace and conversation store (SQLite or Postgres)."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        postgres_store: Optional[PostgresSharedStore] = None,
    ) -> None:
        self._pg: Optional[PostgresSharedStore] = postgres_store
        if self._pg is None and db_path is None:
            # Prefer PostgresSharedStore if DATABASE_URL / shared store is active
            env_store = create_shared_store_from_env()
            if env_store is not None:
                self._pg = env_store

        if db_path is not None:
            self.db_path = Path(db_path)
        else:
            env_path = os.getenv("NEXAQUERY_WORKSPACE_DB_PATH", "").strip()
            self.db_path = Path(env_path) if env_path else DEFAULT_WORKSPACE_DB_PATH

        self._lock = threading.Lock()
        if self._pg is not None:
            self._pg.ensure_schema()
        else:
            self._ensure_sqlite_schema()

    @property
    def backend_name(self) -> str:
        return "postgres" if self._pg is not None else "sqlite"

    def close(self) -> None:
        """Close shared PostgreSQL persistence resources owned by this workspace store."""
        if self._pg is not None:
            close = getattr(self._pg, "close", None)
            if callable(close):
                close()

    @contextmanager
    def _sqlite_conn(self) -> Iterable[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_sqlite_schema(self) -> None:
        with self._lock, self._sqlite_conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ws_owner ON workspaces (owner_user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_conv_ws_owner ON conversations (workspace_id, owner_user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    route TEXT NOT NULL DEFAULT '',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    sql_executed TEXT NOT NULL DEFAULT '',
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_msg_conv_created ON conversation_messages (conversation_id, created_at ASC);

                CREATE TABLE IF NOT EXISTS user_settings (
                    user_id TEXT PRIMARY KEY,
                    settings_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workspace_documents (
                    doc_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'indexed',
                    storage_backend TEXT NOT NULL DEFAULT 'database',
                    storage_object_key TEXT NOT NULL DEFAULT '',
                    processing_status TEXT NOT NULL DEFAULT 'indexed',
                    indexing_status TEXT NOT NULL DEFAULT 'indexed',
                    error_details TEXT NOT NULL DEFAULT '',
                    raw_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_ws_docs_ws ON workspace_documents (workspace_id, owner_user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS workspace_doc_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (doc_id) REFERENCES workspace_documents(doc_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_ws_chunks_ws ON workspace_doc_chunks (workspace_id, doc_id, chunk_index ASC);

                CREATE TABLE IF NOT EXISTS workspace_db_connections (
                    conn_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    db_type TEXT NOT NULL,
                    encrypted_dsn TEXT NOT NULL,
                    allowed_tables_json TEXT NOT NULL DEFAULT '[]',
                    allowed_columns_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_ws_db_ws ON workspace_db_connections (workspace_id, owner_user_id);
                """
            )
            document_columns = {
                row["name"]: row
                for row in conn.execute("PRAGMA table_info(workspace_documents)").fetchall()
            }
            for column_name, column_def in (
                ("storage_backend", "TEXT NOT NULL DEFAULT 'database'"),
                ("storage_object_key", "TEXT NOT NULL DEFAULT ''"),
                ("processing_status", "TEXT NOT NULL DEFAULT 'indexed'"),
                ("indexing_status", "TEXT NOT NULL DEFAULT 'indexed'"),
                ("error_details", "TEXT NOT NULL DEFAULT ''"),
            ):
                if column_name not in document_columns:
                    conn.execute(
                        f"ALTER TABLE workspace_documents ADD COLUMN {column_name} {column_def}"
                    )

    @staticmethod
    def _require_user_id(user_id: str) -> str:
        uid = (user_id or "").strip()
        if not uid:
            raise WorkspaceAccessError("Authenticated user ID is required.")
        return uid

    # ------------------------------------------------------------------
    # Workspaces
    # ------------------------------------------------------------------

    def ensure_default_workspace(self, user_id: str) -> Dict[str, Any]:
        uid = self._require_user_id(user_id)
        existing = self.list_workspaces(uid)
        if existing:
            return existing[0]
        return self.create_workspace(
            uid,
            name=DEFAULT_WORKSPACE_NAME,
            description="Default workspace with built-in EC2 sample knowledge base and pricing dataset.",
        )

    def create_workspace(
        self, user_id: str, name: str, description: str = ""
    ) -> Dict[str, Any]:
        uid = self._require_user_id(user_id)
        clean_name = (name or "").strip()
        if not clean_name or len(clean_name) > 100:
            raise WorkspaceValidationError("Workspace name must be 1 to 100 characters.")
        clean_desc = (description or "").strip()[:500]
        ws_id = _new_id("ws")
        now = _utc_now_iso()

        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    """
                    INSERT INTO workspaces (workspace_id, owner_user_id, name, description, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (ws_id, uid, clean_name, clean_desc, now, now),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO workspaces (workspace_id, owner_user_id, name, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (ws_id, uid, clean_name, clean_desc, now, now),
                )
        return {
            "workspace_id": ws_id,
            "owner_user_id": uid,
            "name": clean_name,
            "description": clean_desc,
            "created_at": now,
            "updated_at": now,
        }

    def list_workspaces(self, user_id: str) -> List[Dict[str, Any]]:
        uid = self._require_user_id(user_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                rows = conn.execute(
                    """
                    SELECT workspace_id, owner_user_id, name, description, created_at, updated_at
                    FROM workspaces WHERE owner_user_id = %s
                    ORDER BY updated_at DESC
                    """,
                    (uid,),
                ).fetchall()
            return [
                {
                    "workspace_id": r["workspace_id"],
                    "owner_user_id": r["owner_user_id"],
                    "name": r["name"],
                    "description": r["description"],
                    "created_at": str(r["created_at"]),
                    "updated_at": str(r["updated_at"]),
                }
                for r in rows
            ]
        with self._lock, self._sqlite_conn() as conn:
            rows = conn.execute(
                """
                SELECT workspace_id, owner_user_id, name, description, created_at, updated_at
                FROM workspaces WHERE owner_user_id = ?
                ORDER BY updated_at DESC
                """,
                (uid,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_workspace(self, user_id: str, workspace_id: str) -> Dict[str, Any]:
        uid = self._require_user_id(user_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                row = conn.execute(
                    "SELECT workspace_id, owner_user_id, name, description, created_at, updated_at FROM workspaces WHERE workspace_id = %s",
                    (workspace_id,),
                ).fetchone()
        else:
            with self._lock, self._sqlite_conn() as conn:
                row = conn.execute(
                    "SELECT workspace_id, owner_user_id, name, description, created_at, updated_at FROM workspaces WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()
        if not row:
            raise WorkspaceAccessError("Workspace not found.")
        data = dict(row)
        if data["owner_user_id"] != uid:
            raise WorkspaceAccessError("Access denied to workspace.")
        data["created_at"] = str(data["created_at"])
        data["updated_at"] = str(data["updated_at"])
        return data

    def rename_workspace(
        self, user_id: str, workspace_id: str, new_name: str
    ) -> Dict[str, Any]:
        ws = self.get_workspace(user_id, workspace_id)
        clean_name = (new_name or "").strip()
        if not clean_name or len(clean_name) > 100:
            raise WorkspaceValidationError("Workspace name must be 1 to 100 characters.")
        now = _utc_now_iso()
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    "UPDATE workspaces SET name = %s, updated_at = %s WHERE workspace_id = %s AND owner_user_id = %s",
                    (clean_name, now, workspace_id, user_id),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    "UPDATE workspaces SET name = ?, updated_at = ? WHERE workspace_id = ? AND owner_user_id = ?",
                    (clean_name, now, workspace_id, user_id),
                )
        ws["name"] = clean_name
        ws["updated_at"] = now
        return ws

    def delete_workspace(self, user_id: str, workspace_id: str) -> bool:
        self.get_workspace(user_id, workspace_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                cur = conn.execute(
                    "DELETE FROM workspaces WHERE workspace_id = %s AND owner_user_id = %s",
                    (workspace_id, user_id),
                )
                return cur.rowcount > 0
        with self._lock, self._sqlite_conn() as conn:
            cur = conn.execute(
                "DELETE FROM workspaces WHERE workspace_id = ? AND owner_user_id = ?",
                (workspace_id, user_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------

    def create_conversation(
        self, user_id: str, workspace_id: str, title: str = "New Chat"
    ) -> Dict[str, Any]:
        self.get_workspace(user_id, workspace_id)
        clean_title = (title or "New Chat").strip()[:120] or "New Chat"
        conv_id = _new_id("conv")
        now = _utc_now_iso()
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    """
                    INSERT INTO conversations (conversation_id, workspace_id, owner_user_id, title, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (conv_id, workspace_id, user_id, clean_title, now, now),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO conversations (conversation_id, workspace_id, owner_user_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (conv_id, workspace_id, user_id, clean_title, now, now),
                )
        return {
            "conversation_id": conv_id,
            "workspace_id": workspace_id,
            "owner_user_id": user_id,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
        }

    def get_conversation(self, user_id: str, conversation_id: str) -> Dict[str, Any]:
        uid = self._require_user_id(user_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                row = conn.execute(
                    "SELECT conversation_id, workspace_id, owner_user_id, title, created_at, updated_at FROM conversations WHERE conversation_id = %s",
                    (conversation_id,),
                ).fetchone()
        else:
            with self._lock, self._sqlite_conn() as conn:
                row = conn.execute(
                    "SELECT conversation_id, workspace_id, owner_user_id, title, created_at, updated_at FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
        if not row:
            raise WorkspaceAccessError("Conversation not found.")
        data = dict(row)
        if data["owner_user_id"] != uid:
            raise WorkspaceAccessError("Access denied to conversation.")
        data["created_at"] = str(data["created_at"])
        data["updated_at"] = str(data["updated_at"])
        return data

    def list_conversations(
        self, user_id: str, workspace_id: str, search_query: str = ""
    ) -> List[Dict[str, Any]]:
        self.get_workspace(user_id, workspace_id)
        q = (search_query or "").strip().lower()
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                if q:
                    rows = conn.execute(
                        """
                        SELECT DISTINCT c.conversation_id, c.workspace_id, c.owner_user_id, c.title, c.created_at, c.updated_at
                        FROM conversations c
                        LEFT JOIN conversation_messages m ON m.conversation_id = c.conversation_id
                        WHERE c.workspace_id = %s AND c.owner_user_id = %s
                          AND (LOWER(c.title) LIKE %s OR LOWER(COALESCE(m.content, '')) LIKE %s)
                        ORDER BY c.updated_at DESC
                        """,
                        (workspace_id, user_id, f"%{q}%", f"%{q}%"),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT conversation_id, workspace_id, owner_user_id, title, created_at, updated_at
                        FROM conversations
                        WHERE workspace_id = %s AND owner_user_id = %s
                        ORDER BY updated_at DESC
                        """,
                        (workspace_id, user_id),
                    ).fetchall()
            return [
                {
                    "conversation_id": r["conversation_id"],
                    "workspace_id": r["workspace_id"],
                    "owner_user_id": r["owner_user_id"],
                    "title": r["title"],
                    "created_at": str(r["created_at"]),
                    "updated_at": str(r["updated_at"]),
                }
                for r in rows
            ]

        with self._lock, self._sqlite_conn() as conn:
            if q:
                rows = conn.execute(
                    """
                    SELECT DISTINCT c.conversation_id, c.workspace_id, c.owner_user_id, c.title, c.created_at, c.updated_at
                    FROM conversations c
                    LEFT JOIN conversation_messages m ON m.conversation_id = c.conversation_id
                    WHERE c.workspace_id = ? AND c.owner_user_id = ?
                      AND (LOWER(c.title) LIKE ? OR LOWER(COALESCE(m.content, '')) LIKE ?)
                    ORDER BY c.updated_at DESC
                    """,
                    (workspace_id, user_id, f"%{q}%", f"%{q}%"),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT conversation_id, workspace_id, owner_user_id, title, created_at, updated_at
                    FROM conversations
                    WHERE workspace_id = ? AND owner_user_id = ?
                    ORDER BY updated_at DESC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
        return [dict(r) for r in rows]

    def rename_conversation(
        self, user_id: str, conversation_id: str, new_title: str
    ) -> Dict[str, Any]:
        conv = self.get_conversation(user_id, conversation_id)
        clean_title = (new_title or "").strip()[:120]
        if not clean_title:
            raise WorkspaceValidationError("Conversation title cannot be empty.")
        now = _utc_now_iso()
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    "UPDATE conversations SET title = %s, updated_at = %s WHERE conversation_id = %s AND owner_user_id = %s",
                    (clean_title, now, conversation_id, user_id),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ? AND owner_user_id = ?",
                    (clean_title, now, conversation_id, user_id),
                )
        conv["title"] = clean_title
        conv["updated_at"] = now
        return conv

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        self.get_conversation(user_id, conversation_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                cur = conn.execute(
                    "DELETE FROM conversations WHERE conversation_id = %s AND owner_user_id = %s",
                    (conversation_id, user_id),
                )
                return cur.rowcount > 0
        with self._lock, self._sqlite_conn() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ? AND owner_user_id = ?",
                (conversation_id, user_id),
            )
            return cur.rowcount > 0

    def append_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        *,
        route: str = "",
        citations: Optional[List[Any]] = None,
        sql_executed: str = "",
        verification: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        conv = self.get_conversation(user_id, conversation_id)
        clean_role = (role or "").strip().lower()
        if clean_role not in {"user", "assistant", "system"}:
            raise WorkspaceValidationError("Message role must be user, assistant, or system.")
        msg_id = _new_id("msg")
        now = _utc_now_iso()
        cit_json = _json_dumps(citations or [])
        ver_json = _json_dumps(verification or {})

        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    """
                    INSERT INTO conversation_messages (
                        message_id, conversation_id, workspace_id, owner_user_id,
                        role, content, route, citations_json, sql_executed, verification_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s)
                    """,
                    (
                        msg_id,
                        conversation_id,
                        conv["workspace_id"],
                        user_id,
                        clean_role,
                        content,
                        route,
                        cit_json,
                        sql_executed,
                        ver_json,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = %s WHERE conversation_id = %s",
                    (now, conversation_id),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO conversation_messages (
                        message_id, conversation_id, workspace_id, owner_user_id,
                        role, content, route, citations_json, sql_executed, verification_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        msg_id,
                        conversation_id,
                        conv["workspace_id"],
                        user_id,
                        clean_role,
                        content,
                        route,
                        cit_json,
                        sql_executed,
                        ver_json,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                    (now, conversation_id),
                )
        return {
            "message_id": msg_id,
            "conversation_id": conversation_id,
            "workspace_id": conv["workspace_id"],
            "owner_user_id": user_id,
            "role": clean_role,
            "content": content,
            "route": route,
            "citations": citations or [],
            "sql_executed": sql_executed,
            "verification": verification or {},
            "created_at": now,
        }

    def list_messages(
        self, user_id: str, conversation_id: str, limit: int = 200
    ) -> List[Dict[str, Any]]:
        self.get_conversation(user_id, conversation_id)
        safe_limit = max(1, min(int(limit), 500))
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                rows = conn.execute(
                    """
                    SELECT message_id, conversation_id, workspace_id, owner_user_id,
                           role, content, route, citations_json, sql_executed, verification_json, created_at
                    FROM conversation_messages
                    WHERE conversation_id = %s AND owner_user_id = %s
                    ORDER BY created_at ASC
                    LIMIT %s
                    """,
                    (conversation_id, user_id, safe_limit),
                ).fetchall()
        else:
            with self._lock, self._sqlite_conn() as conn:
                rows = conn.execute(
                    """
                    SELECT message_id, conversation_id, workspace_id, owner_user_id,
                           role, content, route, citations_json, sql_executed, verification_json, created_at
                    FROM conversation_messages
                    WHERE conversation_id = ? AND owner_user_id = ?
                    ORDER BY created_at ASC
                    LIMIT ?
                    """,
                    (conversation_id, user_id, safe_limit),
                ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            results.append(
                {
                    "message_id": d["message_id"],
                    "conversation_id": d["conversation_id"],
                    "workspace_id": d["workspace_id"],
                    "owner_user_id": d["owner_user_id"],
                    "role": d["role"],
                    "content": d["content"],
                    "route": d["route"],
                    "citations": _json_loads(d.get("citations_json"), []),
                    "sql_executed": d["sql_executed"],
                    "verification": _json_loads(d.get("verification_json"), {}),
                    "created_at": str(d["created_at"]),
                }
            )
        return results

    # ------------------------------------------------------------------
    # User Settings
    # ------------------------------------------------------------------

    def get_user_settings(self, user_id: str) -> Dict[str, Any]:
        uid = self._require_user_id(user_id)
        merged = dict(DEFAULT_USER_SETTINGS)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                row = conn.execute(
                    "SELECT settings_json FROM user_settings WHERE user_id = %s",
                    (uid,),
                ).fetchone()
        else:
            with self._lock, self._sqlite_conn() as conn:
                row = conn.execute(
                    "SELECT settings_json FROM user_settings WHERE user_id = ?",
                    (uid,),
                ).fetchone()
        if row:
            stored = _json_loads(row["settings_json"], {})
            if isinstance(stored, dict):
                merged.update(stored)
        return merged

    def update_user_settings(
        self, user_id: str, updates: Dict[str, Any]
    ) -> Dict[str, Any]:
        uid = self._require_user_id(user_id)
        current = self.get_user_settings(uid)
        for key in (
            "preferred_provider",
            "preferred_model",
            "enable_nli",
            "temperature",
            "max_history_turns",
            "stream_responses",
        ):
            if key in updates:
                current[key] = updates[key]
        if current.get("preferred_provider") not in {"", "auto", "extractive", "ollama", "cloud_openai_compatible"}:
            raise WorkspaceValidationError("Invalid preferred_provider.")
        temp = float(current.get("temperature", 0.2))
        current["temperature"] = max(0.0, min(temp, 1.0))
        current["max_history_turns"] = max(1, min(int(current.get("max_history_turns", 6)), 20))
        current["enable_nli"] = bool(current.get("enable_nli", True))
        current["stream_responses"] = bool(current.get("stream_responses", True))

        now = _utc_now_iso()
        payload = _json_dumps(current)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    """
                    INSERT INTO user_settings (user_id, settings_json, updated_at)
                    VALUES (%s, %s::jsonb, %s)
                    ON CONFLICT (user_id) DO UPDATE SET settings_json = EXCLUDED.settings_json, updated_at = EXCLUDED.updated_at
                    """,
                    (uid, payload, now),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO user_settings (user_id, settings_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT (user_id) DO UPDATE SET settings_json = excluded.settings_json, updated_at = excluded.updated_at
                    """,
                    (uid, payload, now),
                )
        return current

    # ------------------------------------------------------------------
    # Workspace Documents & Chunks
    # ------------------------------------------------------------------

    def find_document_by_sha256(
        self, user_id: str, workspace_id: str, sha256: str
    ) -> Optional[Dict[str, Any]]:
        self.get_workspace(user_id, workspace_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                row = conn.execute(
                    """
                    SELECT doc_id, workspace_id, owner_user_id, filename, file_type, sha256, size_bytes, chunk_count,
                           status, storage_backend, storage_object_key, processing_status, indexing_status, error_details, created_at
                    FROM workspace_documents
                    WHERE workspace_id = %s AND owner_user_id = %s AND sha256 = %s
                    LIMIT 1
                    """,
                    (workspace_id, user_id, sha256),
                ).fetchone()
        else:
            with self._lock, self._sqlite_conn() as conn:
                row = conn.execute(
                    """
                    SELECT doc_id, workspace_id, owner_user_id, filename, file_type, sha256, size_bytes, chunk_count,
                           status, storage_backend, storage_object_key, processing_status, indexing_status, error_details, created_at
                    FROM workspace_documents
                    WHERE workspace_id = ? AND owner_user_id = ? AND sha256 = ?
                    LIMIT 1
                    """,
                    (workspace_id, user_id, sha256),
                ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["created_at"] = str(d["created_at"])
        return d

    def save_document_and_chunks(
        self,
        user_id: str,
        workspace_id: str,
        *,
        filename: str,
        file_type: str,
        sha256: str,
        size_bytes: int,
        raw_text: str,
        chunks: List[Dict[str, Any]],
        doc_id: Optional[str] = None,
        storage_backend: str = "database",
        storage_object_key: str = "",
        processing_status: str = "indexed",
        indexing_status: str = "indexed",
        error_details: str = "",
    ) -> Dict[str, Any]:
        self.get_workspace(user_id, workspace_id)
        target_doc_id = doc_id or _new_id("doc")
        now = _utc_now_iso()

        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    """
                    INSERT INTO workspace_documents (
                        doc_id, workspace_id, owner_user_id, filename, file_type,
                            sha256, size_bytes, chunk_count, status,
                            storage_backend, storage_object_key, processing_status,
                            indexing_status, error_details, raw_text, created_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'indexed', %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        chunk_count = EXCLUDED.chunk_count,
                        status = 'indexed',
                            storage_backend = EXCLUDED.storage_backend,
                            storage_object_key = EXCLUDED.storage_object_key,
                            processing_status = EXCLUDED.processing_status,
                            indexing_status = EXCLUDED.indexing_status,
                            error_details = EXCLUDED.error_details,
                        raw_text = EXCLUDED.raw_text
                    """,
                    (
                        target_doc_id,
                        workspace_id,
                        user_id,
                        filename,
                        file_type,
                        sha256,
                        int(size_bytes),
                        len(chunks),
                        storage_backend,
                        storage_object_key,
                        processing_status,
                        indexing_status,
                        error_details,
                        raw_text,
                        now,
                    ),
                )
                conn.execute(
                    "DELETE FROM workspace_doc_chunks WHERE doc_id = %s AND workspace_id = %s",
                    (target_doc_id, workspace_id),
                )
                for idx, chunk in enumerate(chunks):
                    conn.execute(
                        """
                        INSERT INTO workspace_doc_chunks (
                            chunk_id, doc_id, workspace_id, owner_user_id, chunk_index, text, metadata_json
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                        """,
                        (
                            chunk.get("chunk_id") or f"{target_doc_id}-c{idx}",
                            target_doc_id,
                            workspace_id,
                            user_id,
                            idx,
                            chunk["text"],
                            _json_dumps(chunk.get("metadata") or {}),
                        ),
                    )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO workspace_documents (
                        doc_id, workspace_id, owner_user_id, filename, file_type,
                        sha256, size_bytes, chunk_count, status,
                        storage_backend, storage_object_key, processing_status,
                        indexing_status, error_details, raw_text, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'indexed', ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        chunk_count = excluded.chunk_count,
                        status = 'indexed',
                        storage_backend = excluded.storage_backend,
                        storage_object_key = excluded.storage_object_key,
                        processing_status = excluded.processing_status,
                        indexing_status = excluded.indexing_status,
                        error_details = excluded.error_details,
                        raw_text = excluded.raw_text
                    """,
                    (
                        target_doc_id,
                        workspace_id,
                        user_id,
                        filename,
                        file_type,
                        sha256,
                        int(size_bytes),
                        len(chunks),
                        storage_backend,
                        storage_object_key,
                        processing_status,
                        indexing_status,
                        error_details,
                        raw_text,
                        now,
                    ),
                )
                conn.execute(
                    "DELETE FROM workspace_doc_chunks WHERE doc_id = ? AND workspace_id = ?",
                    (target_doc_id, workspace_id),
                )
                for idx, chunk in enumerate(chunks):
                    conn.execute(
                        """
                        INSERT INTO workspace_doc_chunks (
                            chunk_id, doc_id, workspace_id, owner_user_id, chunk_index, text, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.get("chunk_id") or f"{target_doc_id}-c{idx}",
                            target_doc_id,
                            workspace_id,
                            user_id,
                            idx,
                            chunk["text"],
                            _json_dumps(chunk.get("metadata") or {}),
                        ),
                    )
        return {
            "doc_id": target_doc_id,
            "workspace_id": workspace_id,
            "owner_user_id": user_id,
            "filename": filename,
            "file_type": file_type,
            "sha256": sha256,
            "size_bytes": int(size_bytes),
            "chunk_count": len(chunks),
            "status": "indexed",
            "storage_backend": storage_backend,
            "storage_object_key": storage_object_key,
            "processing_status": processing_status,
            "indexing_status": indexing_status,
            "error_details": error_details,
            "created_at": now,
        }

    def list_documents(self, user_id: str, workspace_id: str) -> List[Dict[str, Any]]:
        self.get_workspace(user_id, workspace_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                rows = conn.execute(
                    """
                    SELECT doc_id, workspace_id, owner_user_id, filename, file_type, sha256, size_bytes, chunk_count, status, created_at
                    FROM workspace_documents
                    WHERE workspace_id = %s AND owner_user_id = %s
                    ORDER BY created_at DESC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
        else:
            with self._lock, self._sqlite_conn() as conn:
                rows = conn.execute(
                    """
                    SELECT doc_id, workspace_id, owner_user_id, filename, file_type, sha256, size_bytes, chunk_count, status, created_at
                    FROM workspace_documents
                    WHERE workspace_id = ? AND owner_user_id = ?
                    ORDER BY created_at DESC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = str(d["created_at"])
            out.append(d)
        return out

    def get_document_with_text(
        self, user_id: str, workspace_id: str, doc_id: str
    ) -> Dict[str, Any]:
        self.get_workspace(user_id, workspace_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                row = conn.execute(
                    """
                    SELECT doc_id, workspace_id, owner_user_id, filename, file_type, sha256, size_bytes, chunk_count,
                           status, storage_backend, storage_object_key, processing_status, indexing_status, error_details,
                           raw_text, created_at
                    FROM workspace_documents
                    WHERE doc_id = %s AND workspace_id = %s
                    """,
                    (doc_id, workspace_id),
                ).fetchone()
        else:
            with self._lock, self._sqlite_conn() as conn:
                row = conn.execute(
                    """
                    SELECT doc_id, workspace_id, owner_user_id, filename, file_type, sha256, size_bytes, chunk_count,
                           status, storage_backend, storage_object_key, processing_status, indexing_status, error_details,
                           raw_text, created_at
                    FROM workspace_documents
                    WHERE doc_id = ? AND workspace_id = ?
                    """,
                    (doc_id, workspace_id),
                ).fetchone()
        if not row:
            raise WorkspaceAccessError("Document not found.")
        d = dict(row)
        if d["owner_user_id"] != user_id:
            raise WorkspaceAccessError("Access denied to document.")
        d["created_at"] = str(d["created_at"])
        return d

    def update_document_storage_metadata(
        self,
        user_id: str,
        workspace_id: str,
        doc_id: str,
        *,
        storage_backend: str,
        storage_object_key: str,
        processing_status: str = "indexed",
        indexing_status: str = "indexed",
        error_details: str = "",
    ) -> bool:
        """Update persisted object-storage and processing metadata for an owned document."""
        self.get_document_with_text(user_id, workspace_id, doc_id)
        if self._pg is not None:
            with self._pg._connect() as conn:
                cur = conn.execute(
                    """
                    UPDATE workspace_documents
                    SET storage_backend = %s,
                        storage_object_key = %s,
                        processing_status = %s,
                        indexing_status = %s,
                        error_details = %s,
                        status = %s
                    WHERE doc_id = %s AND workspace_id = %s AND owner_user_id = %s
                    """,
                    (
                        storage_backend,
                        storage_object_key,
                        processing_status,
                        indexing_status,
                        error_details,
                        processing_status,
                        doc_id,
                        workspace_id,
                        user_id,
                    ),
                )
                return cur.rowcount > 0
        with self._lock, self._sqlite_conn() as conn:
            cur = conn.execute(
                """
                UPDATE workspace_documents
                SET storage_backend = ?, storage_object_key = ?, processing_status = ?,
                    indexing_status = ?, error_details = ?, status = ?
                WHERE doc_id = ? AND workspace_id = ? AND owner_user_id = ?
                """,
                (
                    storage_backend,
                    storage_object_key,
                    processing_status,
                    indexing_status,
                    error_details,
                    processing_status,
                    doc_id,
                    workspace_id,
                    user_id,
                ),
            )
            return cur.rowcount > 0

    def delete_document(
        self, user_id: str, workspace_id: str, doc_id: str
    ) -> bool:
        self.get_document_with_text(user_id, workspace_id, doc_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                cur = conn.execute(
                    "DELETE FROM workspace_documents WHERE doc_id = %s AND workspace_id = %s AND owner_user_id = %s",
                    (doc_id, workspace_id, user_id),
                )
                return cur.rowcount > 0
        with self._lock, self._sqlite_conn() as conn:
            cur = conn.execute(
                "DELETE FROM workspace_documents WHERE doc_id = ? AND workspace_id = ? AND owner_user_id = ?",
                (doc_id, workspace_id, user_id),
            )
            return cur.rowcount > 0

    def list_workspace_chunks(
        self, user_id: str, workspace_id: str
    ) -> List[Dict[str, Any]]:
        self.get_workspace(user_id, workspace_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.doc_id, c.workspace_id, c.chunk_index, c.text, c.metadata_json,
                           d.filename, d.file_type
                    FROM workspace_doc_chunks c
                    JOIN workspace_documents d ON d.doc_id = c.doc_id
                    WHERE c.workspace_id = %s AND c.owner_user_id = %s
                    ORDER BY d.created_at DESC, c.chunk_index ASC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
        else:
            with self._lock, self._sqlite_conn() as conn:
                rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.doc_id, c.workspace_id, c.chunk_index, c.text, c.metadata_json,
                           d.filename, d.file_type
                    FROM workspace_doc_chunks c
                    JOIN workspace_documents d ON d.doc_id = c.doc_id
                    WHERE c.workspace_id = ? AND c.owner_user_id = ?
                    ORDER BY d.created_at DESC, c.chunk_index ASC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = _json_loads(d.pop("metadata_json", "{}"), {})
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Workspace DB Connections
    # ------------------------------------------------------------------

    def save_db_connection(
        self,
        user_id: str,
        workspace_id: str,
        *,
        name: str,
        db_type: str,
        dsn: str,
        allowed_tables: Optional[List[str]] = None,
        allowed_columns: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        self.get_workspace(user_id, workspace_id)
        clean_name = (name or "").strip()[:80]
        clean_type = (db_type or "").strip().lower()
        if not clean_name:
            raise WorkspaceValidationError("Connection name is required.")
        if clean_type not in {"sqlite", "postgres", "postgresql"}:
            raise WorkspaceValidationError("Database type must be sqlite or postgres.")
        norm_type = "postgres" if clean_type == "postgresql" else clean_type
        enc_dsn = encrypt_dsn(dsn)
        conn_id = _new_id("db")
        now = _utc_now_iso()
        tables_json = _json_dumps(allowed_tables or [])
        cols_json = _json_dumps(allowed_columns or {})

        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    """
                    INSERT INTO workspace_db_connections (
                        conn_id, workspace_id, owner_user_id, name, db_type,
                        encrypted_dsn, allowed_tables_json, allowed_columns_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                    """,
                    (
                        conn_id,
                        workspace_id,
                        user_id,
                        clean_name,
                        norm_type,
                        enc_dsn,
                        tables_json,
                        cols_json,
                        now,
                    ),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO workspace_db_connections (
                        conn_id, workspace_id, owner_user_id, name, db_type,
                        encrypted_dsn, allowed_tables_json, allowed_columns_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conn_id,
                        workspace_id,
                        user_id,
                        clean_name,
                        norm_type,
                        enc_dsn,
                        tables_json,
                        cols_json,
                        now,
                    ),
                )
        return {
            "conn_id": conn_id,
            "workspace_id": workspace_id,
            "owner_user_id": user_id,
            "name": clean_name,
            "db_type": norm_type,
            "allowed_tables": allowed_tables or [],
            "allowed_columns": allowed_columns or {},
            "created_at": now,
        }

    def list_db_connections(
        self, user_id: str, workspace_id: str
    ) -> List[Dict[str, Any]]:
        self.get_workspace(user_id, workspace_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                rows = conn.execute(
                    """
                    SELECT conn_id, workspace_id, owner_user_id, name, db_type,
                           allowed_tables_json, allowed_columns_json, created_at
                    FROM workspace_db_connections
                    WHERE workspace_id = %s AND owner_user_id = %s
                    ORDER BY created_at DESC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
        else:
            with self._lock, self._sqlite_conn() as conn:
                rows = conn.execute(
                    """
                    SELECT conn_id, workspace_id, owner_user_id, name, db_type,
                           allowed_tables_json, allowed_columns_json, created_at
                    FROM workspace_db_connections
                    WHERE workspace_id = ? AND owner_user_id = ?
                    ORDER BY created_at DESC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            out.append(
                {
                    "conn_id": d["conn_id"],
                    "workspace_id": d["workspace_id"],
                    "owner_user_id": d["owner_user_id"],
                    "name": d["name"],
                    "db_type": d["db_type"],
                    "allowed_tables": _json_loads(d.get("allowed_tables_json"), []),
                    "allowed_columns": _json_loads(d.get("allowed_columns_json"), {}),
                    "created_at": str(d["created_at"]),
                }
            )
        return out

    def get_db_connection_secret(
        self, user_id: str, workspace_id: str, conn_id: str
    ) -> Dict[str, Any]:
        self.get_workspace(user_id, workspace_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                row = conn.execute(
                    """
                    SELECT conn_id, workspace_id, owner_user_id, name, db_type,
                           encrypted_dsn, allowed_tables_json, allowed_columns_json, created_at
                    FROM workspace_db_connections
                    WHERE conn_id = %s AND workspace_id = %s
                    """,
                    (conn_id, workspace_id),
                ).fetchone()
        else:
            with self._lock, self._sqlite_conn() as conn:
                row = conn.execute(
                    """
                    SELECT conn_id, workspace_id, owner_user_id, name, db_type,
                           encrypted_dsn, allowed_tables_json, allowed_columns_json, created_at
                    FROM workspace_db_connections
                    WHERE conn_id = ? AND workspace_id = ?
                    """,
                    (conn_id, workspace_id),
                ).fetchone()
        if not row:
            raise WorkspaceAccessError("Database connection not found.")
        d = dict(row)
        if d["owner_user_id"] != user_id:
            raise WorkspaceAccessError("Access denied to database connection.")
        return {
            "conn_id": d["conn_id"],
            "workspace_id": d["workspace_id"],
            "owner_user_id": d["owner_user_id"],
            "name": d["name"],
            "db_type": d["db_type"],
            "dsn": decrypt_dsn(d["encrypted_dsn"]),
            "allowed_tables": _json_loads(d.get("allowed_tables_json"), []),
            "allowed_columns": _json_loads(d.get("allowed_columns_json"), {}),
            "created_at": str(d["created_at"]),
        }

    def update_db_allowlist(
        self,
        user_id: str,
        workspace_id: str,
        conn_id: str,
        allowed_tables: List[str],
        allowed_columns: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        meta = self.get_db_connection_secret(user_id, workspace_id, conn_id)
        tables_json = _json_dumps(allowed_tables)
        cols_json = _json_dumps(allowed_columns or {})
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                conn.execute(
                    """
                    UPDATE workspace_db_connections
                    SET allowed_tables_json = %s::jsonb, allowed_columns_json = %s::jsonb
                    WHERE conn_id = %s AND workspace_id = %s AND owner_user_id = %s
                    """,
                    (tables_json, cols_json, conn_id, workspace_id, user_id),
                )
        else:
            with self._lock, self._sqlite_conn() as conn:
                conn.execute(
                    """
                    UPDATE workspace_db_connections
                    SET allowed_tables_json = ?, allowed_columns_json = ?
                    WHERE conn_id = ? AND workspace_id = ? AND owner_user_id = ?
                    """,
                    (tables_json, cols_json, conn_id, workspace_id, user_id),
                )
        meta.pop("dsn", None)
        meta["allowed_tables"] = allowed_tables
        meta["allowed_columns"] = allowed_columns or {}
        return meta

    def delete_db_connection(
        self, user_id: str, workspace_id: str, conn_id: str
    ) -> bool:
        self.get_db_connection_secret(user_id, workspace_id, conn_id)
        if self._pg is not None:
            with self._pg._connect() as conn:  # noqa: SLF001
                cur = conn.execute(
                    "DELETE FROM workspace_db_connections WHERE conn_id = %s AND workspace_id = %s AND owner_user_id = %s",
                    (conn_id, workspace_id, user_id),
                )
                return cur.rowcount > 0
        with self._lock, self._sqlite_conn() as conn:
            cur = conn.execute(
                "DELETE FROM workspace_db_connections WHERE conn_id = ? AND workspace_id = ? AND owner_user_id = ?",
                (conn_id, workspace_id, user_id),
            )
            return cur.rowcount > 0

