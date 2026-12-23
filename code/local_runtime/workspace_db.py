"""Workspace-scoped external database connector, schema discovery, and safe NL-to-SQL.

Supports SQLite (read-only URI) and PostgreSQL (read-only transaction + statement timeout).
Every generated or executed SQL query is validated through AthenaGuard against the
connection's explicit table/column allowlist and capped at LIMIT <= 100.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTION_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "action-lambda"
if str(ACTION_LAMBDA_DIR) not in sys.path:
    sys.path.insert(0, str(ACTION_LAMBDA_DIR))

from athena_guard import AthenaGuard, AthenaGuardConfig  # noqa: E402

try:
    from shared_store import redact_db_dsn
    from workspace_store import WorkspaceStore, WorkspaceValidationError
except ImportError:  # pragma: no cover
    from code.local_runtime.shared_store import redact_db_dsn  # type: ignore
    from code.local_runtime.workspace_store import (  # type: ignore
        WorkspaceStore,
        WorkspaceValidationError,
    )

MAX_WORKSPACE_DB_ROWS = 100
_DESTRUCTIVE_KEYWORDS_RE = re.compile(
    r"\b(delete|drop|truncate|alter|insert|update|create|replace|grant|revoke|attach|detach|pragma)\b",
    re.IGNORECASE,
)


class WorkspaceDatabaseError(WorkspaceValidationError):
    """Raised when workspace database validation, discovery, or execution fails."""


def _normalize_sqlite_path(dsn: str) -> Path:
    raw = (dsn or "").strip()
    if raw.lower().startswith("sqlite:///"):
        raw = raw[len("sqlite:///") :]
    elif raw.lower().startswith("file:"):
        raw = raw[len("file:") :].split("?", 1)[0]
    if not raw or raw == ":memory:":
        raise WorkspaceDatabaseError("SQLite connection must point to an existing .db/.sqlite file.")
    path = Path(raw).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise WorkspaceDatabaseError("SQLite database file does not exist.")
    return path


def _validate_postgres_dsn(dsn: str) -> str:
    raw = (dsn or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise WorkspaceDatabaseError("PostgreSQL DSN must start with postgresql:// and include a host.")
    host = (parsed.hostname or "").lower()
    if host not in {"localhost", "127.0.0.1", "::1"} and "sslmode=require" not in raw.lower():
        sep = "&" if "?" in raw else "?"
        raw = f"{raw}{sep}sslmode=require"
    return raw


def _open_readonly_sqlite(dsn: str) -> sqlite3.Connection:
    path = _normalize_sqlite_path(dsn)
    uri = f"file:{quote(str(path))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _open_readonly_postgres(dsn: str):
    import psycopg
    from psycopg.rows import dict_row
    from urllib.parse import parse_qsl, urlencode, urlunparse

    safe_dsn = _validate_postgres_dsn(dsn)
    parsed = urlparse(safe_dsn)
    host = (parsed.hostname or "").strip().lower()
    params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if host and host not in {"localhost", "127.0.0.1", "::1"} and "sslmode" not in {
        k.lower() for k in params
    }:
        params["sslmode"] = "require"
        safe_dsn = urlunparse(parsed._replace(query=urlencode(params)))

    # Avoid startup `options` rejected by Neon PgBouncer (-pooler); set read-only + timeout inside transaction.
    conn = psycopg.connect(
        safe_dsn,
        connect_timeout=5,
        autocommit=False,
        row_factory=dict_row,
    )
    try:
        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute("SET LOCAL statement_timeout = 5000")
    except Exception:
        conn.close()
        raise
    return conn


def discover_schema(db_type: str, dsn: str) -> Dict[str, List[Dict[str, str]]]:
    """Inspect tables and columns on a read-only SQLite or PostgreSQL database."""
    norm_type = (db_type or "").strip().lower()
    schema: Dict[str, List[Dict[str, str]]] = {}

    if norm_type == "sqlite":
        try:
            conn = _open_readonly_sqlite(dsn)
        except WorkspaceDatabaseError:
            raise
        except Exception as exc:
            raise WorkspaceDatabaseError(f"Unable to open SQLite database: {exc}") from exc
        try:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            for row in tables:
                tname = str(row["name"])
                cols = conn.execute(f'PRAGMA table_info("{tname.replace(chr(34), "")}")').fetchall()
                schema[tname] = [
                    {"name": str(c["name"]), "type": str(c["type"] or "TEXT")}
                    for c in cols
                ]
        finally:
            conn.close()
        return schema

    if norm_type in {"postgres", "postgresql"}:
        try:
            conn = _open_readonly_postgres(dsn)
        except WorkspaceDatabaseError:
            raise
        except Exception as exc:
            raise WorkspaceDatabaseError(
                f"Unable to connect to PostgreSQL ({redact_db_dsn(dsn)}): {type(exc).__name__}"
            ) from exc
        try:
            rows = conn.execute(
                """
                SELECT table_name, column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position
                """
            ).fetchall()
            for r in rows:
                tname = str(r["table_name"])
                schema.setdefault(tname, []).append(
                    {"name": str(r["column_name"]), "type": str(r["data_type"])}
                )
        finally:
            conn.close()
        return schema

    raise WorkspaceDatabaseError(f"Unsupported database type '{db_type}'.")


def _pick_best_table(question: str, allowed_tables: List[str], schema: Dict[str, List[Dict[str, str]]]) -> Optional[str]:
    if not allowed_tables:
        return None
    q_low = (question or "").lower()
    for t in allowed_tables:
        if t.lower() in q_low or t.lower().replace("_", " ") in q_low:
            return t
    # Score by column name overlap
    best_table = allowed_tables[0]
    best_hits = -1
    for t in allowed_tables:
        cols = [c["name"].lower() for c in schema.get(t, [])]
        hits = sum(1 for c in cols if c in q_low or c.replace("_", " ") in q_low)
        if hits > best_hits:
            best_hits = hits
            best_table = t
    return best_table


def generate_workspace_sql(
    question: str,
    *,
    db_type: str,
    schema: Dict[str, List[Dict[str, str]]],
    allowed_tables: List[str],
    allowed_columns: Dict[str, List[str]],
) -> Optional[str]:
    """Generate a deterministic, read-only SELECT query from natural language and schema."""
    q = (question or "").strip()
    if not q or _DESTRUCTIVE_KEYWORDS_RE.search(q):
        return None

    table = _pick_best_table(q, allowed_tables, schema)
    if not table:
        return None

    all_cols = [c["name"] for c in schema.get(table, [])]
    allowed_for_table = allowed_columns.get(table) or all_cols
    if not allowed_for_table:
        return None

    q_low = q.lower()
    col_types = {c["name"]: c["type"].lower() for c in schema.get(table, [])}
    numeric_cols = [
        c
        for c in allowed_for_table
        if any(k in col_types.get(c, "") for k in ("int", "real", "num", "dec", "float", "double"))
    ]
    mentioned_cols = [
        c for c in allowed_for_table if c.lower() in q_low or c.lower().replace("_", " ") in q_low
    ]

    # Aggregation queries
    if any(k in q_low for k in ("how many", "count", "total number")):
        group_col = next((c for c in mentioned_cols if c not in numeric_cols), None)
        if " by " in q_low and group_col:
            return f"SELECT {group_col}, COUNT(*) AS row_count FROM {table} GROUP BY {group_col} ORDER BY row_count DESC LIMIT 50"
        return f"SELECT COUNT(*) AS total_count FROM {table} LIMIT 1"

    for agg_kw, sql_fn in (("average", "AVG"), ("avg", "AVG"), ("mean", "AVG"), ("minimum", "MIN"), ("min", "MIN"), ("lowest", "MIN"), ("cheapest", "MIN"), ("maximum", "MAX"), ("max", "MAX"), ("highest", "MAX"), ("sum", "SUM"), ("total", "SUM")):
        if re.search(rf"\b{agg_kw}\b", q_low):
            target_num = next((c for c in mentioned_cols if c in numeric_cols), None) or (
                numeric_cols[0] if numeric_cols else None
            )
            if target_num:
                return f"SELECT {sql_fn}({target_num}) AS {sql_fn.lower()}_{target_num} FROM {table} LIMIT 1"

    # Top/lowest ordering
    select_cols = ", ".join(allowed_for_table[:8])
    if any(k in q_low for k in ("cheapest", "lowest", "smallest")) and numeric_cols:
        target = next((c for c in mentioned_cols if c in numeric_cols), numeric_cols[0])
        return f"SELECT {select_cols} FROM {table} ORDER BY {target} ASC LIMIT 10"
    if any(k in q_low for k in ("most expensive", "highest", "largest", "top")) and numeric_cols:
        target = next((c for c in mentioned_cols if c in numeric_cols), numeric_cols[0])
        return f"SELECT {select_cols} FROM {table} ORDER BY {target} DESC LIMIT 10"

    # Simple equality filter for quoted value or exact token match on text columns
    quoted = re.search(r"['\"]([^'\"]{1,60})['\"]", q)
    if quoted:
        val = quoted.group(1).replace("'", "''")
        text_col = next((c for c in mentioned_cols if c not in numeric_cols), None) or allowed_for_table[0]
        return f"SELECT {select_cols} FROM {table} WHERE {text_col} = '{val}' LIMIT 25"

    # Default safe preview / list query
    return f"SELECT {select_cols} FROM {table} LIMIT 20"


class WorkspaceDatabaseManager:
    """Manages workspace database connections, schema allowlists, and safe SQL execution."""

    def __init__(self, store: WorkspaceStore) -> None:
        self.store = store
        self._connection_cache: Dict[str, Dict[str, Any]] = {}
        self._connection_lock = threading.RLock()

    def close_connection(self, conn_id: str) -> None:
        """Close and evict a cached workspace database connection."""
        with self._connection_lock:
            entry = self._connection_cache.pop(str(conn_id), None)
        if not entry:
            return
        conn = entry.get("connection")
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def close_all_connections(self) -> None:
        """Close all cached workspace database connections."""
        with self._connection_lock:
            conn_ids = list(self._connection_cache.keys())
        for conn_id in conn_ids:
            self.close_connection(conn_id)

    def _get_cached_connection(
        self,
        conn_id: str,
        db_type: str,
        dsn: str,
    ) -> Any:
        """Reuse a read-only SQLite/PostgreSQL connection for repeated workspace queries."""
        norm_type = "postgres" if db_type in {"postgres", "postgresql"} else "sqlite"
        with self._connection_lock:
            entry = self._connection_cache.get(str(conn_id))
            if (
                entry is not None
                and entry.get("db_type") == norm_type
                and entry.get("dsn") == dsn
                and entry.get("connection") is not None
            ):
                return entry["connection"]

            if entry is not None:
                try:
                    entry["connection"].close()
                except Exception:
                    pass
                self._connection_cache.pop(str(conn_id), None)

            conn = (
                _open_readonly_postgres(dsn)
                if norm_type == "postgres"
                else _open_readonly_sqlite(dsn)
            )
            self._connection_cache[str(conn_id)] = {
                "db_type": norm_type,
                "dsn": dsn,
                "connection": conn,
            }
            return conn

    def __enter__(self) -> "WorkspaceDatabaseManager":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close_all_connections()

    def register_connection(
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
        schema = discover_schema(db_type, dsn)
        if not schema:
            raise WorkspaceDatabaseError("Connected database has no discoverable tables.")
        tables = allowed_tables if allowed_tables else sorted(schema.keys())
        # Filter allowlist to discovered tables only
        valid_tables = [t for t in tables if t in schema]
        if not valid_tables:
            raise WorkspaceDatabaseError("None of the selected tables exist in the database.")
        cols_map: Dict[str, List[str]] = {}
        for t in valid_tables:
            discovered_cols = [c["name"] for c in schema[t]]
            requested_cols = (allowed_columns or {}).get(t)
            cols_map[t] = (
                [c for c in requested_cols if c in discovered_cols]
                if requested_cols
                else discovered_cols
            )
        saved = self.store.save_db_connection(
            user_id,
            workspace_id,
            name=name,
            db_type=db_type,
            dsn=dsn,
            allowed_tables=valid_tables,
            allowed_columns=cols_map,
        )
        saved["schema"] = schema
        return saved

    def inspect_connection_schema(
        self, user_id: str, workspace_id: str, conn_id: str
    ) -> Dict[str, List[Dict[str, str]]]:
        conn_info = self.store.get_db_connection_secret(user_id, workspace_id, conn_id)
        return discover_schema(conn_info["db_type"], conn_info["dsn"])

    def query_connection(
        self,
        user_id: str,
        workspace_id: str,
        conn_id: str,
        *,
        question: str,
        explicit_sql: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and execute a read-only query against a workspace database connection."""
        conn_info = self.store.get_db_connection_secret(user_id, workspace_id, conn_id)
        db_type = conn_info["db_type"]
        dsn = conn_info["dsn"]
        allowed_tables = conn_info["allowed_tables"]
        allowed_columns = conn_info["allowed_columns"]

        if _DESTRUCTIVE_KEYWORDS_RE.search(question or "") and not explicit_sql:
            return {
                "ok": False,
                "blocked": True,
                "error": "Read-only policy: destructive or schema-modifying requests are not permitted.",
                "sql": "",
                "columns": [],
                "rows": [],
                "row_count": 0,
                "connection_name": conn_info["name"],
                "db_type": db_type,
            }

        try:
            conn = self._get_cached_connection(conn_id, db_type, dsn)
        except Exception as exc:
            return {
                "ok": False,
                "blocked": False,
                "error": f"Database connection unavailable safely ({type(exc).__name__}).",
                "sql": "",
                "columns": [],
                "rows": [],
                "row_count": 0,
                "connection_name": conn_info["name"],
                "db_type": db_type,
            }

        try:
            if db_type == "sqlite":
                tables = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                schema: Dict[str, List[Dict[str, str]]] = {}
                for row in tables:
                    tname = str(row["name"])
                    cols = conn.execute(
                        f'PRAGMA table_info("{tname.replace(chr(34), "")}")'
                    ).fetchall()
                    schema[tname] = [
                        {"name": str(c["name"]), "type": str(c["type"] or "TEXT")}
                        for c in cols
                    ]
            else:
                rows = conn.execute(
                    """
                    SELECT table_name, column_name, data_type
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                    ORDER BY table_name, ordinal_position
                    """
                ).fetchall()
                schema = {}
                for row in rows:
                    tname = str(row["table_name"])
                    schema.setdefault(tname, []).append(
                        {"name": str(row["column_name"]), "type": str(row["data_type"])}
                    )
                try:
                    conn.rollback()
                except Exception:
                    pass
        except Exception as exc:
            self.close_connection(conn_id)
            return {
                "ok": False,
                "blocked": False,
                "error": f"Database schema discovery failed safely ({type(exc).__name__}).",
                "sql": "",
                "columns": [],
                "rows": [],
                "row_count": 0,
                "connection_name": conn_info["name"],
                "db_type": db_type,
            }
        candidate_sql = explicit_sql or generate_workspace_sql(
            question,
            db_type=db_type,
            schema=schema,
            allowed_tables=allowed_tables,
            allowed_columns=allowed_columns,
        )
        if not candidate_sql:
            return {
                "ok": False,
                "blocked": True,
                "error": "Could not construct a safe read-only SELECT query for the allowlisted schema.",
                "sql": "",
                "columns": [],
                "rows": [],
                "row_count": 0,
                "connection_name": conn_info["name"],
                "db_type": db_type,
            }

        guard_cfg = AthenaGuardConfig(
            allowed_tables=frozenset(t.lower() for t in allowed_tables),
            allowed_columns_by_table={
                t.lower(): frozenset(c.lower() for c in (allowed_columns.get(t) or []))
                for t in allowed_tables
            },
            max_limit=MAX_WORKSPACE_DB_ROWS,
            dialect="sqlite" if db_type == "sqlite" else "postgres",
        )
        guard = AthenaGuard(guard_cfg)
        validation = guard.validate_and_prepare(candidate_sql)
        if not validation.is_valid or not validation.normalized_sql:
            return {
                "ok": False,
                "blocked": True,
                "error": validation.error_message or "SQL rejected by AthenaGuard.",
                "sql": candidate_sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "connection_name": conn_info["name"],
                "db_type": db_type,
            }

        safe_sql = validation.normalized_sql
        try:
            if db_type == "sqlite":
                cur = conn.execute(safe_sql)
                raw_rows = cur.fetchmany(MAX_WORKSPACE_DB_ROWS)
                columns = [desc[0] for desc in (cur.description or [])]
                rows = [dict(r) for r in raw_rows]
            else:
                cur = conn.execute(safe_sql)
                raw_rows = cur.fetchmany(MAX_WORKSPACE_DB_ROWS)
                columns = [desc.name for desc in (cur.description or [])]
                rows = [dict(r) for r in raw_rows]
                try:
                    conn.rollback()
                except Exception:
                    pass
        except Exception as exc:
            try:
                if db_type != "sqlite":
                    conn.rollback()
            except Exception:
                pass
            self.close_connection(conn_id)
            return {
                "ok": False,
                "blocked": False,
                "error": f"Database query failed safely ({type(exc).__name__}).",
                "sql": safe_sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "connection_name": conn_info["name"],
                "db_type": db_type,
            }

        return {
            "ok": True,
            "blocked": False,
            "error": "",
            "sql": safe_sql,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "connection_name": conn_info["name"],
            "db_type": db_type,
            "provenance": f"Workspace {db_type.upper()} connection '{conn_info['name']}' (read-only, LIMIT <= {MAX_WORKSPACE_DB_ROWS})",
        }

