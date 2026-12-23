"""
Genuine local read-only SQLite database adapter over ec2_pricing_762.csv.

Enforces AthenaGuard validation BEFORE SQLite execution, excludes the
unpopulated/unverified `linux_spot_minimum_cost_hourly` column from the
approved local schema (defense-in-depth so zero Spot values can never be
misrepresented as free pricing), and labels the backend as LOCAL_SQLITE.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ACTION_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "action-lambda"
LOCAL_RUNTIME_DIR = Path(__file__).resolve().parent
for p in (str(ACTION_LAMBDA_DIR), str(LOCAL_RUNTIME_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from athena_guard import (  # noqa: E402
    AthenaGuard,
    AthenaGuardConfig,
    ErrorCategory,
)
from observability import get_metrics_registry, get_structured_logger  # noqa: E402
from security import redact_error_details  # noqa: E402

logger = get_structured_logger("local_db")

MAX_SQL_LENGTH = 4000
MAX_SQL_RESULT_ROWS = 100
SQLITE_PROGRESS_STEP_LIMIT = 500_000
SQLITE_LOCK_TIMEOUT_SECONDS = 5.0

REQUIRED_CSV_COLUMNS: frozenset[str] = frozenset(
    {
        "Instance_Name_Alias",
        "Instance_Name",
        "Instance_Memory_GiB",
        "Number_vCPUs",
        "Instance_Storage_Type_and_Capacity",
        "Network_Performance",
        "On_Demand_hourly_price",
        "Linux_Reserved_Cost_1_Year_Hourly",
    }
)

DEFAULT_PRICING_CSV_PATH = (
    ROOT_DIR / "assets" / "data_query_data_source" / "ec2_pricing" / "ec2_pricing_762.csv"
)
DEFAULT_ACTIVE_PRICING_CSV_PATH = (
    ROOT_DIR / "assets" / "data_query_data_source" / "ec2_pricing" / "ec2_pricing_refreshed.csv"
)
DEFAULT_ACTIVE_MANIFEST_PATH = (
    ROOT_DIR / "assets" / "data_query_data_source" / "ec2_pricing" / "active_manifest.json"
)


def _file_sha256_prefixed(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def resolve_active_pricing_source(
    active_csv_path: Optional[Path] = None,
    active_manifest_path: Optional[Path] = None,
    fallback_csv_path: Optional[Path] = None,
) -> Tuple[Path, Optional[Dict[str, Any]], Optional[str]]:
    """
    Resolve which validated EC2 pricing CSV LocalEC2Database should load.
    Checks explicit env override or verified active_manifest.json checksum;
    falls back cleanly to bundled ec2_pricing_762.csv if unavailable or invalid.
    """
    fallback = fallback_csv_path or DEFAULT_PRICING_CSV_PATH
    env_override = os.environ.get("NEXAQUERY_PRICING_CSV_PATH", "").strip()
    if env_override:
        cand = Path(env_override)
        if cand.is_file():
            return cand, None, None
        return fallback, None, "Configured NEXAQUERY_PRICING_CSV_PATH was not found; fell back to bundled snapshot."

    act_csv = active_csv_path or DEFAULT_ACTIVE_PRICING_CSV_PATH
    act_man = active_manifest_path or DEFAULT_ACTIVE_MANIFEST_PATH
    if act_csv.is_file() and act_man.is_file():
        try:
            manifest = json.loads(act_man.read_text(encoding="utf-8"))
            if isinstance(manifest, dict) and manifest.get("checksum"):
                reg = str(manifest.get("region") or "").strip().lower()
                src_urls = manifest.get("source_urls") if isinstance(manifest.get("source_urls"), dict) else {}
                offer_url = str(src_urls.get("offer_json") or "").lower()
                pub = manifest.get("source_publisher")
                if (
                    manifest.get("schema_version") == "1.0.0"
                    and pub == "Amazon Web Services"
                    and reg
                    and offer_url.startswith("https://pricing.us-east-1.amazonaws.com/")
                    and f"/{reg}/index.json" in offer_url
                    and _file_sha256_prefixed(act_csv) == manifest.get("checksum")
                    and manifest.get("validation_status") in ("VALID", "VALID_WITH_WARNINGS")
                ):
                    return act_csv, manifest, None
            return fallback, None, "Active refreshed pricing manifest failed region/source/checksum verification; fell back to bundled snapshot."
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return fallback, None, "Active refreshed pricing manifest could not be read; fell back to bundled snapshot."
    return fallback, None, None

# Verified local columns ONLY: `linux_spot_minimum_cost_hourly` is intentionally
# excluded because all 1,056 values are 0.0 (unpopulated/unverified, not free).
LOCAL_VERIFIED_COLUMNS: frozenset[str] = frozenset(
    {
        "instance_name_alias",
        "instance_name",
        "instance_memory_gib",
        "number_vcpus",
        "instance_storage_type_and_capacity",
        "network_performance",
        "on_demand_hourly_price",
        "linux_reserved_cost_1_year_hourly",
    }
)

_FORBIDDEN_SQLITE_PATTERN = re.compile(
    r"\b(sqlite_master|sqlite_schema|sqlite_temp_master|pragma|attach|detach|load_extension)\b",
    re.IGNORECASE,
)

_FORBIDDEN_PG_PATTERN = re.compile(
    r"\b(pg_catalog|information_schema|pg_sleep|dblink|pg_read_file|lo_export|copy|current_setting|set_config)\b",
    re.IGNORECASE,
)


def compute_pricing_freshness(
    fetch_ts: Optional[str],
    pub_ts: Optional[str] = None,
    *,
    max_age_days: float = 7.0,
) -> str:
    """Classify pricing snapshot freshness cleanly as 'current', 'stale', or 'unknown'."""
    for candidate in (fetch_ts, pub_ts):
        raw = str(candidate or "").strip()
        if not raw or raw.upper() in {"UNKNOWN", "UNAVAILABLE", "NONE"}:
            continue
        try:
            iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
            if age_days <= max_age_days:
                return "current"
            return "stale"
        except ValueError:
            continue
    return "unknown"


def format_sql_price_cell(col: str, val: Any) -> str:
    """Format a SQLite cell value while keeping SQL NULL distinct from $0 or '$None'."""
    col_lower = str(col or "").lower()
    is_price_col = "price" in col_lower or "hourly" in col_lower
    if val is None:
        if "reserved" in col_lower:
            return "Reserved pricing unavailable in source"
        if is_price_col:
            return "Pricing unavailable in source"
        return "Unavailable in source"
    if is_price_col:
        return f"${val}"
    return f"{val}"


def build_local_athena_guard(max_limit: int = 100) -> AthenaGuard:
    """Construct an AthenaGuard configured strictly with verified local columns."""
    return AthenaGuard(
        AthenaGuardConfig(
            allowed_tables=frozenset({"ec2_pricing"}),
            allowed_columns_by_table={"ec2_pricing": LOCAL_VERIFIED_COLUMNS},
            max_limit=max_limit,
        )
    )


@dataclass
class LocalSQLResult:
    execution_status: str  # "success" | "blocked" | "failed"
    backend: str = "LOCAL_SQLITE"
    sql_query: Optional[str] = None
    rows: List[Dict[str, Any]] = field(default_factory=list)
    returned_information: str = ""
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    truncated: bool = False
    returned_row_count: int = 0
    pricing_region: str = "UNKNOWN"
    pricing_location: str = "UNKNOWN"
    dataset_name: str = "ec2_pricing_762.csv"
    publication_or_effective_date: str = "UNKNOWN"
    fetch_timestamp: str = "UNKNOWN"
    freshness_status: str = "unknown"
    source_url: Optional[str] = None


def generate_local_sql(query: str) -> Optional[str]:
    """
    Deterministically translate supported EC2 pricing/spec questions into SQL.
    Returns None when the question cannot be safely mapped to a verified query.
    """
    if not isinstance(query, str) or not query.strip():
        return None
    lowered = query.lower()

    # Never generate SQL for unverified Spot pricing
    if "spot" in lowered or "linux_spot_minimum_cost_hourly" in lowered:
        return None

    instances = re.findall(
        r"\b[a-z][0-9][a-z0-9-]*\.[0-9]*[a-z0-9]+\b", lowered
    )
    unique_instances = list(dict.fromkeys(instances))

    cols = (
        "instance_name, number_vcpus, instance_memory_gib, "
        "on_demand_hourly_price, linux_reserved_cost_1_year_hourly, "
        "network_performance"
    )

    if len(unique_instances) >= 2:
        in_list = ", ".join(f"'{inst}'" for inst in unique_instances[:10])
        return (
            f"SELECT {cols} FROM ec2_pricing "
            f"WHERE LOWER(instance_name) IN ({in_list}) "
            f"ORDER BY on_demand_hourly_price ASC LIMIT 20"
        )

    if len(unique_instances) == 1:
        inst = unique_instances[0]
        return (
            f"SELECT {cols} FROM ec2_pricing "
            f"WHERE LOWER(instance_name) = '{inst}' LIMIT 5"
        )

    if any(k in lowered for k in ("cheapest", "lowest price", "least expensive")):
        return (
            f"SELECT {cols} FROM ec2_pricing "
            f"ORDER BY on_demand_hourly_price ASC LIMIT 5"
        )

    if any(k in lowered for k in ("most expensive", "highest price")):
        return (
            f"SELECT {cols} FROM ec2_pricing "
            f"ORDER BY on_demand_hourly_price DESC LIMIT 5"
        )

    if any(k in lowered for k in ("most memory", "highest memory", "largest memory")):
        return (
            f"SELECT {cols} FROM ec2_pricing "
            f"ORDER BY instance_memory_gib DESC LIMIT 5"
        )

    if any(k in lowered for k in ("most cpu", "most vcpu", "highest vcpu")):
        return (
            f"SELECT {cols} FROM ec2_pricing "
            f"ORDER BY number_vcpus DESC LIMIT 5"
        )

    if any(k in lowered for k in ("how many", "count")) and "network performance" in lowered:
        return (
            "SELECT network_performance, COUNT(*) AS instance_count "
            "FROM ec2_pricing GROUP BY network_performance "
            "ORDER BY instance_count DESC LIMIT 20"
        )

    if any(k in lowered for k in ("how many", "count")) and any(
        k in lowered for k in ("instance", "ec2", "row")
    ):
        return "SELECT COUNT(*) AS instance_count FROM ec2_pricing LIMIT 1"

    if any(k in lowered for k in ("average", "avg")) and any(
        k in lowered for k in ("price", "cost", "hourly")
    ):
        return (
            "SELECT AVG(on_demand_hourly_price) AS avg_on_demand_hourly_price, "
            "MIN(on_demand_hourly_price) AS min_on_demand_hourly_price, "
            "MAX(on_demand_hourly_price) AS max_on_demand_hourly_price "
            "FROM ec2_pricing LIMIT 1"
        )

    conditions: List[str] = []
    vcpu_match = re.search(
        r"(?:at least|>=)\s*(\d+)\s*v?cpus?|(?:vcpus?|cpus?)\s*(?:>=|at least)\s*(\d+)",
        lowered,
    )
    if vcpu_match:
        n = int(vcpu_match.group(1) or vcpu_match.group(2))
        conditions.append(f"number_vcpus >= {n}")

    mem_match = re.search(
        r"(?:at least|>=)\s*(\d+(?:\.\d+)?)\s*(?:gib|gb)|(?:memory|ram)\s*(?:>=|at least)\s*(\d+(?:\.\d+)?)",
        lowered,
    )
    if mem_match:
        m = float(mem_match.group(1) or mem_match.group(2))
        conditions.append(f"instance_memory_gib >= {m}")

    price_lt_match = re.search(
        r"(?:less than|under|below|cheaper than|<)\s*\$?\s*(\d+(?:\.\d+)?)",
        lowered,
    )
    if price_lt_match:
        p = float(price_lt_match.group(1))
        conditions.append(f"on_demand_hourly_price < {p}")

    price_gt_match = re.search(
        r"(?:more than|above|greater than|over|>)\s*\$?\s*(\d+(?:\.\d+)?)",
        lowered,
    )
    if price_gt_match:
        p = float(price_gt_match.group(1))
        conditions.append(f"on_demand_hourly_price > {p}")

    if conditions:
        where_clause = " AND ".join(conditions)
        return (
            f"SELECT {cols} FROM ec2_pricing "
            f"WHERE {where_clause} ORDER BY on_demand_hourly_price ASC LIMIT 10"
        )

    # Delegate broader Mission 19 hybrid/pricing-record patterns to NexaCore's
    # structured QueryPlanner + AthenaGuard compiler (never unrestricted SQL).
    # Keeps exact equality vCPU/memory parameter-mismatch safety tests intact.
    _nc_planner_cues = (
        "pricing record",
        "pricing records",
        "price record",
        "available pricing",
        "instance record",
        "instance records",
        "available instances",
        "lowest available",
        "lowest on-demand",
        "cheapest",
        "reserved pricing",
        "reserved instance",
        "reserved instances",
        "storage",
        "built-in pricing",
        "uploaded csv",
    )
    if any(cue in lowered for cue in _nc_planner_cues):
        try:
            code_dir = str(ROOT_DIR / "code")
            if code_dir not in sys.path:
                sys.path.insert(0, code_dir)
            from nexacore.database_query_planner import validate_and_compile_plan  # noqa: E402

            _plan, compiled_sql, status, _err = validate_and_compile_plan(query)
            if status == "VALID" and compiled_sql:
                return compiled_sql
        except Exception:  # noqa: BLE001
            pass

    return None


class LocalEC2Database:
    """In-memory read-only SQLite database backed by ec2_pricing_762.csv."""

    def __init__(
        self,
        csv_path: Optional[Path] = None,
        guard: Optional[AthenaGuard] = None,
        active_csv_path: Optional[Path] = None,
        active_manifest_path: Optional[Path] = None,
    ) -> None:
        if csv_path is not None:
            self.csv_path = csv_path
            self.active_manifest: Optional[Dict[str, Any]] = None
            self.fallback_note: Optional[str] = None
        else:
            resolved_path, manifest, fb_note = resolve_active_pricing_source(
                active_csv_path=active_csv_path,
                active_manifest_path=active_manifest_path,
            )
            self.csv_path = resolved_path
            self.active_manifest = manifest
            self.fallback_note = fb_note
        self.dataset_name: str = self.csv_path.name
        if self.active_manifest is not None:
            self.pricing_region: str = str(self.active_manifest.get("region") or "UNKNOWN")
            self.pricing_location: str = str(self.active_manifest.get("pricing_location") or "UNKNOWN")
            self.publication_or_effective_date: str = str(
                self.active_manifest.get("publication_or_effective_date") or "UNKNOWN"
            )
            self.fetch_timestamp: str = str(
                self.active_manifest.get("fetch_timestamp") or "UNKNOWN"
            )
            self.freshness_status: str = compute_pricing_freshness(
                self.fetch_timestamp, self.publication_or_effective_date
            )
            _urls = self.active_manifest.get("source_urls")
            self.source_url: Optional[str] = (
                str(_urls.get("offer_json")) if isinstance(_urls, dict) and _urls.get("offer_json") else None
            )
        else:
            self.pricing_region = "UNKNOWN"
            self.pricing_location = "UNKNOWN"
            self.publication_or_effective_date = "UNKNOWN"
            self.fetch_timestamp = "UNKNOWN"
            self.freshness_status = "unknown"
            self.source_url = None
        self.guard = guard or build_local_athena_guard()
        self.row_count: int = 0
        self.zero_spot_rows: int = 0
        self.unpopulated_spot_rows: int = 0
        self.duplicate_instance_names: int = 0
        self.loaded_at: str = "UNKNOWN"
        self.schema_status: str = "UNKNOWN"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._load_csv()
        except Exception:
            self.close()
            raise

    def _load_csv(self) -> None:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Pricing CSV not found: {self.csv_path}")

        self._conn.execute(
            """
            CREATE TABLE ec2_pricing (
                instance_name_alias TEXT NOT NULL,
                instance_name TEXT NOT NULL,
                instance_memory_gib REAL NOT NULL,
                number_vcpus INTEGER NOT NULL,
                instance_storage_type_and_capacity TEXT NOT NULL,
                network_performance TEXT NOT NULL,
                on_demand_hourly_price REAL NOT NULL,
                linux_reserved_cost_1_year_hourly REAL
            )
            """
        )
        with self.csv_path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            fieldnames = set(reader.fieldnames or [])
            missing_cols = sorted(REQUIRED_CSV_COLUMNS - fieldnames)
            if missing_cols:
                raise ValueError(
                    f"Pricing CSV schema mismatch; missing required columns: {', '.join(missing_cols)}"
                )
            batch: List[Tuple[Any, ...]] = []
            for row_num, row in enumerate(reader, start=2):
                try:
                    raw_spot = (row.get("Linux_Spot_Minimum_Cost_Hourly") or "").strip()
                    if not raw_spot:
                        self.unpopulated_spot_rows += 1
                    else:
                        spot_val = float(raw_spot)
                        if spot_val == 0.0:
                            self.zero_spot_rows += 1
                            self.unpopulated_spot_rows += 1
                    raw_res = (row.get("Linux_Reserved_Cost_1_Year_Hourly") or "").strip()
                    res_val = float(raw_res) if raw_res else None
                    batch.append(
                        (
                            row["Instance_Name_Alias"].strip(),
                            row["Instance_Name"].strip(),
                            float(row["Instance_Memory_GiB"].strip()),
                            int(float(row["Number_vCPUs"].strip())),
                            row["Instance_Storage_Type_and_Capacity"].strip(),
                            row["Network_Performance"].strip(),
                            float(row["On_Demand_hourly_price"].strip()),
                            res_val,
                        )
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Pricing CSV invalid value at row {row_num}: {exc}"
                    ) from exc
            if not batch:
                raise ValueError("Pricing CSV contains 0 data rows.")
            instance_counts = Counter(row_vals[1].lower() for row_vals in batch)
            self.duplicate_instance_names = sum(
                1 for cnt in instance_counts.values() if cnt > 1
            )
            self._conn.executemany(
                "INSERT INTO ec2_pricing VALUES (?, ?, ?, ?, ?, ?, ?, ?)", batch
            )
            self.row_count = len(batch)
            self.schema_status = "VALID"
            self.loaded_at = datetime.now(timezone.utc).isoformat()
        self._conn.commit()
        # Enforce SQLite read-only mode after initial load
        self._conn.execute("PRAGMA query_only = ON")

    def close(self) -> None:
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "LocalEC2Database":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def execute_sql(self, sql: str) -> LocalSQLResult:
        """Validate SQL with AthenaGuard + SQLite dialect checks, then execute read-only."""
        if not isinstance(sql, str) or not sql.strip():
            return LocalSQLResult(
                execution_status="blocked",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message="SQL query must be a non-empty string.",
                returned_information="Blocked: empty SQL query.",
            )

        if len(sql) > MAX_SQL_LENGTH:
            return LocalSQLResult(
                execution_status="blocked",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message=f"SQL query exceeds maximum allowed length ({MAX_SQL_LENGTH} characters).",
                returned_information="Blocked: SQL query exceeds size limit.",
            )

        if _FORBIDDEN_SQLITE_PATTERN.search(sql):
            return LocalSQLResult(
                execution_status="blocked",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message="SQLite system tables or pragmas are not allowed.",
                returned_information="Blocked: disallowed SQLite system identifier.",
            )

        val = self.guard.validate_and_prepare(sql)
        if not val.is_valid or not val.normalized_sql:
            return LocalSQLResult(
                execution_status="blocked",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message=val.error_message or "Query rejected by AthenaGuard.",
                returned_information=f"Blocked by AthenaGuard: {val.error_message}",
            )

        step_budget = [0]

        def _progress_check() -> int:
            step_budget[0] += 1000
            return 1 if step_budget[0] > SQLITE_PROGRESS_STEP_LIMIT else 0

        if not self._lock.acquire(timeout=SQLITE_LOCK_TIMEOUT_SECONDS):
            get_metrics_registry().increment("timeout_count")
            get_metrics_registry().increment("resource_limit_violations")
            logger.warning(
                "LOCAL_SQLITE lock acquisition timed out",
                extra={"event": "sql.lock_timeout", "error_code": ErrorCategory.ATHENA_TIMEOUT.value},
            )
            return LocalSQLResult(
                execution_status="failed",
                sql_query=val.normalized_sql,
                error_code=ErrorCategory.ATHENA_TIMEOUT.value,
                error_message="Local database is busy; lock acquisition timed out.",
                returned_information="LOCAL_SQLITE lock acquisition timed out.",
            )
        try:
            self._conn.set_progress_handler(_progress_check, 1000)
            try:
                cursor = self._conn.execute(val.normalized_sql)
                fetched = cursor.fetchmany(MAX_SQL_RESULT_ROWS + 1)
            finally:
                self._conn.set_progress_handler(None, 0)
        except sqlite3.OperationalError as exc:
            is_interrupted = "interrupted" in str(exc).lower()
            err_code = (
                ErrorCategory.ATHENA_TIMEOUT.value
                if is_interrupted
                else ErrorCategory.ATHENA_EXECUTION_ERROR.value
            )
            if is_interrupted:
                get_metrics_registry().increment("timeout_count")
                get_metrics_registry().increment("resource_limit_violations")
            logger.warning(
                "LOCAL_SQLITE execution failed",
                extra={"event": "sql.execution_failed", "error_code": err_code, "interrupted": is_interrupted},
            )
            if is_interrupted:
                return LocalSQLResult(
                    execution_status="failed",
                    sql_query=val.normalized_sql,
                    error_code=err_code,
                    error_message="Local database query exceeded execution resource limit.",
                    returned_information="LOCAL_SQLITE query exceeded execution step limit.",
                )
            return LocalSQLResult(
                execution_status="failed",
                sql_query=val.normalized_sql,
                error_code=err_code,
                error_message="Local database query execution failed.",
                returned_information="LOCAL_SQLITE query execution failed.",
            )
        except sqlite3.Error:
            logger.warning(
                "LOCAL_SQLITE execution failed",
                extra={"error_code": ErrorCategory.ATHENA_EXECUTION_ERROR.value},
            )
            return LocalSQLResult(
                execution_status="failed",
                sql_query=val.normalized_sql,
                error_code=ErrorCategory.ATHENA_EXECUTION_ERROR.value,
                error_message="Local database query execution failed.",
                returned_information="LOCAL_SQLITE query execution failed.",
            )
        finally:
            self._lock.release()

        truncated = len(fetched) > MAX_SQL_RESULT_ROWS
        if truncated:
            get_metrics_registry().increment("result_truncation_count")
        rows = [dict(r) for r in fetched[:MAX_SQL_RESULT_ROWS]]

        if not rows:
            return LocalSQLResult(
                execution_status="success",
                backend="LOCAL_SQLITE",
                sql_query=val.normalized_sql,
                rows=[],
                returned_information="",
                truncated=False,
                returned_row_count=0,
                pricing_region=self.pricing_region,
                pricing_location=self.pricing_location,
                dataset_name=self.dataset_name,
                publication_or_effective_date=self.publication_or_effective_date,
                fetch_timestamp=self.fetch_timestamp,
                freshness_status=self.freshness_status,
                source_url=self.source_url,
            )

        formatted_lines = [
            ", ".join(f"{k}={format_sql_price_cell(k, v)}" for k, v in r.items())
            for r in rows
        ]

        if truncated:
            formatted_lines.append(
                f"[RESULT TRUNCATED: Showing first {MAX_SQL_RESULT_ROWS} rows; additional matching rows exist.]"
            )

        return LocalSQLResult(
            execution_status="success",
            backend="LOCAL_SQLITE",
            sql_query=val.normalized_sql,
            rows=rows,
            returned_information="\n".join(formatted_lines),
            truncated=truncated,
            returned_row_count=len(rows),
            pricing_region=self.pricing_region,
            pricing_location=self.pricing_location,
            dataset_name=self.dataset_name,
            publication_or_effective_date=self.publication_or_effective_date,
            fetch_timestamp=self.fetch_timestamp,
            freshness_status=self.freshness_status,
            source_url=self.source_url,
        )


class PostgresEC2Database:
    """
    AthenaGuard-protected read-only PostgreSQL pricing adapter backed by synced
    `ec2_pricing` / `ec2_pricing_metadata` tables (Neon / Postgres).
    Explicitly labels every query result with backend='POSTGRESQL', NEVER 'ATHENA'.
    """

    def __init__(
        self,
        shared_store: Any,
        guard: Optional[AthenaGuard] = None,
    ) -> None:
        self._store = shared_store
        self.guard = guard or build_local_athena_guard()
        meta = shared_store.get_active_ec2_pricing_metadata()
        self.active_manifest: Optional[Dict[str, Any]] = meta if isinstance(meta, dict) else None
        self.backend: str = "POSTGRESQL"
        self.dataset_name: str = "ec2_pricing (Neon PostgreSQL)"
        if self.active_manifest is not None:
            self.pricing_region: str = str(self.active_manifest.get("region") or "UNKNOWN")
            self.pricing_location: str = str(self.active_manifest.get("pricing_location") or "UNKNOWN")
            self.publication_or_effective_date: str = str(
                self.active_manifest.get("publication_or_effective_date") or "UNKNOWN"
            )
            self.fetch_timestamp: str = str(
                self.active_manifest.get("fetch_timestamp") or "UNKNOWN"
            )
            self.freshness_status: str = compute_pricing_freshness(
                self.fetch_timestamp, self.publication_or_effective_date
            )
            _urls = self.active_manifest.get("source_urls")
            self.source_url: Optional[str] = (
                str(_urls.get("offer_json")) if isinstance(_urls, dict) and _urls.get("offer_json") else None
            )
            self.row_count: int = int(self.active_manifest.get("record_count") or 0)
            self.loaded_at: str = str(self.active_manifest.get("activated_at") or self.fetch_timestamp)
            _qual = self.active_manifest.get("quality") or {}
            self.unpopulated_spot_rows: int = int(_qual.get("unpopulated_spot_count") or self.row_count)
            self.zero_spot_rows: int = 0
            self.duplicate_instance_names: int = int(_qual.get("duplicate_count") or 0)
            self.schema_status: str = (
                "VALID"
                if self.active_manifest.get("validation_status") in ("VALID", "VALID_WITH_WARNINGS")
                else "UNKNOWN"
            )
        else:
            self.pricing_region = "UNKNOWN"
            self.pricing_location = "UNKNOWN"
            self.publication_or_effective_date = "UNKNOWN"
            self.fetch_timestamp = "UNKNOWN"
            self.freshness_status = "unknown"
            self.source_url = None
            self.row_count = 0
            self.loaded_at = "NOT_SEEDED"
            self.unpopulated_spot_rows = 0
            self.zero_spot_rows = 0
            self.duplicate_instance_names = 0
            self.schema_status = "UNKNOWN"

    def execute_sql(self, sql: str) -> LocalSQLResult:
        """Validate SQL with AthenaGuard + PostgreSQL read-only guard, then execute on Neon PostgreSQL."""
        if not isinstance(sql, str) or not sql.strip():
            return LocalSQLResult(
                execution_status="blocked",
                backend="POSTGRESQL",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message="SQL query must be a non-empty string.",
                returned_information="Blocked: empty SQL query.",
            )
        if len(sql) > MAX_SQL_LENGTH:
            return LocalSQLResult(
                execution_status="blocked",
                backend="POSTGRESQL",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message=f"SQL query exceeds maximum allowed length ({MAX_SQL_LENGTH} characters).",
                returned_information="Blocked: SQL query exceeds size limit.",
            )
        if _FORBIDDEN_SQLITE_PATTERN.search(sql) or _FORBIDDEN_PG_PATTERN.search(sql):
            return LocalSQLResult(
                execution_status="blocked",
                backend="POSTGRESQL",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message="System catalogs or administrative PostgreSQL functions are not allowed.",
                returned_information="Blocked: disallowed system identifier.",
            )
        val = self.guard.validate_and_prepare(sql)
        if not val.is_valid or not val.normalized_sql:
            return LocalSQLResult(
                execution_status="blocked",
                backend="POSTGRESQL",
                error_code=ErrorCategory.SQL_VALIDATION_ERROR.value,
                error_message=val.error_message or "Query rejected by AthenaGuard.",
                returned_information=f"Blocked by AthenaGuard: {val.error_message}",
            )

        try:
            rows, truncated = self._store.execute_readonly_ec2_sql(
                val.normalized_sql, max_rows=MAX_SQL_RESULT_ROWS
            )
        except Exception as exc:
            logger.warning(
                "POSTGRESQL EC2 pricing query failed: %s",
                redact_error_details(exc),
                extra={"error_code": ErrorCategory.ATHENA_EXECUTION_ERROR.value},
            )
            return LocalSQLResult(
                execution_status="failed",
                backend="POSTGRESQL",
                sql_query=val.normalized_sql,
                error_code=ErrorCategory.ATHENA_EXECUTION_ERROR.value,
                error_message="PostgreSQL pricing query execution failed.",
                returned_information="POSTGRESQL pricing query execution failed.",
                pricing_region=self.pricing_region,
                pricing_location=self.pricing_location,
                dataset_name=self.dataset_name,
                publication_or_effective_date=self.publication_or_effective_date,
                fetch_timestamp=self.fetch_timestamp,
                freshness_status=self.freshness_status,
                source_url=self.source_url,
            )

        if not rows:
            return LocalSQLResult(
                execution_status="success",
                backend="POSTGRESQL",
                sql_query=val.normalized_sql,
                rows=[],
                returned_information="",
                truncated=False,
                returned_row_count=0,
                pricing_region=self.pricing_region,
                pricing_location=self.pricing_location,
                dataset_name=self.dataset_name,
                publication_or_effective_date=self.publication_or_effective_date,
                fetch_timestamp=self.fetch_timestamp,
                freshness_status=self.freshness_status,
                source_url=self.source_url,
            )

        formatted_lines = [
            ", ".join(f"{k}={format_sql_price_cell(k, v)}" for k, v in r.items())
            for r in rows
        ]
        if truncated:
            formatted_lines.append(
                f"[RESULT TRUNCATED: Showing first {MAX_SQL_RESULT_ROWS} rows; additional matching rows exist.]"
            )
        return LocalSQLResult(
            execution_status="success",
            backend="POSTGRESQL",
            sql_query=val.normalized_sql,
            rows=rows,
            returned_information="\n".join(formatted_lines),
            truncated=truncated,
            returned_row_count=len(rows),
            pricing_region=self.pricing_region,
            pricing_location=self.pricing_location,
            dataset_name=self.dataset_name,
            publication_or_effective_date=self.publication_or_effective_date,
            fetch_timestamp=self.fetch_timestamp,
            freshness_status=self.freshness_status,
            source_url=self.source_url,
        )

