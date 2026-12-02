"""
Genuine local read-only SQLite database adapter over ec2_pricing_762.csv.

Enforces AthenaGuard validation BEFORE SQLite execution, excludes the
unpopulated/unverified `linux_spot_minimum_cost_hourly` column from the
approved local schema (defense-in-depth so zero Spot values can never be
misrepresented as free pricing), and labels the backend as LOCAL_SQLITE.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import logging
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

    return None


class LocalEC2Database:
    """In-memory read-only SQLite database backed by ec2_pricing_762.csv."""

    def __init__(
        self,
        csv_path: Path = DEFAULT_PRICING_CSV_PATH,
        guard: Optional[AthenaGuard] = None,
    ) -> None:
        self.csv_path = csv_path
        self.guard = guard or build_local_athena_guard()
        self.row_count: int = 0
        self.zero_spot_rows: int = 0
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
                linux_reserved_cost_1_year_hourly REAL NOT NULL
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
                    spot_val = float((row.get("Linux_Spot_Minimum_Cost_Hourly") or "0").strip())
                    if spot_val == 0.0:
                        self.zero_spot_rows += 1
                    batch.append(
                        (
                            row["Instance_Name_Alias"].strip(),
                            row["Instance_Name"].strip(),
                            float(row["Instance_Memory_GiB"].strip()),
                            int(float(row["Number_vCPUs"].strip())),
                            row["Instance_Storage_Type_and_Capacity"].strip(),
                            row["Network_Performance"].strip(),
                            float(row["On_Demand_hourly_price"].strip()),
                            float(row["Linux_Reserved_Cost_1_Year_Hourly"].strip()),
                        )
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Pricing CSV invalid value at row {row_num}: {exc}"
                    ) from exc
            if not batch:
                raise ValueError("Pricing CSV contains 0 data rows.")
            self._conn.executemany(
                "INSERT INTO ec2_pricing VALUES (?, ?, ?, ?, ?, ?, ?, ?)", batch
            )
            self.row_count = len(batch)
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
                sql_query=val.normalized_sql,
                rows=[],
                returned_information="",
                truncated=False,
                returned_row_count=0,
            )

        formatted_lines = []
        for r in rows:
            parts = []
            for k, v in r.items():
                if "price" in k or "hourly" in k:
                    parts.append(f"{k}=${v}")
                else:
                    parts.append(f"{k}={v}")
            formatted_lines.append(", ".join(parts))

        if truncated:
            formatted_lines.append(
                f"[RESULT TRUNCATED: Showing first {MAX_SQL_RESULT_ROWS} rows; additional matching rows exist.]"
            )

        return LocalSQLResult(
            execution_status="success",
            sql_query=val.normalized_sql,
            rows=rows,
            returned_information="\n".join(formatted_lines),
            truncated=truncated,
            returned_row_count=len(rows),
        )

