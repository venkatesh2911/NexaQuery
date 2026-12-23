"""
Model C: Structured Database Query Planner & Safe SQL Compiler.

Converts supported natural-language database questions into structured JSON
query plans (table, select, filters, group_by, aggregates, sort, limit),
compiles them deterministically into read-only SQL, and validates through
AthenaGuard before execution.

NEVER executes unrestricted model-generated SQL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ACTION_LAMBDA_DIR = REPO_ROOT / "code" / "lambdas" / "action-lambda"
LOCAL_RUNTIME_DIR = REPO_ROOT / "code" / "local_runtime"
for _p in (str(ACTION_LAMBDA_DIR), str(LOCAL_RUNTIME_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from athena_guard import AthenaGuard, AthenaGuardConfig  # noqa: E402

EC2_PRICING_VERIFIED_COLUMNS: frozenset[str] = frozenset(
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

_DEFAULT_SELECT_COLS: List[str] = [
    "instance_name",
    "number_vcpus",
    "instance_memory_gib",
    "on_demand_hourly_price",
    "linux_reserved_cost_1_year_hourly",
    "network_performance",
]

_INSTANCE_RE = re.compile(
    r"\b([a-z][0-9][a-z0-9\-]*\.(?:nano|micro|small|medium|large|[0-9]*xlarge|metal(?:-[0-9]+xl)?))\b",
    re.IGNORECASE,
)
_PRICE_LT_RE = re.compile(
    r"\b(?:under|below|less than|cheaper than|at most|<=)\s*\$?\s*(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_PRICE_GT_RE = re.compile(
    r"\b(?:over|above|more than|greater than|at least|>=)\s*\$?\s*(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_VCPU_NUM_RE = re.compile(
    r"\b(\d+)\s*(?:\+\s*)?(?:vcpus?|cpus?|cores?)\b",
    re.IGNORECASE,
)
_MEM_NUM_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:gib|gb)\b",
    re.IGNORECASE,
)
_TOP_N_RE = re.compile(r"\b(?:top|first|lowest|cheapest|show)\s+(\d{1,2})\b", re.IGNORECASE)
_FAMILY_RE = re.compile(r"\b([a-z][0-9][a-z]?)(?:\s+family|\s+series|\s+instances?)\b", re.IGNORECASE)
_DESTRUCTIVE_RE = re.compile(
    r"\b(?:drop|delete|truncate|insert|update|alter|create|grant|revoke|wipe|erase|purge|modify)\b"
    r"(?:\s+(?:the|all|every|existing|fake|new|old|my|this|ec2_pricing|ec2|pricing)){0,4}"
    r"\s*(?:table|tables|from|into|database|databases|records?|rows?|schema|dataset|prices?)?\b",
    re.IGNORECASE,
)
_DESTRUCTIVE_ACTION_VERB_RE = re.compile(
    r"\b(?:drop|delete|truncate|insert|update|alter|grant|revoke|wipe|erase|purge)\b",
    re.IGNORECASE,
)


@dataclass
class QueryPlan:
    table: str
    select: List[str]
    filters: List[Dict[str, Any]] = field(default_factory=list)
    group_by: List[str] = field(default_factory=list)
    aggregates: List[Dict[str, str]] = field(default_factory=list)
    sort: List[Dict[str, str]] = field(default_factory=list)
    limit: int = 10
    plan_type: str = "structured_read_only"
    confidence: float = 0.9
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_limit(lowered: str, default: int = 10) -> int:
    m = _TOP_N_RE.search(lowered)
    if m:
        val = int(m.group(1))
        return max(1, min(val, 50))
    return default


def plan_database_query(query: str) -> Optional[QueryPlan]:
    """
    Convert a supported natural-language EC2 pricing/spec question into a
    validated QueryPlan. Returns None if destructive, Spot-only, or unsupported.
    """
    if not isinstance(query, str) or not query.strip():
        return None
    lowered = query.lower().strip()

    # Never plan destructive or Spot queries (Spot column is unpopulated/unverified)
    if _DESTRUCTIVE_ACTION_VERB_RE.search(lowered) or _DESTRUCTIVE_RE.search(lowered) and "missing" not in lowered:
        if _DESTRUCTIVE_ACTION_VERB_RE.search(lowered):
            return None
    if "spot" in lowered or "linux_spot_minimum_cost_hourly" in lowered:
        return None

    instances = list(dict.fromkeys(m.lower() for m in _INSTANCE_RE.findall(query)))
    include_storage = any(k in lowered for k in ("storage", "nvme", "ssd", "ebs-only", "disk"))
    select_cols = list(_DEFAULT_SELECT_COLS)
    if include_storage and "instance_storage_type_and_capacity" not in select_cols:
        select_cols.append("instance_storage_type_and_capacity")

    # 1. Exact comparison or multi-instance lookup
    if len(instances) >= 2:
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=[{"field": "instance_name", "op": "IN", "value": instances[:10]}],
            sort=[{"field": "on_demand_hourly_price", "direction": "ASC"}],
            limit=20,
            notes="Multi-instance lookup/comparison plan.",
        )

    # 2. Single specific instance lookup (works inside HYBRID questions too!)
    if len(instances) == 1:
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=[{"field": "instance_name", "op": "=", "value": instances[0]}],
            limit=5,
            notes=f"Single-instance lookup for {instances[0]}.",
        )

    # 3. Grouping / aggregation queries
    if (
        any(k in lowered for k in ("how many", "count", "all available", "list all", "categories", "breakdown"))
        and "network performance" in lowered
    ):
        return QueryPlan(
            table="ec2_pricing",
            select=["network_performance"],
            group_by=["network_performance"],
            aggregates=[{"func": "COUNT", "field": "*", "alias": "instance_count"}],
            sort=[{"field": "instance_count", "direction": "DESC"}],
            limit=25,
            notes="Grouped instance count by network performance category.",
        )

    # Missing Reserved pricing records (SQL NULL must remain NULL, never 0!)
    if "missing" in lowered and "reserved" in lowered:
        return QueryPlan(
            table="ec2_pricing",
            select=[
                "instance_name",
                "number_vcpus",
                "instance_memory_gib",
                "on_demand_hourly_price",
                "linux_reserved_cost_1_year_hourly",
            ],
            filters=[{"field": "linux_reserved_cost_1_year_hourly", "op": "IS_NULL", "value": True}],
            sort=[{"field": "on_demand_hourly_price", "direction": "ASC"}],
            limit=_extract_limit(lowered, default=15),
            confidence=0.9,
            notes="Records where 1-year Reserved price is SQL NULL (unavailable in source).",
        )

    # General memory + pricing comparison without specific instance names
    if "compare" in lowered and "memory" in lowered and ("price" in lowered or "pricing" in lowered):
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=[{"field": "on_demand_hourly_price", "op": "IS_NOT_NULL", "value": True}],
            sort=[{"field": "instance_memory_gib", "direction": "ASC"}, {"field": "on_demand_hourly_price", "direction": "ASC"}],
            limit=_extract_limit(lowered, default=10),
            confidence=0.86,
            notes="Memory and On-Demand hourly pricing comparison across EC2 instances.",
        )

    if any(k in lowered for k in ("how many", "count")) and any(
        k in lowered for k in ("instance", "ec2", "row", "record")
    ):
        return QueryPlan(
            table="ec2_pricing",
            select=[],
            aggregates=[{"func": "COUNT", "field": "*", "alias": "instance_count"}],
            limit=1,
            notes="Total EC2 pricing row count.",
        )

    if any(k in lowered for k in ("average", "avg")) and any(
        k in lowered for k in ("price", "cost", "hourly")
    ):
        return QueryPlan(
            table="ec2_pricing",
            select=[],
            aggregates=[
                {"func": "AVG", "field": "on_demand_hourly_price", "alias": "avg_on_demand_hourly_price"},
                {"func": "COUNT", "field": "*", "alias": "instance_count"},
            ],
            limit=1,
            notes="Average On-Demand hourly price across available records.",
        )

    # 4. Superlatives & flexible ranking queries
    filters: List[Dict[str, Any]] = []
    m_lt = _PRICE_LT_RE.search(lowered)
    if m_lt:
        filters.append({"field": "on_demand_hourly_price", "op": "<=", "value": float(m_lt.group(1))})
    m_gt = _PRICE_GT_RE.search(lowered)
    if m_gt and "vcpu" not in lowered and "cpu" not in lowered and "gib" not in lowered:
        filters.append({"field": "on_demand_hourly_price", "op": ">=", "value": float(m_gt.group(1))})
    m_vcpu = _VCPU_NUM_RE.search(lowered)
    if m_vcpu:
        op = ">=" if any(w in lowered for w in ("at least", "more than", "over", "minimum", "min ")) else "="
        filters.append({"field": "number_vcpus", "op": op, "value": int(m_vcpu.group(1))})
    m_mem = _MEM_NUM_RE.search(lowered)
    if m_mem:
        op = ">=" if any(w in lowered for w in ("at least", "more than", "over", "minimum", "min ")) else "="
        filters.append({"field": "instance_memory_gib", "op": op, "value": float(m_mem.group(1))})

    # Optional instance-family prefix filter (e.g., "t3 instances", "m5 family")
    fam_match = _FAMILY_RE.search(lowered)
    if fam_match and not filters:
        fam = fam_match.group(1).lower()
        if fam in {"t2", "t3", "t3a", "t4g", "m5", "m6i", "m6g", "c5", "c6i", "c6g", "r5", "r6i", "a1", "i3"}:
            filters.append({"field": "instance_name", "op": "LIKE_PREFIX", "value": f"{fam}."})

    is_reserved = "reserved" in lowered
    is_lowest = any(k in lowered for k in ("cheapest", "lowest", "least expensive", "budget", "affordable"))
    is_highest = any(k in lowered for k in ("most expensive", "highest price", "priciest"))
    is_most_mem = any(k in lowered for k in ("most memory", "highest memory", "largest memory", "most ram"))
    is_most_cpu = any(k in lowered for k in ("most cpu", "most vcpu", "highest vcpu", "most cores"))
    is_records_request = any(
        k in lowered
        for k in (
            "pricing record",
            "pricing records",
            "price record",
            "available pricing",
            "instance record",
            "instance records",
            "available instances",
            "list instances",
            "show instances",
            "show pricing",
            "pricing table",
            "pricing database",
            "compare the pricing",
        )
    )

    if is_reserved and (is_records_request or "price" in lowered or "pricing" in lowered or "record" in lowered):
        res_filters = list(filters) + [{"field": "linux_reserved_cost_1_year_hourly", "op": "IS_NOT_NULL", "value": True}]
        return QueryPlan(
            table="ec2_pricing",
            select=[
                "instance_name",
                "number_vcpus",
                "instance_memory_gib",
                "on_demand_hourly_price",
                "linux_reserved_cost_1_year_hourly",
            ],
            filters=res_filters,
            sort=[{"field": "linux_reserved_cost_1_year_hourly", "direction": "ASC"}],
            limit=_extract_limit(lowered, default=10),
            confidence=0.88,
            notes="Non-null 1-year Standard No-Upfront Linux Reserved pricing records.",
        )

    if is_lowest:
        lim = _extract_limit(lowered, default=10 if "available" in lowered or "prices" in lowered else 5)
        low_filters = list(filters) + [{"field": "on_demand_hourly_price", "op": "IS_NOT_NULL", "value": True}]
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=low_filters,
            sort=[{"field": "on_demand_hourly_price", "direction": "ASC"}],
            limit=lim,
            confidence=0.92,
            notes="Lowest available On-Demand EC2 hourly prices.",
        )

    if is_highest:
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=filters,
            sort=[{"field": "on_demand_hourly_price", "direction": "DESC"}],
            limit=_extract_limit(lowered, default=5),
            confidence=0.92,
            notes="Highest On-Demand EC2 hourly prices.",
        )

    if is_most_mem:
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=filters,
            sort=[{"field": "instance_memory_gib", "direction": "DESC"}],
            limit=_extract_limit(lowered, default=5),
            confidence=0.9,
            notes="Instances ordered by highest memory (GiB).",
        )

    if is_most_cpu:
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=filters,
            sort=[{"field": "number_vcpus", "direction": "DESC"}],
            limit=_extract_limit(lowered, default=5),
            confidence=0.9,
            notes="Instances ordered by highest vCPU count.",
        )

    if filters:
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=filters,
            sort=[{"field": "on_demand_hourly_price", "direction": "ASC"}],
            limit=_extract_limit(lowered, default=10),
            confidence=0.85,
            notes="Filtered EC2 pricing/spec records.",
        )

    if is_records_request or (include_storage and any(k in lowered for k in ("instance", "record", "show", "table", "corresponding"))):
        return QueryPlan(
            table="ec2_pricing",
            select=select_cols,
            filters=[{"field": "on_demand_hourly_price", "op": "IS_NOT_NULL", "value": True}],
            sort=[{"field": "on_demand_hourly_price", "direction": "ASC"}],
            limit=_extract_limit(lowered, default=10),
            confidence=0.82,
            notes="Representative EC2 pricing and specification records ordered by On-Demand hourly price.",
        )

    return None


def _escape_sql_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value).replace("'", "''")
    # Reject semicolons / comment tokens inside literals defensively
    text = text.replace(";", "").replace("--", "")
    return f"'{text}'"


def compile_query_plan_to_sql(plan: QueryPlan) -> str:
    """Deterministically compile an allowlisted QueryPlan into read-only SQL."""
    if plan.table != "ec2_pricing":
        raise ValueError(f"Table '{plan.table}' is not allowlisted.")

    select_parts: List[str] = []
    for col in plan.select:
        if col not in EC2_PRICING_VERIFIED_COLUMNS:
            raise ValueError(f"Column '{col}' is not allowlisted.")
        select_parts.append(col)

    for agg in plan.aggregates:
        func = str(agg.get("func", "")).upper()
        fld = str(agg.get("field", ""))
        alias = str(agg.get("alias", "")).strip()
        if func not in {"COUNT", "AVG", "MIN", "MAX", "SUM"}:
            raise ValueError(f"Aggregate function '{func}' is not allowlisted.")
        if fld != "*" and fld not in EC2_PRICING_VERIFIED_COLUMNS:
            raise ValueError(f"Aggregate column '{fld}' is not allowlisted.")
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", alias):
            raise ValueError(f"Invalid aggregate alias '{alias}'.")
        select_parts.append(f"{func}({fld}) AS {alias}")

    if not select_parts:
        raise ValueError("QueryPlan must specify at least one select column or aggregate.")

    sql = f"SELECT {', '.join(select_parts)} FROM {plan.table}"

    where_clauses: List[str] = []
    for flt in plan.filters:
        fld = str(flt.get("field", ""))
        op = str(flt.get("op", "")).upper()
        val = flt.get("value")
        if fld not in EC2_PRICING_VERIFIED_COLUMNS:
            raise ValueError(f"Filter column '{fld}' is not allowlisted.")
        if op == "=":
            if isinstance(val, str):
                where_clauses.append(f"LOWER({fld}) = {_escape_sql_literal(val.lower())}")
            else:
                where_clauses.append(f"{fld} = {_escape_sql_literal(val)}")
        elif op == "IN" and isinstance(val, list) and val:
            vals = ", ".join(_escape_sql_literal(str(v).lower()) for v in val[:10])
            where_clauses.append(f"LOWER({fld}) IN ({vals})")
        elif op == "LIKE_PREFIX" and isinstance(val, str):
            safe_prefix = re.sub(r"[^a-z0-9.]", "", val.lower())
            where_clauses.append(f"LOWER({fld}) LIKE '{safe_prefix}%'")
        elif op in {"<", "<=", ">", ">="} and isinstance(val, (int, float)):
            where_clauses.append(f"{fld} {op} {val}")
        elif op == "IS_NOT_NULL":
            where_clauses.append(f"{fld} IS NOT NULL")
        elif op == "IS_NULL":
            where_clauses.append(f"{fld} IS NULL")
        else:
            raise ValueError(f"Unsupported filter operator '{op}' for field '{fld}'.")

    if where_clauses:
        sql += " WHERE " + " AND ".join(where_clauses)

    if plan.group_by:
        for col in plan.group_by:
            if col not in EC2_PRICING_VERIFIED_COLUMNS:
                raise ValueError(f"Group-by column '{col}' is not allowlisted.")
        sql += " GROUP BY " + ", ".join(plan.group_by)

    allowed_sort_fields = EC2_PRICING_VERIFIED_COLUMNS | {
        str(a.get("alias", "")) for a in plan.aggregates
    }
    if plan.sort:
        order_parts: List[str] = []
        for s in plan.sort:
            sf = str(s.get("field", ""))
            sd = str(s.get("direction", "ASC")).upper()
            if sf not in allowed_sort_fields or sd not in {"ASC", "DESC"}:
                raise ValueError(f"Invalid sort directive: {sf} {sd}")
            order_parts.append(f"{sf} {sd}")
        sql += " ORDER BY " + ", ".join(order_parts)

    lim = max(1, min(int(plan.limit), 100))
    sql += f" LIMIT {lim}"
    return sql


def validate_and_compile_plan(
    query: str,
    *,
    max_limit: int = 100,
) -> Tuple[Optional[QueryPlan], Optional[str], str, Optional[str]]:
    """
    Plan -> compile -> validate through AthenaGuard.
    Returns (plan, sql_or_none, validation_status, error_message_or_none).
    """
    plan = plan_database_query(query)
    if plan is None:
        return None, None, "NOT_PLANNED", "Could not map question to a structured allowlisted query plan."

    try:
        sql = compile_query_plan_to_sql(plan)
    except ValueError as exc:
        return plan, None, "REJECTED", str(exc)

    guard = AthenaGuard(
        AthenaGuardConfig(
            allowed_tables=frozenset({"ec2_pricing"}),
            allowed_columns_by_table={"ec2_pricing": EC2_PRICING_VERIFIED_COLUMNS},
            max_limit=max_limit,
        )
    )
    decision = guard.validate_and_prepare(sql)
    if not decision.is_valid:
        return plan, sql, "BLOCKED", decision.error_message or "Blocked by AthenaGuard."
    return plan, decision.normalized_sql or sql, "VALID", None
