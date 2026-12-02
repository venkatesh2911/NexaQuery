"""
AthenaGuard: SQL security validation, allow-list enforcement, query limit
enforcement, Athena error classification, and single-attempt controlled repair.

This module is intentionally independent of AWS connectivity and can be
imported and tested locally without AWS credentials or LlamaIndex.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import os
import re
from typing import Callable, Dict, Optional, Set, Tuple

import sqlglot
from sqlglot import Tokenizer, exp
from sqlglot.errors import ParseError, TokenError

logger = logging.getLogger(__name__)

# Actual EC2 pricing table and columns from assets/data_query_data_source/ec2_pricing/ec2_pricing_762.csv
# (AWS Glue Crawler lowercases column names in the Glue Data Catalog / Athena).
DEFAULT_ALLOWED_TABLE = "ec2_pricing"
DEFAULT_ALLOWED_COLUMNS: frozenset[str] = frozenset(
    {
        "instance_name_alias",
        "instance_name",
        "instance_memory_gib",
        "number_vcpus",
        "instance_storage_type_and_capacity",
        "network_performance",
        "on_demand_hourly_price",
        "linux_reserved_cost_1_year_hourly",
        "linux_spot_minimum_cost_hourly",
    }
)
DEFAULT_MAX_LIMIT = 100


class ErrorCategory(str, Enum):
    """Structured error categories for AthenaGuard."""

    SQL_VALIDATION_ERROR = "SQL_VALIDATION_ERROR"
    SQL_SYNTAX_ERROR = "SQL_SYNTAX_ERROR"
    ATHENA_PERMISSION_ERROR = "ATHENA_PERMISSION_ERROR"
    ATHENA_RESOURCE_ERROR = "ATHENA_RESOURCE_ERROR"
    ATHENA_TIMEOUT = "ATHENA_TIMEOUT"
    ATHENA_EXECUTION_ERROR = "ATHENA_EXECUTION_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


NON_RETRYABLE_CATEGORIES: frozenset[ErrorCategory] = frozenset(
    {
        ErrorCategory.SQL_VALIDATION_ERROR,
        ErrorCategory.ATHENA_PERMISSION_ERROR,
        ErrorCategory.ATHENA_TIMEOUT,
        ErrorCategory.UNKNOWN_ERROR,
    }
)

REPAIRABLE_CATEGORIES: frozenset[ErrorCategory] = frozenset(
    {
        ErrorCategory.SQL_SYNTAX_ERROR,
        ErrorCategory.ATHENA_RESOURCE_ERROR,
        ErrorCategory.ATHENA_EXECUTION_ERROR,
    }
)


@dataclass(frozen=True)
class AthenaGuardConfig:
    """Centralized configuration for AthenaGuard."""

    allowed_tables: frozenset[str] = frozenset({DEFAULT_ALLOWED_TABLE})
    allowed_columns_by_table: dict[str, frozenset[str]] = field(
        default_factory=lambda: {DEFAULT_ALLOWED_TABLE: DEFAULT_ALLOWED_COLUMNS}
    )
    allowed_schemas: frozenset[str] = field(default_factory=frozenset)
    max_limit: int = DEFAULT_MAX_LIMIT
    max_repair_attempts: int = 1
    dialect: str = "athena"

    @classmethod
    def from_env(cls, database_name: Optional[str] = None) -> "AthenaGuardConfig":
        """Build configuration from environment variables with safe defaults."""
        raw_limit = os.environ.get("ATHENA_GUARD_MAX_LIMIT", str(DEFAULT_MAX_LIMIT))
        try:
            max_limit = max(1, int(raw_limit))
        except ValueError:
            max_limit = DEFAULT_MAX_LIMIT

        schemas: frozenset[str] = (
            frozenset({database_name.strip().lower()})
            if database_name and database_name.strip()
            else frozenset()
        )
        return cls(allowed_schemas=schemas, max_limit=max_limit)


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating and normalizing a SQL query."""

    is_valid: bool
    normalized_sql: Optional[str] = None
    error_category: Optional[ErrorCategory] = None
    error_message: Optional[str] = None
    applied_limit: Optional[int] = None


@dataclass(frozen=True)
class ClassifiedError:
    """Structured error classification with safe user message and diagnostics."""

    category: ErrorCategory
    safe_message: str
    diagnostic_detail: str
    is_repairable: bool


@dataclass
class ExecutionRecord:
    """Audit record of a guarded SQL execution and optional single repair."""

    original_sql: str
    validated_sql: Optional[str] = None
    repaired_sql: Optional[str] = None
    repair_attempted: bool = False
    repair_succeeded: bool = False
    error_category: Optional[ErrorCategory] = None
    safe_error_message: Optional[str] = None
    diagnostic_detail: Optional[str] = None


class AthenaGuardError(Exception):
    """Raised when SQL validation or guarded execution fails."""

    def __init__(
        self,
        category: ErrorCategory,
        safe_message: str,
        diagnostic_detail: str = "",
        record: Optional[ExecutionRecord] = None,
    ) -> None:
        super().__init__(safe_message)
        self.category = category
        self.safe_message = safe_message
        self.diagnostic_detail = diagnostic_detail
        self.record = record


def _sanitize_diagnostic(text: str) -> str:
    """Redact potential AWS account IDs, ARNs, S3 paths, or credentials from messages."""
    redacted = re.sub(r"arn:aws:[a-zA-Z0-9\-_/:*]+", "[REDACTED_ARN]", text)
    redacted = re.sub(r"s3://[^\s'\"`]+", "[REDACTED_S3_PATH]", redacted)
    redacted = re.sub(r"\bAKIA[0-9A-Z]{16}\b", "[REDACTED_KEY]", redacted)
    return redacted


def classify_athena_error(exc: Exception) -> ClassifiedError:
    """
    Classify an Athena / SQLAlchemy exception into a structured ErrorCategory
    with a safe, user-facing message.
    """
    if isinstance(exc, AthenaGuardError):
        return ClassifiedError(
            category=exc.category,
            safe_message=exc.safe_message,
            diagnostic_detail=_sanitize_diagnostic(exc.diagnostic_detail or str(exc)),
            is_repairable=exc.category in REPAIRABLE_CATEGORIES,
        )

    raw = str(exc)
    lowered = raw.lower()
    diag = _sanitize_diagnostic(raw)

    if any(
        kw in lowered
        for kw in (
            "accessdenied",
            "access denied",
            "not authorized",
            "insufficientpermissions",
            "insufficient permissions",
            "unauthorized",
            "forbidden",
        )
    ):
        return ClassifiedError(
            category=ErrorCategory.ATHENA_PERMISSION_ERROR,
            safe_message="Query execution was blocked due to insufficient database permissions.",
            diagnostic_detail=diag,
            is_repairable=False,
        )

    if any(
        kw in lowered
        for kw in (
            "timeout",
            "timed out",
            "querytimeout",
            "deadline exceeded",
        )
    ):
        return ClassifiedError(
            category=ErrorCategory.ATHENA_TIMEOUT,
            safe_message="The database query timed out before completing.",
            diagnostic_detail=diag,
            is_repairable=False,
        )

    if any(
        kw in lowered
        for kw in (
            "syntax_error",
            "syntax error",
            "parseexception",
            "mismatched input",
            "extraneous input",
            "no viable alternative",
        )
    ):
        return ClassifiedError(
            category=ErrorCategory.SQL_SYNTAX_ERROR,
            safe_message="The generated SQL query had a syntax error.",
            diagnostic_detail=diag,
            is_repairable=True,
        )

    if any(
        kw in lowered
        for kw in (
            "table_not_found",
            "column_not_found",
            "schema_not_found",
            "entitynotfoundexception",
            "does not exist",
            "cannot be resolved",
            "no such table",
            "no such column",
        )
    ):
        return ClassifiedError(
            category=ErrorCategory.ATHENA_RESOURCE_ERROR,
            safe_message="The query referenced a table or column that could not be resolved.",
            diagnostic_detail=diag,
            is_repairable=True,
        )

    if any(
        kw in lowered
        for kw in (
            "invalidrequestexception",
            "type_mismatch",
            "invalid_function_argument",
            "division_by_zero",
            "operationalerror",
            "databaseerror",
            "programmingerror",
            "is invalid sql",
            "athena",
        )
    ):
        return ClassifiedError(
            category=ErrorCategory.ATHENA_EXECUTION_ERROR,
            safe_message="The database query failed during execution.",
            diagnostic_detail=diag,
            is_repairable=True,
        )

    return ClassifiedError(
        category=ErrorCategory.UNKNOWN_ERROR,
        safe_message="An unexpected error occurred while processing the database query.",
        diagnostic_detail=diag,
        is_repairable=False,
    )


class AthenaGuard:
    """
    Validates, normalizes, and executes SQL queries against Athena with
    strict read-only enforcement, allow-lists, row limits, and at most one
    controlled repair attempt.
    """

    def __init__(self, config: Optional[AthenaGuardConfig] = None) -> None:
        self.config = config or AthenaGuardConfig()
        self._all_allowed_columns: frozenset[str] = frozenset(
            col.lower()
            for cols in self.config.allowed_columns_by_table.values()
            for col in cols
        )

    def _reject(self, category: ErrorCategory, message: str) -> ValidationResult:
        return ValidationResult(
            is_valid=False,
            normalized_sql=None,
            error_category=category,
            error_message=message,
        )

    def _check_tokens_for_comments_and_multistatement(self, sql: str) -> Optional[str]:
        """Reject SQL comments and multiple semicolon-separated statements at token level."""
        try:
            tokens = Tokenizer(dialect=self.config.dialect).tokenize(sql)
        except TokenError as exc:
            return f"Malformed SQL tokens: {exc}"

        if not tokens:
            return "Empty SQL query is not allowed."

        semicolon_indices = []
        for idx, tok in enumerate(tokens):
            if tok.comments:
                return "SQL comments are not allowed."
            if tok.token_type.name == "SEMICOLON":
                semicolon_indices.append(idx)

        # Allow at most a single trailing semicolon.
        if len(semicolon_indices) > 1:
            return "Multiple SQL statements are not allowed."
        if len(semicolon_indices) == 1 and semicolon_indices[0] != len(tokens) - 1:
            return "Multiple SQL statements are not allowed."

        return None

    def _collect_cte_definitions(
        self, root: exp.Expression
    ) -> Tuple[Dict[str, Set[str]], Optional[str]]:
        """
        Collect CTE names and their output column names.
        Rejects CTEs that shadow approved base tables.
        """
        cte_columns: Dict[str, Set[str]] = {}
        for cte in root.find_all(exp.CTE):
            alias = (cte.alias_or_name or "").strip().lower()
            if not alias:
                return {}, "Unnamed CTE is not allowed."
            if alias in self.config.allowed_tables:
                return {}, f"CTE '{alias}' cannot shadow an approved table."

            cols: Set[str] = set()
            table_alias = cte.args.get("alias")
            if isinstance(table_alias, exp.TableAlias) and table_alias.columns:
                for col_ident in table_alias.columns:
                    if col_ident.name:
                        cols.add(col_ident.name.strip().lower())
            elif isinstance(cte.this, exp.Select):
                for proj in cte.this.expressions:
                    out_name = proj.alias_or_name
                    if out_name:
                        cols.add(out_name.strip().lower())
            cte_columns[alias] = cols
        return cte_columns, None

    def _validate_tables(
        self, root: exp.Expression, cte_names: Set[str]
    ) -> Optional[str]:
        tables = list(root.find_all(exp.Table))
        if not tables:
            return "Query must reference at least one approved table."

        has_base_table = False
        for tbl in tables:
            table_name = (tbl.name or "").strip().lower()
            if not table_name:
                return "Unnamed table reference is not allowed."

            if table_name in cte_names and not tbl.db and not tbl.catalog:
                continue

            if tbl.catalog:
                return f"Cross-catalog reference '{tbl.catalog}' is not allowed."

            if tbl.db:
                schema_name = tbl.db.strip().lower()
                if (
                    not self.config.allowed_schemas
                    or schema_name not in self.config.allowed_schemas
                ):
                    return f"Schema '{tbl.db}' is not in the approved allow-list."

            if table_name not in self.config.allowed_tables:
                return f"Table '{tbl.name}' is not in the approved allow-list."

            has_base_table = True

        if not has_base_table:
            return "Query must reference at least one approved base table."

        return None

    def _nearest_enclosing_select(self, node: exp.Expression) -> Optional[exp.Select]:
        """Return the nearest enclosing exp.Select for `node`."""
        cur = node.parent
        while cur is not None:
            if isinstance(cur, exp.Select):
                return cur
            cur = cur.parent
        return None

    def _is_in_clause_within_select(
        self, node: exp.Expression, select_node: exp.Select, clause_keys: Tuple[str, ...]
    ) -> bool:
        """
        True if `node` belongs to one of `clause_keys` (e.g. 'order', 'group', 'having')
        directly on `select_node`, without crossing into a nested Select.
        """
        clauses = [select_node.args.get(k) for k in clause_keys if select_node.args.get(k) is not None]
        if not clauses:
            return False

        cur: Optional[exp.Expression] = node.parent
        while cur is not None and cur is not select_node:
            if isinstance(cur, exp.Select):
                return False
            if any(cur is c for c in clauses):
                return True
            cur = cur.parent
        return False

    def _direct_from_and_join_sources(
        self, select_node: exp.Select, cte_columns: Dict[str, Set[str]]
    ) -> Tuple[Dict[str, str], Dict[str, Set[str]]]:
        """
        Return (base_table_aliases, derived_source_columns) for sources directly
        referenced in `select_node`'s FROM and JOIN clauses.
        """
        base_aliases: Dict[str, str] = {}
        derived_sources: Dict[str, Set[str]] = {}

        sources = []
        from_clause = select_node.args.get("from_")
        if from_clause is not None and from_clause.this is not None:
            sources.append(from_clause.this)
        for join_node in select_node.args.get("joins") or []:
            if join_node.this is not None:
                sources.append(join_node.this)

        for src in sources:
            if isinstance(src, exp.Table):
                tname = (src.name or "").strip().lower()
                alias = (src.alias or tname).strip().lower()
                if tname in cte_columns and not src.db and not src.catalog:
                    derived_sources[alias] = cte_columns[tname]
                elif tname in self.config.allowed_tables:
                    base_aliases[alias] = tname
            elif isinstance(src, exp.Subquery):
                sub_alias = (src.alias or "").strip().lower()
                sub_cols: Set[str] = set()
                if isinstance(src.this, exp.Select):
                    for proj in src.this.expressions:
                        out_name = proj.alias_or_name
                        if out_name:
                            sub_cols.add(out_name.strip().lower())
                if sub_alias:
                    derived_sources[sub_alias] = sub_cols
                else:
                    derived_sources["__anonymous_subquery__"] = sub_cols

        return base_aliases, derived_sources

    def _validate_columns_and_stars(
        self, root: exp.Expression, cte_columns: Dict[str, Set[str]]
    ) -> Optional[str]:
        # Reject SELECT * or table.* while permitting COUNT(*).
        for star in root.find_all(exp.Star):
            if isinstance(star.parent, exp.Count):
                continue
            return "Wildcard 'SELECT *' is not allowed; specify explicit columns."

        # Precompute per-Select scope metadata.
        select_scopes: Dict[int, Tuple[Set[str], Dict[str, str], Dict[str, Set[str]]]] = {}
        for sel in root.find_all(exp.Select):
            own_aliases: Set[str] = set()
            for proj in sel.expressions:
                if isinstance(proj, exp.Alias) and proj.alias:
                    own_aliases.add(proj.alias.strip().lower())
            base_aliases, derived_sources = self._direct_from_and_join_sources(
                sel, cte_columns
            )
            select_scopes[id(sel)] = (own_aliases, base_aliases, derived_sources)

        for col in root.find_all(exp.Column):
            if isinstance(col.this, exp.Star):
                if isinstance(col.parent, exp.Count):
                    continue
                return "Wildcard column selection is not allowed; specify explicit columns."

            col_name = (col.name or "").strip().lower()
            if not col_name:
                return "Empty column reference is not allowed."

            sel = self._nearest_enclosing_select(col)
            if sel is None:
                return "Column reference outside SELECT scope is not allowed."

            own_aliases, base_aliases, derived_sources = select_scopes[id(sel)]

            if col.db:
                schema_name = col.db.strip().lower()
                if (
                    not self.config.allowed_schemas
                    or schema_name not in self.config.allowed_schemas
                ):
                    return f"Schema '{col.db}' is not in the approved allow-list."

            if col.table:
                qualifier = col.table.strip().lower()
                if qualifier in base_aliases:
                    base_table = base_aliases[qualifier]
                    allowed = self.config.allowed_columns_by_table.get(
                        base_table, frozenset()
                    )
                    if col_name not in allowed:
                        return f"Column '{col.name}' is not allowed on table '{base_table}'."
                    continue

                if qualifier in derived_sources:
                    if col_name not in derived_sources[qualifier]:
                        return f"Column '{col.name}' is not exposed by '{col.table}'."
                    continue

                return f"Unknown table qualifier '{col.table}'."

            # Unqualified column reference:
            # 1. Alias references are ONLY allowed in ORDER BY / GROUP BY / HAVING
            #    of the same Select scope where the alias was defined.
            if col_name in own_aliases and self._is_in_clause_within_select(
                col, sel, ("order", "group", "having")
            ):
                continue

            # 2. Check derived sources (CTEs / subqueries) in this Select's FROM/JOIN.
            all_derived_cols = {
                c for cols in derived_sources.values() for c in cols
            }
            if col_name in all_derived_cols:
                continue

            # 3. If this Select queries base table(s), column must be in allow-list
            #    for those base table(s).
            if base_aliases:
                allowed_for_scope = frozenset(
                    c
                    for tbl_name in base_aliases.values()
                    for c in self.config.allowed_columns_by_table.get(
                        tbl_name, frozenset()
                    )
                )
                if col_name in allowed_for_scope:
                    continue

            return f"Column '{col.name}' is not in the approved allow-list."

        return None

    def _enforce_limit(self, root: exp.Select) -> Tuple[Optional[int], Optional[str]]:
        """
        Enforce row-count LIMIT across every SELECT scope in the AST.

        Note: SQL LIMIT caps returned rows only; it is NOT query-cost protection.
        Athena query scan cost is enforced at execution time by the Athena WorkGroup
        BytesScannedCutoffPerQuery setting.
        """
        max_limit = self.config.max_limit
        outer_effective: Optional[int] = None

        for select_node in root.find_all(exp.Select):
            limit_node = select_node.args.get("limit")
            if limit_node is None:
                if select_node is root:
                    select_node.set(
                        "limit", exp.Limit(expression=exp.Literal.number(max_limit))
                    )
                    outer_effective = max_limit
                continue

            limit_expr = limit_node.expression
            if not isinstance(limit_expr, exp.Literal) or not limit_expr.is_int:
                return None, "LIMIT must be a positive integer literal."

            try:
                requested = int(limit_expr.this)
            except (TypeError, ValueError):
                return None, "LIMIT must be a valid positive integer."

            if requested <= 0:
                return None, "LIMIT must be greater than zero."

            effective = min(requested, max_limit)
            if effective != requested:
                select_node.set(
                    "limit", exp.Limit(expression=exp.Literal.number(effective))
                )

            if select_node is root:
                outer_effective = effective

        return outer_effective, None

    def validate_and_prepare(self, sql: str) -> ValidationResult:
        """
        Parse, validate, allow-list check, and limit-enforce a SQL query.
        Fails closed on any ambiguity or parse error.
        """
        if not isinstance(sql, str) or not sql.strip():
            return self._reject(
                ErrorCategory.SQL_VALIDATION_ERROR,
                "SQL query must be a non-empty string.",
            )

        token_err = self._check_tokens_for_comments_and_multistatement(sql)
        if token_err:
            return self._reject(ErrorCategory.SQL_VALIDATION_ERROR, token_err)

        try:
            parsed_list = sqlglot.parse(sql, read=self.config.dialect)
        except ParseError as exc:
            return self._reject(
                ErrorCategory.SQL_SYNTAX_ERROR,
                f"Malformed SQL syntax: {exc}",
            )

        if len(parsed_list) != 1 or parsed_list[0] is None:
            return self._reject(
                ErrorCategory.SQL_VALIDATION_ERROR,
                "Exactly one valid SQL SELECT statement is required.",
            )

        root = parsed_list[0]

        # Strict read-only check: only SELECT statements are permitted.
        if not isinstance(root, exp.Select):
            return self._reject(
                ErrorCategory.SQL_VALIDATION_ERROR,
                f"Only SELECT queries are permitted; '{type(root).__name__.upper()}' is rejected.",
            )

        # Reject nested non-SELECT or Command nodes anywhere in the AST.
        disallowed_nodes = (
            exp.Insert,
            exp.Update,
            exp.Delete,
            exp.Drop,
            exp.Alter,
            exp.Create,
            exp.Command,
            exp.Merge,
            exp.Grant,
        )
        for node in root.walk():
            if isinstance(node, disallowed_nodes):
                return self._reject(
                    ErrorCategory.SQL_VALIDATION_ERROR,
                    f"Disallowed SQL operation '{type(node).__name__.upper()}' detected.",
                )

        # Reject SELECT ... INTO
        if root.args.get("into") is not None:
            return self._reject(
                ErrorCategory.SQL_VALIDATION_ERROR,
                "SELECT INTO is not allowed.",
            )

        cte_columns, cte_err = self._collect_cte_definitions(root)
        if cte_err:
            return self._reject(ErrorCategory.SQL_VALIDATION_ERROR, cte_err)

        table_err = self._validate_tables(root, set(cte_columns.keys()))
        if table_err:
            return self._reject(ErrorCategory.SQL_VALIDATION_ERROR, table_err)

        col_err = self._validate_columns_and_stars(root, cte_columns)
        if col_err:
            return self._reject(ErrorCategory.SQL_VALIDATION_ERROR, col_err)

        applied_limit, limit_err = self._enforce_limit(root)
        if limit_err:
            return self._reject(ErrorCategory.SQL_VALIDATION_ERROR, limit_err)

        normalized_sql = root.sql(dialect=self.config.dialect)
        return ValidationResult(
            is_valid=True,
            normalized_sql=normalized_sql,
            applied_limit=applied_limit,
        )

    def execute_with_repair(
        self,
        sql: str,
        execute_fn: Callable[[str], object],
        repair_fn: Optional[Callable[[str, ClassifiedError], str]] = None,
    ) -> Tuple[object, ExecutionRecord]:
        """
        Validate SQL, execute via `execute_fn`, and on a repairable execution
        error perform at most ONE repair attempt via `repair_fn`, re-validating
        the repaired SQL before execution.
        """
        record = ExecutionRecord(original_sql=sql)

        validation = self.validate_and_prepare(sql)
        if not validation.is_valid or not validation.normalized_sql:
            record.error_category = validation.error_category
            record.safe_error_message = validation.error_message
            raise AthenaGuardError(
                category=validation.error_category or ErrorCategory.SQL_VALIDATION_ERROR,
                safe_message=validation.error_message or "SQL validation failed.",
                diagnostic_detail=validation.error_message or "",
                record=record,
            )

        record.validated_sql = validation.normalized_sql

        try:
            result = execute_fn(validation.normalized_sql)
            return result, record
        except Exception as first_exc:
            classified = classify_athena_error(first_exc)
            record.error_category = classified.category
            record.safe_error_message = classified.safe_message
            record.diagnostic_detail = classified.diagnostic_detail

            if (
                not classified.is_repairable
                or repair_fn is None
                or self.config.max_repair_attempts < 1
            ):
                raise AthenaGuardError(
                    category=classified.category,
                    safe_message=classified.safe_message,
                    diagnostic_detail=classified.diagnostic_detail,
                    record=record,
                ) from first_exc

        # Exactly ONE controlled repair attempt
        record.repair_attempted = True
        try:
            repaired_candidate = repair_fn(record.validated_sql, classified)
        except Exception as repair_gen_exc:
            raise AthenaGuardError(
                category=classified.category,
                safe_message=classified.safe_message,
                diagnostic_detail=(
                    f"Initial error: {classified.diagnostic_detail} | "
                    f"Repair generation failed: {_sanitize_diagnostic(str(repair_gen_exc))}"
                ),
                record=record,
            ) from repair_gen_exc

        repaired_validation = self.validate_and_prepare(repaired_candidate)
        if not repaired_validation.is_valid or not repaired_validation.normalized_sql:
            record.error_category = repaired_validation.error_category
            record.safe_error_message = repaired_validation.error_message
            raise AthenaGuardError(
                category=repaired_validation.error_category
                or ErrorCategory.SQL_VALIDATION_ERROR,
                safe_message=(
                    repaired_validation.error_message
                    or "Repaired SQL failed security validation."
                ),
                diagnostic_detail=(
                    f"Initial error: {classified.diagnostic_detail} | "
                    f"Repaired SQL rejected: {repaired_validation.error_message}"
                ),
                record=record,
            )

        record.repaired_sql = repaired_validation.normalized_sql

        try:
            result = execute_fn(repaired_validation.normalized_sql)
            record.repair_succeeded = True
            record.error_category = None
            record.safe_error_message = None
            return result, record
        except Exception as second_exc:
            second_classified = classify_athena_error(second_exc)
            record.error_category = second_classified.category
            record.safe_error_message = second_classified.safe_message
            record.diagnostic_detail = (
                f"Initial error: {classified.diagnostic_detail} | "
                f"Retry error: {second_classified.diagnostic_detail}"
            )
            raise AthenaGuardError(
                category=second_classified.category,
                safe_message=second_classified.safe_message,
                diagnostic_detail=record.diagnostic_detail,
                record=record,
            ) from second_exc
