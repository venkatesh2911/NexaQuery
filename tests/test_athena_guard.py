"""
Unit tests for AthenaGuard SQL validation, allow-listing, limit enforcement,
error classification, single-attempt controlled repair, and action-lambda integration.

All tests run locally with mocked Athena execution and require no AWS credentials.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ACTION_LAMBDA_DIR = (
    Path(__file__).resolve().parent.parent / "code" / "lambdas" / "action-lambda"
)
if str(ACTION_LAMBDA_DIR) not in sys.path:
    sys.path.insert(0, str(ACTION_LAMBDA_DIR))

from athena_guard import (  # noqa: E402
    AthenaGuard,
    AthenaGuardConfig,
    AthenaGuardError,
    ErrorCategory,
    classify_athena_error,
)


class TestAthenaGuardValidation(unittest.TestCase):
    """Tests 1–16: SQL parsing, allow-list, limit enforcement, and security rejections."""

    def setUp(self) -> None:
        self.guard = AthenaGuard(
            AthenaGuardConfig(
                allowed_schemas=frozenset({"chatbot_stack_text2sql_db"}),
                max_limit=50,
            )
        )

    def test_01_valid_select_query(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing"
        )
        self.assertTrue(res.is_valid)
        self.assertIsNotNone(res.normalized_sql)
        self.assertIn("SELECT", res.normalized_sql.upper())
        self.assertEqual(res.applied_limit, 50)

    def test_02_select_with_where(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name, on_demand_hourly_price "
            "FROM ec2_pricing WHERE number_vcpus >= 4"
        )
        self.assertTrue(res.is_valid)
        self.assertIn("WHERE", res.normalized_sql.upper())

    def test_03_select_with_order_by(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name, on_demand_hourly_price "
            "FROM ec2_pricing ORDER BY on_demand_hourly_price ASC"
        )
        self.assertTrue(res.is_valid)
        self.assertIn("ORDER BY", res.normalized_sql.upper())

    def test_04_select_with_group_by(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT network_performance, COUNT(*) AS instance_count, "
            "MIN(on_demand_hourly_price) AS min_price "
            "FROM ec2_pricing GROUP BY network_performance ORDER BY min_price ASC"
        )
        self.assertTrue(res.is_valid)
        self.assertIn("GROUP BY", res.normalized_sql.upper())

    def test_05_select_with_existing_valid_limit(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 5"
        )
        self.assertTrue(res.is_valid)
        self.assertEqual(res.applied_limit, 5)
        self.assertIn("LIMIT 5", res.normalized_sql.upper())

    def test_06_select_without_limit_adds_default_max(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name FROM ec2_pricing"
        )
        self.assertTrue(res.is_valid)
        self.assertEqual(res.applied_limit, 50)
        self.assertIn("LIMIT 50", res.normalized_sql.upper())

    def test_07_excessive_limit_is_clamped_to_max(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name FROM ec2_pricing LIMIT 5000"
        )
        self.assertTrue(res.is_valid)
        self.assertEqual(res.applied_limit, 50)
        self.assertIn("LIMIT 50", res.normalized_sql.upper())
        self.assertNotIn("5000", res.normalized_sql)

    def test_08_drop_rejection(self) -> None:
        res = self.guard.validate_and_prepare("DROP TABLE ec2_pricing")
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_09_delete_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "DELETE FROM ec2_pricing WHERE instance_name = 't3.micro'"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_10_update_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "UPDATE ec2_pricing SET on_demand_hourly_price = 0.0"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_11_insert_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "INSERT INTO ec2_pricing (instance_name) VALUES ('fake.xlarge')"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_12_multiple_statement_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name FROM ec2_pricing LIMIT 1; DROP TABLE ec2_pricing;"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_13_unknown_table_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name FROM secret_users LIMIT 5"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_13b_unauthorized_schema_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT table_name FROM information_schema.tables LIMIT 5"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_14_unknown_column_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name, non_existent_secret_col FROM ec2_pricing LIMIT 5"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_14b_select_star_rejection(self) -> None:
        res = self.guard.validate_and_prepare("SELECT * FROM ec2_pricing LIMIT 5")
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_15_malformed_sql_rejection(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT FROM WHERE ec2_pricing ((("
        )
        self.assertFalse(res.is_valid)
        self.assertIn(
            res.error_category,
            (ErrorCategory.SQL_SYNTAX_ERROR, ErrorCategory.SQL_VALIDATION_ERROR),
        )

    def test_16_sql_comment_and_injection_attempts(self) -> None:
        injections = [
            "SELECT instance_name FROM ec2_pricing -- bypass limit",
            "SELECT instance_name FROM ec2_pricing /* comment */ LIMIT 5",
            "SELECT instance_name FROM ec2_pricing WHERE instance_name = 'x' OR 1=1; --",
            "SELECT instance_name FROM ec2_pricing LIMIT 0",
        ]
        for query in injections:
            with self.subTest(query=query):
                res = self.guard.validate_and_prepare(query)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)


class TestAthenaGuardRepairAndExecution(unittest.TestCase):
    """Tests 17–20: Error classification, 1-retry repair, and fail-closed guarantees."""

    def setUp(self) -> None:
        self.guard = AthenaGuard(AthenaGuardConfig(max_limit=25, max_repair_attempts=1))

    def test_17_repair_attempt_succeeds(self) -> None:
        calls = []

        def mock_execute(sql: str):
            calls.append(sql)
            if len(calls) == 1:
                raise RuntimeError("SYNTAX_ERROR: line 1:8: mismatched input 'FROM'")
            return [("t3.micro", 0.0104)], {}

        repair_calls = []

        def mock_repair(failed_sql: str, classified):
            repair_calls.append((failed_sql, classified.category))
            return "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 5"

        result, record = self.guard.execute_with_repair(
            sql="SELECT instance_name, on_demand_hourly_price FROM ec2_pricing",
            execute_fn=mock_execute,
            repair_fn=mock_repair,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(repair_calls), 1)
        self.assertEqual(repair_calls[0][1], ErrorCategory.SQL_SYNTAX_ERROR)
        self.assertTrue(record.repair_attempted)
        self.assertTrue(record.repair_succeeded)
        self.assertIn("LIMIT 5", record.repaired_sql.upper())
        self.assertEqual(result[0][0][0], "t3.micro")

    def test_18_repair_attempt_fails_stops_after_one_retry(self) -> None:
        execute_calls = []

        def mock_execute(sql: str):
            execute_calls.append(sql)
            raise RuntimeError("COLUMN_NOT_FOUND: Column cannot be resolved")

        repair_calls = []

        def mock_repair(failed_sql: str, classified):
            repair_calls.append(failed_sql)
            return "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 3"

        with self.assertRaises(AthenaGuardError) as ctx:
            self.guard.execute_with_repair(
                sql="SELECT instance_name FROM ec2_pricing",
                execute_fn=mock_execute,
                repair_fn=mock_repair,
            )

        self.assertEqual(len(execute_calls), 2)
        self.assertEqual(len(repair_calls), 1)
        self.assertEqual(ctx.exception.category, ErrorCategory.ATHENA_RESOURCE_ERROR)
        self.assertTrue(ctx.exception.record.repair_attempted)
        self.assertFalse(ctx.exception.record.repair_succeeded)

    def test_19_repair_cannot_bypass_validation(self) -> None:
        execute_calls = []

        def mock_execute(sql: str):
            execute_calls.append(sql)
            raise RuntimeError("SYNTAX_ERROR: bad query")

        def malicious_repair(failed_sql: str, classified):
            return "DROP TABLE ec2_pricing"

        with self.assertRaises(AthenaGuardError) as ctx:
            self.guard.execute_with_repair(
                sql="SELECT instance_name FROM ec2_pricing",
                execute_fn=mock_execute,
                repair_fn=malicious_repair,
            )

        # Executed only once (initial validated query); malicious repaired SQL never ran.
        self.assertEqual(len(execute_calls), 1)
        self.assertEqual(ctx.exception.category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_20_permission_errors_do_not_trigger_retries(self) -> None:
        execute_calls = []

        def mock_execute(sql: str):
            execute_calls.append(sql)
            raise PermissionError(
                "AccessDeniedException: User arn:aws:iam::123456789012:user/test "
                "is not authorized on s3://secret-bucket/path"
            )

        repair_called = False

        def mock_repair(failed_sql: str, classified):
            nonlocal repair_called
            repair_called = True
            return failed_sql

        with self.assertRaises(AthenaGuardError) as ctx:
            self.guard.execute_with_repair(
                sql="SELECT instance_name FROM ec2_pricing",
                execute_fn=mock_execute,
                repair_fn=mock_repair,
            )

        self.assertEqual(len(execute_calls), 1)
        self.assertFalse(repair_called)
        self.assertEqual(ctx.exception.category, ErrorCategory.ATHENA_PERMISSION_ERROR)
        # Ensure sensitive ARN/S3 path is not exposed in user-facing safe_message
        self.assertNotIn("123456789012", ctx.exception.safe_message)
        self.assertNotIn("secret-bucket", ctx.exception.safe_message)

    def test_21_timeout_error_classification_no_retry(self) -> None:
        classified = classify_athena_error(TimeoutError("Athena QueryTimeout after 60s"))
        self.assertEqual(classified.category, ErrorCategory.ATHENA_TIMEOUT)
        self.assertFalse(classified.is_repairable)


class TestActionLambdaIntegration(unittest.TestCase):
    """Verify action-lambda index.py uses lazy get_query_engine() and handles AthenaGuardError safely."""

    def test_get_response_handles_athena_guard_error_safely(self) -> None:
        # Stub build_query_engine so importing index.py requires no LlamaIndex/AWS dependencies.
        fake_bqe = types.ModuleType("build_query_engine")
        mock_engine = MagicMock()
        mock_engine.query.side_effect = AthenaGuardError(
            category=ErrorCategory.SQL_VALIDATION_ERROR,
            safe_message="Only SELECT queries are permitted.",
            diagnostic_detail="DROP TABLE ec2_pricing",
        )
        fake_db = MagicMock()
        fake_bqe.get_query_engine = MagicMock(return_value=(mock_engine, fake_db))

        with patch.dict(sys.modules, {"build_query_engine": fake_bqe}):
            spec = importlib.util.spec_from_file_location(
                "action_lambda_index", ACTION_LAMBDA_DIR / "index.py"
            )
            action_index = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(action_index)

            event = {
                "actionGroup": "ChatBotBedrockAgentActionGroup",
                "apiPath": "/uc2",
                "httpMethod": "GET",
                "parameters": [{"name": "uc2Question", "value": "drop the table"}],
            }
            resp = action_index.get_response(event, None)

        self.assertEqual(resp["messageVersion"], "1.0")
        self.assertEqual(resp["response"]["httpStatusCode"], 200)
        body_text = resp["response"]["responseBody"]["application/json"]["body"]
        self.assertIn("SQL_VALIDATION_ERROR", body_text)
        self.assertIn("Only SELECT queries are permitted.", body_text)
        self.assertNotIn("DROP TABLE", body_text)

        import json as _json
        payload = _json.loads(body_text)
        self.assertEqual(payload["execution_status"], "blocked")
        self.assertIsNone(payload["sql_query"])
        self.assertEqual(payload["error_code"], "SQL_VALIDATION_ERROR")

    def test_get_response_structured_success_and_execution_failure(self) -> None:
        import json as _json
        from athena_guard import ExecutionRecord

        fake_bqe = types.ModuleType("build_query_engine")
        mock_engine = MagicMock()
        mock_resp = MagicMock()
        mock_resp.response = "t3.micro costs $0.0104 per hour."
        mock_engine.query.return_value = mock_resp

        fake_db = MagicMock()
        record_for_query = ExecutionRecord(
            original_sql="SELECT instance_name FROM ec2_pricing",
            validated_sql="SELECT instance_name FROM ec2_pricing LIMIT 100",
        )

        def _simulate_query(_q):
            fake_db.last_record = record_for_query
            return mock_resp

        mock_engine.query.side_effect = _simulate_query
        fake_bqe.get_query_engine = MagicMock(return_value=(mock_engine, fake_db))

        with patch.dict(sys.modules, {"build_query_engine": fake_bqe}):
            spec = importlib.util.spec_from_file_location(
                "action_lambda_index", ACTION_LAMBDA_DIR / "index.py"
            )
            action_index = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(action_index)

            event = {
                "actionGroup": "ChatBotBedrockAgentActionGroup",
                "apiPath": "/uc2",
                "httpMethod": "GET",
                "parameters": [{"name": "uc2Question", "value": "price of t3.micro?"}],
            }
            ok_resp = action_index.get_response(event, None)
            ok_payload = _json.loads(
                ok_resp["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(ok_payload["execution_status"], "success")
            self.assertEqual(
                ok_payload["sql_query"],
                "SELECT instance_name FROM ec2_pricing LIMIT 100",
            )
            self.assertIsNone(ok_payload["error_code"])

            # If last_record is missing (query() returns without calling run_sql()), must NOT report success
            mock_engine.query.side_effect = None
            mock_engine.query.return_value = mock_resp
            unconfirmed_resp = action_index.get_response(event, None)
            unconfirmed_payload = _json.loads(
                unconfirmed_resp["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(unconfirmed_payload["execution_status"], "failed")
            self.assertEqual(unconfirmed_payload["error_code"], "EXECUTION_NOT_CONFIRMED")
            self.assertIsNone(unconfirmed_payload["sql_query"])

            # Database exception -> execution_status == "failed"
            mock_engine.query.side_effect = AthenaGuardError(
                category=ErrorCategory.ATHENA_EXECUTION_ERROR,
                safe_message="The database query failed during execution.",
                diagnostic_detail="TYPE_MISMATCH",
                record=ExecutionRecord(
                    original_sql="SELECT instance_name FROM ec2_pricing",
                    validated_sql="SELECT instance_name FROM ec2_pricing LIMIT 100",
                ),
            )
            fail_resp = action_index.get_response(event, None)
            fail_payload = _json.loads(
                fail_resp["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(fail_payload["execution_status"], "failed")
            self.assertIsNone(fail_payload["sql_query"])
            self.assertEqual(fail_payload["error_code"], "ATHENA_EXECUTION_ERROR")

    def test_last_record_reset_prevents_stale_reuse_across_invocations(self) -> None:
        import json as _json
        from athena_guard import ExecutionRecord

        fake_bqe = types.ModuleType("build_query_engine")
        mock_engine = MagicMock()
        fake_db = MagicMock()
        fake_bqe.get_query_engine = MagicMock(return_value=(mock_engine, fake_db))

        with patch.dict(sys.modules, {"build_query_engine": fake_bqe}):
            spec = importlib.util.spec_from_file_location(
                "action_lambda_index", ACTION_LAMBDA_DIR / "index.py"
            )
            action_index = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(action_index)

            event = {
                "actionGroup": "ChatBotBedrockAgentActionGroup",
                "apiPath": "/uc2",
                "httpMethod": "GET",
                "parameters": [{"name": "uc2Question", "value": "price?"}],
            }

            # 1. Previous invocation succeeds and leaves last_record populated
            def run_first(_q):
                fake_db.last_record = ExecutionRecord(
                    original_sql="SELECT instance_name FROM ec2_pricing",
                    validated_sql="SELECT instance_name FROM ec2_pricing LIMIT 100",
                )
                r = MagicMock()
                r.response = "t3.micro"
                return r

            mock_engine.query.side_effect = run_first
            first_out = _json.loads(
                action_index.get_response(event, None)["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(first_out["execution_status"], "success")

            # 2. Next invocation returns WITHOUT calling run_sql() -> must NOT reuse previous record
            def run_without_sql(_q):
                r = MagicMock()
                r.response = "Skipped SQL"
                return r

            mock_engine.query.side_effect = run_without_sql
            second_out = _json.loads(
                action_index.get_response(event, None)["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(second_out["execution_status"], "failed")
            self.assertEqual(second_out["error_code"], "EXECUTION_NOT_CONFIRMED")
            self.assertIsNone(second_out["sql_query"])

            # 3. Previous succeeds -> next fails BEFORE SQL execution
            mock_engine.query.side_effect = run_first
            action_index.get_response(event, None)
            mock_engine.query.side_effect = RuntimeError("LLM connection error")
            pre_fail_out = _json.loads(
                action_index.get_response(event, None)["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(pre_fail_out["execution_status"], "failed")
            self.assertIsNone(pre_fail_out["sql_query"])

            # 4. Repaired SQL succeeds -> reports repaired_sql
            def run_repaired(_q):
                fake_db.last_record = ExecutionRecord(
                    original_sql="SELECT bad FROM ec2_pricing",
                    validated_sql="SELECT bad FROM ec2_pricing LIMIT 100",
                    repaired_sql="SELECT instance_name FROM ec2_pricing LIMIT 100",
                    repair_attempted=True,
                    repair_succeeded=True,
                )
                r = MagicMock()
                r.response = "t3.micro repaired"
                return r

            mock_engine.query.side_effect = run_repaired
            rep_out = _json.loads(
                action_index.get_response(event, None)["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(rep_out["execution_status"], "success")
            self.assertEqual(
                rep_out["sql_query"],
                "SELECT instance_name FROM ec2_pricing LIMIT 100",
            )

            # 5. Empty query result remains valid successful result
            def run_empty(_q):
                fake_db.last_record = ExecutionRecord(
                    original_sql="SELECT instance_name FROM ec2_pricing WHERE number_vcpus > 9999",
                    validated_sql="SELECT instance_name FROM ec2_pricing WHERE number_vcpus > 9999 LIMIT 100",
                )
                r = MagicMock()
                r.response = ""
                return r

            mock_engine.query.side_effect = run_empty
            empty_out = _json.loads(
                action_index.get_response(event, None)["response"]["responseBody"]["application/json"]["body"]
            )
            self.assertEqual(empty_out["execution_status"], "success")
            self.assertEqual(empty_out["returned_information"], "")


class TestAthenaGuardAliasScoping(unittest.TestCase):
    """Adversarial tests for AST scope-aware alias and column allow-list resolution."""

    def setUp(self) -> None:
        self.guard = AthenaGuard(
            AthenaGuardConfig(
                allowed_schemas=frozenset({"chatbot_stack_text2sql_db"}),
                max_limit=50,
            )
        )

    def test_alias_01_self_aliasing_unauthorized_column_rejected(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT secret_col AS secret_col FROM ec2_pricing"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_alias_02_unauthorized_column_aliased_to_allowed_name_rejected(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT secret_col AS instance_name FROM ec2_pricing"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_alias_03_allowed_column_aliased_to_another_name_allowed(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name AS ec2_type FROM ec2_pricing LIMIT 5"
        )
        self.assertTrue(res.is_valid)
        self.assertIn("ec2_type", res.normalized_sql)

    def test_alias_04_order_by_alias_allowed(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT instance_name, on_demand_hourly_price AS price "
            "FROM ec2_pricing ORDER BY price ASC LIMIT 5"
        )
        self.assertTrue(res.is_valid)

    def test_alias_05_group_by_alias_allowed(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT network_performance AS net, COUNT(*) AS cnt "
            "FROM ec2_pricing GROUP BY net"
        )
        self.assertTrue(res.is_valid)

    def test_alias_06_having_alias_allowed(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT network_performance AS net, COUNT(*) AS cnt "
            "FROM ec2_pricing GROUP BY network_performance HAVING cnt > 5"
        )
        self.assertTrue(res.is_valid)

    def test_alias_07_nested_query_aliases(self) -> None:
        valid_nested = self.guard.validate_and_prepare(
            "SELECT sub.price FROM "
            "(SELECT on_demand_hourly_price AS price FROM ec2_pricing) AS sub LIMIT 5"
        )
        self.assertTrue(valid_nested.is_valid)

        bad_nested = self.guard.validate_and_prepare(
            "SELECT sub.price FROM "
            "(SELECT secret_col AS price FROM ec2_pricing) AS sub LIMIT 5"
        )
        self.assertFalse(bad_nested.is_valid)
        self.assertEqual(bad_nested.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_alias_08_cte_alias_resolution(self) -> None:
        valid_cte = self.guard.validate_and_prepare(
            "WITH priced AS ("
            "  SELECT instance_name, on_demand_hourly_price AS price FROM ec2_pricing"
            ") SELECT instance_name, price FROM priced ORDER BY price ASC LIMIT 5"
        )
        self.assertTrue(valid_cte.is_valid)

        shadow_cte = self.guard.validate_and_prepare(
            "WITH ec2_pricing AS (SELECT 1 AS x) SELECT x FROM ec2_pricing"
        )
        self.assertFalse(shadow_cte.is_valid)
        self.assertEqual(shadow_cte.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

        bad_cte_col = self.guard.validate_and_prepare(
            "WITH priced AS (SELECT instance_name FROM ec2_pricing) "
            "SELECT priced.secret_col FROM priced"
        )
        self.assertFalse(bad_cte_col.is_valid)
        self.assertEqual(bad_cte_col.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_alias_09_identical_alias_names_in_different_scopes(self) -> None:
        res = self.guard.validate_and_prepare(
            "SELECT (SELECT secret_col FROM ec2_pricing) AS x "
            "FROM (SELECT instance_name AS x FROM ec2_pricing) AS sub"
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

        res_where = self.guard.validate_and_prepare(
            "SELECT instance_name AS secret_col FROM ec2_pricing "
            "WHERE secret_col = 'x'"
        )
        self.assertFalse(res_where.is_valid)
        self.assertEqual(res_where.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_alias_10_qualified_and_unqualified_references(self) -> None:
        ok = self.guard.validate_and_prepare(
            "SELECT e.instance_name, on_demand_hourly_price "
            "FROM ec2_pricing AS e LIMIT 5"
        )
        self.assertTrue(ok.is_valid)

        bad_col = self.guard.validate_and_prepare(
            "SELECT e.secret_col FROM ec2_pricing AS e LIMIT 5"
        )
        self.assertFalse(bad_col.is_valid)

        bad_qual = self.guard.validate_and_prepare(
            "SELECT unknown_alias.instance_name FROM ec2_pricing AS e LIMIT 5"
        )
        self.assertFalse(bad_qual.is_valid)


class TestGuardedSQLDatabaseCompatibility(unittest.TestCase):
    """
    Test GuardedSQLDatabase.run_sql() signature and argument forwarding using a
    lightweight SQLDatabase stub (llama-index is not installed in the local venv).
    """

    def _load_build_query_engine_with_stubs(self):
        parent_calls = []

        class StubSQLDatabase:
            def __init__(self, *args, **kwargs):
                self._all_tables = ["ec2_pricing"]

            def run_sql(self, command: str):
                parent_calls.append(command)
                return "[('t3.micro', 0.0104)]", {
                    "result": [("t3.micro", 0.0104)],
                    "col_keys": ["instance_name", "on_demand_hourly_price"],
                }

        llama_core = types.ModuleType("llama_index.core")
        llama_core.Settings = MagicMock()
        llama_core.SQLDatabase = StubSQLDatabase
        llama_core.VectorStoreIndex = MagicMock()

        llama_struct = types.ModuleType("llama_index.core.indices.struct_store")
        llama_struct.SQLTableRetrieverQueryEngine = MagicMock()

        llama_objects = types.ModuleType("llama_index.core.objects")
        llama_objects.ObjectIndex = MagicMock()
        llama_objects.SQLTableNodeMapping = MagicMock()
        llama_objects.SQLTableSchema = MagicMock()

        llama_prompts = types.ModuleType("llama_index.core.prompts")
        llama_prompts.Prompt = MagicMock()
        llama_prompts.PromptTemplate = MagicMock()

        llama_schema = types.ModuleType("llama_index.core.schema")
        llama_schema.TextNode = MagicMock()

        llama_emb = types.ModuleType("llama_index.embeddings.bedrock")
        llama_emb.BedrockEmbedding = MagicMock()

        llama_llm = types.ModuleType("llama_index.llms.bedrock")
        llama_llm.Bedrock = MagicMock()

        sqlalchemy_mod = types.ModuleType("sqlalchemy")
        sqlalchemy_mod.create_engine = MagicMock()

        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = MagicMock()
        boto3_mod.resource = MagicMock()

        stubs = {
            "llama_index": types.ModuleType("llama_index"),
            "llama_index.core": llama_core,
            "llama_index.core.indices": types.ModuleType("llama_index.core.indices"),
            "llama_index.core.indices.struct_store": llama_struct,
            "llama_index.core.objects": llama_objects,
            "llama_index.core.prompts": llama_prompts,
            "llama_index.core.schema": llama_schema,
            "llama_index.embeddings": types.ModuleType("llama_index.embeddings"),
            "llama_index.embeddings.bedrock": llama_emb,
            "llama_index.llms": types.ModuleType("llama_index.llms"),
            "llama_index.llms.bedrock": llama_llm,
            "sqlalchemy": sqlalchemy_mod,
            "boto3": boto3_mod,
        }

        with patch.dict(sys.modules, stubs):
            for mod_name in ("connections", "build_query_engine"):
                if mod_name in sys.modules:
                    del sys.modules[mod_name]
            bqe = importlib.import_module("build_query_engine")
        return bqe, parent_calls

    def test_guarded_sql_database_run_sql_and_rejection(self) -> None:
        bqe, parent_calls = self._load_build_query_engine_with_stubs()
        db = bqe.GuardedSQLDatabase(guard=AthenaGuard(AthenaGuardConfig(max_limit=25)))

        res_str, res_meta = db.run_sql("SELECT instance_name FROM ec2_pricing")
        db.run_sql("SELECT instance_name FROM ec2_pricing LIMIT 5")

        self.assertEqual(len(parent_calls), 2)
        self.assertIn("LIMIT 25", parent_calls[0].upper())
        self.assertIn("LIMIT 5", parent_calls[1].upper())
        self.assertIsInstance(res_str, str)
        self.assertIn("result", res_meta)

        # Rejection must block parent run_sql execution
        with self.assertRaises(AthenaGuardError):
            db.run_sql("DROP TABLE ec2_pricing")
        self.assertEqual(len(parent_calls), 2)


class TestConnectionsLazyInit(unittest.TestCase):
    """Verify connections.py performs no import-time env lookups or AWS calls."""

    def _import_connections_with_stubs(self):
        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = MagicMock(return_value="mock-bedrock-client")
        boto3_mod.resource = MagicMock(return_value="mock-s3-resource")

        llama_llm = types.ModuleType("llama_index.llms.bedrock")
        llama_llm.Bedrock = MagicMock(side_effect=lambda **kw: kw)

        stubs = {
            "boto3": boto3_mod,
            "llama_index": types.ModuleType("llama_index"),
            "llama_index.llms": types.ModuleType("llama_index.llms"),
            "llama_index.llms.bedrock": llama_llm,
        }
        with patch.dict(sys.modules, stubs):
            if "connections" in sys.modules:
                del sys.modules["connections"]
            conn_mod = importlib.import_module("connections")
        return conn_mod, boto3_mod, llama_llm

    def test_import_without_env_vars_and_no_aws_calls(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in {
                "AWS_REGION",
                "ATHENA_BUCKET_NAME",
                "TEXT2SQL_DATABASE",
                "FEWSHOT_EXAMPLES_PATH",
            }
        }
        with patch.dict(os.environ, clean_env, clear=True):
            conn_mod, boto3_mod, _ = self._import_connections_with_stubs()
            boto3_mod.client.assert_not_called()
            boto3_mod.resource.assert_not_called()

            with self.assertRaises(conn_mod.ConfigurationError) as ctx:
                conn_mod.Connections.get_athena_bucket_name()
            self.assertIn("ATHENA_BUCKET_NAME", str(ctx.exception))

    def test_valid_config_initializes_clients_lazily(self) -> None:
        env = {
            "AWS_REGION": "us-east-1",
            "ATHENA_BUCKET_NAME": "demo-athena-bucket",
            "ATHENA_WORKGROUP": "nexaquery-wg",
            "TEXT2SQL_DATABASE": "chatbot_db",
            "FEWSHOT_EXAMPLES_PATH": "dynamic_examples.csv",
        }
        with patch.dict(os.environ, env, clear=True):
            conn_mod, boto3_mod, _ = self._import_connections_with_stubs()
            boto3_mod.client.assert_not_called()

            self.assertEqual(conn_mod.Connections.get_athena_workgroup(), "nexaquery-wg")

            client = conn_mod.Connections.get_bedrock_client()
            self.assertEqual(client, "mock-bedrock-client")
            boto3_mod.client.assert_called_once_with(
                "bedrock-runtime", region_name="us-east-1"
            )

            llm_cfg = conn_mod.Connections.get_bedrock_llm("Opus48", max_tokens=512)
            self.assertEqual(llm_cfg["model"], "us.anthropic.claude-opus-4-8")
            self.assertEqual(llm_cfg["temperature"], 1.0)
            self.assertEqual(llm_cfg["aws_region_name"], "us-east-1")


class TestNestedLimitAndWorkGroupConfig(unittest.TestCase):
    """Tests for nested SELECT LIMIT enforcement and Athena WorkGroup configuration."""

    def test_nested_excessive_limit_clamped_and_invalid_rejected(self) -> None:
        guard = AthenaGuard(AthenaGuardConfig(max_limit=25))

        res = guard.validate_and_prepare(
            "SELECT instance_name FROM "
            "(SELECT instance_name FROM ec2_pricing LIMIT 5000) AS sub"
        )
        self.assertTrue(res.is_valid)
        self.assertNotIn("5000", res.normalized_sql)
        self.assertEqual(res.normalized_sql.upper().count("LIMIT 25"), 2)

        bad_nested = guard.validate_and_prepare(
            "SELECT instance_name FROM "
            "(SELECT instance_name FROM ec2_pricing LIMIT 0) AS sub"
        )
        self.assertFalse(bad_nested.is_valid)
        self.assertEqual(bad_nested.error_category, ErrorCategory.SQL_VALIDATION_ERROR)

    def test_create_sql_engine_includes_enforced_workgroup(self) -> None:
        bqe_helper = TestGuardedSQLDatabaseCompatibility()
        bqe, _ = bqe_helper._load_build_query_engine_with_stubs()
        env = {
            "AWS_REGION": "us-east-1",
            "ATHENA_BUCKET_NAME": "demo-athena-bucket",
            "ATHENA_WORKGROUP": "chatbot-stack-nexaquery-workgroup-123456789012",
            "TEXT2SQL_DATABASE": "chatbot_db",
            "FEWSHOT_EXAMPLES_PATH": "dynamic_examples.csv",
        }
        with patch.dict(os.environ, env, clear=True):
            bqe.create_sql_engine()
            bqe.create_engine.assert_called_once()
            conn_url = bqe.create_engine.call_args[0][0]
            self.assertIn(
                "work_group=chatbot-stack-nexaquery-workgroup-123456789012", conn_url
            )

    def test_cdk_athena_workgroup_config_present_and_enforced(self) -> None:
        import json

        root = Path(__file__).resolve().parent.parent
        cdk_data = json.loads((root / "cdk.json").read_text(encoding="utf-8"))
        athena_cfg = cdk_data["context"]["config"]["athena"]
        self.assertTrue(athena_cfg["workgroup_name"])
        self.assertGreater(int(athena_cfg["bytes_scanned_cutoff_per_query"]), 0)

        stack_src = (root / "code" / "code_stack.py").read_text(encoding="utf-8")
        self.assertIn("athena.CfnWorkGroup", stack_src)
        self.assertIn("enforce_work_group_configuration=True", stack_src)
        self.assertIn(
            "bytes_scanned_cutoff_per_query=self.ATHENA_BYTES_SCANNED_CUTOFF", stack_src
        )
        self.assertIn('"ATHENA_WORKGROUP": workgroup.name', stack_src.replace("athena_workgroup.name", "workgroup.name"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

