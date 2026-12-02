"""
Task 12 Production Security Engineering regression tests.

Covers input/request boundary validation, SQL bypass prevention, unauthorized
tables/columns, nested SQL & CTEs, session isolation, concurrent execution and
feedback persistence, secret/path redaction, error-message safety, LOCAL-mode
network/AWS isolation, configuration validation, and resource limits.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import socket
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
ACTION_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "action-lambda"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"

for p in (
    str(LOCAL_RUNTIME_DIR),
    str(INVOKE_LAMBDA_DIR),
    str(ACTION_LAMBDA_DIR),
):
    if p not in sys.path:
        sys.path.insert(0, p)

_fb_spec = importlib.util.spec_from_file_location(
    "streamlit_feedback_sec", STREAMLIT_DIR / "feedback.py"
)
feedback = importlib.util.module_from_spec(_fb_spec)
assert _fb_spec and _fb_spec.loader
sys.modules["streamlit_feedback_sec"] = feedback
_fb_spec.loader.exec_module(feedback)  # noqa: E402
from flow_router import MAX_QUERY_LENGTH, validate_user_query  # noqa: E402
from local_db import (  # noqa: E402
    MAX_SQL_LENGTH,
    MAX_SQL_RESULT_ROWS,
    LocalEC2Database,
    build_local_athena_guard,
)
from local_engine import get_local_database, get_local_retriever, process_local_query  # noqa: E402
from security import (  # noqa: E402
    get_validated_execution_mode,
    redact_error_details,
    validate_aws_runtime_config,
)


class TestTask12InputAndConfigSecurity(unittest.TestCase):
    """Input validation at execution boundaries and centralized config validation."""

    def test_validate_user_query_rejects_oversized_empty_and_malformed(self):
        self.assertIsNotNone(validate_user_query(None)[1])
        self.assertIsNotNone(validate_user_query(12345)[1])
        self.assertIsNotNone(validate_user_query("   ")[1])
        self.assertIsNotNone(validate_user_query("a" * (MAX_QUERY_LENGTH + 1))[1])
        self.assertIsNotNone(validate_user_query("hello\x00world")[1])
        self.assertIsNotNone(validate_user_query("bad\ud800surrogate")[1])
        self.assertIsNotNone(validate_user_query("valid question", session_id="s" * 101)[1])
        self.assertIsNotNone(validate_user_query("valid question", session_id="bad\x00sid")[1])

        cleaned, err = validate_user_query("  What is t3.micro?  ", session_id="sess-1")
        self.assertIsNone(err)
        self.assertEqual(cleaned, "What is t3.micro?")

    def test_process_local_query_rejects_oversized_before_retrieval_or_sql(self):
        fake_retriever = MagicMock()
        fake_db = MagicMock()
        res = process_local_query(
            "What is t3.micro? " + ("x" * MAX_QUERY_LENGTH),
            retriever=fake_retriever,
            local_db=fake_db,
        )
        self.assertIn("too long", res["answer"].lower())
        fake_retriever.retrieve.assert_not_called()
        fake_db.execute_sql.assert_not_called()

    def test_process_local_query_rejects_null_bytes_before_execution(self):
        fake_retriever = MagicMock()
        fake_db = MagicMock()
        res = process_local_query(
            "What is t3.micro?\x00DROP TABLE ec2_pricing",
            retriever=fake_retriever,
            local_db=fake_db,
        )
        self.assertIn("control characters", res["answer"].lower())
        fake_retriever.retrieve.assert_not_called()
        fake_db.execute_sql.assert_not_called()

    def test_execution_mode_and_aws_config_validation(self):
        self.assertEqual(get_validated_execution_mode(""), "LOCAL")
        self.assertEqual(get_validated_execution_mode("local"), "LOCAL")
        self.assertEqual(get_validated_execution_mode("AWS"), "AWS")
        with self.assertRaises(ValueError):
            get_validated_execution_mode("PRODUCTION_UNSAFE")

        with patch.dict(os.environ, {}, clear=True):
            ok, err = validate_aws_runtime_config()
            self.assertFalse(ok)
            self.assertIsNotNone(err)

        with patch.dict(os.environ, {"AWS_REGION": "us-east-1"}, clear=True):
            ok, err = validate_aws_runtime_config()
            self.assertTrue(ok)
            self.assertIsNone(err)

    def test_invoke_lambda_handler_rejects_oversized_query_before_bedrock(self):
        """Mocked external AWS boundary: verifies invoke-lambda rejects oversized input."""
        spec = importlib.util.spec_from_file_location(
            "invoke_lambda_sec_test", INVOKE_LAMBDA_DIR / "index.py"
        )
        mod = importlib.util.module_from_spec(spec)
        fake_boto3 = types.ModuleType("boto3")
        fake_boto3.client = MagicMock(side_effect=AssertionError("Must not call boto3"))
        fake_boto3.resource = MagicMock(side_effect=AssertionError("Must not call boto3"))
        with (
            patch.dict(
                os.environ,
                {"NEXAQUERY_AUTH_REQUIRED": "true", "NEXAQUERY_CLOUD_IDP_CONFIGURED": "true"},
            ),
            patch.dict(sys.modules, {"boto3": fake_boto3}),
        ):
            spec.loader.exec_module(mod)
            with patch.object(
                mod,
                "_verify_cloud_request_identity",
                return_value=(True, "mock-cloud-user", ""),
            ):
                out = mod.lambda_handler(
                    {"body": {"query": "q" * (MAX_QUERY_LENGTH + 5), "session_id": "s1"}},
                    None,
                )
        self.assertIn("too long", out["answer"].lower())
        self.assertIsNone(out["route"])


class TestTask12SQLAndResourceSecurity(unittest.TestCase):
    """SQL bypass, unauthorized schema/column, CTE/nested SQL, and resource limits."""

    @classmethod
    def setUpClass(cls):
        cls.db = LocalEC2Database()

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def test_sql_bypass_attempts_blocked(self):
        bypasses = [
            "SELECT instance_name FROM ec2_pricing LIMIT 5; DROP TABLE ec2_pricing;",
            "DROP TABLE ec2_pricing",
            "DELETE FROM ec2_pricing WHERE instance_name = 't3.micro'",
            "UPDATE ec2_pricing SET on_demand_hourly_price = 0",
            "INSERT INTO ec2_pricing (instance_name) VALUES ('evil')",
            "PRAGMA table_info(ec2_pricing)",
            "ATTACH DATABASE ':memory:' AS aux",
            "SELECT name FROM sqlite_master LIMIT 5",
            "SELECT name FROM sqlite_schema LIMIT 5",
            "SELECT /* comment */ * FROM ec2_pricing LIMIT 5",
            "SELECT instance_name -- comment\nFROM unknown_table LIMIT 5",
            "SELECT instance_name, linux_spot_minimum_cost_hourly FROM ec2_pricing LIMIT 5",
            "SELECT instance_name FROM ec2_pricing UNION SELECT name FROM sqlite_master LIMIT 5",
        ]
        for sql in bypasses:
            with self.subTest(sql=sql):
                res = self.db.execute_sql(sql)
                self.assertEqual(res.execution_status, "blocked", msg=f"Should block: {sql}")

    def test_nested_sql_and_cte_enforcement(self):
        # Valid CTE over allowed columns succeeds
        ok_cte = (
            "WITH cheap AS (SELECT instance_name, on_demand_hourly_price "
            "FROM ec2_pricing WHERE on_demand_hourly_price < 0.02 LIMIT 10) "
            "SELECT instance_name, on_demand_hourly_price FROM cheap LIMIT 5"
        )
        ok_res = self.db.execute_sql(ok_cte)
        self.assertEqual(ok_res.execution_status, "success")
        self.assertGreater(len(ok_res.rows), 0)

        # CTE referencing unauthorized Spot column must be blocked
        bad_cte = (
            "WITH spot_cte AS (SELECT instance_name, linux_spot_minimum_cost_hourly "
            "FROM ec2_pricing LIMIT 5) "
            "SELECT instance_name FROM spot_cte LIMIT 5"
        )
        self.assertEqual(self.db.execute_sql(bad_cte).execution_status, "blocked")

        # Subquery alias attempting to expose unauthorized column must be blocked
        bad_nested = (
            "SELECT sub.secret_col FROM ("
            "SELECT linux_spot_minimum_cost_hourly AS secret_col FROM ec2_pricing LIMIT 5"
            ") AS sub LIMIT 5"
        )
        self.assertEqual(self.db.execute_sql(bad_nested).execution_status, "blocked")

    def test_sql_resource_limits_enforced(self):
        oversized_sql = "SELECT instance_name FROM ec2_pricing WHERE " + ("1=1 AND " * 600) + "1=1 LIMIT 5"
        self.assertGreater(len(oversized_sql), MAX_SQL_LENGTH)
        res = self.db.execute_sql(oversized_sql)
        self.assertEqual(res.execution_status, "blocked")

        # Row limit clamped to MAX_SQL_RESULT_ROWS
        res_rows = self.db.execute_sql(
            "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 500"
        )
        self.assertEqual(res_rows.execution_status, "success")
        self.assertLessEqual(len(res_rows.rows), MAX_SQL_RESULT_ROWS)


class TestTask12RedactionErrorSafetyAndIsolation(unittest.TestCase):
    """Redaction, safe error messages, LOCAL network/AWS isolation, and concurrency."""

    def test_redact_error_details_strips_secrets_and_paths(self):
        raw = (
            "Failed reading C:\\Users\\Admin\\secrets\\config.json with "
            "AKIAIOSFODNN7EXAMPLE password=SuperSecret123 "
            "Bearer eyJhbGciOiJIUzI1NiJ9.payload "
            "arn:aws:iam::123456789012:role/MyRole and /home/ec2-user/.env"
        )
        redacted = redact_error_details(raw, max_chars=500)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", redacted)
        self.assertNotIn("SuperSecret123", redacted)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", redacted)
        self.assertNotIn("123456789012", redacted)
        self.assertNotIn("C:\\Users\\Admin", redacted)
        self.assertNotIn("/home/ec2-user/.env", redacted)
        self.assertIn("[REDACTED_AWS_KEY]", redacted)
        self.assertIn("[REDACTED_PATH]", redacted)

    def test_local_engine_error_does_not_leak_filesystem_paths(self):
        broken_retriever = MagicMock()
        broken_retriever.retrieve.side_effect = RuntimeError(
            "Cannot open C:\\venky\\secret_dir\\ec2_dg.zip with token=abc123"
        )
        res = process_local_query(
            "How do I connect to an EC2 instance?",
            retriever=broken_retriever,
        )
        self.assertIn("incomplete evidence warning", res["answer"].lower())
        self.assertNotIn("C:\\venky", res["answer"])
        self.assertNotIn("abc123", res["answer"])
        for ev in res["evidence"]:
            self.assertIn("internal error", ev.get("content", "").lower())
            self.assertNotIn("C:\\venky", ev.get("content", ""))
            self.assertNotIn("abc123", ev.get("validation_notes", ""))

    def test_local_mode_works_with_aws_env_absent_and_network_blocked(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("AWS_") and k not in ("ACCOUNT_ID", "AGENT_ID", "LAMBDA_FUNCTION_NAME")
        }
        clean_env["NEXAQUERY_EXECUTION_MODE"] = "LOCAL"

        with patch.dict(os.environ, clean_env, clear=True):
            with patch.object(
                socket,
                "create_connection",
                side_effect=AssertionError("Network access must not occur in LOCAL mode"),
            ):
                res = process_local_query("What is the hourly price of t3.micro?")
                self.assertEqual(res["execution_mode"], "LOCAL")
                self.assertEqual(res["sql_backend"], "LOCAL_SQLITE")
                self.assertIn("t3.micro", res["answer"])

    def test_concurrent_local_queries_and_feedback_writes(self):
        db = get_local_database()
        retriever = get_local_retriever()

        def _run_query(i: int):
            q = "What is the hourly price of t3.micro?" if i % 2 == 0 else "How do I connect to an EC2 instance?"
            return process_local_query(q, session_id=f"thread-sess-{i}", retriever=retriever, local_db=db)

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_run_query, range(12)))

        self.assertEqual(len(results), 12)
        for idx, res in enumerate(results):
            self.assertEqual(res["execution_mode"], "LOCAL")
            if idx % 2 == 0:
                self.assertEqual(res["route"]["route"], "DATABASE")
                self.assertIn("t3.micro", res["answer"])
            else:
                self.assertEqual(res["route"]["route"], "DOCUMENT")

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "concurrent_feedback.jsonl"

            def _write_fb(i: int):
                return feedback.save_feedback(
                    session_id=f"sess-{i}",
                    question=f"Question {i} with AKIAIOSFODNN7EXAMPLE",
                    answer=f"Answer {i}",
                    route="DATABASE",
                    rating="helpful" if i % 2 == 0 else "not_helpful",
                    comment=f"Comment {i}",
                    log_path=log_path,
                )

            with ThreadPoolExecutor(max_workers=6) as pool:
                records = list(pool.map(_write_fb, range(12)))

            self.assertEqual(len(records), 12)
            summary = feedback.summarize_feedback(log_path=log_path)
            self.assertEqual(summary["total"], 12)
            loaded, malformed = feedback.load_feedback_with_diagnostics(log_path=log_path)
            self.assertEqual(malformed, 0)
            for rec in loaded:
                self.assertNotIn("AKIAIOSFODNN7EXAMPLE", rec.question)


class TestTask121ClosureAndRecovery(unittest.TestCase):
    """Task 12.1: row truncation detection, SQLite recovery, config integration, and LOCAL isolation."""

    def test_row_truncation_detection_0_1_99_100_and_over_100(self):
        db_default = LocalEC2Database()
        try:
            res_0 = db_default.execute_sql(
                "SELECT instance_name FROM ec2_pricing WHERE instance_name = 'nonexistent.99xl' LIMIT 5"
            )
            self.assertEqual(res_0.execution_status, "success")
            self.assertEqual(res_0.returned_row_count, 0)
            self.assertFalse(res_0.truncated)

            res_1 = db_default.execute_sql(
                "SELECT instance_name FROM ec2_pricing LIMIT 1"
            )
            self.assertEqual(res_1.returned_row_count, 1)
            self.assertFalse(res_1.truncated)

            res_99 = db_default.execute_sql(
                "SELECT instance_name FROM ec2_pricing LIMIT 99"
            )
            self.assertEqual(res_99.returned_row_count, 99)
            self.assertFalse(res_99.truncated)

            res_100 = db_default.execute_sql(
                "SELECT instance_name FROM ec2_pricing LIMIT 100"
            )
            self.assertEqual(res_100.returned_row_count, 100)
            self.assertFalse(res_100.truncated)
        finally:
            db_default.close()

        # Guard allowing 150 rows lets us verify LocalEC2Database caps at 100 and marks truncated=True
        db_wide = LocalEC2Database(guard=build_local_athena_guard(max_limit=150))
        try:
            res_over = db_wide.execute_sql(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 150"
            )
            self.assertEqual(res_over.execution_status, "success")
            self.assertEqual(len(res_over.rows), MAX_SQL_RESULT_ROWS)
            self.assertEqual(res_over.returned_row_count, MAX_SQL_RESULT_ROWS)
            self.assertTrue(res_over.truncated)
            self.assertIn("RESULT TRUNCATED", res_over.returned_information)
        finally:
            db_wide.close()

    def test_process_local_query_labels_truncated_sql_results(self):
        mock_db = MagicMock()
        mock_db.execute_sql.return_value = types.SimpleNamespace(
            execution_status="success",
            backend="LOCAL_SQLITE",
            sql_query="SELECT instance_name FROM ec2_pricing LIMIT 100",
            rows=[{"instance_name": "t3.micro"}] * 100,
            returned_information="instance_name=t3.micro\n[RESULT TRUNCATED: Showing first 100 rows; additional matching rows exist.]",
            error_code=None,
            error_message=None,
            truncated=True,
            returned_row_count=100,
        )
        res = process_local_query("What is the hourly price of t3.micro?", local_db=mock_db)
        self.assertIn("TRUNCATED to 100 rows", res["answer"])
        sql_details = res["execution_summary"]["source_execution_details"]["athena_sql"]
        self.assertTrue(sql_details["truncated"])
        self.assertEqual(sql_details["returned_row_count"], 100)

    def test_sqlite_progress_limit_interruption_and_recovery(self):
        db = LocalEC2Database()
        try:
            # 3-way cross-join over 1,056 rows exceeds SQLITE_PROGRESS_STEP_LIMIT (500,000)
            expensive_sql = (
                "SELECT COUNT(a.instance_name) AS total_combos "
                "FROM ec2_pricing a, ec2_pricing b, ec2_pricing c LIMIT 1"
            )
            fail_res = db.execute_sql(expensive_sql)
            self.assertEqual(fail_res.execution_status, "failed")
            self.assertEqual(fail_res.error_code, "ATHENA_TIMEOUT")
            self.assertIn("resource limit", (fail_res.error_message or "").lower())

            # Subsequent valid query on the SAME connection must succeed (lock released, handler cleared)
            ok_res = db.execute_sql(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
            )
            self.assertEqual(ok_res.execution_status, "success")
            self.assertEqual(len(ok_res.rows), 1)
            self.assertEqual(ok_res.rows[0]["instance_name"], "t3.micro")

            # Concurrent queries after/around interruption must all succeed
            def _worker(i: int):
                if i == 0:
                    return db.execute_sql(expensive_sql).execution_status
                return db.execute_sql(
                    "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
                ).execution_status

            with ThreadPoolExecutor(max_workers=4) as pool:
                statuses = list(pool.map(_worker, range(8)))
            self.assertEqual(statuses[0], "failed")
            self.assertTrue(all(s == "success" for s in statuses[1:]))
        finally:
            db.close()

    def test_aws_config_validation_edge_cases_and_app_integration(self):
        with self.assertRaises(ValueError):
            get_validated_execution_mode(123)  # type: ignore[arg-type]

        with patch.dict(os.environ, {"AWS_REGION": "   "}, clear=True):
            ok, err = validate_aws_runtime_config()
            self.assertFalse(ok)
            self.assertIsNotNone(err)

        with patch.dict(os.environ, {"AWS_REGION": "invalid region!"}, clear=True):
            ok, err = validate_aws_runtime_config()
            self.assertFalse(ok)
            self.assertIn("Invalid AWS region", err or "")

        # Verify app.py get_response() invokes validate_aws_runtime_config() in AWS mode
        st_stub = types.ModuleType("streamlit")
        st_stub.session_state = {}
        utils_stub = types.ModuleType("utils")
        utils_stub.clear_input = MagicMock()
        utils_stub.show_empty_container = MagicMock()
        utils_stub.show_footer = MagicMock()
        fb_stub = types.ModuleType("feedback")
        fb_stub.save_feedback = MagicMock()
        fb_stub.summarize_feedback = MagicMock(return_value={"total": 0})

        with (
            patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "AWS"}, clear=True),
            patch.dict(
                sys.modules,
                {
                    "streamlit": st_stub,
                    "utils": utils_stub,
                    "feedback": fb_stub,
                },
            ),
        ):
            # Ensure 'connections' is not pre-loaded so app.py runs validate_aws_runtime_config()
            saved_conn = sys.modules.pop("connections", None)
            try:
                spec = importlib.util.spec_from_file_location(
                    "streamlit_app_cfg_test", STREAMLIT_DIR / "app.py"
                )
                app_mod = importlib.util.module_from_spec(spec)
                assert spec and spec.loader
                spec.loader.exec_module(app_mod)
                with self.assertRaises(ValueError) as ctx:
                    app_mod.get_response("What is t3.micro?", "sess-aws-cfg")
                self.assertIn("AWS_REGION", str(ctx.exception))
            finally:
                if saved_conn is not None:
                    sys.modules["connections"] = saved_conn

    def test_local_mode_blocks_socket_connect_and_boto3(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("AWS_") and k not in ("ACCOUNT_ID", "AGENT_ID", "LAMBDA_FUNCTION_NAME")
        }
        clean_env["NEXAQUERY_EXECUTION_MODE"] = "LOCAL"

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("Outbound socket.connect forbidden in LOCAL mode"),
            ),
            patch.dict(sys.modules, {"boto3": None, "botocore": None}),
        ):
            res = process_local_query(
                "What is the hourly price of t3.micro and how do security groups work?"
            )
            self.assertEqual(res["execution_mode"], "LOCAL")
            self.assertEqual(res["route"]["route"], "HYBRID")
            self.assertIn("t3.micro", res["answer"])


class TestTask122ConfigValidationNoBypass(unittest.TestCase):
    """Task 12.2: AWS config validation cannot be bypassed via sys.modules import state."""

    def _load_app_with_stubs(self, conn_stub=None):
        st_stub = types.ModuleType("streamlit")
        st_stub.session_state = {}
        utils_stub = types.ModuleType("utils")
        utils_stub.clear_input = MagicMock()
        utils_stub.show_empty_container = MagicMock()
        utils_stub.show_footer = MagicMock()
        fb_stub = types.ModuleType("feedback")
        fb_stub.save_feedback = MagicMock()
        fb_stub.summarize_feedback = MagicMock(return_value={"total": 0})

        modules = {
            "streamlit": st_stub,
            "utils": utils_stub,
            "feedback": fb_stub,
        }
        if conn_stub is not None:
            modules["connections"] = conn_stub

        spec = importlib.util.spec_from_file_location(
            "streamlit_app_122_test", STREAMLIT_DIR / "app.py"
        )
        app_mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(app_mod)
        return app_mod, modules

    def test_aws_validation_enforced_even_when_connections_already_in_sys_modules(self):
        conn_stub = types.ModuleType("connections")
        conn_stub.Connections = MagicMock()
        conn_stub.Connections.lambda_function_name = "fn-test"
        conn_stub.Connections.lambda_client.invoke.side_effect = AssertionError(
            "AWS client must not be invoked when AWS config is invalid"
        )

        # Pre-populated connections in sys.modules MUST NOT bypass validation
        app_mod, modules = self._load_app_with_stubs(conn_stub=conn_stub)
        with (
            patch.dict(
                os.environ,
                {
                    "NEXAQUERY_EXECUTION_MODE": "AWS",
                    "AWS_SECRET_ACCESS_KEY": "SecretShouldNeverAppearInError",
                },
                clear=True,
            ),
            patch.dict(sys.modules, modules),
        ):
            with self.assertRaises(ValueError) as ctx:
                app_mod.get_response("What is t3.micro?", "sess-bypass-check")
            self.assertIn("AWS_REGION", str(ctx.exception))
            self.assertNotIn("SecretShouldNeverAppearInError", str(ctx.exception))
            conn_stub.Connections.lambda_client.invoke.assert_not_called()

        # Invalid region format when connections is already in sys.modules must also fail
        with (
            patch.dict(
                os.environ,
                {"NEXAQUERY_EXECUTION_MODE": "AWS", "AWS_REGION": "bad_region!"},
                clear=True,
            ),
            patch.dict(sys.modules, modules),
        ):
            with self.assertRaises(ValueError) as ctx:
                app_mod.get_response("What is t3.micro?", "sess-bad-region")
            self.assertIn("Invalid AWS region", str(ctx.exception))
            conn_stub.Connections.lambda_client.invoke.assert_not_called()

    def test_legitimate_aws_region_partitions_accepted_and_invalid_rejected(self):
        valid_regions = (
            "us-east-1",
            "eu-central-1",
            "ap-south-1",
            "ap-southeast-2",
            "me-central-1",
            "il-central-1",
            "us-gov-west-1",
            "us-gov-east-1",
            "cn-north-1",
            "cn-northwest-1",
            "us-iso-east-1",
            "us-isob-east-1",
            "eu-isoe-west-1",
            "us-isof-south-1",
            "eusc-de-east-1",
        )
        for region in valid_regions:
            with self.subTest(valid_region=region):
                with patch.dict(os.environ, {"AWS_REGION": region}, clear=True):
                    ok, err = validate_aws_runtime_config()
                    self.assertTrue(ok, msg=f"Expected valid region {region}, got {err}")
                    self.assertIsNone(err)

        invalid_regions = (
            "",
            "   ",
            "us-east",
            "us_east_1",
            "123-east-1",
            "US-EAST-1",
            "us-east-1; rm -rf /",
        )
        for region in invalid_regions:
            with self.subTest(invalid_region=region):
                with patch.dict(os.environ, {"AWS_REGION": region}, clear=True):
                    ok, err = validate_aws_runtime_config()
                    self.assertFalse(ok, msg=f"Expected invalid region {region!r}")
                    self.assertIsNotNone(err)


if __name__ == "__main__":
    unittest.main()
