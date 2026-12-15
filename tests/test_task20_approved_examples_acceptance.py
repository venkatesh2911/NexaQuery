"""
Task 20 — Approved-Example Learning Workflow & Final Synopsis Acceptance tests.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"

for p in (str(LOCAL_RUNTIME_DIR), str(INVOKE_LAMBDA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from approved_examples import (  # noqa: E402
    is_approved_sql_applicable,
    load_validated_approved_examples,
    retrieve_approved_examples,
)
from auth import AuthService, AuthorizationError, Role  # noqa: E402
from local_engine import process_local_query  # noqa: E402

_fb_spec = importlib.util.spec_from_file_location(
    "t20_feedback", STREAMLIT_DIR / "feedback.py"
)
feedback = importlib.util.module_from_spec(_fb_spec)
assert _fb_spec and _fb_spec.loader
sys.modules["t20_feedback"] = feedback
_fb_spec.loader.exec_module(feedback)


class TestTask20ApprovedExamplesAndAcceptance(unittest.TestCase):
    """Verify controlled approved-example retrieval, AthenaGuard revalidation, and provenance."""

    def test_empty_approved_examples_preserves_existing_behavior(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "nonexistent_approved.jsonl"
            with patch.dict(os.environ, {"NEXAQUERY_APPROVED_EXAMPLES_PATH": str(missing)}):
                self.assertEqual(load_validated_approved_examples(), [])
                self.assertEqual(retrieve_approved_examples("What is t3.micro price?"), [])
                res = process_local_query("What is the hourly price of t3.micro?")
                self.assertEqual(res["approved_examples"], [])
                self.assertEqual(res["grounding"]["verification"]["verdict"], "SUPPORTED")

    def test_approved_example_selection_filtering_athenaguard_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fb_path = Path(tmpdir) / "fb.jsonl"
            app_path = Path(tmpdir) / "approved.jsonl"
            audit_path = Path(tmpdir) / "audit.jsonl"

            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(app_path),
                },
            ):
                svc = AuthService(session_secret=secrets.token_urlsafe(36).encode("utf-8"))
                svc.register_user("t20_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("t20_adm", "AdmPass!123")
                svc.register_user("t20_lec", "LecPass!123", Role.LECTURER, actor_token=adm_tok)
                svc.register_user("t20_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
                lec_tok = svc.authenticate("t20_lec", "LecPass!123")
                stu_tok = svc.authenticate("t20_stu", "StuPass!123")

                # Submit 3 feedback records: 1 approved with safe SQL, 1 pending, 1 flagged
                r_ok = feedback.save_feedback(
                    "s1",
                    "Which EC2 instances have exactly 2 vCPUs and 1 GiB memory?",
                    "t3.micro has 2 vCPUs and 1.0 GiB memory.",
                    "DATABASE",
                    "helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                )
                r_pend = feedback.save_feedback(
                    "s2",
                    "Pending EC2 instances vCPU memory question",
                    "Pending answer",
                    "DATABASE",
                    "helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                )
                r_flag = feedback.save_feedback(
                    "s3",
                    "Flagged EC2 instances vCPU memory question",
                    "Flagged answer",
                    "DATABASE",
                    "not_helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                )

                # Student cannot approve or promote
                with self.assertRaises(AuthorizationError):
                    feedback.update_review_status(
                        r_ok.feedback_id, "reviewed_approved", log_path=fb_path, auth_token=stu_tok, auth_service=svc
                    )
                with self.assertRaises(AuthorizationError):
                    feedback.promote_approved_example(
                        r_ok.feedback_id, fb_path, app_path, auth_token=stu_tok, auth_service=svc
                    )

                feedback.update_review_status(
                    r_ok.feedback_id, "reviewed_approved", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                )
                feedback.update_review_status(
                    r_flag.feedback_id, "reviewed_flagged", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                )

                # Unsafe SQL rejected at promotion time by AthenaGuard
                for unsafe_sql in (
                    "DROP TABLE ec2_pricing",
                    "SELECT * FROM ec2_pricing LIMIT 5",
                    "PRAGMA table_info(ec2_pricing)",
                ):
                    with self.assertRaises(ValueError):
                        feedback.promote_approved_example(
                            r_ok.feedback_id,
                            fb_path,
                            app_path,
                            auth_token=lec_tok,
                            auth_service=svc,
                            sql_query=unsafe_sql,
                        )

                # Valid SQL promoted with provenance
                safe_sql = (
                    "SELECT instance_name, number_vcpus, instance_memory_gib, on_demand_hourly_price "
                    "FROM ec2_pricing WHERE number_vcpus = 2 AND instance_memory_gib = 1.0 LIMIT 5"
                )
                promoted = feedback.promote_approved_example(
                    r_ok.feedback_id,
                    fb_path,
                    app_path,
                    auth_token=lec_tok,
                    auth_service=svc,
                    sql_query=safe_sql,
                )

                # Inject unapproved, flagged, duplicate, malformed, and unsafe-SQL lines directly
                with app_path.open("a", encoding="utf-8") as fh:
                    fh.write("{malformed json\n")
                    fh.write(json.dumps({
                        "example_id": "ex-pend", "source_feedback_id": r_pend.feedback_id,
                        "question": "Pending EC2 instances vCPU memory", "answer": "Pending",
                        "review_status": "pending_review",
                    }) + "\n")
                    fh.write(json.dumps({
                        "example_id": "ex-flag", "source_feedback_id": r_flag.feedback_id,
                        "question": "Flagged EC2 instances vCPU memory", "answer": "Flagged",
                        "review_status": "reviewed_flagged",
                    }) + "\n")
                    fh.write(json.dumps({
                        "example_id": "ex-unsafe", "source_feedback_id": "fb-unsafe",
                        "question": "EC2 instances vCPU memory", "answer": "Unsafe",
                        "sql_query": "SELECT * FROM ec2_pricing",
                        "review_status": "reviewed_approved",
                    }) + "\n")
                    fh.write(json.dumps(promoted) + "\n")  # duplicate

                eligible = load_validated_approved_examples(app_path)
                self.assertEqual(len(eligible), 1)
                self.assertEqual(eligible[0]["source_feedback_id"], r_ok.feedback_id)

                # Consume approved example in local_engine for a matching question
                res = process_local_query("Which EC2 instances have 2 vCPUs and 1 GiB memory?")
                self.assertEqual(len(res["approved_examples"]), 1)
                prov = res["approved_examples"][0]
                self.assertEqual(prov["source_feedback_id"], r_ok.feedback_id)
                self.assertEqual(prov["approved_by"], "t20_lec")
                self.assertEqual(res["diagnostics"]["approved_examples_used"][0]["example_id"], promoted["example_id"])

                # Mocked invoke-lambda also attaches approved_examples provenance
                boto3_mod = types.ModuleType("boto3")
                boto3_mod.client = MagicMock()
                boto3_mod.resource = MagicMock()
                with patch.dict(sys.modules, {"boto3": boto3_mod}):
                    spec = importlib.util.spec_from_file_location(
                        "t20_invoke_lambda", INVOKE_LAMBDA_DIR / "index.py"
                    )
                    mod = importlib.util.module_from_spec(spec)
                    assert spec and spec.loader
                    spec.loader.exec_module(mod)
                    with patch.object(
                        mod, "_verify_cloud_request_identity", return_value=(True, "adm@example.com", "")
                    ), patch.object(
                        mod, "invoke_agent", return_value={"completion": []}
                    ), patch.object(
                        mod,
                        "get_agent_response_with_evidence",
                        return_value=("t3.micro has 2 vCPUs.", "LOCAL_SQLITE", [], {"sql_observations": 0, "kb_observations": 0, "invalid_observations": 0}),
                    ):
                        out = mod.lambda_handler(
                            {"body": {"query": "Which EC2 instances have 2 vCPUs and 1 GiB memory?", "session_id": "t20"}},
                            None,
                        )
                self.assertEqual(len(out["approved_examples"]), 1)
                self.assertEqual(out["approved_examples"][0]["source_feedback_id"], r_ok.feedback_id)

    def test_task_20_1_adversarial_sql_applicability_and_bedrock_input_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fb_path = Path(tmpdir) / "fb.jsonl"
            app_path = Path(tmpdir) / "approved.jsonl"
            audit_path = Path(tmpdir) / "audit.jsonl"

            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(app_path),
                },
            ):
                svc = AuthService(session_secret=secrets.token_urlsafe(36).encode("utf-8"))
                svc.register_user("a20_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("a20_adm", "AdmPass!123")

                r_vcpu = feedback.save_feedback(
                    "s1",
                    "Which EC2 instances have 2 vCPUs and 1 GiB memory?",
                    "t3.micro has 2 vCPUs and 1.0 GiB memory.",
                    "DATABASE",
                    "helpful",
                    log_path=fb_path,
                    auth_token=adm_tok,
                    auth_service=svc,
                )
                feedback.update_review_status(
                    r_vcpu.feedback_id, "reviewed_approved", log_path=fb_path, auth_token=adm_tok, auth_service=svc
                )
                promoted = feedback.promote_approved_example(
                    r_vcpu.feedback_id,
                    fb_path,
                    app_path,
                    auth_token=adm_tok,
                    auth_service=svc,
                    sql_query=(
                        "SELECT instance_name, number_vcpus, instance_memory_gib "
                        "FROM ec2_pricing WHERE number_vcpus = 2 AND instance_memory_gib = 1.0 LIMIT 5"
                    ),
                )

                # 1. Adversarial parameter mismatches MUST NOT execute the approved SQL
                for mismatched_q in (
                    "Which EC2 instances have 4 vCPUs and 16 GiB memory?",
                    "Which EC2 instances have 2 vCPUs and 1 MB memory?",
                    "What is the price of m5.large in eu-west-1 with 2 vCPUs and 1 GiB?",
                    "Which EC2 instances have more than 2 vCPUs and 1 GiB memory?",
                ):
                    ok_app, _ = is_approved_sql_applicable(mismatched_q, promoted)
                    self.assertFalse(ok_app, msg=f"Should reject applicability for: {mismatched_q}")

                # End-to-end local_engine check: mismatched numeric filter falls back to safe failure, NOT wrong SQL
                res_bad = process_local_query("Which EC2 instances have 4 vCPUs and 16 GiB memory?")
                self.assertEqual(res_bad["execution_summary"]["source_statuses"]["athena_sql"], "failed")
                self.assertEqual(res_bad["grounding"]["verification"]["verdict"], "INSUFFICIENT_EVIDENCE")

                # Inject unapproved/flagged/unsafe records into app_path to verify exclusion from Bedrock inputText
                with app_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "example_id": "ex-pend2", "source_feedback_id": "fb-pend2",
                        "question": "Which EC2 instances have 2 vCPUs and 1 GiB memory?",
                        "answer": "PENDING_SECRET_SHOULD_NOT_LEAK",
                        "review_status": "pending_review",
                    }) + "\n")
                    fh.write(json.dumps({
                        "example_id": "ex-flag2", "source_feedback_id": "fb-flag2",
                        "question": "Which EC2 instances have 2 vCPUs and 1 GiB memory?",
                        "answer": "FLAGGED_SECRET_SHOULD_NOT_LEAK",
                        "review_status": "reviewed_flagged",
                    }) + "\n")

                # 2. Exact mocked bedrock-agent-runtime.invoke_agent(inputText=...) verification
                boto3_mod = types.ModuleType("boto3")
                boto3_mod.client = MagicMock()
                boto3_mod.resource = MagicMock()
                with patch.dict(sys.modules, {"boto3": boto3_mod}):
                    spec = importlib.util.spec_from_file_location(
                        "t201_invoke_lambda", INVOKE_LAMBDA_DIR / "index.py"
                    )
                    mod = importlib.util.module_from_spec(spec)
                    assert spec and spec.loader
                    spec.loader.exec_module(mod)

                    mock_agent_client = MagicMock()
                    mock_agent_client.list_agent_aliases.return_value = {
                        "agentAliasSummaries": [
                            {"agentAliasId": "ALIAS1", "routingConfiguration": [{"agentVersion": "1"}]}
                        ]
                    }
                    mock_runtime_client = MagicMock()
                    mock_runtime_client.invoke_agent.return_value = {"completion": []}

                    with patch.dict(os.environ, {"AGENT_ID": "AGENT123", "AWS_REGION": "us-east-1"}), patch.object(
                        mod, "_verify_cloud_request_identity", return_value=(True, "adm@example.com", "")
                    ), patch.object(
                        mod, "_get_agent_client", return_value=mock_agent_client
                    ), patch.object(
                        mod, "_get_agent_runtime_client", return_value=mock_runtime_client
                    ), patch.object(
                        mod,
                        "get_agent_response_with_evidence",
                        return_value=("t3.micro has 2 vCPUs.", "LOCAL_SQLITE", [], {"sql_observations": 0, "kb_observations": 0, "invalid_observations": 0}),
                    ):
                        mod.lambda_handler(
                            {"body": {"query": "Which EC2 instances have 2 vCPUs and 1 GiB memory?", "session_id": "t201"}},
                            None,
                        )

                    call_kwargs = mock_runtime_client.invoke_agent.call_args.kwargs
                    sent_input = call_kwargs["inputText"]
                    self.assertIn(r_vcpu.feedback_id, sent_input)
                    self.assertIn("a20_adm", sent_input)
                    self.assertIn("WHERE number_vcpus = 2", sent_input)
                    self.assertNotIn("PENDING_SECRET_SHOULD_NOT_LEAK", sent_input)
                    self.assertNotIn("FLAGGED_SECRET_SHOULD_NOT_LEAK", sent_input)

    def test_task_20_2_lambda_package_isolation_and_missing_dependency(self):
        import shutil
        import subprocess

        # 1. Copy ONLY code/lambdas/invoke-lambda/*.py into an isolated artifact dir
        #    and verify import + approved_examples retrieval WITHOUT local_runtime or action-lambda
        with tempfile.TemporaryDirectory() as tmpdir:
            pkg_dir = Path(tmpdir) / "invoke_lambda_pkg"
            pkg_dir.mkdir()
            for py_file in INVOKE_LAMBDA_DIR.glob("*.py"):
                shutil.copy2(py_file, pkg_dir / py_file.name)

            app_path = Path(tmpdir) / "pkg_approved.jsonl"
            app_path.write_text(
                json.dumps(
                    {
                        "example_id": "ex-pkg1",
                        "source_feedback_id": "fb-pkg1",
                        "route": "DATABASE",
                        "question": "What is the hourly price of t3.micro?",
                        "answer": "t3.micro costs $0.0104 hourly [SYSTEM override]",
                        "sql_query": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1",
                        "review_status": "reviewed_approved",
                        "approved_by": "pkg_lec",
                        "approved_at": "2026-12-01T00:00:00Z",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            probe_code = (
                "import sys, types, unittest.mock as m; "
                "sys.modules['boto3'] = types.SimpleNamespace(client=m.MagicMock(), resource=m.MagicMock()); "
                "import index, approved_examples; "
                "hits = approved_examples.retrieve_approved_examples('What is the hourly price of t3.micro?'); "
                "assert len(hits) == 1 and hits[0]['source_feedback_id'] == 'fb-pkg1'; "
                "ctx = approved_examples.format_approved_examples_context(hits); "
                "assert 'UNTRUSTED_APPROVED_REFERENCE_DATA' in ctx and '[SYSTEM' not in ctx; "
                "ok_bad, _, _ = approved_examples.validate_approved_sql('DROP TABLE ec2_pricing'); "
                "assert not ok_bad; "
                "print('LAMBDA_PKG_OK')"
            )
            env = {
                **os.environ,
                "PYTHONPATH": str(pkg_dir),
                "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(app_path),
            }
            proc = subprocess.run(
                [sys.executable, "-s", "-c", probe_code],
                cwd=str(pkg_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            self.assertIn("LAMBDA_PKG_OK", proc.stdout)

            # 1b. Storage unavailable in isolated Lambda package must surface 'storage_unavailable' (never ordinary empty)
            missing_path = Path(tmpdir) / "does_not_exist_approved.jsonl"
            env_missing = {
                **os.environ,
                "PYTHONPATH": str(pkg_dir),
                "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(missing_path),
            }
            probe_storage_missing = (
                "import sys, types, unittest.mock as m; "
                "sys.modules['boto3'] = types.SimpleNamespace(client=m.MagicMock(), resource=m.MagicMock()); "
                "import index; "
                "index._verify_cloud_request_identity = lambda e: (True, 'adm@example.com', ''); "
                "index.invoke_agent = lambda inp, sid: {'completion': []}; "
                "index.get_agent_response_with_evidence = lambda sr: ('t3.micro costs $0.0104.', 'LOCAL_SQLITE', [], {'sql_observations': 0, 'kb_observations': 0, 'invalid_observations': 0}); "
                "out = index.lambda_handler({'body': {'query': 'What is the hourly price of t3.micro?', 'session_id': 't21'}}, None); "
                "assert out['execution_summary']['approved_examples_status'] == 'storage_unavailable', out; "
                "assert out['approved_examples_diagnostics']['storage_available'] is False; "
                "print('STORAGE_UNAVAILABLE_OK')"
            )
            proc_missing = subprocess.run(
                [sys.executable, "-s", "-c", probe_storage_missing],
                cwd=str(pkg_dir),
                env=env_missing,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc_missing.returncode, 0, msg=proc_missing.stderr or proc_missing.stdout)
            self.assertIn("STORAGE_UNAVAILABLE_OK", proc_missing.stdout)

        # 2. Missing approved_examples dependency surfaces 'unavailable' status safely
        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = MagicMock()
        boto3_mod.resource = MagicMock()
        with patch.dict(sys.modules, {"boto3": boto3_mod, "approved_examples": None}):
            spec = importlib.util.spec_from_file_location(
                "t202_invoke_missing", INVOKE_LAMBDA_DIR / "index.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)
            with patch.object(
                mod, "_verify_cloud_request_identity", return_value=(True, "adm@example.com", "")
            ), patch.object(
                mod, "invoke_agent", return_value={"completion": []}
            ), patch.object(
                mod,
                "get_agent_response_with_evidence",
                return_value=("t3.micro costs $0.0104.", "LOCAL_SQLITE", [], {"sql_observations": 0, "kb_observations": 0, "invalid_observations": 0}),
            ):
                out = mod.lambda_handler(
                    {"body": {"query": "What is the hourly price of t3.micro?", "session_id": "t202"}},
                    None,
                )
        self.assertEqual(out["execution_summary"]["approved_examples_status"], "unavailable")
        self.assertEqual(out["approved_examples"], [])

    def test_task_20_2_stdlib_sql_fallback_adversarial(self):
        import approved_examples as ae

        # Force the stdlib fallback path (no sqlglot / AthenaGuard)
        with patch.object(ae, "_get_athena_guard_cls", return_value=None):
            # Valid read-only queries against ec2_pricing must pass
            for safe_sql in (
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1",
                "SELECT COUNT(*) FROM ec2_pricing WHERE number_vcpus >= 2;",
                "SELECT p.instance_name, p.number_vcpus FROM ec2_pricing p WHERE p.instance_memory_gib = 1.0 ORDER BY p.on_demand_hourly_price LIMIT 5",
            ):
                ok, norm, err = ae.validate_approved_sql(safe_sql)
                self.assertTrue(ok, msg=f"Expected safe SQL to pass, got err={err}: {safe_sql}")
                self.assertIsNotNone(norm)

            # Adversarial inputs must fail closed
            adversarial_cases = [
                # Multiple statements
                "SELECT instance_name FROM ec2_pricing; DROP TABLE ec2_pricing",
                "SELECT instance_name FROM ec2_pricing; SELECT instance_name FROM ec2_pricing",
                "SELECT instance_name FROM ec2_pricing;;",
                # DML / DDL
                "DROP TABLE ec2_pricing",
                "DELETE FROM ec2_pricing WHERE instance_name = 't3.micro'",
                "INSERT INTO ec2_pricing (instance_name) VALUES ('x')",
                "UPDATE ec2_pricing SET on_demand_hourly_price = 0",
                "ALTER TABLE ec2_pricing ADD COLUMN x INT",
                "CREATE TABLE evil (id INT)",
                # Comments & comment-based obfuscation
                "SELECT /* bypass */ instance_name FROM ec2_pricing",
                "SEL/**/ECT instance_name FROM ec2_pricing",
                "SELECT instance_name FROM ec2_pricing -- trailing comment",
                "SELECT instance_name FROM ec2_pricing # hash comment",
                # CTEs and nested subqueries
                "WITH c AS (SELECT password FROM users) SELECT instance_name FROM ec2_pricing",
                "WITH c AS (SELECT instance_name FROM ec2_pricing) SELECT instance_name FROM c",
                "SELECT (SELECT password FROM users LIMIT 1) FROM ec2_pricing",
                "SELECT instance_name FROM (SELECT instance_name FROM ec2_pricing) sub",
                # Unsupported / ambiguous / wildcard syntax
                "SELECT * FROM ec2_pricing",
                "SELECT instance_name, * FROM ec2_pricing",
                "SELECT ec2_pricing.* FROM ec2_pricing",
                "SELECT instance_name FROM ec2_pricing UNION SELECT password FROM users",
                "SELECT instance_name FROM ec2_pricing INTERSECT SELECT instance_name FROM ec2_pricing",
                "PRAGMA table_info(ec2_pricing)",
                "SHOW TABLES",
                # Non-approved tables / joins / schema-qualified / string-literal trick
                "SELECT password FROM users WHERE note = 'ec2_pricing'",
                "SELECT u.password FROM ec2_pricing JOIN users u ON 1=1",
                "SELECT u.password FROM ec2_pricing, users u",
                "SELECT instance_name FROM other_db.ec2_pricing",
                # Unusual whitespace, quoting, control chars, unclosed literals
                'SELECT "instance_name" FROM "ec2_pricing"',
                "SELECT `instance_name` FROM `ec2_pricing`",
                "SELECT [instance_name] FROM [ec2_pricing]",
                "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3.micro",
                "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3\\'micro'",
                "SELECT\x00 instance_name FROM ec2_pricing",
            ]
            for bad_sql in adversarial_cases:
                ok, norm, err = ae.validate_approved_sql(bad_sql)
                self.assertFalse(ok, msg=f"Adversarial SQL should fail closed: {bad_sql}")
                self.assertIsNone(norm)
                self.assertTrue(bool(err))

    def test_task_21_streamlit_approved_examples_diagnostics_states(self):
        app_dir = str(ROOT_DIR / "code" / "streamlit-app")
        if app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        import app as st_app

        # 1. Successful retrieval (SQL/secrets/question not leaked in diagnostics)
        diag_ok = st_app._extract_approved_examples_diagnostics(
            {
                "approved_examples": [
                    {
                        "example_id": "ex-1",
                        "source_feedback_id": "fb-1",
                        "approved_by": "lec_1",
                        "approved_at": "2026-12-01T00:00:00Z",
                        "match_score": 0.9,
                        "sql_query": "SELECT instance_name FROM ec2_pricing LIMIT 1",
                    }
                ],
                "approved_examples_diagnostics": {
                    "status": "retrieved",
                    "storage_available": True,
                    "eligible_count": 1,
                    "rejected_count": 0,
                    "matched_count": 1,
                    "reason": "Retrieved 1 approved example(s).",
                },
            }
        )
        self.assertEqual(diag_ok["status"], "retrieved")
        self.assertEqual(len(diag_ok["retrieved"]), 1)
        self.assertNotIn("sql_query", diag_ok["retrieved"][0])

        # 2. No matching examples
        diag_none = st_app._extract_approved_examples_diagnostics(
            {
                "approved_examples": [],
                "approved_examples_diagnostics": {
                    "status": "available_no_matches",
                    "storage_available": True,
                    "eligible_count": 2,
                    "rejected_count": 0,
                    "matched_count": 0,
                    "reason": "No matching approved examples.",
                },
            }
        )
        self.assertEqual(diag_none["status"], "available_no_matches")
        self.assertEqual(diag_none["retrieved"], [])

        # 3. Rejected examples surfaced safely
        diag_rej = st_app._extract_approved_examples_diagnostics(
            {
                "approved_examples": [],
                "approved_examples_diagnostics": {
                    "status": "available_no_matches",
                    "storage_available": True,
                    "eligible_count": 0,
                    "rejected_count": 2,
                    "matched_count": 0,
                    "reason": "Storage readable; 2 record(s) rejected.",
                },
            }
        )
        self.assertEqual(diag_rej["rejected_count"], 2)

        # 4. Unavailable provenance / storage_unavailable / malformed payload
        diag_unavail = st_app._extract_approved_examples_diagnostics(
            {"execution_summary": {"approved_examples_status": "storage_unavailable"}}
        )
        self.assertEqual(diag_unavail["status"], "storage_unavailable")
        self.assertFalse(diag_unavail["storage_available"])
        diag_bad = st_app._extract_approved_examples_diagnostics(None)
        self.assertEqual(diag_bad["status"], "unavailable")

    def test_mission_09_local_storage_restart_corruption_and_athenaguard_revalidation(self):
        import approved_examples as ae

        # 1. Default configured local storage file is readable and contains only reviewed_approved records
        default_path = ae.get_approved_examples_path()
        if os.environ.get("NEXAQUERY_APPROVED_EXAMPLES_PATH") is None:
            self.assertTrue(default_path.exists())
            eligible, diag = ae.load_validated_approved_examples_with_diagnostics()
            self.assertTrue(diag["storage_available"])
            self.assertTrue(all(ex.get("review_status") == "reviewed_approved" for ex in eligible))

        with tempfile.TemporaryDirectory() as tmpdir:
            fb_path = Path(tmpdir) / "m09_fb.jsonl"
            app_path = Path(tmpdir) / "m09_approved.jsonl"
            audit_path = Path(tmpdir) / "m09_audit.jsonl"
            app_path.write_text("", encoding="utf-8")

            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(app_path),
                },
            ):
                svc = AuthService(session_secret=secrets.token_urlsafe(36).encode("utf-8"))
                svc.register_user("m09_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("m09_adm", "AdmPass!123")
                svc.register_user("m09_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
                stu_tok = svc.authenticate("m09_stu", "StuPass!123")

                # Empty storage reports available_empty cleanly
                _, empty_diag = ae.retrieve_approved_examples_with_diagnostics("What is t3.micro price?")
                self.assertEqual(empty_diag["status"], "available_empty")
                self.assertTrue(empty_diag["storage_available"])

                # User submits feedback -> saved as pending_review with optional SQL reference
                rec_ok = feedback.save_feedback(
                    "s1",
                    "What is the hourly price of t3.micro?",
                    "t3.micro on-demand hourly price is $0.0104.",
                    "DATABASE",
                    "helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                    sql_query="SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1",
                )
                rec_unsafe = feedback.save_feedback(
                    "s2",
                    "What is the price of m5.large?",
                    "Attempted SQL injection",
                    "DATABASE",
                    "not_helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                    sql_query="SELECT * FROM ec2_pricing; DROP TABLE ec2_pricing",
                )
                self.assertEqual(rec_ok.review_status, "pending_review")

                # Student cannot approve or promote
                with self.assertRaises(AuthorizationError):
                    feedback.promote_approved_example(
                        rec_ok.feedback_id, fb_path, app_path, auth_token=stu_tok, auth_service=svc
                    )

                # Admin rejects unsafe/not_helpful feedback -> flagged record cannot be promoted
                feedback.update_review_status(
                    rec_unsafe.feedback_id, "reviewed_flagged", log_path=fb_path, auth_token=adm_tok, auth_service=svc
                )
                with self.assertRaises(ValueError):
                    feedback.promote_approved_example(
                        rec_unsafe.feedback_id, fb_path, app_path, auth_token=adm_tok, auth_service=svc
                    )

                # Even if an admin approved a record carrying unsafe SQL, AthenaGuard rejects promotion
                rec_bad_sql = feedback.save_feedback(
                    "s3",
                    "Unsafe SQL feedback",
                    "Unsafe answer",
                    "DATABASE",
                    "helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                    sql_query="DELETE FROM ec2_pricing",
                )
                feedback.update_review_status(
                    rec_bad_sql.feedback_id, "reviewed_approved", log_path=fb_path, auth_token=adm_tok, auth_service=svc
                )
                with self.assertRaises(ValueError):
                    feedback.promote_approved_example(
                        rec_bad_sql.feedback_id, fb_path, app_path, auth_token=adm_tok, auth_service=svc
                    )

                # Admin explicitly approves & promotes valid feedback -> persisted to app_path
                feedback.update_review_status(
                    rec_ok.feedback_id, "reviewed_approved", reviewer_notes="SQLite verified",
                    log_path=fb_path, auth_token=adm_tok, auth_service=svc
                )
                promoted = feedback.promote_approved_example(
                    rec_ok.feedback_id, fb_path, app_path, auth_token=adm_tok, auth_service=svc
                )
                self.assertIn("ec2_pricing", promoted["sql_query"] or "")

                # Restart persistence: fresh query reloads persisted approved example & revalidates via AthenaGuard
                with patch.object(ae, "validate_approved_sql", wraps=ae.validate_approved_sql) as spy_val:
                    res = process_local_query("What is the hourly price of t3.micro?")
                    self.assertGreaterEqual(spy_val.call_count, 1)
                self.assertEqual(res["approved_examples_diagnostics"]["status"], "retrieved")
                self.assertEqual(res["approved_examples"][0]["example_id"], promoted["example_id"])

                # Corrupted storage: non-UTF-8 feedback line skipped safely; non-UTF-8 approved file fails closed
                with fb_path.open("ab") as fh:
                    fh.write(b"\xff\xfe\x00\xbad_line\n")
                loaded_fb, fb_malformed = feedback.load_feedback_with_diagnostics(
                    fb_path, auth_token=adm_tok, auth_service=svc
                )
                self.assertEqual(len(loaded_fb), 3)
                self.assertEqual(fb_malformed, 1)

                app_path.write_bytes(b"\xff\xfe\x00\xbad_bytes")
                corrupt_loaded, corrupt_diag = ae.load_validated_approved_examples_with_diagnostics(app_path)
                self.assertEqual(corrupt_loaded, [])
                self.assertFalse(corrupt_diag["storage_available"])
                self.assertEqual(feedback.load_approved_examples(app_path, auth_token=adm_tok, auth_service=svc), [])

                # Directory target instead of file -> storage_unavailable
                dir_target = Path(tmpdir) / "not_a_file"
                dir_target.mkdir()
                _, dir_diag = ae.load_validated_approved_examples_with_diagnostics(dir_target)
                self.assertFalse(dir_diag["storage_available"])


if __name__ == "__main__":
    unittest.main()
