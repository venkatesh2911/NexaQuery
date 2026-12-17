"""
Comprehensive mocked AWS (botocore Stubber / MagicMock), Operating Mode,
Cloud Persistence Fail-Closed, and UI Navigation tests for NexaQuery.

Does NOT call live AWS endpoints or create AWS resources.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import secrets
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = PROJECT_ROOT / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "invoke-lambda"
ACTION_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "action-lambda"
STREAMLIT_APP_DIR = PROJECT_ROOT / "code" / "streamlit-app"

for _p in (LOCAL_RUNTIME_DIR, INVOKE_LAMBDA_DIR, ACTION_LAMBDA_DIR, STREAMLIT_APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aws_integration import (  # noqa: E402
    MODE_AWS_PRODUCTION,
    MODE_CURRENT_CLOUD_HOSTING,
    MODE_LOCAL_DEVELOPMENT,
    AWSIntegrationError,
    DirectAthenaExecutor,
    execute_aws_mode_query,
    get_detailed_operating_mode,
    verify_aws_service_connections,
)
from athena_guard import ErrorCategory  # noqa: E402
from object_storage import ObjectStorageError, S3ObjectStorageProvider  # noqa: E402
from service_interfaces import (  # noqa: E402
    AWSNotConfiguredError,
    AthenaSQLExecutionProvider,
    BedrockModelProvider,
    GlueSchemaCatalogProvider,
)
from workspace_docs import DocumentIngestionError, WorkspaceDocumentManager  # noqa: E402
from workspace_store import WorkspaceAccessError, WorkspaceStore  # noqa: E402


def _build_pdf_bytes(lines) -> bytes:
    stream_lines = ["BT", "/F1 12 Tf", "50 750 Td"]
    for idx, txt in enumerate(lines):
        esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            stream_lines.append("0 -18 Td")
        stream_lines.append(f"({esc}) Tj")
    stream_lines.append("ET")
    stream = "\n".join(stream_lines).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offs = []
    for idx, body in enumerate(objs, 1):
        offs.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xp = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offs:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xp}\n%%EOF\n".encode("ascii"))
    return bytes(buf)


def _stub_client(service: str, region: str = "us-east-1"):
    client = boto3.client(
        service,
        region_name=region,
        aws_access_key_id="AKIAIOSFODNN7EXAMPLE",
        aws_secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    )
    stubber = Stubber(client)
    return client, stubber


class TestRealAWSIntegrationsMocked(unittest.TestCase):
    def test_01_three_operating_modes_and_missing_credentials_fail_safe(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_DEPLOYMENT_PROFILE": "local",
            },
            clear=True,
        ):
            m_local = get_detailed_operating_mode()
            self.assertEqual(m_local["mode_id"], MODE_LOCAL_DEVELOPMENT)
            self.assertFalse(m_local["is_aws_mode"])

        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_DEPLOYMENT_PROFILE": "streamlit_cloud",
            },
            clear=True,
        ):
            m_cloud = get_detailed_operating_mode()
            self.assertEqual(m_cloud["mode_id"], MODE_CURRENT_CLOUD_HOSTING)
            self.assertTrue(m_cloud["is_cloud_host"])

        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_EXECUTION_MODE": "AWS",
                "AWS_REGION": "us-east-1",
                "BEDROCK_MODEL_ID": "anthropic.claude-3-haiku-20240307-v1:0",
            },
            clear=True,
        ):
            m_aws = get_detailed_operating_mode()
            self.assertEqual(m_aws["mode_id"], MODE_AWS_PRODUCTION)
            self.assertTrue(m_aws["is_aws_mode"])
            self.assertTrue(m_aws["bedrock_model_configured"])

        # Missing credentials fail cleanly without executing queries
        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_EXECUTION_MODE": "AWS",
                "AWS_REGION": "us-east-1",
                "BEDROCK_MODEL_ID": "anthropic.claude-3-haiku-20240307-v1:0",
            },
            clear=True,
        ):
            with patch("botocore.session.get_session") as mock_sess:
                mock_sess.return_value.get_credentials.return_value = None
                with self.assertRaises(AWSIntegrationError):
                    execute_aws_mode_query(query="What is the hourly price of t3.micro?", session_id="s1")

    def test_02_verify_aws_service_connections_stubbed_and_permission_denied(self) -> None:
        sts_c, s_sts = _stub_client("sts")
        s3_c, s_s3 = _stub_client("s3")
        glue_c, s_glue = _stub_client("glue")
        ath_c, s_ath = _stub_client("athena")
        br_c, s_br = _stub_client("bedrock")

        s_sts.add_response(
            "get_caller_identity",
            {"UserId": "AIDATEST", "Account": "123456789012", "Arn": "arn:aws:iam::123456789012:role/nq"},
            {},
        )
        s_s3.add_response("head_bucket", {}, {"Bucket": "nq-docs-bucket"})
        s_s3.add_response(
            "get_public_access_block",
            {
                "PublicAccessBlockConfiguration": {
                    "BlockPublicAcls": True,
                    "IgnorePublicAcls": True,
                    "BlockPublicPolicy": True,
                    "RestrictPublicBuckets": True,
                }
            },
            {"Bucket": "nq-docs-bucket"},
        )
        s_glue.add_response("get_database", {"Database": {"Name": "ec2_pricing"}}, {"Name": "ec2_pricing"})
        s_glue.add_response("get_tables", {"TableList": [{"Name": "ec2_pricing"}]}, {"DatabaseName": "ec2_pricing"})
        s_ath.add_response(
            "get_work_group",
            {"WorkGroup": {"Name": "nexaquery-wg", "State": "ENABLED"}},
            {"WorkGroup": "nexaquery-wg"},
        )
        s_br.add_response(
            "get_foundation_model",
            {
                "modelDetails": {
                    "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-text-express-v1",
                    "modelId": "amazon.titan-text-express-v1",
                }
            },
            {"modelIdentifier": "amazon.titan-text-express-v1"},
        )

        for st in (s_sts, s_s3, s_glue, s_ath, s_br):
            st.activate()
        try:
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_EXECUTION_MODE": "AWS",
                    "AWS_REGION": "us-east-1",
                    "NEXAQUERY_S3_BUCKET": "nq-docs-bucket",
                    "GLUE_DATABASE_NAME": "ec2_pricing",
                    "ATHENA_WORKGROUP": "nexaquery-wg",
                    "BEDROCK_MODEL_ID": "amazon.titan-text-express-v1",
                },
                clear=True,
            ):
                res = verify_aws_service_connections(
                    sts_client=sts_c,
                    s3_client=s3_c,
                    glue_client=glue_c,
                    athena_client=ath_c,
                    bedrock_client=br_c,
                )
                self.assertTrue(res["identity_verified"])
                self.assertTrue(res["all_required_connected"])
                self.assertEqual(res["account_masked"], "****9012")
                self.assertNotIn("123456789012", str(res))
                for svc_name in ("sts", "s3", "glue", "athena", "bedrock"):
                    self.assertTrue(res["services"][svc_name]["connected"], msg=svc_name)
                    self.assertEqual(res["services"][svc_name]["status"], "CONNECTED")
        finally:
            for st in (s_sts, s_s3, s_glue, s_ath, s_br):
                st.deactivate()

        # Verify STS AccessDenied marks subsequent checks blocked cleanly
        sts_bad, s_sts_bad = _stub_client("sts")
        s_sts_bad.add_client_error("get_caller_identity", service_error_code="AccessDenied", service_message="Denied")
        s_sts_bad.activate()
        try:
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_EXECUTION_MODE": "AWS",
                    "AWS_REGION": "us-east-1",
                    "NEXAQUERY_S3_BUCKET": "nq-docs-bucket",
                    "BEDROCK_MODEL_ID": "amazon.titan-text-express-v1",
                },
                clear=True,
            ):
                bad_res = verify_aws_service_connections(sts_client=sts_bad)
                self.assertFalse(bad_res["identity_verified"])
                self.assertEqual(bad_res["services"]["sts"]["status"], "PERMISSION_DENIED")
                self.assertEqual(bad_res["services"]["s3"]["status"], "BLOCKED_NO_IDENTITY")
        finally:
            s_sts_bad.deactivate()

    def test_03_bedrock_requires_config_and_fallback_never_claims_bedrock(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(AWSNotConfiguredError):
                BedrockModelProvider(require_env_model=True)

        brt, stub_brt = _stub_client("bedrock-runtime")
        stub_brt.add_client_error(
            "converse",
            service_error_code="ThrottlingException",
            service_message="Rate exceeded",
            http_status_code=429,
        )
        stub_brt.activate()
        try:
            prov = BedrockModelProvider(
                model_id="anthropic.claude-3-haiku-20240307-v1:0",
                bedrock_runtime_client=brt,
                require_env_model=True,
            )
            fb = prov.generate_with_fallback(
                "Explain security groups.",
                evidence_items=[{"evidence_id": "ws-doc-1", "content": "Security groups filter EC2 traffic."}],
            )
            self.assertFalse(fb["is_bedrock"])
            self.assertFalse(fb["is_live_aws"])
            self.assertTrue(fb["fallback_used"])
            self.assertEqual(fb["provider_id"], "extractive_fallback")
            self.assertIn("ThrottlingException", fb["fallback_reason"])
            self.assertIn("ws-doc-1", fb["answer"])
            stub_brt.assert_no_pending_responses()
        finally:
            stub_brt.deactivate()

    def test_04_s3_upload_retrieval_rollback_on_s3_failure_and_glue_allowlist(self) -> None:
        s3_c, s_s3 = _stub_client("s3")
        pdf_bytes = _build_pdf_bytes(
            [
                "NexaQuery AWS Acceptance Test",
                "NexaQuery supports S3 document storage and Bedrock grounded QA.",
                "Identifier: NQ-S3-TEST-01",
            ]
        )
        s_s3.add_response(
            "put_object",
            {"ETag": '"etag-s3-pdf"'},
            {
                "Bucket": "nq-docs",
                "Key": ANY,
                "Body": pdf_bytes,
                "ContentType": "application/pdf",
                "Metadata": ANY,
                "ServerSideEncryption": "AES256",
            },
        )
        s_s3.add_response(
            "get_object",
            {
                "Body": StreamingBody(io.BytesIO(pdf_bytes), len(pdf_bytes)),
                "ContentType": "application/pdf",
                "Metadata": {"document_id": "d1", "sha256": "abc"},
            },
            {"Bucket": "nq-docs", "Key": ANY},
        )
        s_s3.activate()
        try:
            s3_prov = S3ObjectStorageProvider(
                bucket_name="nq-docs",
                s3_client=s3_c,
                server_side_encryption="AES256",
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                ws_store = WorkspaceStore(db_path=Path(tmpdir) / "ws.db")
                ws_a = ws_store.create_workspace("user-a", "WS A")
                mgr = WorkspaceDocumentManager(ws_store, object_store=s3_prov)
                saved = mgr.ingest_document("user-a", ws_a["workspace_id"], "guide.pdf", pdf_bytes)
                self.assertEqual(saved["object_storage_provider"], "aws_s3")
                fetched = s3_prov.get_object(saved["object_storage_key"])
                self.assertEqual(fetched["body"], pdf_bytes)

                # Workspace isolation: user-b cannot read user-a docs
                with self.assertRaises(WorkspaceAccessError):
                    ws_store.list_documents("user-b", ws_a["workspace_id"])
                s_s3.assert_no_pending_responses()
        finally:
            s_s3.deactivate()

        # S3 put_object failure cleans up DB metadata cleanly
        s3_fail, s_fail = _stub_client("s3")
        s_fail.add_client_error("put_object", service_error_code="AccessDenied", service_message="Denied")
        s_fail.activate()
        try:
            s3_bad = S3ObjectStorageProvider(bucket_name="nq-docs", s3_client=s3_fail)
            with tempfile.TemporaryDirectory() as tmpdir:
                ws_store = WorkspaceStore(db_path=Path(tmpdir) / "ws2.db")
                ws_a = ws_store.create_workspace("user-a", "WS A")
                mgr = WorkspaceDocumentManager(ws_store, object_store=s3_bad)
                with self.assertRaises(DocumentIngestionError):
                    mgr.ingest_document("user-a", ws_a["workspace_id"], "fail.txt", b"hello s3 rollback")
                self.assertEqual(ws_store.list_documents("user-a", ws_a["workspace_id"]), [])
        finally:
            s_fail.deactivate()

        # Glue allowlist blocks unapproved tables
        glue_c, s_glue = _stub_client("glue")
        s_glue.add_response(
            "get_tables",
            {"TableList": [{"Name": "ec2_pricing"}, {"Name": "internal_secrets"}]},
            {"DatabaseName": "ec2_pricing"},
        )
        s_glue.activate()
        try:
            cat = GlueSchemaCatalogProvider(
                database_name="ec2_pricing",
                glue_client=glue_c,
                allowed_tables=["ec2_pricing"],
            )
            self.assertEqual(cat.list_tables(), ["ec2_pricing"])
            with self.assertRaises(PermissionError):
                cat.get_table_schema("internal_secrets")
        finally:
            s_glue.deactivate()

    def test_05_direct_athena_guardrails_execution_and_timeout_cancellation(self) -> None:
        ath_c, s_ath = _stub_client("athena")
        executor = DirectAthenaExecutor(
            database_name="ec2_pricing",
            workgroup="nexaquery-wg",
            output_location="s3://nq-ath/results/",
            athena_client=ath_c,
            timeout_seconds=1.0,
            poll_interval_seconds=0.05,
            sleep_fn=lambda _s: None,
        )

        # Destructive and unapproved SQL blocked BEFORE any boto3 Athena call
        for unsafe_sql in (
            "DROP TABLE ec2_pricing",
            "DELETE FROM ec2_pricing WHERE instance_name = 't3.micro'",
            "SELECT * FROM ec2_pricing LIMIT 5",
            "SELECT instance_name FROM secret_users LIMIT 5",
        ):
            blocked = executor.execute_query(unsafe_sql)
            self.assertFalse(blocked["success"], msg=unsafe_sql)
            self.assertEqual(blocked["execution_status"], "blocked")
            self.assertEqual(blocked["error_category"], ErrorCategory.SQL_VALIDATION_ERROR.value)

        # Stubbed read-only SELECT succeeds with Query ID, rows & scan stats
        s_ath.add_response(
            "start_query_execution",
            {"QueryExecutionId": "ath-qid-9001"},
            {
                "QueryString": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5",
                "QueryExecutionContext": {"Database": "ec2_pricing"},
                "WorkGroup": "nexaquery-wg",
                "ResultConfiguration": {"OutputLocation": "s3://nq-ath/results/"},
            },
        )
        s_ath.add_response(
            "get_query_execution",
            {
                "QueryExecution": {
                    "QueryExecutionId": "ath-qid-9001",
                    "Status": {"State": "SUCCEEDED"},
                    "Statistics": {"DataScannedInBytes": 2048, "EngineExecutionTimeInMillis": 140},
                }
            },
            {"QueryExecutionId": "ath-qid-9001"},
        )
        s_ath.add_response(
            "get_query_results",
            {
                "ResultSet": {
                    "Rows": [
                        {"Data": [{"VarCharValue": "instance_name"}, {"VarCharValue": "on_demand_hourly_price"}]},
                        {"Data": [{"VarCharValue": "t3.micro"}, {"VarCharValue": "0.0104"}]},
                    ]
                }
            },
            {"QueryExecutionId": "ath-qid-9001"},
        )
        s_ath.activate()
        try:
            ok_res = executor.execute_query(
                "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5"
            )
            self.assertTrue(ok_res["success"])
            self.assertEqual(ok_res["athena_query_id"], "ath-qid-9001")
            self.assertEqual(ok_res["row_count"], 1)
            self.assertEqual(ok_res["rows"][0]["on_demand_hourly_price"], "0.0104")
            self.assertEqual(ok_res["data_scanned_bytes"], 2048)
            s_ath.assert_no_pending_responses()
        finally:
            s_ath.deactivate()

        # Athena timeout cancels running query cleanly
        ath_to, s_to = _stub_client("athena")
        s_to.add_response("start_query_execution", {"QueryExecutionId": "ath-qid-timeout"})
        for _ in range(30):
            s_to.add_response(
                "get_query_execution",
                {"QueryExecution": {"QueryExecutionId": "ath-qid-timeout", "Status": {"State": "RUNNING"}}},
                {"QueryExecutionId": "ath-qid-timeout"},
            )
        s_to.add_response("stop_query_execution", {}, {"QueryExecutionId": "ath-qid-timeout"})
        s_to.activate()
        try:
            to_exec = DirectAthenaExecutor(
                database_name="ec2_pricing",
                workgroup="nexaquery-wg",
                athena_client=ath_to,
                timeout_seconds=1.0,
                poll_interval_seconds=0.05,
                sleep_fn=lambda _s: None,
            )
            # Advance monotonic clock past deadline on second poll
            ticks = iter([100.0, 100.1, 102.0, 102.5])
            with patch("aws_integration.time.monotonic", side_effect=lambda: next(ticks, 105.0)):
                t_res = to_exec.execute_query("SELECT instance_name FROM ec2_pricing LIMIT 1")
            self.assertFalse(t_res["success"])
            self.assertEqual(t_res["execution_status"], "timeout")
            self.assertEqual(t_res["error_category"], ErrorCategory.ATHENA_TIMEOUT.value)
            self.assertEqual(t_res["athena_query_id"], "ath-qid-timeout")
        finally:
            s_to.deactivate()

    def test_06_full_aws_hybrid_orchestration_and_shared_persistence_fail_closed_ui(self) -> None:
        brt, s_brt = _stub_client("bedrock-runtime")
        kb_c, s_kb = _stub_client("bedrock-agent-runtime")
        s3_c, s_s3 = _stub_client("s3")
        ath_c, s_ath = _stub_client("athena")

        s_kb.add_response(
            "retrieve",
            {
                "retrievalResults": [
                    {
                        "content": {"text": "Security groups act as a virtual firewall controlling inbound/outbound traffic."},
                        "location": {"type": "S3", "s3Location": {"uri": "s3://nq-docs/ec2-sg.pdf"}},
                        "metadata": {"Topic": "EC2 Security Groups"},
                    }
                ]
            },
        )
        s_ath.add_response("start_query_execution", {"QueryExecutionId": "ath-hyb-1"})
        s_ath.add_response(
            "get_query_execution",
            {"QueryExecution": {"QueryExecutionId": "ath-hyb-1", "Status": {"State": "SUCCEEDED"}}},
            {"QueryExecutionId": "ath-hyb-1"},
        )
        s_ath.add_response(
            "get_query_results",
            {
                "ResultSet": {
                    "Rows": [
                        {"Data": [{"VarCharValue": "instance_name"}, {"VarCharValue": "on_demand_hourly_price"}]},
                        {"Data": [{"VarCharValue": "t3.micro"}, {"VarCharValue": "0.0104"}]},
                    ]
                }
            },
            {"QueryExecutionId": "ath-hyb-1"},
        )
        s_brt.add_response(
            "converse",
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "text": "t3.micro costs $0.0104/hour [aws-sql-1] and EC2 security groups filter instance traffic [aws-kb-1]."
                            }
                        ],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 40, "outputTokens": 20, "totalTokens": 60},
                "metrics": {"latencyMs": 100},
            },
        )
        for st in (s_kb, s_ath, s_brt):
            st.activate()
        try:
            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_EXECUTION_MODE": "AWS",
                    "AWS_REGION": "us-east-1",
                    "AWS_ACCESS_KEY_ID": "AKIAIOSFODNN7EXAMPLE",
                    "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                    "BEDROCK_MODEL_ID": "anthropic.claude-3-haiku-20240307-v1:0",
                    "KNOWLEDGEBASE_ID": "KB-AWS-1",
                    "NEXAQUERY_S3_BUCKET": "nq-docs",
                    "ATHENA_WORKGROUP": "nexaquery-wg",
                    "GLUE_DATABASE_NAME": "ec2_pricing",
                },
                clear=True,
            ):
                hyb = execute_aws_mode_query(
                    query="What is the hourly price of t3.micro and how do security groups work?",
                    session_id="aws-sess-1",
                    bedrock_runtime_client=brt,
                    bedrock_agent_runtime_client=kb_c,
                    s3_client=s3_c,
                    athena_client=ath_c,
                )
                self.assertEqual(hyb["route"]["route"], "HYBRID")
                self.assertTrue(hyb["ai_provider"]["is_bedrock"])
                self.assertEqual(hyb["execution_summary"]["athena_query_id"], "ath-hyb-1")
                self.assertIn("[aws-sql-1]", hyb["answer"])
                self.assertIn("[aws-kb-1]", hyb["answer"])
        finally:
            for st in (s_kb, s_ath, s_brt):
                st.deactivate()

        # Verify cloud WorkspaceStore NEVER falls back to SQLite when shared persistence is required,
        # and verify the 6 new UI navigation tabs render in local AppTest cleanly
        clean_env_fail = {
            "USERPROFILE": os.environ.get("USERPROFILE", ""),
            "HOMEDRIVE": os.environ.get("HOMEDRIVE", "C:"),
            "HOMEPATH": os.environ.get("HOMEPATH", "\\Users\\User"),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
            "NEXAQUERY_EXECUTION_MODE": "LOCAL",
            "NEXAQUERY_AUTH_REQUIRED": "false",
            "NEXAQUERY_REQUIRE_SHARED_PERSISTENCE": "true",
            "NEXAQUERY_DATABASE_URL": "postgresql://u:VerySecretDbPass1@127.0.0.1:15999/neondb?sslmode=require",
        }
        with (
            patch.dict(os.environ, clean_env_fail, clear=True),
            patch("streamlit.secrets", {}),
        ):
            at_fail_ws = AppTest.from_file(str(STREAMLIT_APP_DIR / "app.py"))
            at_fail_ws.run(timeout=30)
            self.assertFalse(at_fail_ws.exception)
            errs = " ".join(e.value for e in at_fail_ws.error)
            self.assertIn("unavailable", errs.lower())
            self.assertNotIn("VerySecretDbPass1", errs)
            self.assertEqual(len(at_fail_ws.tabs), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            clean_env_tabs = {
                "USERPROFILE": os.environ.get("USERPROFILE", ""),
                "HOMEDRIVE": os.environ.get("HOMEDRIVE", "C:"),
                "HOMEPATH": os.environ.get("HOMEPATH", "\\Users\\User"),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "false",
                "NEXAQUERY_WORKSPACE_DB_PATH": str(Path(tmpdir) / "ui_tabs.db"),
                "NEXAQUERY_LOCAL_LLM_PROVIDER": "extractive",
                "NEXAQUERY_NLI_ENABLED": "false",
            }
            with patch.dict(os.environ, clean_env_tabs, clear=True):
                at_tabs = AppTest.from_file(str(STREAMLIT_APP_DIR / "app.py"))
                at_tabs.run(timeout=30)
                self.assertFalse(at_tabs.exception)
                labels = [t.label for t in at_tabs.tabs]
                for expected in (
                    "Hybrid Intelligence",
                    "Document Intelligence",
                    "Database Intelligence",
                    "Answer Evidence",
                    "AWS Service Status",
                    "Verification Dashboard",
                ):
                    self.assertIn(expected, labels)


if __name__ == "__main__":
    unittest.main()
