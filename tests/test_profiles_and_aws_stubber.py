"""
Tests for Dual Operating Profiles (LOCAL_AWS_COMPATIBLE vs AWS), Shared Service
Interfaces, Local Object Storage / Schema Catalog Adapters, Benchmark Manual Review
Workflow, botocore.stub.Stubber AWS API serialization, and CDK IAM security checks.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import boto3
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = PROJECT_ROOT / "code" / "local_runtime"
INVOKE_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "invoke-lambda"
ACTION_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "action-lambda"
EVAL_DIR = PROJECT_ROOT / "evaluation"

for _p in (LOCAL_RUNTIME_DIR, INVOKE_LAMBDA_DIR, ACTION_LAMBDA_DIR, EVAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from athena_guard import AthenaGuard, AthenaGuardError, ErrorCategory  # noqa: E402
from benchmark_review import (  # noqa: E402
    generate_manual_review_sheet_markdown,
    record_human_review_decision,
    summarize_manual_review,
)
from object_storage import (  # noqa: E402
    LocalObjectStorageProvider,
    ObjectStorageError,
    S3ObjectStorageProvider,
)
from security import (  # noqa: E402
    PROFILE_AWS,
    PROFILE_LOCAL_AWS_COMPATIBLE,
    get_operating_profile,
    get_profile_banner,
    get_validated_execution_mode,
    inspect_aws_runtime_status,
)
from service_interfaces import (  # noqa: E402
    AWSNotConfiguredError,
    AthenaSQLExecutionProvider,
    BedrockKnowledgeRetrievalProvider,
    BedrockModelProvider,
    GlueSchemaCatalogProvider,
    KnowledgeRetrievalProvider,
    LocalKnowledgeRetrievalProvider,
    LocalOllamaModelProvider,
    LocalOrchestrationProvider,
    LocalSQLExecutionProvider,
    LocalSchemaCatalogProvider,
    ModelProvider,
    ObjectStorageProvider,
    OrchestrationProvider,
    SQLExecutionProvider,
    SchemaCatalogProvider,
    resolve_profile_registry,
)
from workspace_docs import WorkspaceDocumentManager  # noqa: E402
from workspace_store import WorkspaceStore  # noqa: E402
import bedrock_orchestrator  # noqa: E402


class TestDualProfilesAndLocalAdapters(unittest.TestCase):
    def test_profile_resolution_conflict_and_banners(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_operating_profile(), PROFILE_LOCAL_AWS_COMPATIBLE)
            self.assertEqual(get_validated_execution_mode(), "LOCAL")
            self.assertEqual(
                get_profile_banner(),
                "LOCAL COMPATIBILITY MODE — AWS services are represented by local adapters.",
            )

        with patch.dict(
            os.environ, {"NEXAQUERY_EXECUTION_MODE": "LOCAL_AWS_COMPATIBLE"}, clear=True
        ):
            self.assertEqual(get_validated_execution_mode(), "LOCAL")
            self.assertEqual(get_operating_profile(), PROFILE_LOCAL_AWS_COMPATIBLE)

        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "AWS", "NEXAQUERY_PROFILE": "LOCAL_AWS_COMPATIBLE"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                get_operating_profile()

        self.assertEqual(
            get_profile_banner(PROFILE_AWS),
            "AWS MODE — Real AWS services are used only when configured and verified.",
        )

    def test_local_registry_implements_all_six_interfaces_and_blocks_aws_when_unconfigured(self):
        tmp = Path(tempfile.mkdtemp(prefix="nq_profile_"))
        try:
            with patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "LOCAL"}, clear=True):
                reg = resolve_profile_registry(local_object_store_dir=tmp / "obj")
                self.assertEqual(reg.profile, PROFILE_LOCAL_AWS_COMPATIBLE)
                self.assertFalse(reg.is_live_aws)
                self.assertIsInstance(reg.model_provider, ModelProvider)
                self.assertIsInstance(reg.object_storage, ObjectStorageProvider)
                self.assertIsInstance(reg.knowledge_retrieval, KnowledgeRetrievalProvider)
                self.assertIsInstance(reg.schema_catalog, SchemaCatalogProvider)
                self.assertIsInstance(reg.sql_execution, SQLExecutionProvider)
                self.assertIsInstance(reg.orchestration, OrchestrationProvider)
                self.assertEqual(reg.model_provider.provider_id, "local_ollama")
                self.assertEqual(reg.knowledge_retrieval.provider_id, "local_lexical_bm25")
                desc = reg.describe_providers()
                self.assertTrue(all(not v["is_live_aws"] for v in desc.values()))

            # AWS profile without credentials must fail closed and show NOT CONFIGURED
            with patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "AWS"}, clear=True):
                with patch("botocore.session.Session.get_credentials", return_value=None):
                    aws_stat = inspect_aws_runtime_status()
                    self.assertEqual(aws_stat["status"], "NOT CONFIGURED")
                    self.assertFalse(aws_stat["configured"])
                    with self.assertRaises(AWSNotConfiguredError):
                        resolve_profile_registry()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_local_object_storage_and_workspace_lifecycle(self):
        tmp = Path(tempfile.mkdtemp(prefix="nq_obj_"))
        try:
            obj_store = LocalObjectStorageProvider(root_dir=tmp / "store")
            with self.assertRaises(ObjectStorageError):
                obj_store.put_object("../escape.txt", b"bad")

            ws_store = WorkspaceStore(db_path=tmp / "ws.db")
            ws = ws_store.ensure_default_workspace("alice")
            doc_mgr = WorkspaceDocumentManager(ws_store, object_store=obj_store)
            saved = doc_mgr.ingest_document(
                "alice",
                ws["workspace_id"],
                "architecture_notes.txt",
                b"NexaQuery Guard validates SQL via SQLGlot before SQLite execution.",
            )
            self.assertIn("object_storage_key", saved)
            listed = obj_store.list_objects(f"workspaces/{ws['workspace_id']}")
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["document_id"], saved["doc_id"])
            fetched = obj_store.get_object(saved["object_storage_key"])
            self.assertEqual(fetched["sha256"], saved["sha256"])

            # KnowledgeRetrievalProvider finds indexed doc
            kb_prov = LocalKnowledgeRetrievalProvider(workspace_doc_manager=doc_mgr)
            hits = kb_prov.retrieve(
                "How does NexaQuery Guard validate SQL?",
                top_k=3,
                user_id="alice",
                workspace_id=ws["workspace_id"],
            )
            self.assertTrue(hits)
            self.assertFalse(hits[0]["is_live_aws"])

            # Deletion removes both index and object store artifact
            self.assertTrue(doc_mgr.delete_document("alice", ws["workspace_id"], saved["doc_id"]))
            self.assertIsNone(obj_store.head_object(saved["object_storage_key"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_local_schema_catalog_and_sql_provider_guardrails(self):
        catalog = LocalSchemaCatalogProvider()
        tables = catalog.list_tables()
        self.assertIn("ec2_pricing", tables)
        ec2_schema = catalog.get_table_schema("ec2_pricing")
        col_names = {c["name"] for c in ec2_schema["columns"]}
        self.assertIn("on_demand_hourly_price", col_names)
        self.assertNotIn("linux_spot_minimum_cost_hourly", col_names)
        self.assertFalse(ec2_schema["is_live_aws"])

        sql_prov = LocalSQLExecutionProvider()
        val_bad = sql_prov.validate_sql("DELETE FROM ec2_pricing")
        self.assertFalse(val_bad.is_valid)

        # Verify AthenaGuard one-repair limit and no-retry on permission/timeout/empty
        guard = AthenaGuard()
        attempts = {"count": 0}

        def flaky_exec(norm_sql: str):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("SYNTAX_ERROR: near t3")
            return [{"ok": 1}]

        res, rec = guard.execute_with_repair(
            "SELECT instance_name FROM ec2_pricing LIMIT 1",
            flaky_exec,
            repair_fn=lambda sql, err: sql,
        )
        self.assertEqual(attempts["count"], 2)
        self.assertTrue(rec.repair_attempted)
        self.assertEqual(res, [{"ok": 1}])

        perm_calls = {"count": 0}

        def perm_fail(_sql: str):
            perm_calls["count"] += 1
            raise RuntimeError("AccessDeniedException: not authorized to perform athena:StartQueryExecution")

        with self.assertRaises(AthenaGuardError) as ctx:
            guard.execute_with_repair(
                "SELECT instance_name FROM ec2_pricing LIMIT 1",
                perm_fail,
                repair_fn=lambda sql, err: sql,
            )
        self.assertEqual(ctx.exception.category, ErrorCategory.ATHENA_PERMISSION_ERROR)
        self.assertEqual(perm_calls["count"], 1)

    def test_manual_benchmark_review_workflow_preserves_pending_until_human_signs(self):
        summary = summarize_manual_review()
        self.assertEqual(summary["total_cases"], 40)
        self.assertEqual(summary["overall_human_review_status"], "pending_human_review")
        self.assertFalse(summary["human_review_complete"])

        tmp = Path(tempfile.mkdtemp(prefix="nq_rev_"))
        try:
            temp_bench = tmp / "benchmark_40.json"
            shutil.copyfile(EVAL_DIR / "benchmark_40.json", temp_bench)
            res = record_human_review_decision(
                "B01",
                "approved",
                reviewer="proctor_test",
                notes="Verified grounded EC2 overview.",
                benchmark_path=temp_bench,
            )
            self.assertEqual(res["updated_case"]["human_review_status"], "approved")
            self.assertEqual(res["summary"]["approved"], 1)
            self.assertEqual(res["summary"]["pending_human_review"], 39)
            self.assertFalse(res["summary"]["human_review_complete"])

            md = generate_manual_review_sheet_markdown(
                benchmark_path=temp_bench, output_path=tmp / "sheet.md"
            )
            self.assertIn("proctor_test: Verified grounded EC2 overview.", md)
            self.assertIn("[x] Approve", md)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestAWSBotocoreStubberAndCDKSecurity(unittest.TestCase):
    def _stub_client(self, service: str):
        client = boto3.client(
            service,
            region_name="us-east-1",
            aws_access_key_id="AKIATESTDUMMY1234567",
            aws_secret_access_key="dummy-secret-key-not-real",
        )
        return client, Stubber(client)

    def test_bedrock_retrieve_and_converse_stubbed(self):
        agent_rt, stub_kb = self._stub_client("bedrock-agent-runtime")
        stub_kb.add_response(
            "retrieve",
            {
                "retrievalResults": [
                    {
                        "content": {"text": "Security groups act as a virtual firewall for EC2 instances."},
                        "location": {"type": "S3", "s3Location": {"uri": "s3://docs/sg.json"}},
                        "score": 0.94,
                    }
                ]
            },
            {
                "knowledgeBaseId": "KB12345",
                "retrievalQuery": {"text": "How do security groups work?"},
                "retrievalConfiguration": {"vectorSearchConfiguration": {"numberOfResults": 4}},
            },
        )
        stub_kb.activate()
        try:
            kb_prov = BedrockKnowledgeRetrievalProvider(
                knowledge_base_id="KB12345", bedrock_agent_runtime_client=agent_rt
            )
            docs = kb_prov.retrieve("How do security groups work?", top_k=4)
            self.assertEqual(len(docs), 1)
            self.assertTrue(docs[0]["is_live_aws"])
            self.assertIn("virtual firewall", docs[0]["text"])
            stub_kb.assert_no_pending_responses()
        finally:
            stub_kb.deactivate()

        brt, stub_llm = self._stub_client("bedrock-runtime")
        stub_llm.add_response(
            "converse",
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"text": "Security groups act as a virtual firewall [aws-kb-1]."}
                        ],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 45, "outputTokens": 12, "totalTokens": 57},
                "metrics": {"latencyMs": 120},
            },
            expected_params={
                "modelId": "us.anthropic.claude-opus-4-8",
                "messages": [{"role": "user", "content": [{"text": "Explain security groups"}]}],
                "inferenceConfig": {"maxTokens": 700, "temperature": 0.2},
            },
        )
        stub_llm.activate()
        try:
            model_prov = BedrockModelProvider(bedrock_runtime_client=brt)
            out = model_prov.generate("Explain security groups", temperature=0.2)
            self.assertTrue(out["is_live_aws"])
            self.assertIn("[aws-kb-1]", out["answer"])
            stub_llm.assert_no_pending_responses()
        finally:
            stub_llm.deactivate()

    def test_s3_and_glue_stubbed(self):
        s3, stub_s3 = self._stub_client("s3")
        body_bytes = b"sample s3 doc"
        stub_s3.add_response(
            "put_object",
            {"ETag": '"abc123"'},
            {
                "Bucket": "nq-docs",
                "Key": "kb/doc.txt",
                "Body": body_bytes,
                "ContentType": "text/plain",
                "Metadata": ANY,
            },
        )
        stub_s3.add_response(
            "get_object",
            {
                "Body": StreamingBody(io.BytesIO(body_bytes), len(body_bytes)),
                "ContentType": "text/plain",
                "Metadata": {"document_id": "d1"},
            },
            {"Bucket": "nq-docs", "Key": "kb/doc.txt"},
        )
        stub_s3.add_response(
            "delete_object",
            {},
            {"Bucket": "nq-docs", "Key": "kb/doc.txt"},
        )
        stub_s3.activate()
        try:
            s3_prov = S3ObjectStorageProvider(bucket_name="nq-docs", s3_client=s3)
            put_res = s3_prov.put_object(
                "kb/doc.txt", body_bytes, document_id="d1", content_type="text/plain"
            )
            self.assertEqual(put_res["etag"], '"abc123"')
            got = s3_prov.get_object("kb/doc.txt")
            self.assertEqual(got["body"], body_bytes)
            self.assertTrue(s3_prov.delete_object("kb/doc.txt"))
            stub_s3.assert_no_pending_responses()
        finally:
            stub_s3.deactivate()

        glue, stub_glue = self._stub_client("glue")
        stub_glue.add_response(
            "get_database",
            {"Database": {"Name": "ec2_pricing"}},
            {"Name": "ec2_pricing"},
        )
        stub_glue.add_response(
            "get_tables",
            {"TableList": [{"Name": "ec2_pricing"}]},
            {"DatabaseName": "ec2_pricing"},
        )
        stub_glue.add_response(
            "get_table",
            {
                "Table": {
                    "Name": "ec2_pricing",
                    "StorageDescriptor": {
                        "Columns": [
                            {"Name": "instance_name", "Type": "string"},
                            {"Name": "on_demand_hourly_price", "Type": "double"},
                        ]
                    },
                }
            },
            {"DatabaseName": "ec2_pricing", "Name": "ec2_pricing"},
        )
        stub_glue.activate()
        try:
            cat = GlueSchemaCatalogProvider(database_name="ec2_pricing", glue_client=glue)
            desc = cat.describe_catalog()
            self.assertEqual(desc["tables"], ["ec2_pricing"])
            schema = cat.get_table_schema("ec2_pricing")
            self.assertEqual(len(schema["columns"]), 2)
            stub_glue.assert_no_pending_responses()
        finally:
            stub_glue.deactivate()

    def test_athena_stubbed_and_lambda_hybrid_assembly_with_error_handling(self):
        athena_c, stub_ath = self._stub_client("athena")
        stub_ath.add_response(
            "start_query_execution",
            {"QueryExecutionId": "qid-123"},
            {
                "QueryString": "SELECT instance_name FROM ec2_pricing LIMIT 1",
                "WorkGroup": "nq-wg",
            },
        )
        stub_ath.add_response(
            "get_query_execution",
            {"QueryExecution": {"QueryExecutionId": "qid-123", "Status": {"State": "SUCCEEDED"}}},
            {"QueryExecutionId": "qid-123"},
        )
        stub_ath.add_response(
            "get_query_results",
            {
                "ResultSet": {
                    "Rows": [
                        {"Data": [{"VarCharValue": "instance_name"}]},
                        {"Data": [{"VarCharValue": "t3.micro"}]},
                    ]
                }
            },
            {"QueryExecutionId": "qid-123"},
        )
        stub_ath.activate()
        try:
            start = athena_c.start_query_execution(
                QueryString="SELECT instance_name FROM ec2_pricing LIMIT 1", WorkGroup="nq-wg"
            )
            status = athena_c.get_query_execution(QueryExecutionId=start["QueryExecutionId"])
            self.assertEqual(status["QueryExecution"]["Status"]["State"], "SUCCEEDED")
            rows = athena_c.get_query_results(QueryExecutionId="qid-123")["ResultSet"]["Rows"]
            self.assertEqual(rows[1]["Data"][0]["VarCharValue"], "t3.micro")
            stub_ath.assert_no_pending_responses()
        finally:
            stub_ath.deactivate()

        # Lambda Invoke stubbed error handling
        lam_c, stub_lam = self._stub_client("lambda")
        stub_lam.add_client_error(
            "invoke",
            service_error_code="AccessDeniedException",
            service_message="Not authorized to invoke function",
            http_status_code=403,
        )
        stub_lam.activate()
        try:
            sql_prov = AthenaSQLExecutionProvider(
                action_lambda_name="action-fn", lambda_client=lam_c
            )
            res = sql_prov.execute_query("What is the price of t3.micro?")
            self.assertFalse(res["success"])
            stub_lam.assert_no_pending_responses()
        finally:
            stub_lam.deactivate()

    def test_cdk_template_least_privilege_iam_and_athena_workgroup(self):
        code_stack_src = (PROJECT_ROOT / "code" / "code_stack.py").read_text(encoding="utf-8")
        # Regression check: ensure overly broad AWS managed policies are removed
        self.assertNotIn("AmazonAthenaFullAccess", code_stack_src)
        self.assertNotIn("AmazonBedrockFullAccess", code_stack_src)
        self.assertIn("bytes_scanned_cutoff_per_query=self.ATHENA_BYTES_SCANNED_CUTOFF", code_stack_src)
        self.assertIn('"ORCHESTRATION_MODE": "direct"', code_stack_src)

        tmpl_path = PROJECT_ROOT / "cdk.out" / "chatbot-stack.template.json"
        if tmpl_path.exists():
            tmpl = json.loads(tmpl_path.read_text(encoding="utf-8"))
            resources = tmpl.get("Resources") or {}
            wg = [r for r in resources.values() if r.get("Type") == "AWS::Athena::WorkGroup"]
            self.assertTrue(wg, "Expected synthesized Athena WorkGroup resource")
            cutoff = (
                (wg[0].get("Properties") or {})
                .get("WorkGroupConfiguration", {})
                .get("BytesScannedCutoffPerQuery")
            )
            self.assertEqual(cutoff, 104857600)

    def test_ui_profile_transparency_banners_and_not_configured_aws(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "false",
            },
        ):
            at_loc = AppTest.from_file(
                str(PROJECT_ROOT / "code" / "streamlit-app" / "app.py"), default_timeout=20
            )
            at_loc.run()
            self.assertFalse(at_loc.exception)
            infos = " ".join(i.value for i in at_loc.info)
            self.assertIn(
                "LOCAL COMPATIBILITY MODE — AWS services are represented by local adapters.",
                infos,
            )

        with (
            patch.dict(
                os.environ,
                {"NEXAQUERY_EXECUTION_MODE": "AWS", "NEXAQUERY_AUTH_REQUIRED": "false"},
            ),
            patch("botocore.session.Session.get_credentials", return_value=None),
        ):
            at_aws = AppTest.from_file(
                str(PROJECT_ROOT / "code" / "streamlit-app" / "app.py"), default_timeout=20
            )
            at_aws.run()
            self.assertFalse(at_aws.exception)
            infos = " ".join(i.value for i in at_aws.info)
            warns = " ".join(w.value for w in at_aws.warning)
            self.assertIn(
                "AWS MODE — Real AWS services are used only when configured and verified.",
                infos,
            )
            self.assertIn("NOT CONFIGURED", warns)

    def test_llama_cpp_provider_interface_and_benchmark_review_audit_export(self):
        import types
        import answer_generator as ag
        from benchmark_review import (
            DuplicateReviewError,
            UnauthenticatedReviewerError,
            export_review_results,
            load_benchmark_with_review,
        )

        # 1. Verify LlamaCppLocalProvider checksum, path safety, single-instance cache & inference
        tmp = Path(tempfile.mkdtemp(prefix="nq_lcpp_"))
        try:
            gguf = tmp / "tiny-qwen.gguf"
            gguf.write_bytes(b"GGUF-FAKE-WEIGHTS")
            import hashlib

            digest = hashlib.sha256(b"GGUF-FAKE-WEIGHTS").hexdigest()
            load_calls = {"count": 0}

            class _FakeLlama:
                def __init__(self, **kwargs):
                    load_calls["count"] += 1

                def create_chat_completion(self, **kwargs):
                    return {
                        "choices": [{"message": {"content": "Grounded test response."}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }

            fake_mod = types.ModuleType("llama_cpp")
            fake_mod.Llama = _FakeLlama
            ag._LLAMA_CPP_INSTANCE_CACHE.clear()
            with patch.dict(sys.modules, {"llama_cpp": fake_mod}):
                prov = ag.LlamaCppLocalProvider(
                    model_path=str(gguf), expected_sha256=digest, n_ctx=1024, max_tokens=128
                )
                ok, _ = prov.is_available()
                self.assertTrue(ok)
                r1 = prov.generate("Test prompt 1")
                r2 = prov.generate("Test prompt 2")
                self.assertTrue(r1.success and r2.success)
                self.assertEqual(load_calls["count"], 1)  # Single cached model instance

                bad_prov = ag.LlamaCppLocalProvider(
                    model_path=str(gguf), expected_sha256="0" * 64
                )
                ok_bad, _ = bad_prov.is_available()
                self.assertFalse(ok_bad)

            # 2. Verify rich benchmark_40 fields, duplicate block, auth block, audit history & exports
            loaded = load_benchmark_with_review()
            self.assertEqual(len(loaded["cases"]), 40)
            b07 = next(c for c in loaded["cases"] if c["id"] == "B07")
            self.assertEqual(b07["expected_route"], "DATABASE")
            self.assertIn("AI-assisted", b07["proposed_ai_assessment"]["label"])
            self.assertFalse(b07["proposed_ai_assessment"]["human_approval_granted"])

            temp_bench = tmp / "benchmark_40.json"
            shutil.copyfile(EVAL_DIR / "benchmark_40.json", temp_bench)
            with self.assertRaises(UnauthenticatedReviewerError):
                record_human_review_decision(
                    "B07", "APPROVE", reviewer="lead", benchmark_path=temp_bench, is_authenticated=False
                )
            r_ok = record_human_review_decision(
                "B07", "NEEDS REVISION", reviewer="proctor_1", notes="Check region", benchmark_path=temp_bench
            )
            self.assertEqual(r_ok["updated_case"]["human_review_status"], "needs_revision")
            self.assertEqual(len(r_ok["updated_case"]["review_history"]), 1)
            with self.assertRaises(DuplicateReviewError):
                record_human_review_decision(
                    "B07", "NEEDS REVISION", reviewer="proctor_1", notes="Check region", benchmark_path=temp_bench
                )
            csv_out = export_review_results("csv", benchmark_path=temp_bench)
            self.assertIn("proctor_1", csv_out)
            json_out = export_review_results("json", benchmark_path=temp_bench)
            self.assertIn("needs_revision", json_out)
        finally:
            ag._LLAMA_CPP_INSTANCE_CACHE.clear()
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
