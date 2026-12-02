"""
Integrated Application Verification & Acceptance Tests (Task 04).

Exercises the real local integration across:
  - AthenaGuard (code/lambdas/action-lambda/athena_guard.py & build_query_engine.py)
  - NexaQuery Flow (code/lambdas/invoke-lambda/index.py, flow_router.py, evidence.py, evidence_engine.py)
  - NexaQuery Verify (code/streamlit-app/feedback.py & evaluation/)
  - Streamlit UI (code/streamlit-app/app.py)

External AWS service boundaries (Bedrock Agent, S3, Lambda invoke, LlamaIndex LLM/Athena)
are explicitly mocked with clearly labelled test fixtures. Live AWS is NOT called.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
ACTION_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "action-lambda"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"


def _load_module(name: str, file_path: Path, sys_modules_overrides: dict | None = None):
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    overrides = dict(sys_modules_overrides or {})
    overrides[name] = mod
    with patch.dict(sys.modules, overrides):
        spec.loader.exec_module(mod)
    return mod


def _build_invoke_lambda():
    """Load real invoke-lambda/index.py with stubbed boto3."""
    for p in (str(INVOKE_LAMBDA_DIR),):
        if p not in sys.path:
            sys.path.insert(0, p)
    boto3_stub = types.ModuleType("boto3")
    boto3_stub.client = MagicMock()
    boto3_stub.resource = MagicMock()
    return _load_module(
        "invoke_lambda_acceptance",
        INVOKE_LAMBDA_DIR / "index.py",
        {"boto3": boto3_stub},
    )


class TestIntegratedGuardAndFlowAcceptance04(unittest.TestCase):
    """Workstream 1 & 2: Integrated Guard + Flow + Evidence + Verify lifecycle."""

    def setUp(self) -> None:
        self.invoke_mod = _build_invoke_lambda()
        self.invoke_mod._SESSION_CLARIFICATION_STATE.clear()
        self._idp_patch = patch.object(
            self.invoke_mod,
            "_verify_cloud_request_identity",
            return_value=(True, "mock-cloud-user", ""),
        )
        self._idp_patch.start()
        self.addCleanup(self._idp_patch.stop)
        self.env_patch = patch.dict(
            os.environ,
            {
                "REGION_NAME": "us-east-1",
                "AGENT_ID": "test-agent-id",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_CLOUD_IDP_CONFIGURED": "true",
            },
        )
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()

    def _mock_bedrock_stream(self, answer: str, traces: list[dict]):
        events = [{"trace": t} for t in traces]
        events.append({"chunk": {"bytes": answer.encode("utf-8")}})
        return {"completion": events}

    def test_01_document_database_hybrid_and_unsupported_routes(self) -> None:
        kb_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseLookupOutput": {
                        "retrievedReferences": [
                            {
                                "location": {"s3Location": {"uri": "s3://test-kb/sg.txt"}},
                                "content": {"text": "Security groups act as virtual firewalls."},
                            }
                        ]
                    },
                }
            }
        }
        sql_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "ACTION_GROUP",
                    "actionGroupInvocationOutput": {
                        "text": json.dumps(
                            {
                                "execution_status": "success",
                                "sql_query": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1",
                                "returned_information": "t3.micro is $0.0104/hr.",
                                "error_code": None,
                                "error_message": None,
                            }
                        )
                    },
                }
            }
        }
        meta_map = {
            "s3://test-kb/sg.txt": {
                "Topic": "Security group rules",
                "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/security-group-rules-reference.html",
            }
        }

        with (
            patch.object(
                self.invoke_mod,
                "_fetch_s3_kb_metadata",
                side_effect=lambda uri: meta_map.get(uri, {}),
            ),
            patch.object(self.invoke_mod, "invoke_agent") as mock_invoke,
        ):
            # 1. Document-only
            mock_invoke.return_value = self._mock_bedrock_stream(
                "A security group is a virtual firewall.", [kb_trace]
            )
            doc_resp = self.invoke_mod.lambda_handler(
                {"body": {"query": "How do EC2 security groups work?", "session_id": "s-doc"}},
                None,
            )
            self.assertEqual(doc_resp["route"]["route"], "DOCUMENT")
            self.assertIn("security-group-rules-reference.html", doc_resp["source"])
            self.assertEqual(
                doc_resp["execution_summary"]["source_statuses"]["athena_sql"],
                "not_requested",
            )

            # 2. Database-only
            mock_invoke.return_value = self._mock_bedrock_stream(
                "t3.micro costs $0.0104/hr.", [sql_trace]
            )
            db_resp = self.invoke_mod.lambda_handler(
                {"body": {"query": "What is the hourly price of t3.micro?", "session_id": "s-db"}},
                None,
            )
            self.assertEqual(db_resp["route"]["route"], "DATABASE")
            self.assertIn("SELECT instance_name", db_resp["source"])
            self.assertEqual(
                db_resp["execution_summary"]["source_statuses"]["knowledge_base"],
                "not_requested",
            )

            # 3. Hybrid (both sources succeed, neither overwrites the other)
            mock_invoke.return_value = self._mock_bedrock_stream(
                "t3.micro costs $0.0104/hr and uses security groups.",
                [kb_trace, sql_trace],
            )
            hyb_resp = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "What is the hourly price of t3.micro and how do security groups work?",
                        "session_id": "s-hyb",
                    }
                },
                None,
            )
            self.assertEqual(hyb_resp["route"]["route"], "HYBRID")
            self.assertEqual(hyb_resp["fusion"]["overall_status"], "CORROBORATED")
            self.assertIn("SELECT instance_name", hyb_resp["source"])
            self.assertIn("security-group-rules-reference.html", hyb_resp["source"])
            self.assertEqual(len(hyb_resp["evidence"]), 2)

            # 4. Unsupported (never calls Bedrock Agent)
            mock_invoke.reset_mock()
            unsup_resp = self.invoke_mod.lambda_handler(
                {"body": {"query": "What is the live spot price of m5.large right now?", "session_id": "s-unsup"}},
                None,
            )
            self.assertEqual(unsup_resp["route"]["route"], "UNSUPPORTED")
            mock_invoke.assert_not_called()

    def test_02_stateless_clarification_and_malformed_state_rejection(self) -> None:
        # Round 1: ambiguous query triggers CLARIFICATION
        r1 = self.invoke_mod.lambda_handler(
            {"body": {"query": "What is the price of an EC2 instance?", "session_id": "s-clar"}},
            None,
        )
        self.assertEqual(r1["route"]["route"], "CLARIFICATION")
        clar_state = r1["clarification_state"]
        self.assertIsNotNone(clar_state)

        # Simulate cold start / different container by clearing in-memory cache
        self.invoke_mod._SESSION_CLARIFICATION_STATE.clear()

        sql_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "ACTION_GROUP",
                    "actionGroupInvocationOutput": {
                        "text": json.dumps(
                            {
                                "execution_status": "success",
                                "sql_query": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1",
                                "returned_information": "$0.0104",
                                "error_code": None,
                                "error_message": None,
                            }
                        )
                    },
                }
            }
        }
        with patch.object(
            self.invoke_mod,
            "invoke_agent",
            return_value=self._mock_bedrock_stream("t3.micro is $0.0104/hr.", [sql_trace]),
        ):
            r2 = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "t3.micro",
                        "session_id": "s-clar",
                        "clarification_state": clar_state,
                    }
                },
                None,
            )
        self.assertEqual(r2["route"]["route"], "DATABASE")
        self.assertIsNone(r2["clarification_state"])

        # Malformed / oversized clarification state is safely ignored/rejected
        oversized = {"original_query": "x" * 20000, "pending": True}
        r_bad = self.invoke_mod.lambda_handler(
            {
                "body": {
                    "query": "t3.micro",
                    "session_id": "s-bad-clar",
                    "clarification_state": oversized,
                }
            },
            None,
        )
        self.assertIsNone(r_bad.get("clarification_state"))
        self.assertIn("invalid", r_bad.get("answer", "").lower())

    def test_03_hybrid_partial_and_total_failures_and_empty_vs_failed_sql(self) -> None:
        kb_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseLookupOutput": {
                        "retrievedReferences": [
                            {
                                "location": {"s3Location": {"uri": "s3://test-kb/burstable.txt"}},
                                "content": {"text": "Burstable instances earn CPU credits."},
                            }
                        ]
                    },
                }
            }
        }
        failed_sql_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "ACTION_GROUP",
                    "actionGroupInvocationOutput": {
                        "text": json.dumps(
                            {
                                "execution_status": "error",
                                "sql_query": "SELECT * FROM ec2_pricing",
                                "returned_information": "Blocked by AthenaGuard.",
                                "error_code": "SQL_VALIDATION_ERROR",
                                "error_message": "SELECT * is disallowed.",
                            }
                        )
                    },
                }
            }
        }
        empty_success_sql_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "ACTION_GROUP",
                    "actionGroupInvocationOutput": {
                        "text": json.dumps(
                            {
                                "execution_status": "success",
                                "sql_query": "SELECT instance_name FROM ec2_pricing WHERE instance_name = 'nonexistent.99xlarge' LIMIT 1",
                                "returned_information": "",
                                "error_code": None,
                                "error_message": None,
                            }
                        )
                    },
                }
            }
        }

        with (
            patch.object(
                self.invoke_mod,
                "_fetch_s3_kb_metadata",
                return_value={
                    "Topic": "Burstable instances",
                    "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances.html",
                },
            ),
            patch.object(self.invoke_mod, "invoke_agent") as mock_invoke,
        ):
            # A. Hybrid with DB failure -> KB complete, DB failed, partial warning
            mock_invoke.return_value = self._mock_bedrock_stream(
                "Burstable instances use CPU credits.", [kb_trace, failed_sql_trace]
            )
            r_db_fail = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "What is the hourly price of t3.micro and explain burstable CPU credits?",
                        "session_id": "s-dbfail",
                    }
                },
                None,
            )
            self.assertEqual(
                r_db_fail["execution_summary"]["source_statuses"]["knowledge_base"],
                "complete",
            )
            self.assertEqual(
                r_db_fail["execution_summary"]["source_statuses"]["athena_sql"],
                "failed",
            )
            self.assertIn("athena_sql", r_db_fail["execution_summary"]["failed_sources"])
            self.assertIn("database/SQL pricing evidence was unavailable", r_db_fail["answer"])

            # B. Hybrid with KB failure (missing KB trace) -> DB complete, KB missing_or_failed
            ok_sql = {
                "orchestrationTrace": {
                    "observation": {
                        "type": "ACTION_GROUP",
                        "actionGroupInvocationOutput": {
                            "text": json.dumps(
                                {
                                    "execution_status": "success",
                                    "sql_query": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1",
                                    "returned_information": "$0.0104",
                                    "error_code": None,
                                    "error_message": None,
                                }
                            )
                        },
                    }
                }
            }
            mock_invoke.return_value = self._mock_bedrock_stream("t3.micro is $0.0104", [ok_sql])
            r_kb_fail = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "What is the hourly price of t3.micro and explain burstable CPU credits?",
                        "session_id": "s-kbfail",
                    }
                },
                None,
            )
            self.assertEqual(
                r_kb_fail["execution_summary"]["source_statuses"]["knowledge_base"],
                "failed",
            )
            self.assertEqual(
                r_kb_fail["execution_summary"]["source_statuses"]["athena_sql"],
                "complete",
            )
            self.assertIn("knowledge_base", r_kb_fail["execution_summary"]["failed_sources"])
            self.assertIn("official documentation was unavailable", r_kb_fail["answer"])

            # C. Both sources failing -> INSUFFICIENT
            mock_invoke.return_value = self._mock_bedrock_stream(
                "Unable to retrieve.", [failed_sql_trace]
            )
            r_both_fail = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "What is the hourly price of t3.micro and explain burstable CPU credits?",
                        "session_id": "s-bothfail",
                    }
                },
                None,
            )
            self.assertEqual(r_both_fail["fusion"]["overall_status"], "INSUFFICIENT")

            # D. Empty successful SQL is distinct from failed SQL
            mock_invoke.return_value = self._mock_bedrock_stream(
                "No matching rows.", [empty_success_sql_trace]
            )
            r_empty = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "What is the hourly price of t3.micro?",
                        "session_id": "s-empty",
                    }
                },
                None,
            )
            self.assertEqual(
                r_empty["execution_summary"]["source_statuses"]["athena_sql"],
                "complete",
            )
            self.assertIn("nonexistent.99xlarge", r_empty["source"])

    def test_04_athena_guard_blocks_nested_bypass_and_unsafe_repair(self) -> None:
        if str(ACTION_LAMBDA_DIR) not in sys.path:
            sys.path.insert(0, str(ACTION_LAMBDA_DIR))
        from athena_guard import AthenaGuard, AthenaGuardConfig, AthenaGuardError

        mock_db_calls: list[str] = []
        mock_db_side_effect: list[Exception] = []

        class _FakeSQLDatabase:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def run_sql(self, command: str):
                mock_db_calls.append(command)
                if mock_db_side_effect:
                    raise mock_db_side_effect[0]
                return ("ok", {})

        llama_core = types.ModuleType("llama_index.core")
        llama_core.Settings = MagicMock()
        llama_core.SQLDatabase = _FakeSQLDatabase
        llama_core.VectorStoreIndex = MagicMock()
        llama_indices = types.ModuleType("llama_index.core.indices")
        llama_struct = types.ModuleType("llama_index.core.indices.struct_store")
        llama_struct.SQLTableRetrieverQueryEngine = MagicMock()
        llama_qe = types.ModuleType("llama_index.core.query_engine")
        llama_qe.NLSQLTableQueryEngine = MagicMock()
        llama_obj = types.ModuleType("llama_index.core.objects")
        llama_obj.ObjectIndex = MagicMock()
        llama_obj.SQLTableNodeMapping = MagicMock()
        llama_obj.SQLTableSchema = MagicMock()
        llama_prompts = types.ModuleType("llama_index.core.prompts")
        llama_prompts.Prompt = MagicMock()
        llama_prompts.PromptTemplate = MagicMock()
        llama_schema = types.ModuleType("llama_index.core.schema")
        llama_schema.TextNode = MagicMock()
        llama_emb_bedrock = types.ModuleType("llama_index.embeddings.bedrock")
        llama_emb_bedrock.BedrockEmbedding = MagicMock()
        sqla_mod = types.ModuleType("sqlalchemy")
        sqla_mod.create_engine = MagicMock()
        action_conn_mod = types.ModuleType("connections")
        action_conn_mod.Connections = MagicMock()
        llama_pkg = types.ModuleType("llama_index")
        llama_pkg.core = llama_core
        bqe_mod = _load_module(
            "build_query_engine_acceptance",
            ACTION_LAMBDA_DIR / "build_query_engine.py",
            {
                "llama_index": llama_pkg,
                "llama_index.core": llama_core,
                "llama_index.core.indices": llama_indices,
                "llama_index.core.indices.struct_store": llama_struct,
                "llama_index.core.objects": llama_obj,
                "llama_index.core.prompts": llama_prompts,
                "llama_index.core.schema": llama_schema,
                "llama_index.core.query_engine": llama_qe,
                "llama_index.llms": types.ModuleType("llama_index.llms"),
                "llama_index.llms.bedrock": types.ModuleType("llama_index.llms.bedrock"),
                "llama_index.llms.bedrock_converse": types.ModuleType("llama_index.llms.bedrock_converse"),
                "llama_index.embeddings": types.ModuleType("llama_index.embeddings"),
                "llama_index.embeddings.bedrock": llama_emb_bedrock,
                "sqlalchemy": sqla_mod,
                "connections": action_conn_mod,
            },
        )
        GuardedSQLDatabase = bqe_mod.GuardedSQLDatabase

        guard = AthenaGuard(AthenaGuardConfig(max_limit=100))
        guarded = GuardedSQLDatabase(
            guard=guard,
            repair_fn=lambda bad_sql, err: "DROP TABLE ec2_pricing",
        )

        # Nested subquery alias bypass rejected before DB execution
        with self.assertRaises(AthenaGuardError):
            guarded.run_sql(
                "SELECT instance_name FROM (SELECT secret_col AS instance_name FROM ec2_pricing LIMIT 5) sub LIMIT 5"
            )
        self.assertEqual(len(mock_db_calls), 0)

        # Execution error triggers 1 repair attempt; unsafe repaired SQL is blocked
        mock_db_side_effect.append(Exception("COLUMN_NOT_FOUND: bad_col"))
        with self.assertRaises(AthenaGuardError):
            guarded.run_sql(
                "SELECT instance_name FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5"
            )
        self.assertEqual(len(mock_db_calls), 1)

    def test_05_contradictory_stale_and_invalid_evidence_ids(self) -> None:
        if str(INVOKE_LAMBDA_DIR) not in sys.path:
            sys.path.insert(0, str(INVOKE_LAMBDA_DIR))
        from evidence import EvidenceItem, EvidenceType, ValidationStatus, evaluate_freshness
        from evidence_engine import (
            ComparableObservation,
            FreshnessStatus,
            FusionStatus,
            build_grounded_answer,
            fuse_evidence,
            verify_claim_references,
        )

        sql_item = EvidenceItem(
            evidence_id="E1",
            evidence_type=EvidenceType.DATABASE.value,
            validation_status=ValidationStatus.VALID.value,
            content="t3.micro is $0.0104/hr",
            freshness_status=evaluate_freshness("2026-11-28T00:00:00+00:00"),
        )
        stale_kb_item = EvidenceItem(
            evidence_id="E2",
            evidence_type=EvidenceType.DOCUMENT.value,
            validation_status=ValidationStatus.VALID.value,
            content="t3.micro is $0.0200/hr",
            freshness_status=evaluate_freshness("2020-01-01T00:00:00+00:00"),
        )
        self.assertEqual(sql_item.freshness_status, FreshnessStatus.CURRENT.value)
        self.assertEqual(stale_kb_item.freshness_status, FreshnessStatus.STALE.value)

        obs = [
            ComparableObservation(
                evidence_id="E1",
                metric="on_demand_hourly_price",
                value=0.0104,
                unit="USD/hour",
                currency="USD",
                region="us-east-1",
                instance_type="t3.micro",
            ),
            ComparableObservation(
                evidence_id="E2",
                metric="on_demand_hourly_price",
                value=0.0200,
                unit="USD/hour",
                currency="USD",
                region="us-east-1",
                instance_type="t3.micro",
            ),
        ]
        fusion = fuse_evidence([sql_item, stale_kb_item], observations=obs)
        self.assertEqual(fusion.overall_status, FusionStatus.CONFLICTING.value)
        self.assertTrue(fusion.conflicts_detected)

        grounded = build_grounded_answer(
            "t3.micro price differs across sources.", [sql_item, stale_kb_item], fusion
        )
        ok, bad = verify_claim_references(grounded.claims, [sql_item, stale_kb_item])
        self.assertTrue(ok)
        self.assertEqual(bad, [])

        # Inject invalid evidence ID
        grounded.claims[0].supporting_evidence_ids.append("E999")
        ok_after, bad_after = verify_claim_references(
            grounded.claims, [sql_item, stale_kb_item]
        )
        self.assertFalse(ok_after)
        self.assertTrue(any("E999" in msg for msg in bad_after))

    def test_06_hybrid_execution_contract_six_states(self) -> None:
        # 1. Missing KB invocation trace (Bedrock skipped KB) vs SQL executed with empty result
        empty_sql_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "ACTION_GROUP",
                    "actionGroupInvocationOutput": {
                        "text": json.dumps(
                            {
                                "execution_status": "success",
                                "sql_query": "SELECT instance_name FROM ec2_pricing WHERE instance_name = 'none' LIMIT 1",
                                "returned_information": "",
                                "error_code": None,
                                "error_message": None,
                            }
                        )
                    },
                }
            }
        }
        with patch.object(
            self.invoke_mod,
            "invoke_agent",
            return_value=self._mock_bedrock_stream("No rows.", [empty_sql_trace]),
        ):
            resp = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "What is the hourly price of t3.micro and explain burstable CPU credits?",
                        "session_id": "s-contract-1",
                    }
                },
                None,
            )
        details = resp["execution_summary"]["source_execution_details"]
        kb = details["knowledge_base"]
        sql = details["athena_sql"]
        # KB was requested but NEVER invoked
        self.assertTrue(kb["requested"])
        self.assertFalse(kb["invocation_attempted"])
        self.assertFalse(kb["executed_successfully"])
        self.assertTrue(kb["failed"])
        # SQL was requested, invoked, executed successfully, and returned empty result
        self.assertTrue(sql["requested"])
        self.assertTrue(sql["invocation_attempted"])
        self.assertTrue(sql["executed_successfully"])
        self.assertFalse(sql["returned_usable_evidence"])
        self.assertFalse(sql["failed"])
        self.assertTrue(sql["returned_empty_result"])

        # 2. KB invoked and returned empty retrievedReferences []
        empty_kb_trace = {
            "orchestrationTrace": {
                "observation": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseLookupOutput": {"retrievedReferences": []},
                }
            }
        }
        with patch.object(
            self.invoke_mod,
            "invoke_agent",
            return_value=self._mock_bedrock_stream("No docs.", [empty_kb_trace]),
        ):
            resp_kb = self.invoke_mod.lambda_handler(
                {
                    "body": {
                        "query": "How do EC2 security groups work?",
                        "session_id": "s-contract-2",
                    }
                },
                None,
            )
        kb2 = resp_kb["execution_summary"]["source_execution_details"]["knowledge_base"]
        self.assertTrue(kb2["requested"])
        self.assertTrue(kb2["invocation_attempted"])
        self.assertTrue(kb2["executed_successfully"])
        self.assertFalse(kb2["returned_usable_evidence"])
        self.assertTrue(kb2["returned_empty_result"])

    def test_07_unverified_spot_pricing_and_set_operations_blocked(self) -> None:
        # 1. Spot pricing queries (even without 'live'/'real-time') must route to UNSUPPORTED
        for q in (
            "What is the spot price of t3.micro?",
            "Compare spot prices of t3.micro and m5.large",
            "Which instance has the lowest linux_spot_minimum_cost_hourly?",
        ):
            resp = self.invoke_mod.lambda_handler(
                {"body": {"query": q, "session_id": "s-spot"}}, None
            )
            self.assertEqual(resp["route"]["route"], "UNSUPPORTED", q)

        # 2. AthenaGuard allows valid CTE/JOIN and blocks UNION ALL / INTERSECT / EXCEPT
        if str(ACTION_LAMBDA_DIR) not in sys.path:
            sys.path.insert(0, str(ACTION_LAMBDA_DIR))
        from athena_guard import AthenaGuard, AthenaGuardConfig

        guard = AthenaGuard(AthenaGuardConfig(max_limit=100))
        self.assertTrue(
            guard.validate_and_prepare(
                "WITH c AS (SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 5) "
                "SELECT instance_name, on_demand_hourly_price FROM c LIMIT 5"
            ).is_valid
        )
        self.assertTrue(
            guard.validate_and_prepare(
                "SELECT a.instance_name FROM ec2_pricing a JOIN ec2_pricing b ON a.instance_name = b.instance_name LIMIT 5"
            ).is_valid
        )
        for unsafe_sql in (
            "SELECT instance_name FROM ec2_pricing UNION ALL SELECT instance_name FROM ec2_pricing",
            "SELECT instance_name FROM ec2_pricing INTERSECT SELECT instance_name FROM ec2_pricing",
            "SELECT instance_name FROM ec2_pricing EXCEPT SELECT instance_name FROM ec2_pricing",
        ):
            self.assertFalse(guard.validate_and_prepare(unsafe_sql).is_valid, unsafe_sql)


class TestIntegratedStreamlitUI04(unittest.TestCase):
    """Workstream 3: Real local Streamlit UI integration with connections, feedback, and flow."""

    def test_streamlit_end_to_end_clarification_conflicts_warnings_and_feedback(self) -> None:
        class _SessionState(dict):
            def __getattr__(self, k: str):
                return self.get(k)

            def __setattr__(self, k: str, v) -> None:
                self[k] = v

        with tempfile.TemporaryDirectory() as tmp:
            fb_log = Path(tmp) / "ui_feedback.jsonl"
            st_mod = types.ModuleType("streamlit")
            st_mod.session_state = _SessionState()
            st_mod.set_page_config = MagicMock()
            st_mod.image = MagicMock()
            st_mod.markdown = MagicMock()
            st_mod.write = MagicMock()
            st_mod.caption = MagicMock()
            st_mod.spinner = MagicMock(return_value=MagicMock())
            st_mod.chat_message = MagicMock(return_value=MagicMock())
            st_mod.expander = MagicMock(return_value=MagicMock())
            st_mod.columns = MagicMock(return_value=[MagicMock(), MagicMock()])
            st_mod.success = MagicMock()
            st_mod.info = MagicMock()
            st_mod.error = MagicMock()
            st_mod.json = MagicMock()

            fake_lambda = MagicMock()
            fake_lambda.invoke.return_value = {
                "Payload": MagicMock(
                    read=lambda: json.dumps(
                        {
                            "answer": "t3.micro is $0.0104/hr.",
                            "source": "SELECT instance_name FROM ec2_pricing LIMIT 1",
                            "route": {"route": "HYBRID"},
                            "execution_summary": {
                                "source_statuses": {
                                    "knowledge_base": "missing_or_failed",
                                    "athena_sql": "complete",
                                },
                                "warnings": ["Document source failed."],
                            },
                            "fusion": {
                                "overall_status": "CONFLICTING",
                                "conflicts_detected": True,
                                "explanation": "Price mismatch between SQL and KB.",
                            },
                            "evidence": [{"freshness_status": "stale"}],
                            "clarification_state": None,
                        }
                    ).encode("utf-8")
                )
            }

            boto3_stub = types.ModuleType("boto3")
            boto3_stub.Session = MagicMock(return_value=MagicMock())
            boto3_stub.client = MagicMock(return_value=fake_lambda)
            botocore_stub = types.ModuleType("botocore")
            botocore_cfg_stub = types.ModuleType("botocore.config")
            botocore_cfg_stub.Config = MagicMock()

            utils_mod = types.ModuleType("utils")
            utils_mod.clear_input = MagicMock()
            utils_mod.show_empty_container = MagicMock(return_value=MagicMock())
            utils_mod.show_footer = MagicMock()

            fb_mod = _load_module("streamlit_feedback_ui_real", STREAMLIT_DIR / "feedback.py")

            with (
                patch.dict(
                    os.environ,
                    {
                        "NEXAQUERY_EXECUTION_MODE": "AWS",
                        "NEXAQUERY_AUTH_REQUIRED": "true",
                        "NEXAQUERY_CLOUD_IDP_CONFIGURED": "true",
                        "ACCOUNT_ID": "123456789012",
                        "AWS_REGION": "us-east-1",
                        "LAMBDA_FUNCTION_NAME": "test-invoke-fn",
                        "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
                    },
                ),
                patch("auth.verify_cloud_identity", return_value=(True, "mock-cloud-user", "")),
                patch.dict(
                    sys.modules,
                    {
                        "streamlit": st_mod,
                        "boto3": boto3_stub,
                        "botocore": botocore_stub,
                        "botocore.config": botocore_cfg_stub,
                        "utils": utils_mod,
                        "feedback": fb_mod,
                    },
                ),
            ):
                conn_mod = _load_module(
                    "streamlit_connections_real",
                    STREAMLIT_DIR / "connections.py",
                    {
                        "boto3": boto3_stub,
                        "botocore": botocore_stub,
                        "botocore.config": botocore_cfg_stub,
                    },
                )
                with patch.dict(sys.modules, {"connections": conn_mod}):
                    app_mod = _load_module(
                        "streamlit_app_real",
                        STREAMLIT_DIR / "app.py",
                        {
                            "streamlit": st_mod,
                            "connections": conn_mod,
                            "utils": utils_mod,
                            "feedback": fb_mod,
                        },
                    )
                    # 1. Startup & initialization
                    app_mod.header()
                    app_mod.initialization()

                    # 2. Submit question, click Helpful feedback
                    st_mod.text_input = MagicMock(
                        side_effect=["What is t3.micro price?", "Helpful SQL"]
                    )
                    st_mod.button = MagicMock(side_effect=[False, True, False])
                    app_mod.show_message()

                    rendered = st_mod.session_state["answers"][0]
                    self.assertIn("Warnings: Document source failed.", rendered)
                    self.assertIn("Conflicts: `DETECTED`", rendered)
                    self.assertIn("Freshness: `stale`", rendered)
                    self.assertEqual(st_mod.session_state.last_route, "HYBRID")

                    # Feedback persisted via real feedback.py
                    saved = fb_mod.load_feedback(fb_log)
                    self.assertEqual(len(saved), 1)
                    self.assertEqual(saved[0].route, "HYBRID")

                    # 3. New Conversation resets clarification_state and last_route
                    st_mod.text_input = MagicMock(side_effect=["", ""])
                    st_mod.button = MagicMock(side_effect=[True, False, False])
                    app_mod.show_message()
                    self.assertIsNone(st_mod.session_state.clarification_state)
                    self.assertEqual(st_mod.session_state.last_route, "UNKNOWN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
