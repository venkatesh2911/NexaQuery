"""Mocked AWS orchestration, CDK synthesis/IAM, and 40-question benchmark verification tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVOKE_DIR = PROJECT_ROOT / "code" / "lambdas" / "invoke-lambda"
ACTION_DIR = PROJECT_ROOT / "code" / "lambdas" / "action-lambda"
EVAL_DIR = PROJECT_ROOT / "evaluation"
for _p in (INVOKE_DIR, ACTION_DIR, EVAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bedrock_orchestrator import orchestrate_direct_aws  # noqa: E402
from run_benchmark_40 import run_benchmark_40  # noqa: E402


class TestAWSOrchestratorAndBenchmark(unittest.TestCase):
    def test_01_direct_kb_document_orchestration_mocked(self) -> None:
        kb_client = MagicMock()
        kb_client.retrieve.return_value = {
            "retrievalResults": [
                {
                    "content": {"text": "Security groups act as a virtual firewall for EC2 instances."},
                    "location": {"s3Location": {"uri": "s3://kb-bucket/ec2_dg/sg.json"}},
                    "metadata": {
                        "Topic": "Amazon EC2 security groups",
                        "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html",
                    },
                }
            ]
        }
        rt_client = MagicMock()
        rt_client.converse.return_value = {
            "output": {
                "message": {
                    "content": [
                        {"text": "Security groups act as a virtual firewall for EC2 instances [aws-kb-1]."}
                    ]
                }
            }
        }
        res = orchestrate_direct_aws(
            query="How do EC2 security groups work?",
            route="DOCUMENT",
            knowledge_base_id="KBTEST123",
            action_lambda_name="act-fn",
            model_id="us.anthropic.claude-opus-4-8",
            bedrock_agent_runtime_client=kb_client,
            bedrock_runtime_client=rt_client,
            lambda_client=MagicMock(),
        )
        self.assertEqual(res["synthesis_mode"], "bedrock_converse")
        self.assertIn("[aws-kb-1]", res["answer_text"])
        self.assertEqual(len(res["evidence_items"]), 1)
        self.assertEqual(
            res["evidence_items"][0].source_url,
            "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html",
        )

    def test_02_direct_parallel_hybrid_and_partial_failure_preservation(self) -> None:
        kb_client = MagicMock()
        kb_client.retrieve.side_effect = RuntimeError("Simulated Bedrock KB outage")

        sql_payload = {
            "response": {
                "responseBody": {
                    "application/json": {
                        "body": json.dumps(
                            {
                                "execution_status": "success",
                                "sql_query": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5",
                                "returned_information": "t3.micro on-demand hourly price is $0.0104.",
                                "athena_query_id": "ath-qid-999",
                                "row_count": 1,
                            }
                        )
                    }
                }
            }
        }
        lmb_client = MagicMock()
        lmb_client.invoke.return_value = {
            "Payload": MagicMock(read=lambda: json.dumps(sql_payload).encode("utf-8"))
        }

        rt_client = MagicMock()
        rt_client.converse.return_value = {
            "output": {
                "message": {
                    "content": [{"text": "t3.micro hourly price is $0.0104 [aws-sql-1]."}]
                }
            }
        }

        res = orchestrate_direct_aws(
            query="What is the hourly price of t3.micro and how do security groups work?",
            route="HYBRID",
            knowledge_base_id="KBTEST123",
            action_lambda_name="act-fn",
            model_id="us.anthropic.claude-opus-4-8",
            bedrock_agent_runtime_client=kb_client,
            bedrock_runtime_client=rt_client,
            lambda_client=lmb_client,
        )
        self.assertTrue(res["kb_meta"]["failed"])
        self.assertTrue(res["sql_meta"]["executed_successfully"])
        self.assertEqual(res["sql_meta"]["athena_query_id"], "ath-qid-999")
        self.assertEqual(res["sql_meta"]["row_count"], 1)
        self.assertEqual(len(res["evidence_items"]), 2)

    def test_03_benchmark_40_passes_all_categories(self) -> None:
        report = run_benchmark_40()
        self.assertEqual(report["overall_human_review_status"], "pending_human_review")
        self.assertFalse(report["live_aws_executed"])
        imp = report["improved_nexaquery_summary"]
        self.assertEqual(imp["total_cases"], 40)
        self.assertEqual(imp["routing_correctness"], 1.0)
        self.assertEqual(imp["sql_validation_accuracy"], 1.0)
        self.assertEqual(imp["repair_behavior_accuracy"], 1.0)
        self.assertEqual(imp["citation_completeness"], 1.0)
        self.assertEqual(imp["source_completeness"], 1.0)

