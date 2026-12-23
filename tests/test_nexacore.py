"""
Mission 19 acceptance & regression tests for NexaCore independent intelligence,
project-owned datasets, specialist models, and end-to-end Hybrid Intelligence.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    str(REPO_ROOT / "code"),
    str(REPO_ROOT / "code" / "local_runtime"),
    str(REPO_ROOT / "code" / "lambdas" / "invoke-lambda"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flow_router import classify_query  # noqa: E402
from local_db import LocalEC2Database, generate_local_sql  # noqa: E402
from local_engine import process_local_query  # noqa: E402
from nexacore import (  # noqa: E402
    ARTIFACTS_DIR,
    DATASETS_DIR,
    SUPPORTED_ANSWER_STYLES,
    DomainClassifier,
    IntentClassifier,
    KnowledgeRegistry,
    MultiDomainRetriever,
    NexaCoreOrchestrator,
    RetrievalRanker,
    compose_answer,
    validate_and_compile_plan,
)
from nexacore.model_trainer import check_data_leakage, load_jsonl  # noqa: E402


class TestNexaCoreModelsAndDatasets(unittest.TestCase):
    def test_01_model_artifacts_load_offline(self) -> None:
        intent = IntentClassifier.load(ARTIFACTS_DIR / "intent_model.json")
        domain = DomainClassifier.load(ARTIFACTS_DIR / "domain_model.json")
        ranker = RetrievalRanker.load(ARTIFACTS_DIR / "ranker_model.json")
        self.assertTrue(intent.is_trained)
        self.assertTrue(domain.is_trained)
        self.assertTrue(ranker.is_trained)

    def test_02_dataset_metadata_and_zero_leakage(self) -> None:
        required = {
            "dataset_id", "dataset_version", "domain", "task", "example_id",
            "input", "label", "source", "license", "collection_date", "validation_status",
        }
        jsonl_files = sorted(DATASETS_DIR.rglob("*.jsonl"))
        self.assertGreaterEqual(len(jsonl_files), 15)
        for p in jsonl_files:
            rows = load_jsonl(p)
            self.assertTrue(rows, f"Empty dataset: {p}")
            self.assertTrue(required.issubset(rows[0].keys()), f"Missing keys in {p}")

        self.assertEqual(
            check_data_leakage(
                load_jsonl(DATASETS_DIR / "training" / "intent_classification" / "intent_train.jsonl"),
                load_jsonl(DATASETS_DIR / "evaluation" / "held_out_questions" / "intent_eval.jsonl"),
            ),
            [],
        )
        self.assertEqual(
            check_data_leakage(
                load_jsonl(DATASETS_DIR / "training" / "domain_classification" / "domain_train.jsonl"),
                load_jsonl(DATASETS_DIR / "evaluation" / "domain_benchmarks" / "domain_eval.jsonl"),
            ),
            [],
        )

    def test_03_intent_and_domain_predictions(self) -> None:
        intent = IntentClassifier.load(ARTIFACTS_DIR / "intent_model.json")
        domain = DomainClassifier.load(ARTIFACTS_DIR / "domain_model.json")
        i_pred = intent.predict("Explain EC2 security groups and show the t3.micro On-Demand price.")
        self.assertIn(i_pred.intent, {"HYBRID", "DOCUMENT", "DATABASE"})
        self.assertGreater(i_pred.confidence, 0.2)

        d_pred = domain.predict("Explain Python decorators with a simple example.")
        self.assertIn("python", d_pred.domains)

    def test_04_query_planner_and_athenaguard(self) -> None:
        plan, sql, status, err = validate_and_compile_plan("Show the lowest available On-Demand EC2 prices.")
        self.assertEqual(status, "VALID", err)
        self.assertIsNotNone(plan)
        self.assertIn("ORDER BY on_demand_hourly_price ASC", sql or "")

        plan_r, sql_r, status_r, _ = validate_and_compile_plan("Explain EC2 Reserved Instances and show the available pricing records.")
        self.assertEqual(status_r, "VALID")
        self.assertIsNotNone(plan_r)
        self.assertTrue(
            "IS NOT NULL" in (sql_r or "") or "NOT linux_reserved_cost_1_year_hourly IS NULL" in (sql_r or ""),
            sql_r,
        )

        plan_s, sql_s, status_s, _ = validate_and_compile_plan("Find information about EC2 storage in documents and show the corresponding instance records.")
        self.assertEqual(status_s, "VALID")
        self.assertIn("instance_storage_type_and_capacity", sql_s or "")

        # Destructive & Spot blocked
        self.assertEqual(validate_and_compile_plan("Delete all records from ec2_pricing.")[2], "NOT_PLANNED")
        self.assertEqual(validate_and_compile_plan("Show live EC2 Spot pricing.")[2], "NOT_PLANNED")

    def test_05_knowledge_registry_12_domains_and_offline_retrieval(self) -> None:
        reg = KnowledgeRegistry()
        summary = reg.summary()
        self.assertGreaterEqual(summary["domain_count"], 12)
        retriever = MultiDomainRetriever(registry=reg)
        hits = retriever.retrieve("How do Python decorators work?", domains=["python"], top_k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0].domain, "python")

    def test_06_answer_composer_styles(self) -> None:
        for style in SUPPORTED_ANSWER_STYLES:
            ans = compose_answer(
                query="Explain EC2 security groups and show t3.micro price.",
                actual_route="HYBRID",
                answer_style=style,
                doc_evidence=[{"evidence_id": "doc-1", "title": "Security Groups", "content": "Stateful virtual firewall."}],
                db_rows=[{"instance_name": "t3.micro", "on_demand_hourly_price": 0.0104}],
                db_backend="LOCAL_SQLITE",
                sql_query="SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name='t3.micro' LIMIT 5",
                execution_status="BOTH_EXECUTED",
            )
            self.assertIn("t3.micro", ans)
            self.assertIn("0.0104", ans)

    def test_07_orchestrator_end_to_end_real_db_and_partial_failure(self) -> None:
        db = LocalEC2Database()
        orch = NexaCoreOrchestrator()

        def real_sql(sql: str):
            res = db.execute_sql(sql)
            return {
                "execution_status": res.execution_status,
                "backend": res.backend,
                "rows": res.rows,
                "error_message": res.error_message,
            }

        resp = orch.run(
            "Explain EC2 security groups and show the t3.micro On-Demand price.",
            sql_exec_fn=real_sql,
        )
        d = resp.to_dict()
        required_keys = {
            "requested_route", "actual_route", "document_required", "database_required",
            "document_retrieval_status", "database_query_status", "generated_sql_or_query_plan",
            "sql_validation_status", "sql_executed", "document_evidence", "database_evidence",
            "execution_status", "answer_verification_verdict", "final_answer_source",
        }
        self.assertTrue(required_keys.issubset(d.keys()))
        self.assertEqual(resp.actual_route, "HYBRID")
        self.assertEqual(resp.execution_status, "BOTH_EXECUTED")
        self.assertTrue(resp.sql_executed)
        self.assertTrue(resp.document_evidence)
        self.assertTrue(resp.database_evidence)
        self.assertEqual(resp.answer_verification_verdict, "VERIFIED_HYBRID")

        # Partial failure when DB fails must NEVER report BOTH_EXECUTED
        partial = orch.run(
            "Explain EC2 security groups and show the t3.micro On-Demand price.",
            sql_exec_fn=lambda _sql: {"execution_status": "failed", "error_message": "Simulated DB outage"},
        )
        self.assertEqual(partial.execution_status, "PARTIAL")
        self.assertEqual(partial.answer_verification_verdict, "PARTIAL_EVIDENCE")
        self.assertTrue(partial.confidence["should_abstain"])

        # Destructive rejected safely
        blocked = orch.run("Delete all records from the EC2 pricing database.")
        self.assertEqual(blocked.actual_route, "UNSUPPORTED")
        self.assertFalse(blocked.sql_executed)

        # General multi-domain offline without Ollama/LLM
        gen = orch.run("Explain Python decorators with a simple example.")
        self.assertEqual(gen.final_answer_source, "nexacore_independent_engine")
        self.assertIn("decorator", gen.answer.lower())


class TestHybridRoutingAndEngineEndToEnd(unittest.TestCase):
    def test_01_all_five_mission19_hybrid_questions_route_correctly(self) -> None:
        self.assertEqual(
            classify_query("Explain EC2 security groups and show the t3.micro On-Demand price.").route,
            "HYBRID",
        )
        self.assertEqual(
            classify_query("Find the EC2 security-group rules in my uploaded document and compare them with AWS documentation.").route,
            "DOCUMENT",
        )
        self.assertEqual(
            classify_query("Explain EC2 Reserved Instances and show the available pricing records.").route,
            "HYBRID",
        )
        self.assertEqual(
            classify_query("Compare the pricing in my uploaded CSV with the built-in pricing database.").route,
            "HYBRID",
        )
        self.assertEqual(
            classify_query("Find information about EC2 storage in documents and show the corresponding instance records.").route,
            "HYBRID",
        )

    def test_02_real_local_engine_hybrid_both_executed(self) -> None:
        for q in (
            "Explain EC2 security groups and show the t3.micro On-Demand price.",
            "Explain EC2 Reserved Instances and show the available pricing records.",
            "Find information about EC2 storage in documents and show the corresponding instance records.",
        ):
            self.assertIsNotNone(generate_local_sql(q), f"SQL planner failed for: {q}")
            res = process_local_query(q)
            exec_sum = res["execution_summary"]
            self.assertEqual(res["route"]["route"], "HYBRID", q)
            self.assertEqual(exec_sum["execution_status"], "BOTH_EXECUTED", q)
            self.assertEqual(exec_sum["document_retrieval_status"], "DOCUMENT_RETRIEVED", q)
            self.assertEqual(exec_sum["database_query_status"], "DATABASE_EXECUTED", q)
            self.assertTrue(exec_sum["sql_executed"], q)
            self.assertTrue(res["document_evidence"], q)
            self.assertTrue(res["database_evidence"], q)


if __name__ == "__main__":
    unittest.main()
