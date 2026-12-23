"""
Genuine Local Runtime Verification Tests (Task 09).

Exercises real local document retrieval (ec2_dg.zip), guarded read-only SQLite
execution (ec2_pricing_762.csv), Spot-pricing defense-in-depth, hybrid local
orchestration, extractive answers, and AWS isolation fail-fast guarantees.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
if str(LOCAL_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_RUNTIME_DIR))

from document_retriever import LocalDocumentRetriever  # noqa: E402
from local_db import LocalEC2Database, generate_local_sql  # noqa: E402
from local_engine import process_local_query  # noqa: E402


class TestLocalRuntime09(unittest.TestCase):
    """Verify genuine local adapters, AWS isolation, and Spot-pricing security."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = LocalDocumentRetriever()
        cls.db = LocalEC2Database()

    def test_01_local_document_retriever_uses_genuine_archive_and_blocks_traversal(self) -> None:
        self.assertEqual(len(self.retriever.documents), 761)
        self.assertEqual(self.retriever.skipped_checkpoints, 1)

        hits = self.retriever.retrieve("security group rules", top_k=3)
        self.assertTrue(len(hits) >= 1)
        self.assertTrue(hits[0].url.startswith("https://docs.aws.amazon.com/AWSEC2/"))
        self.assertEqual(hits[0].freshness_status, "unknown")
        self.assertEqual(hits[0].license, "UNKNOWN")
        self.assertEqual(hits[0].retrieval_method, "lexical_keyword_ranking")

        # Empty retrieval on nonsense query
        self.assertEqual(self.retriever.retrieve("xyzzyqwerty999"), [])

        # Archive path traversal rejected
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "traversal.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../evil.txt", '{"Topic":"x","Url":"https://a.com","Content":"y"}')
            with self.assertRaises(ValueError):
                LocalDocumentRetriever(bad_zip)

    def test_02_local_database_executes_verified_sql_and_blocks_spot_and_dialect_bypass(self) -> None:
        # 1. Genuine local query
        res = self.db.execute_sql(
            "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5"
        )
        self.assertEqual(res.execution_status, "success")
        self.assertEqual(res.backend, "LOCAL_SQLITE")
        self.assertEqual(len(res.rows), 1)
        self.assertAlmostEqual(res.rows[0]["on_demand_hourly_price"], 0.0104)

        # 2. Empty successful SQL result is distinct from failed SQL
        empty = self.db.execute_sql(
            "SELECT instance_name FROM ec2_pricing WHERE instance_name = 'nonexistent.99xlarge' LIMIT 5"
        )
        self.assertEqual(empty.execution_status, "success")
        self.assertEqual(empty.rows, [])
        self.assertEqual(empty.returned_information, "")

        # 3. Spot-pricing defense-in-depth: blocked across direct, alias, filter, order, agg, nested
        spot_queries = (
            "SELECT instance_name, linux_spot_minimum_cost_hourly FROM ec2_pricing LIMIT 5",
            "SELECT linux_spot_minimum_cost_hourly AS price FROM ec2_pricing LIMIT 5",
            "SELECT instance_name FROM ec2_pricing WHERE linux_spot_minimum_cost_hourly = 0 LIMIT 5",
            "SELECT instance_name FROM ec2_pricing ORDER BY linux_spot_minimum_cost_hourly ASC LIMIT 5",
            "SELECT MIN(linux_spot_minimum_cost_hourly) FROM ec2_pricing LIMIT 5",
            "SELECT instance_name FROM (SELECT linux_spot_minimum_cost_hourly AS p FROM ec2_pricing LIMIT 5) s LIMIT 5",
        )
        for bad_sql in spot_queries:
            blocked = self.db.execute_sql(bad_sql)
            self.assertEqual(blocked.execution_status, "blocked", bad_sql)

        # 4. SQLite dialect / write bypasses blocked
        for dialect_bad in (
            "SELECT name FROM sqlite_master LIMIT 5",
            "PRAGMA table_info(ec2_pricing)",
            "DELETE FROM ec2_pricing WHERE instance_name = 't3.micro'",
            "DROP TABLE ec2_pricing",
        ):
            blocked = self.db.execute_sql(dialect_bad)
            self.assertEqual(blocked.execution_status, "blocked", dialect_bad)

        self.assertIsNone(generate_local_sql("What is the spot price of t3.micro?"))

    def test_03_local_hybrid_execution_and_aws_isolation(self) -> None:
        # Prove LOCAL mode never imports or uses boto3
        with patch.dict(sys.modules, {"boto3": None}):
            doc_resp = process_local_query(
                "How do EC2 security groups work?",
                retriever=self.retriever,
                local_db=self.db,
            )
            self.assertEqual(doc_resp["execution_mode"], "LOCAL")
            self.assertEqual(doc_resp["route"]["route"], "DOCUMENT")
            self.assertIn("https://docs.aws.amazon.com/AWSEC2/", doc_resp["source"])

            db_resp = process_local_query(
                "What is the hourly price of t3.micro?",
                retriever=self.retriever,
                local_db=self.db,
            )
            self.assertEqual(db_resp["route"]["route"], "DATABASE")
            self.assertEqual(db_resp["sql_backend"], "LOCAL_SQLITE")
            self.assertIn("0.0104", db_resp["answer"])

            hyb_resp = process_local_query(
                "What is the hourly price of t3.micro and how do security groups work?",
                retriever=self.retriever,
                local_db=self.db,
            )
            self.assertEqual(hyb_resp["route"]["route"], "HYBRID")
            details = hyb_resp["execution_summary"]["source_execution_details"]
            self.assertTrue(details["knowledge_base"]["returned_usable_evidence"])
            self.assertTrue(details["athena_sql"]["returned_usable_evidence"])
            self.assertEqual(hyb_resp["execution_summary"]["overall_execution_status"], "BOTH_EXECUTED")
            self.assertTrue(hyb_resp["execution_summary"]["document_retrieved"])
            self.assertTrue(hyb_resp["execution_summary"]["sql_executed"])
            self.assertEqual(hyb_resp["execution_summary"]["sql_validation_status"], "VALID")
            self.assertEqual(hyb_resp["execution_summary"]["database_validation_status"], "VALID")
            self.assertGreaterEqual(hyb_resp["execution_summary"]["database_result_count"], 1)
            self.assertGreaterEqual(hyb_resp["execution_summary"]["document_evidence_count"], 1)
            self.assertTrue(hyb_resp["grounding"]["references_verified"])
            self.assertIn("0.0104", hyb_resp["answer"])
            self.assertIn("https://docs.aws.amazon.com/AWSEC2/", hyb_resp["source"])

            # Clarification round-trip in LOCAL mode
            c1 = process_local_query(
                "What is the price of an EC2 instance?",
                retriever=self.retriever,
                local_db=self.db,
            )
            self.assertEqual(c1["route"]["route"], "CLARIFICATION")
            c2 = process_local_query(
                "m5.large",
                clarification_state=c1["clarification_state"],
                retriever=self.retriever,
                local_db=self.db,
            )
            self.assertEqual(c2["route"]["route"], "DATABASE")
            self.assertIn("0.096", c2["answer"])

            # Spot pricing rejected honestly
            spot_resp = process_local_query(
                "What is the spot price of t3.micro?",
                retriever=self.retriever,
                local_db=self.db,
            )
            self.assertEqual(spot_resp["route"]["route"], "UNSUPPORTED")

    def test_04_hybrid_six_state_matrix_and_athena_guard_aggregates(self) -> None:
        class _EmptyRetriever:
            def retrieve(self, query: str, top_k: int = 3):
                return []

        class _FailingRetriever:
            def retrieve(self, query: str, top_k: int = 3):
                raise RuntimeError("Simulated archive read error")

        class _FailingDB:
            def execute_sql(self, sql: str):
                from local_db import LocalSQLResult
                return LocalSQLResult(
                    execution_status="failed",
                    sql_query=sql,
                    error_code="ATHENA_EXECUTION_ERROR",
                    error_message="Simulated SQLite failure",
                )

        class _EmptyDB:
            def execute_sql(self, sql: str):
                from local_db import LocalSQLResult
                return LocalSQLResult(
                    execution_status="success",
                    sql_query=sql,
                    rows=[],
                    returned_information="",
                )

        hyb_q = "What is the hourly price of t3.micro and how do security groups work?"

        # 1. Doc empty + SQL succeeds
        r1 = process_local_query(hyb_q, retriever=_EmptyRetriever(), local_db=self.db)
        d1 = r1["execution_summary"]["source_execution_details"]
        self.assertTrue(d1["knowledge_base"]["executed_successfully"])
        self.assertTrue(d1["knowledge_base"]["returned_empty_result"])
        self.assertFalse(d1["knowledge_base"]["failed"])
        self.assertTrue(d1["athena_sql"]["returned_usable_evidence"])

        # 2. SQL empty + Doc succeeds
        r2 = process_local_query(hyb_q, retriever=self.retriever, local_db=_EmptyDB())
        d2 = r2["execution_summary"]["source_execution_details"]
        self.assertTrue(d2["athena_sql"]["executed_successfully"])
        self.assertTrue(d2["athena_sql"]["returned_empty_result"])
        self.assertFalse(d2["athena_sql"]["failed"])
        self.assertTrue(d2["knowledge_base"]["returned_usable_evidence"])

        # 3. Both empty
        r3 = process_local_query(hyb_q, retriever=_EmptyRetriever(), local_db=_EmptyDB())
        d3 = r3["execution_summary"]["source_execution_details"]
        self.assertTrue(d3["knowledge_base"]["returned_empty_result"])
        self.assertTrue(d3["athena_sql"]["returned_empty_result"])
        self.assertFalse(d3["knowledge_base"]["failed"])
        self.assertFalse(d3["athena_sql"]["failed"])

        # 4. Doc fails + SQL succeeds (partial)
        r4 = process_local_query(hyb_q, retriever=_FailingRetriever(), local_db=self.db)
        d4 = r4["execution_summary"]["source_execution_details"]
        self.assertTrue(d4["knowledge_base"]["failed"])
        self.assertTrue(d4["athena_sql"]["returned_usable_evidence"])
        self.assertIn("knowledge_base", r4["execution_summary"]["failed_sources"])
        self.assertEqual(r4["execution_summary"]["overall_execution_status"], "PARTIAL")
        self.assertEqual(
            r4["grounding"]["verification"]["verdict"],
            "INSUFFICIENT_EVIDENCE",
        )
        self.assertFalse(r4["ai_provider"]["verification_passed"])
        self.assertTrue(r4["ai_provider"]["verification_rejected"])

        # 5. SQL fails + Doc succeeds (partial)
        r5 = process_local_query(hyb_q, retriever=self.retriever, local_db=_FailingDB())
        d5 = r5["execution_summary"]["source_execution_details"]
        self.assertTrue(d5["athena_sql"]["failed"])
        self.assertTrue(d5["knowledge_base"]["returned_usable_evidence"])
        self.assertIn("athena_sql", r5["execution_summary"]["failed_sources"])

        # 6. Both fail
        r6 = process_local_query(hyb_q, retriever=_FailingRetriever(), local_db=_FailingDB())
        d6 = r6["execution_summary"]["source_execution_details"]
        self.assertTrue(d6["knowledge_base"]["failed"])
        self.assertTrue(d6["athena_sql"]["failed"])

        # 7. AthenaGuard COUNT(*)/AVG allowed while SELECT * and SELECT *, COUNT(*) blocked
        self.assertEqual(
            self.db.execute_sql("SELECT COUNT(*) AS cnt FROM ec2_pricing LIMIT 1").execution_status,
            "success",
        )
        self.assertEqual(
            self.db.execute_sql("SELECT AVG(on_demand_hourly_price) AS avg_p FROM ec2_pricing LIMIT 1").execution_status,
            "success",
        )
        self.assertEqual(
            self.db.execute_sql("SELECT * FROM ec2_pricing LIMIT 5").execution_status,
            "blocked",
        )
        self.assertEqual(
            self.db.execute_sql("SELECT *, COUNT(*) FROM ec2_pricing LIMIT 5").execution_status,
            "blocked",
        )

    def test_05_numeric_and_source_type_claim_grounding(self) -> None:
        INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
        if str(INVOKE_LAMBDA_DIR) not in sys.path:
            sys.path.insert(0, str(INVOKE_LAMBDA_DIR))
        from evidence import EvidenceItem, EvidenceType, ValidationStatus
        from evidence_engine import GroundedClaim, GroundingStatus, verify_claim_grounding

        ev = [
            EvidenceItem(
                evidence_id="sql-1",
                evidence_type=EvidenceType.DATABASE.value,
                content="t3.micro on_demand_hourly_price=$0.0104",
                validation_status=ValidationStatus.VALID.value,
            )
        ]
        good_claim = GroundedClaim(
            claim_id="c1",
            claim_text="t3.micro costs $0.0104 per hour.",
            supporting_evidence_ids=["sql-1"],
            source_types=[EvidenceType.DATABASE.value],
            references=["SELECT ..."],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status="SINGLE_SOURCE",
            freshness_statuses=["unknown"],
        )
        self.assertTrue(verify_claim_grounding([good_claim], ev)[0])

        # Valid ID, but unsupported numeric value ($0.9999)
        bad_num_claim = GroundedClaim(
            claim_id="c2",
            claim_text="t3.micro costs $0.9999 per hour.",
            supporting_evidence_ids=["sql-1"],
            source_types=[EvidenceType.DATABASE.value],
            references=["SELECT ..."],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status="SINGLE_SOURCE",
            freshness_statuses=["unknown"],
        )
        ok_num, errs_num = verify_claim_grounding([bad_num_claim], ev)
        self.assertFalse(ok_num)
        self.assertTrue(any("$0.9999" in e for e in errs_num))

        # Valid ID, but wrong source_type
        wrong_src_claim = GroundedClaim(
            claim_id="c3",
            claim_text="t3.micro costs $0.0104 per hour.",
            supporting_evidence_ids=["sql-1"],
            source_types=[EvidenceType.DOCUMENT.value],
            references=["https://..."],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status="SINGLE_SOURCE",
            freshness_statuses=["unknown"],
        )
        ok_src, errs_src = verify_claim_grounding([wrong_src_claim], ev)
        self.assertFalse(ok_src)
        self.assertTrue(any("source_type mismatch" in e for e in errs_src))

    def test_06_claim_grounding_lexical_boundaries_explicitly_documented(self) -> None:
        """Document what lexical numeric grounding rejects vs what requires NLI."""
        INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
        if str(INVOKE_LAMBDA_DIR) not in sys.path:
            sys.path.insert(0, str(INVOKE_LAMBDA_DIR))
        from evidence import EvidenceItem, EvidenceType, ValidationStatus
        from evidence_engine import GroundedClaim, GroundingStatus, verify_claim_grounding

        ev = [
            EvidenceItem(
                evidence_id="sql-1",
                evidence_type=EvidenceType.DATABASE.value,
                content="t3.micro linux_reserved_cost_1_year_hourly=$0.0061, on_demand_hourly_price=$0.0104",
                validation_status=ValidationStatus.VALID.value,
            )
        ]
        # Rejected by lexical grounding: rounding/value mismatch ($0.01 vs $0.0104)
        rounding_claim = GroundedClaim(
            claim_id="c-round",
            claim_text="t3.micro costs $0.01 per hour.",
            supporting_evidence_ids=["sql-1"],
            source_types=[EvidenceType.DATABASE.value],
            references=["SELECT ..."],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status="SINGLE_SOURCE",
            freshness_statuses=["unknown"],
        )
        self.assertFalse(verify_claim_grounding([rounding_claim], ev)[0])

        # Known lexical-only boundary (requires semantic NLI, unimplemented):
        # unit mismatch ($0.0104/minute) still contains the literal string '$0.0104'
        unit_mismatch_claim = GroundedClaim(
            claim_id="c-unit",
            claim_text="t3.micro costs $0.0104 per minute.",
            supporting_evidence_ids=["sql-1"],
            source_types=[EvidenceType.DATABASE.value],
            references=["SELECT ..."],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status="SINGLE_SOURCE",
            freshness_statuses=["unknown"],
        )
        self.assertTrue(verify_claim_grounding([unit_mismatch_claim], ev)[0])

    def test_07_local_mode_no_boto3_import_and_no_network_socket_connect(self) -> None:
        with patch("socket.socket.connect", side_effect=AssertionError("Network call in LOCAL mode")):
            with patch.dict(sys.modules, {"boto3": None}):
                res = process_local_query(
                    "What is the hourly price of t3.micro and how do security groups work?",
                    retriever=self.retriever,
                    local_db=self.db,
                )
                self.assertEqual(res["execution_mode"], "LOCAL")
                self.assertEqual(res["route"]["route"], "HYBRID")

    def test_08_document_boilerplate_cleaning_ranking_and_extractive_quality(self) -> None:
        """
        Mission 16 regression tests:
        - Duplicate title and AWS breadcrumb boilerplate removal
        - Repeated sentence deduplication & Concent key detection
        - Relevant canonical doc ranking over unrelated task titles
        - Malformed/empty doc handling, valid citations, evidence IDs, and HYBRID parity
        """
        import json as _json

        with tempfile.TemporaryDirectory() as tmp:
            kb_zip = Path(tmp) / "test_kb.zip"
            with zipfile.ZipFile(kb_zip, "w") as zf:
                zf.writestr(
                    "output/Amazon EC2 security groups.txt",
                    _json.dumps(
                        {
                            "Topic": "Amazon EC2 security groups",
                            "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html",
                            "Concent": (
                                "Amazon EC2 security groups - Amazon Elastic Compute Cloud "
                                "Amazon EC2 security groups - Amazon Elastic Compute Cloud "
                                "Documentation Amazon EC2 User Guide Overview "
                                "A security group acts as a virtual firewall for your EC2 instances. "
                                "A security group acts as a virtual firewall for your EC2 instances. "
                                "Inbound rules control incoming traffic and outbound rules control outgoing traffic."
                            ),
                        }
                    ),
                )
                zf.writestr(
                    "output/Task_RDS.txt",
                    _json.dumps(
                        {
                            "Topic": "Task 3: Manually connect\n\t\tyour EC2 instance to RDS with security groups",
                            "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/rds-task.html",
                            "Content": "Connect an EC2 instance to an RDS database using two security groups.",
                        }
                    ),
                )
                zf.writestr("output/malformed.txt", "{not valid json")
                zf.writestr(
                    "output/empty_body.txt",
                    _json.dumps(
                        {
                            "Topic": "Empty doc",
                            "Url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/empty.html",
                            "Content": "   ",
                        }
                    ),
                )

            custom_ret = LocalDocumentRetriever(kb_zip)
            self.assertEqual(custom_ret.typo_concent_key_count, 1)
            self.assertEqual(custom_ret.malformed_count, 2)

            hits = custom_ret.retrieve("How do EC2 security groups work?", top_k=3)
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0].topic, "Amazon EC2 security groups")
            self.assertEqual(
                hits[0].url,
                "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html",
            )
            self.assertNotIn("Documentation Amazon EC2 User Guide", hits[0].excerpt)
            self.assertEqual(
                hits[0].excerpt.count("A security group acts as a virtual firewall"),
                1,
            )

        # Real ec2_dg.zip + HYBRID check
        doc_res = process_local_query(
            "How do EC2 security groups work?",
            retriever=self.retriever,
            local_db=self.db,
        )
        self.assertEqual(doc_res["route"]["route"], "DOCUMENT")
        self.assertEqual(doc_res["evidence"][0]["evidence_id"], "local-doc-1")
        self.assertTrue(doc_res["evidence"][0]["source_url"].startswith("https://docs.aws.amazon.com/AWSEC2/"))
        self.assertNotIn("Documentation Amazon EC2 User Guide", doc_res["answer"])
        self.assertEqual(doc_res["grounding"]["verification"]["verdict"], "SUPPORTED")
        self.assertEqual(doc_res["grounding"]["verification"]["unsupported_claims"], 0)
        self.assertTrue(doc_res["grounding"]["verification"]["citation_valid"])

        hyb_res = process_local_query(
            "What is the hourly price of t3.micro and how do security groups work?",
            retriever=self.retriever,
            local_db=self.db,
        )
        self.assertEqual(hyb_res["route"]["route"], "HYBRID")
        self.assertIn("0.0104", hyb_res["answer"])
        self.assertIn("security group", hyb_res["answer"].lower())
        self.assertTrue(hyb_res["grounding"]["verification"]["citation_valid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

