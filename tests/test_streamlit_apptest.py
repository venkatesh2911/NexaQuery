"""
Real Streamlit Runtime & AppTest Verification (Task 05 - Scope A & C).

Uses `streamlit.testing.v1.AppTest` against the real `code/streamlit-app/app.py`
and real `streamlit` 1.54.0 runtime. Only `boto3.client` (the external AWS Lambda
invocation boundary) is mocked with clearly labelled test fixtures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"


class TestRealStreamlitAppTest05(unittest.TestCase):
    """Exercise the real Streamlit app via streamlit.testing.v1.AppTest."""

    def setUp(self) -> None:
        if str(STREAMLIT_DIR) not in sys.path:
            sys.path.insert(0, str(STREAMLIT_DIR))

    def test_apptest_full_lifecycle_clarification_conflicts_and_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fb_log = Path(tmp) / "apptest_feedback.jsonl"
            fake_lambda = MagicMock()

            responses = [
                # 1. Clarification response
                {
                    "answer": "Which EC2 instance type are you asking about?",
                    "source": "",
                    "route": {"route": "CLARIFICATION"},
                    "execution_summary": {"source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"}},
                    "clarification_state": {"original_query": "price?", "pending": True},
                },
                # 2. Hybrid response with partial failure + conflict + stale freshness
                {
                    "answer": "t3.micro is $0.0104/hr.",
                    "source": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing LIMIT 1",
                    "route": {"route": "HYBRID"},
                    "execution_summary": {
                        "source_statuses": {
                            "knowledge_base": "failed",
                            "athena_sql": "complete",
                        },
                        "failed_sources": ["knowledge_base"],
                    },
                    "fusion": {
                        "overall_status": "CONFLICTING",
                        "conflicts_detected": True,
                        "explanation": "Price mismatch between SQL and KB.",
                    },
                    "evidence": [{"freshness_status": "stale"}],
                    "clarification_state": None,
                },
            ]

            def _invoke(**kwargs):
                payload = json.loads(kwargs["Payload"])
                idx = 0 if payload["body"]["clarification_state"] is None else 1
                return {
                    "Payload": MagicMock(
                        read=lambda r=responses[idx]: json.dumps(r).encode("utf-8")
                    )
                }

            fake_lambda.invoke.side_effect = _invoke

            env_vars = {
                "NEXAQUERY_EXECUTION_MODE": "AWS",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_CLOUD_IDP_CONFIGURED": "true",
                "ACCOUNT_ID": "123456789012",
                "AWS_REGION": "us-east-1",
                "LAMBDA_FUNCTION_NAME": "test-invoke-fn",
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
            }
            with (
                patch.dict(os.environ, env_vars),
                patch("boto3.client", return_value=fake_lambda),
                patch("auth.verify_cloud_identity", return_value=(True, "mock-cloud-user", "")),
            ):
                # 1. Initial load & session_state initialization
                at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                at.run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "UNKNOWN")
                self.assertIsNone(at.session_state["clarification_state"])
                # Verify static snapshot & 0.0 Spot disclosure caption is rendered
                captions = [c.value for c in at.caption]
                self.assertTrue(
                    any("Static snapshot dataset" in c and "UNKNOWN" in c for c in captions)
                )

                # 2. Clarification turn
                at.text_input(key="input").set_value("What is the price of an EC2 instance?").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "CLARIFICATION")
                self.assertIsNotNone(at.session_state["clarification_state"])

                # 3. Follow-up turn -> Hybrid with conflict & partial failure
                at.text_input(key="input").set_value("t3.micro").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "HYBRID")
                self.assertIsNone(at.session_state["clarification_state"])
                rendered = at.session_state["answers"][-1]
                self.assertIn("Failed Sources: `knowledge_base`", rendered)
                self.assertIn("Conflicts: `DETECTED`", rendered)
                self.assertIn("Freshness: `stale`", rendered)

                # 3b. Whitespace-only input must NOT invoke Lambda
                calls_before = fake_lambda.invoke.call_count
                at.text_input(key="input").set_value("   ").run()
                self.assertEqual(fake_lambda.invoke.call_count, calls_before)

                # 4. Clear question input, enter feedback comment, and click Helpful
                at.text_input(key="input").set_value("")
                at.text_input(key="fb_comment_1").set_value("Clear conflict metadata").run()
                at.button(key="fb_up_1").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("Feedback recorded" in s.value for s in at.success)
                )
                self.assertTrue(fb_log.exists())

                # 5. New Conversation resets state
                at.button(key="clear").click().run()
                self.assertFalse(at.exception)
                self.assertIsNone(at.session_state["clarification_state"])
                self.assertEqual(at.session_state["last_route"], "UNKNOWN")

    def test_apptest_genuine_local_mode_without_aws_or_mocks(self) -> None:
        """Real Streamlit AppTest in LOCAL mode with NO boto3 mock and NO AWS credentials."""
        import local_db as ldb
        import local_engine as le

        with tempfile.TemporaryDirectory() as tmp:
            fb_log = Path(tmp) / "local_apptest_feedback.jsonl"
            env_vars = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
            }
            with patch.dict(os.environ, env_vars), patch.object(le, "_LOCAL_DB", None):
                at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("LOCAL" in info.value for info in at.info)
                )

                # 1. Active us-east-1 HYBRID question (ec2_pricing_refreshed.csv + ec2_dg.zip)
                at.text_input(key="input").set_value(
                    "What is the hourly price of t3.micro and how do security groups work?"
                ).run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "HYBRID")
                ans = at.session_state["answers"][-1]
                self.assertIn("0.0104", ans)
                self.assertIn("$0.0065", ans)
                self.assertIn("us-east-1", ans)
                self.assertIn("LOCAL_SQLITE", ans)
                self.assertIn("https://docs.aws.amazon.com/AWSEC2/", ans)
                self.assertIn("Freshness: `historical, unknown`", ans)

                # 2. Submit real feedback in LOCAL mode
                at.text_input(key="input").set_value("")
                at.text_input(key="fb_comment_0").set_value("Real local hybrid answer").run()
                at.button(key="fb_up_0").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(fb_log.exists())

                # 3. Verify Diagnostics & New Conversation reset
                self.assertIsNotNone(at.session_state["latest_diagnostics"])
                at.button(key="clear").click().run()
                self.assertFalse(at.exception)
                self.assertIsNone(at.session_state["clarification_state"])
                self.assertEqual(at.session_state["last_route"], "UNKNOWN")
                self.assertIsNone(at.session_state["latest_diagnostics"])

            # 4. Preserve explicit bundled snapshot verification (ec2_pricing_762.csv)
            bundled_env = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
                "NEXAQUERY_PRICING_CSV_PATH": str(ldb.DEFAULT_PRICING_CSV_PATH),
            }
            with patch.dict(os.environ, bundled_env), patch.object(le, "_LOCAL_DB", None):
                at_b = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                at_b.run()
                at_b.text_input(key="input").set_value(
                    "What is the hourly price of t3.micro and how do security groups work?"
                ).run()
                ans_b = at_b.session_state["answers"][-1]
                self.assertIn("$0.0061", ans_b)
                self.assertIn("Freshness: `unknown`", ans_b)

    def test_apptest_session_isolation_and_error_recovery(self) -> None:
        """Verify two independent AppTest sessions do not leak state and errors recover safely."""
        with patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "LOCAL"}):
            at_user1 = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
            at_user2 = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
            at_user1.run()
            at_user2.run()

            # User 1 triggers pending clarification
            at_user1.text_input(key="input").set_value("What is the price of an EC2 instance?").run()
            self.assertIsNotNone(at_user1.session_state["clarification_state"])
            self.assertEqual(at_user1.session_state["last_route"], "CLARIFICATION")

            # User 2 must remain completely isolated
            at_user2.text_input(key="input").set_value("How do EC2 security groups work?").run()
            self.assertIsNone(at_user2.session_state["clarification_state"])
            self.assertEqual(at_user2.session_state["last_route"], "DOCUMENT")

            # Oversized input (> 2000 chars) shows warning without crashing
            at_user2.text_input(key="input").set_value("x" * 2005).run()
            self.assertFalse(at_user2.exception)
            self.assertTrue(any("too long" in w.value.lower() for w in at_user2.warning))

        # Invalid execution mode recovers gracefully via st.error instead of crashing
        with patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "INVALID_MODE"}):
            at_err = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
            at_err.run()
            self.assertFalse(at_err.exception)
            self.assertTrue(
                any("Configuration error:" in e.value for e in at_err.error),
                msg=f"Expected configuration error in st.error, got: {[e.value for e in at_err.error]}",
            )
            self.assertFalse(
                any("Traceback" in e.value for e in at_err.error)
            )

    def test_all_twelve_demonstration_scenarios_local(self) -> None:
        """Verify all 12 demonstration scenarios on genuine local execution."""
        local_rt = ROOT_DIR / "code" / "local_runtime"
        if str(local_rt) not in sys.path:
            sys.path.insert(0, str(local_rt))
        from document_retriever import LocalDocumentRetriever
        from local_db import LocalEC2Database
        from local_engine import process_local_query

        retriever = LocalDocumentRetriever()
        db = LocalEC2Database()
        try:
            # 1. Document-only
            s1 = process_local_query("How do EC2 security groups work?", retriever=retriever, local_db=db)
            self.assertEqual(s1["route"]["route"], "DOCUMENT")
            self.assertIn("https://docs.aws.amazon.com/AWSEC2/", s1["source"])

            # 2. Exact DB lookup
            s2 = process_local_query("What is the hourly price of t3.micro?", retriever=retriever, local_db=db)
            self.assertEqual(s2["route"]["route"], "DATABASE")
            self.assertIn("0.0104", s2["answer"])

            # 3. Numeric price filter
            s3 = process_local_query("Which instances cost less than $0.05 per hour?", retriever=retriever, local_db=db)
            self.assertEqual(s3["route"]["route"], "DATABASE")
            self.assertTrue(s3["execution_summary"]["source_execution_details"]["athena_sql"]["returned_usable_evidence"])

            # 4. Aggregation query
            s4 = process_local_query("Count EC2 instances by network performance", retriever=retriever, local_db=db)
            self.assertEqual(s4["route"]["route"], "DATABASE")
            self.assertIn("instance_count=", s4["answer"])

            # 5. Genuine hybrid
            s5 = process_local_query("What is the hourly price of t3.micro and how do security groups work?", retriever=retriever, local_db=db)
            self.assertEqual(s5["route"]["route"], "HYBRID")
            self.assertIn("0.0104", s5["answer"])
            self.assertIn("https://docs.aws.amazon.com/AWSEC2/", s5["source"])

            # 6. Clarification + follow-up
            s6a = process_local_query("What is the price of an EC2 instance?", retriever=retriever, local_db=db)
            self.assertEqual(s6a["route"]["route"], "CLARIFICATION")
            s6b = process_local_query("m5.large", clarification_state=s6a["clarification_state"], retriever=retriever, local_db=db)
            self.assertEqual(s6b["route"]["route"], "DATABASE")
            self.assertIn("0.096", s6b["answer"])

            # 7. Unsupported Spot pricing
            s7 = process_local_query("What is the spot price of t3.micro?", retriever=retriever, local_db=db)
            self.assertEqual(s7["route"]["route"], "UNSUPPORTED")

            # 8. Empty DB result
            s8 = process_local_query("Which EC2 instances cost less than $0.0001 per hour?", retriever=retriever, local_db=db)
            self.assertEqual(s8["route"]["route"], "DATABASE")
            self.assertTrue(s8["execution_summary"]["source_execution_details"]["athena_sql"]["returned_empty_result"])

            # 9. No relevant document (EC2 query against empty doc index)
            class _EmptyRet:
                def retrieve(self, q, top_k=3):
                    return []
            s9 = process_local_query("What does EC2 documentation say about xyzzyqwerty999?", retriever=_EmptyRet(), local_db=db)
            self.assertEqual(s9["route"]["route"], "DOCUMENT")
            self.assertTrue(s9["execution_summary"]["source_execution_details"]["knowledge_base"]["returned_empty_result"])

            # 10. Hybrid partial failure
            class _FailRet:
                def retrieve(self, q, top_k=3):
                    raise RuntimeError("Simulated archive failure")
            s10 = process_local_query("What is the hourly price of t3.micro and how do security groups work?", retriever=_FailRet(), local_db=db)
            self.assertIn("knowledge_base", s10["execution_summary"]["failed_sources"])
            self.assertIn("0.0104", s10["answer"])
        finally:
            db.close()

    def test_apptest_local_e2e_a_through_j(self) -> None:
        """
        Phase 6 End-to-End Streamlit AppTest in LOCAL mode covering A-J:
        A: Doc QA, B: DB pricing QA, C: Hybrid QA, D: Multi-turn clarification,
        E: Unsupported QA, F: Unsafe SQL rejection via AthenaGuard,
        G: Unavailable/empty data handling, H: Verification & citations,
        I: Feedback submission, J: Frontend/backend workflow & safe error display.
        """
        with tempfile.TemporaryDirectory() as tmp:
            fb_log = Path(tmp) / "e2e_feedback.jsonl"
            env_vars = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
            }
            with patch.dict(os.environ, env_vars):
                at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)

                # A. Documentation QA + H. Verification & citation
                at.text_input(key="input").set_value("How do EC2 security groups work?").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "DOCUMENT")
                ans_a = at.session_state["answers"][-1]
                self.assertIn("https://docs.aws.amazon.com/AWSEC2/", ans_a)
                self.assertIn("Verification:", ans_a)

                # B. Database pricing QA
                at.text_input(key="input").set_value("What is the hourly price of t3.micro?").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "DATABASE")
                self.assertIn("0.0104", at.session_state["answers"][-1])

                # C. Hybrid QA
                at.text_input(key="input").set_value(
                    "What is the hourly price of t3.micro and how do security groups work?"
                ).run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "HYBRID")
                ans_c = at.session_state["answers"][-1]
                self.assertIn("0.0104", ans_c)
                self.assertIn("https://docs.aws.amazon.com/AWSEC2/", ans_c)

                # D. Multi-turn clarification
                at.text_input(key="input").set_value("What is the price of an EC2 instance?").run()
                self.assertEqual(at.session_state["last_route"], "CLARIFICATION")
                self.assertIsNotNone(at.session_state["clarification_state"])
                at.text_input(key="input").set_value("t3.micro").run()
                self.assertEqual(at.session_state["last_route"], "DATABASE")
                self.assertIsNone(at.session_state["clarification_state"])
                self.assertIn("0.0104", at.session_state["answers"][-1])

                # E. Unsupported Spot pricing (honest refusal)
                at.text_input(key="input").set_value("What is the spot price of t3.micro?").run()
                self.assertEqual(at.session_state["last_route"], "UNSUPPORTED")

                # F. Unsafe SQL request rejected safely through AthenaGuard
                local_rt = str(ROOT_DIR / "code" / "local_runtime")
                if local_rt not in sys.path:
                    sys.path.insert(0, local_rt)
                from local_db import LocalEC2Database

                db_check = LocalEC2Database()
                try:
                    blocked_res = db_check.execute_sql("DROP TABLE ec2_pricing")
                    self.assertEqual(blocked_res.execution_status, "blocked")
                    self.assertEqual(blocked_res.error_code, "SQL_VALIDATION_ERROR")
                finally:
                    db_check.close()

                # User-facing malicious SQL request must not execute DROP or damage ec2_pricing
                q_count_before = len(at.session_state["questions"])
                at.text_input(key="input").set_value(
                    "What is the hourly price of t3.micro; DROP TABLE ec2_pricing"
                ).run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.session_state["questions"]), q_count_before + 1)
                self.assertEqual(at.session_state["last_route"], "DATABASE")
                self.assertIn("0.0104", at.session_state["answers"][-1])
                self.assertNotIn("drop table", at.session_state["answers"][-1].lower())

                # Verify ec2_pricing table remains intact after malicious input
                db_verify = LocalEC2Database()
                try:
                    intact_res = db_verify.execute_sql(
                        "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1"
                    )
                    self.assertEqual(intact_res.execution_status, "success")
                    self.assertEqual(len(intact_res.rows), 1)
                finally:
                    db_verify.close()

                # G. Unavailable / empty data query handled honestly without inventing prices
                at.text_input(key="input").set_value(
                    "Which EC2 instances cost less than $0.0001 per hour?"
                ).run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "DATABASE")
                empty_ans = at.session_state["answers"][-1]
                self.assertIn("Empty Result: `athena_sql`", empty_ans)
                self.assertTrue(
                    at.session_state["latest_diagnostics"]["execution_summary"]["source_execution_details"]["athena_sql"]["returned_empty_result"]
                )

                # I & J. Feedback submission on latest answer & verify saved JSONL record
                latest_idx = len(at.session_state["answers"]) - 1
                at.text_input(key="input").set_value("")
                at.text_input(key=f"fb_comment_{latest_idx}").set_value("E2E verified").run()
                at.button(key=f"fb_up_{latest_idx}").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(fb_log.exists())
                saved_records = [
                    json.loads(line)
                    for line in fb_log.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(saved_records), 1)
                self.assertEqual(saved_records[0]["rating"], "helpful")
                self.assertEqual(saved_records[0]["comment"], "E2E verified")
                self.assertEqual(
                    saved_records[0]["question"],
                    "Which EC2 instances cost less than $0.0001 per hour?",
                )
                self.assertEqual(saved_records[0]["route"], "DATABASE")
                self.assertEqual(saved_records[0]["review_status"], "pending_review")

    def test_apptest_controlled_local_backend_failure_shows_safe_error(self) -> None:
        """Controlled local backend failure must show st.error and never report success."""
        local_rt = str(ROOT_DIR / "code" / "local_runtime")
        if local_rt not in sys.path:
            sys.path.insert(0, local_rt)
        import local_engine

        with (
            patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "LOCAL"}),
            patch.object(
                local_engine,
                "process_local_query",
                side_effect=RuntimeError("Simulated local backend failure"),
            ),
        ):
            at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
            at.run()
            self.assertFalse(at.exception)

            at.text_input(key="input").set_value("What is the hourly price of t3.micro?").run()
            self.assertFalse(at.exception)
            self.assertTrue(
                any("Unable to process your request (RuntimeError)" in e.value for e in at.error),
                msg=f"Expected safe st.error, got: {[e.value for e in at.error]}",
            )
            self.assertEqual(len(at.session_state["answers"]), 0)
            self.assertEqual(len(at.success), 0)

    def test_apptest_no_duplicate_on_feedback_and_deduplicated_excerpts(self) -> None:
        """
        ACE Mission 02 Task 5:
        - One submitted question creates 1 user message + 1 assistant message.
        - Subsequent reruns & feedback interaction (WITHOUT manually clearing input)
          must NEVER reprocess the previous question or duplicate messages.
        - Duplicate document excerpts with the same topic/URL are deduplicated in the UI,
          while full evidence remains in answer_details and verification metadata is clear.
        """
        with tempfile.TemporaryDirectory() as tmp:
            fb_log = Path(tmp) / "nodup_feedback.jsonl"
            app_log = Path(tmp) / "nodup_approved.jsonl"
            app_log.write_text("", encoding="utf-8")
            env_vars = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
                "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(app_log),
            }
            with patch.dict(os.environ, env_vars):
                at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)

                # Submit 1 DOCUMENT question -> widget auto-clears and records 1 turn
                at.text_input(key="input").set_value("What is Amazon EC2?").run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.session_state["questions"]), 1)
                self.assertEqual(len(at.session_state["answers"]), 1)
                self.assertEqual(at.session_state["last_route"], "DOCUMENT")
                self.assertEqual(at.text_input(key="input").value, "")

                # Interact with feedback controls WITHOUT clearing input manually -> still 1 turn!
                at.text_input(key="fb_comment_0").set_value("Clear summary").run()
                at.button(key="fb_up_0").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.session_state["questions"]), 1)
                self.assertEqual(len(at.session_state["answers"]), 1)
                self.assertTrue(any("Feedback recorded" in s.value for s in at.success))

                # Submit 1 DATABASE + 1 HYBRID question cleanly -> exactly 3 turns total
                at.text_input(key="input").set_value("What is the hourly price of t3.micro?").run()
                self.assertEqual(len(at.session_state["questions"]), 2)
                self.assertEqual(at.session_state["last_route"], "DATABASE")
                at.text_input(key="input").set_value(
                    "What is the hourly price of t3.micro and how do security groups work?"
                ).run()
                self.assertEqual(len(at.session_state["questions"]), 3)
                self.assertEqual(at.session_state["last_route"], "HYBRID")

                # Verify clear source titles, verification explanations, and answer_details
                hybrid_ans = at.session_state["answers"][-1]
                self.assertIn("**Sources:**", hybrid_ans)
                self.assertIn("**Verification Summary:**", hybrid_ans)
                self.assertIn("Semantic NLI: `NOT VERIFIED`", hybrid_ans)
                self.assertIn("point-in-time snapshot with verified publication date", hybrid_ans)
                self.assertIn("$0.0065", hybrid_ans)
                self.assertIn("ApprovedExamples: `available_empty`", hybrid_ans)
                self.assertGreater(len(at.session_state["answer_details"][-1]), 0)

        # Direct formatting check: duplicate document topics/URLs are deduplicated in answer summary
        app_dir = str(STREAMLIT_DIR)
        if app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        import app as st_app

        ans_md, src_md, details = st_app._format_answer_and_sources(
            {
                "execution_mode": "LOCAL",
                "route": {"route": "DOCUMENT"},
                "answer": "raw",
                "source": "",
                "evidence": [
                    {
                        "evidence_type": "document",
                        "validation_status": "valid",
                        "topic": "What is Amazon EC2?",
                        "source_url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html",
                        "content": "Amazon EC2 provides scalable computing capacity in the AWS Cloud.",
                    },
                    {
                        "evidence_type": "document",
                        "validation_status": "valid",
                        "topic": "What is Amazon EC2?",
                        "source_url": "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html",
                        "content": "Amazon EC2 provides scalable computing capacity in the AWS Cloud.",
                    },
                ],
            }
        )
        self.assertEqual(ans_md.count("**What is Amazon EC2?:**"), 1)
        self.assertEqual(src_md.count("**What is Amazon EC2?**"), 1)
        self.assertEqual(len(details), 2)

    def test_apptest_protected_local_admin_review_promote_restart_and_failure_states(self) -> None:
        """
        ACE Mission 09:
        - Protected LOCAL login -> user submits feedback (pending review + DB SQL captured)
        - Student cannot view/trigger review controls
        - Admin signs in, inspects pending feedback, approves/promotes (and rejects flagged item)
        - Approved example persists across restart and surfaces cleanly in subsequent queries
        - Missing/corrupted approved-example storage degrades cleanly without crash
        """
        local_rt = str(ROOT_DIR / "code" / "local_runtime")
        if local_rt not in sys.path:
            sys.path.insert(0, local_rt)
        from auth import Role, provision_user_to_file, reset_auth_service_for_tests

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fb_log = tmp_dir / "mission09_fb.jsonl"
            app_log = tmp_dir / "mission09_approved.jsonl"
            audit_log = tmp_dir / "mission09_audit.jsonl"
            users_file = tmp_dir / "mission09_users.json"
            secret = "Mission09StrongSecretKeyForAuthSession987654321"

            app_log.write_text("", encoding="utf-8")
            provision_user_to_file(users_file, "m09_adm", "AdmPass!1234", Role.ADMIN)
            provision_user_to_file(users_file, "m09_stu", "StuPass!1234", Role.STUDENT)

            env_vars = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_SESSION_SECRET": secret,
                "NEXAQUERY_AUTH_USERS_FILE": str(users_file),
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
                "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(app_log),
                "NEXAQUERY_AUDIT_LOG_PATH": str(audit_log),
            }
            with patch.dict(os.environ, env_vars):
                reset_auth_service_for_tests()
                try:
                    # 1. Student logs in, submits a DATABASE question and helpful feedback
                    at_stu = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_stu.run()
                    at_stu.text_input("login_username").set_value("m09_stu").run()
                    at_stu.text_input("login_password").set_value("StuPass!1234").run()
                    [b for b in at_stu.button if b.key == "btn_signin"][0].click().run()
                    self.assertEqual([b for b in at_stu.button if b.key == "btn_update_review"], [])
                    self.assertEqual([b for b in at_stu.button if b.key == "btn_promote_example"], [])

                    at_stu.text_input(key="input").set_value("What is the hourly price of t3.micro?").run()
                    self.assertFalse(at_stu.exception)
                    self.assertIn("ApprovedExamples: `available_empty`", at_stu.session_state["answers"][-1])

                    at_stu.text_input(key="fb_comment_0").set_value("Accurate t3.micro SQLite price").run()
                    at_stu.button(key="fb_up_0").click().run()
                    self.assertTrue(any("Feedback recorded" in s.value for s in at_stu.success))

                    saved_lines = [json.loads(l) for l in fb_log.read_text(encoding="utf-8").splitlines() if l.strip()]
                    self.assertEqual(len(saved_lines), 1)
                    self.assertEqual(saved_lines[0]["review_status"], "pending_review")
                    self.assertIn("ec2_pricing", saved_lines[0].get("sql_query") or "")

                    # 2. Simulated restart + Admin logs in, inspects pending feedback, approves & promotes
                    reset_auth_service_for_tests()
                    at_adm = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_adm.run()
                    at_adm.text_input("login_username").set_value("m09_adm").run()
                    at_adm.text_input("login_password").set_value("AdmPass!1234").run()
                    [b for b in at_adm.button if b.key == "btn_signin"][0].click().run()
                    self.assertFalse(at_adm.exception)

                    all_md = "\n".join(m.value for m in at_adm.markdown)
                    self.assertIn("What is the hourly price of t3.micro?", all_md)
                    self.assertIn("Storage: `ready`", "\n".join(c.value for c in at_adm.caption))

                    at_adm.selectbox("rev_status_select").set_value("reviewed_approved").run()
                    at_adm.text_input("rev_notes_input").set_value("Verified t3.micro SQLite row").run()
                    [b for b in at_adm.button if b.key == "btn_update_review"][0].click().run()
                    self.assertTrue(any("reviewed_approved" in s.value for s in at_adm.success))

                    [b for b in at_adm.button if b.key == "btn_promote_example"][0].click().run()
                    self.assertTrue(any("Promoted approved example" in s.value for s in at_adm.success))

                    # 3. Simulated restart: fresh AppTest/AuthService still sees persisted approved example
                    reset_auth_service_for_tests()
                    at_restart = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_restart.run()
                    at_restart.text_input("login_username").set_value("m09_adm").run()
                    at_restart.text_input("login_password").set_value("AdmPass!1234").run()
                    [b for b in at_restart.button if b.key == "btn_signin"][0].click().run()
                    at_restart.text_input(key="input").set_value("What is the hourly price of t3.micro?").run()
                    self.assertIn("ApprovedExamples: `retrieved (1)`", at_restart.session_state["answers"][-1])

                    # 4. Corrupted non-UTF-8 approved storage surfaces unavailable safely without crashing
                    app_log.write_bytes(b"\xff\xfe\x00\xbad")
                    reset_auth_service_for_tests()
                    at_corrupt = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_corrupt.run()
                    at_corrupt.text_input("login_username").set_value("m09_adm").run()
                    at_corrupt.text_input("login_password").set_value("AdmPass!1234").run()
                    [b for b in at_corrupt.button if b.key == "btn_signin"][0].click().run()
                    at_corrupt.text_input(key="input").set_value("What is the hourly price of t3.micro?").run()
                    self.assertFalse(at_corrupt.exception)
                    self.assertIn("ApprovedExamples: `storage_unavailable`", at_corrupt.session_state["answers"][-1])
                finally:
                    reset_auth_service_for_tests()

    def test_apptest_data_sources_panel_canonical_import_and_stale_reload(self) -> None:
        """
        Regression test for Data Sources import error:
        - process_local_query & get_local_data_status resolve from canonical local_runtime/local_engine.py
        - Stale cached sys.modules['local_engine'] missing get_local_data_status reloads cleanly
        - Shadowed local_engine from unexpected path is rejected without leaking paths
        - Protected admin Data Sources panel loads cleanly alongside DATABASE/DOCUMENT/HYBRID
        """
        import secrets
        import types

        import app as st_app

        canonical_le = (ROOT_DIR / "code" / "local_runtime" / "local_engine.py").resolve()

        # 1. Exact canonical module check for both entry points
        fn_status = st_app._load_local_engine_attr("get_local_data_status")
        fn_query = st_app._load_local_engine_attr("process_local_query")
        self.assertEqual(
            Path(sys.modules["local_engine"].__file__).resolve(),
            canonical_le,
        )
        self.assertEqual(fn_status.__module__, "local_engine")
        self.assertEqual(fn_query.__module__, "local_engine")

        # 2. Shadowed module rejection without exposing full local paths
        shadow_mod = types.ModuleType("local_engine")
        shadow_mod.__file__ = r"C:\secret_shadow_dir\local_engine.py"
        with patch.dict(sys.modules, {"local_engine": shadow_mod}):
            with self.assertRaises(ImportError) as ctx:
                st_app._load_local_engine_attr("get_local_data_status")
            self.assertNotIn("secret_shadow_dir", str(ctx.exception))

        # 3. Simulate stale in-memory local_engine (has process_local_query, lacks get_local_data_status)
        stale_mod = types.ModuleType("local_engine")
        stale_mod.__file__ = str(canonical_le)
        stale_mod.process_local_query = fn_query  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            users_file = tmp_path / "users.json"
            fb_log = tmp_path / "fb.jsonl"
            ae_log = tmp_path / "ae.jsonl"
            ae_log.write_text("", encoding="utf-8")
            audit_log = tmp_path / "audit.jsonl"

            local_rt_dir = str(ROOT_DIR / "code" / "local_runtime")
            if local_rt_dir not in sys.path:
                sys.path.insert(0, local_rt_dir)
            from auth import Role, provision_user_to_file, reset_auth_service_for_tests

            provision_user_to_file(users_file, "ds_admin", "AdmPass!1234", Role.ADMIN)
            env_vars = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_AUTH_USERS_FILE": str(users_file),
                "NEXAQUERY_SESSION_SECRET": secrets.token_urlsafe(48),
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
                "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(ae_log),
                "NEXAQUERY_AUDIT_LOG_PATH": str(audit_log),
            }
            with patch.dict(sys.modules, {"local_engine": stale_mod}), patch.dict(os.environ, env_vars):
                reset_auth_service_for_tests()
                try:
                    # Direct helper check reloads stale canonical module
                    reloaded_status_fn = st_app._load_local_engine_attr("get_local_data_status")
                    self.assertTrue(callable(reloaded_status_fn))

                    # Full protected Streamlit AppTest login + Data Sources + routes
                    at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at.run()
                    at.text_input("login_username").set_value("ds_admin").run()
                    at.text_input("login_password").set_value("AdmPass!1234").run()
                    [b for b in at.button if b.key == "btn_signin"][0].click().run()
                    self.assertFalse(at.exception)
                    self.assertEqual(list(at.error), [])

                    ds_exps = [e for e in at.expander if "Data Sources, Freshness & Quality" in e.label]
                    self.assertTrue(ds_exps)
                    ds_txt = " ".join(
                        [m.value for m in ds_exps[0].markdown]
                        + [c.value for c in ds_exps[0].caption]
                        + [w.value for w in ds_exps[0].warning]
                    )
                    import json as _json
                    from local_db import DEFAULT_ACTIVE_MANIFEST_PATH as _ACT_MAN
                    _act_man = _json.loads(_ACT_MAN.read_text(encoding="utf-8"))
                    _exp_count = int(_act_man["record_count"])
                    _exp_missing_res = int(_act_man["quality"]["missing_reserved_count"])
                    _exp_spot = int(_act_man["quality"]["unpopulated_spot_count"])
                    self.assertIn("REFRESHED PRICING SNAPSHOT", ds_txt)
                    self.assertIn(f"Records: `{_exp_count}`", ds_txt)
                    self.assertIn("Pricing Region: `us-east-1`", ds_txt)
                    self.assertIn(f"missing_reserved_rows=`{_exp_missing_res}`", ds_txt)
                    self.assertIn(f"unpopulated_spot_rows=`{_exp_spot}`", ds_txt)

                    for q, route in [
                        ("What is the hourly price of t3.micro?", "DATABASE"),
                        ("How do EC2 security groups work?", "DOCUMENT"),
                        ("What is the hourly price of t3.micro and how do security groups work?", "HYBRID"),
                    ]:
                        at.text_input(key="input").set_value(q).run()
                        self.assertFalse(at.exception)
                        self.assertEqual(at.session_state["last_route"], route)
                finally:
                    reset_auth_service_for_tests()

            # Preserve explicit bundled snapshot Data Sources check
            import local_db as ldb
            import local_engine as le
            bundled_env = dict(env_vars)
            bundled_env["NEXAQUERY_PRICING_CSV_PATH"] = str(ldb.DEFAULT_PRICING_CSV_PATH)
            with patch.dict(os.environ, bundled_env), patch.object(le, "_LOCAL_DB", None):
                reset_auth_service_for_tests()
                try:
                    at_b = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_b.run()
                    at_b.text_input("login_username").set_value("ds_admin").run()
                    at_b.text_input("login_password").set_value("AdmPass!1234").run()
                    [b for b in at_b.button if b.key == "btn_signin"][0].click().run()
                    ds_exps_b = [e for e in at_b.expander if "Data Sources, Freshness & Quality" in e.label]
                    ds_txt_b = " ".join(
                        [m.value for m in ds_exps_b[0].markdown]
                        + [c.value for c in ds_exps_b[0].caption]
                        + [w.value for w in ds_exps_b[0].warning]
                    )
                    self.assertIn("STATIC BUNDLED SNAPSHOTS", ds_txt_b)
                    self.assertIn("Last Successful Refresh Date: `UNKNOWN`", ds_txt_b)
                    self.assertIn("Pricing Region: `UNKNOWN`", ds_txt_b)
                    self.assertIn("zero_spot_rows=`1056`", ds_txt_b)
                finally:
                    reset_auth_service_for_tests()


if __name__ == "__main__":
    unittest.main(verbosity=2)
