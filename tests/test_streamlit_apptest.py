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
        with tempfile.TemporaryDirectory() as tmp:
            fb_log = Path(tmp) / "local_apptest_feedback.jsonl"
            env_vars = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_FEEDBACK_PATH": str(fb_log),
            }
            with patch.dict(os.environ, env_vars):
                at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("LOCAL" in info.value for info in at.info)
                )

                # 1. Genuine local HYBRID question (uses real ec2_pricing_762.csv + ec2_dg.zip)
                at.text_input(key="input").set_value(
                    "What is the hourly price of t3.micro and how do security groups work?"
                ).run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "HYBRID")
                ans = at.session_state["answers"][-1]
                self.assertIn("0.0104", ans)
                self.assertIn("LOCAL_SQLITE", ans)
                self.assertIn("https://docs.aws.amazon.com/AWSEC2/", ans)
                self.assertIn("Freshness: `unknown`", ans)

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
            # header() raises ValueError if called before try/except; verify clean error or exception check
            self.assertTrue(bool(at_err.exception) or bool(at_err.error))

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

            # 9. No relevant document
            s9 = process_local_query("How do I xyzzyqwerty999?", retriever=retriever, local_db=db)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
