"""
Task 19 — Complete Remaining NexaQuery Synopsis Requirements tests.

Covers:
- Part A: RBAC-gated human feedback review UI & backend workflow
- Part B: Safe reviewed-example promotion & duplicate/malformed rejection
- Part C: Answer verification verdict & semantic NLI boundary in UI
- Part D: AWS Lambda (invoke-lambda) verification parity via mocked boundary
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

from auth import (  # noqa: E402
    AuthService,
    AuthorizationError,
    Role,
    get_auth_service,
    provision_user_to_file,
    reset_auth_service_for_tests,
)

_fb_spec = importlib.util.spec_from_file_location(
    "t19_feedback", STREAMLIT_DIR / "feedback.py"
)
feedback = importlib.util.module_from_spec(_fb_spec)
assert _fb_spec and _fb_spec.loader
sys.modules["t19_feedback"] = feedback
_fb_spec.loader.exec_module(feedback)


class TestTask19SynopsisCompletion(unittest.TestCase):
    """Verify Task 19 reviewer UI, approved examples, verification UI, and Lambda parity."""

    def test_approved_example_validation_rbac_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fb_path = Path(tmpdir) / "fb.jsonl"
            app_path = Path(tmpdir) / "approved.jsonl"
            audit_path = Path(tmpdir) / "audit.jsonl"

            with patch.dict(os.environ, {"NEXAQUERY_AUDIT_LOG_PATH": str(audit_path)}):
                svc = AuthService(session_secret=secrets.token_urlsafe(36).encode("utf-8"))
                svc.register_user("t19_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
                adm_tok = svc.authenticate("t19_adm", "AdmPass!123")
                svc.register_user("t19_lec", "LecPass!123", Role.LECTURER, actor_token=adm_tok)
                svc.register_user("t19_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
                lec_tok = svc.authenticate("t19_lec", "LecPass!123")
                stu_tok = svc.authenticate("t19_stu", "StuPass!123")

                rec = feedback.save_feedback(
                    "s1",
                    "What is t3.micro price with token=secret123?",
                    "t3.micro costs $0.0104 USD hourly.",
                    "DATABASE",
                    "helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                )

                # Student cannot promote or load approved examples
                with self.assertRaises(AuthorizationError):
                    feedback.promote_approved_example(
                        rec.feedback_id, fb_path, app_path, auth_token=stu_tok, auth_service=svc
                    )
                with self.assertRaises(AuthorizationError):
                    feedback.load_approved_examples(app_path, auth_token=stu_tok, auth_service=svc)

                # Pending review cannot be promoted
                with self.assertRaises(ValueError):
                    feedback.promote_approved_example(
                        rec.feedback_id, fb_path, app_path, auth_token=lec_tok, auth_service=svc
                    )

                # Flagged feedback cannot be promoted
                feedback.update_review_status(
                    rec.feedback_id, "reviewed_flagged", log_path=fb_path, auth_token=lec_tok, auth_service=svc
                )
                with self.assertRaises(ValueError):
                    feedback.promote_approved_example(
                        rec.feedback_id, fb_path, app_path, auth_token=lec_tok, auth_service=svc
                    )

                # Approved feedback CAN be promoted once, preserving source_feedback_id & redaction
                feedback.update_review_status(
                    rec.feedback_id,
                    "reviewed_approved",
                    reviewer_notes="Verified against SQLite",
                    log_path=fb_path,
                    auth_token=lec_tok,
                    auth_service=svc,
                )
                promoted = feedback.promote_approved_example(
                    rec.feedback_id, fb_path, app_path, auth_token=lec_tok, auth_service=svc
                )
                self.assertEqual(promoted["source_feedback_id"], rec.feedback_id)
                self.assertNotIn("secret123", promoted["question"])

                # Duplicate promotion rejected
                with self.assertRaises(ValueError):
                    feedback.promote_approved_example(
                        rec.feedback_id, fb_path, app_path, auth_token=lec_tok, auth_service=svc
                    )

                loaded = feedback.load_approved_examples(app_path, auth_token=lec_tok, auth_service=svc)
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0]["example_id"], promoted["example_id"])

    def test_streamlit_reviewer_and_verification_ui_rbac(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fb_path = Path(tmpdir) / "ui_fb.jsonl"
            app_path = Path(tmpdir) / "ui_approved.jsonl"
            audit_path = Path(tmpdir) / "ui_audit.jsonl"
            users_path = Path(tmpdir) / "ui_users.json"

            provision_user_to_file(users_path, "ui_lec", "LecPass!123", Role.LECTURER)
            provision_user_to_file(users_path, "ui_stu", "StuPass!123", Role.STUDENT)

            with patch.dict(
                os.environ,
                {
                    "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                    "NEXAQUERY_AUTH_REQUIRED": "true",
                    "NEXAQUERY_SESSION_SECRET": secrets.token_urlsafe(36),
                    "NEXAQUERY_FEEDBACK_PATH": str(fb_path),
                    "NEXAQUERY_APPROVED_EXAMPLES_PATH": str(app_path),
                    "NEXAQUERY_AUDIT_LOG_PATH": str(audit_path),
                    "NEXAQUERY_AUTH_USERS_FILE": str(users_path),
                },
            ):
                reset_auth_service_for_tests()
                svc = get_auth_service()
                stu_tok = svc.authenticate("ui_stu", "StuPass!123")
                rec = feedback.save_feedback(
                    "s",
                    "What is the hourly price of t3.micro?",
                    "t3.micro costs $0.0104 USD hourly.",
                    "DATABASE",
                    "helpful",
                    log_path=fb_path,
                    auth_token=stu_tok,
                    auth_service=svc,
                )

                added_st = str(STREAMLIT_DIR) not in sys.path
                if added_st:
                    sys.path.insert(0, str(STREAMLIT_DIR))
                try:
                    from streamlit.testing.v1 import AppTest

                    # 1. Student submits a query -> sees Verification Verdict & Semantic NLI: NOT VERIFIED,
                    #    and CANNOT see reviewer buttons!
                    at_stu = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_stu.run()
                    at_stu.text_input("login_username").set_value("ui_stu").run()
                    at_stu.text_input("login_password").set_value("StuPass!123").run()
                    [b for b in at_stu.button if b.key == "btn_signin"][0].click().run()
                    self.assertEqual([b for b in at_stu.button if b.key == "btn_update_review"], [])
                    self.assertEqual([b for b in at_stu.button if b.key == "btn_promote_example"], [])

                    at_stu.text_input(key="input").set_value("What is the hourly price of t3.micro?").run()
                    chat_md = "\n".join(m.value for m in at_stu.markdown)
                    self.assertIn("Verification: `SUPPORTED`", chat_md)
                    self.assertIn("Citations: `valid`", chat_md)
                    self.assertIn("Semantic NLI: `NOT VERIFIED`", chat_md)

                    # 2. Lecturer signs in -> updates review status & promotes approved example via UI
                    at_lec = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_lec.run()
                    at_lec.text_input("login_username").set_value("ui_lec").run()
                    at_lec.text_input("login_password").set_value("LecPass!123").run()
                    [b for b in at_lec.button if b.key == "btn_signin"][0].click().run()
                    at_lec.selectbox("rev_status_select").set_value("reviewed_approved").run()
                    at_lec.text_input("rev_notes_input").set_value("Checked in SQLite").run()
                    [b for b in at_lec.button if b.key == "btn_update_review"][0].click().run()
                    [b for b in at_lec.button if b.key == "btn_promote_example"][0].click().run()

                    lec_tok = svc.authenticate("ui_lec", "LecPass!123")
                    updated_recs = feedback.load_feedback(fb_path, auth_token=lec_tok, auth_service=svc)
                    self.assertEqual(
                        next(r for r in updated_recs if r.feedback_id == rec.feedback_id).review_status,
                        "reviewed_approved",
                    )
                    promoted = feedback.load_approved_examples(app_path, auth_token=lec_tok, auth_service=svc)
                    self.assertEqual(len(promoted), 1)
                    self.assertEqual(promoted[0]["source_feedback_id"], rec.feedback_id)
                finally:
                    if added_st and str(STREAMLIT_DIR) in sys.path:
                        sys.path.remove(str(STREAMLIT_DIR))
                    reset_auth_service_for_tests()

    def test_invoke_lambda_mocked_verification_parity(self):
        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = MagicMock()
        boto3_mod.resource = MagicMock()
        with patch.dict(sys.modules, {"boto3": boto3_mod}):
            spec = importlib.util.spec_from_file_location(
                "t19_invoke_lambda", INVOKE_LAMBDA_DIR / "index.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)

            payload = {
                "execution_status": "success",
                "sql_query": "SELECT instance_name, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 1",
                "returned_information": "t3.micro in us-east-1 costs $0.0104 USD hourly on-demand.",
            }
            fake_traces = [
                {
                    "trace": {
                        "orchestrationTrace": {
                            "observation": {
                                "type": "ACTION_GROUP",
                                "actionGroupInvocationOutput": {"text": json.dumps(payload)},
                            }
                        }
                    }
                }
            ]
            with patch.dict(
                os.environ,
                {"NEXAQUERY_CLOUD_IDP_CONFIGURED": "true", "AWS_REGION": "us-east-1"},
            ), patch.object(
                mod,
                "_verify_cloud_request_identity",
                return_value=(True, "adm@example.com", ""),
            ), patch.object(
                mod, "invoke_agent", return_value={"completion": []}
            ):
                # Use mocked get_agent_response_with_evidence returning real extracted EvidenceItem
                real_items, real_summary = mod.extract_trace_observations(fake_traces)
                with patch.object(
                    mod,
                    "get_agent_response_with_evidence",
                    return_value=(
                        "t3.micro in us-east-1 costs $0.0104 USD hourly on-demand.",
                        "LOCAL_SQLITE",
                        real_items,
                        real_summary,
                    ),
                ):
                    out = mod.lambda_handler(
                        {
                            "body": {
                                "query": "What is the hourly price of t3.micro?",
                                "session_id": "t19-sess",
                            },
                        },
                        None,
                    )
            self.assertIn("verification", out["grounding"])
            ver = out["grounding"]["verification"]
            self.assertEqual(ver["verdict"], "SUPPORTED")
            self.assertTrue(ver["citation_valid"])
            self.assertFalse(ver["semantic_verification_performed"])
            self.assertTrue(out["grounding"]["references_verified"])


if __name__ == "__main__":
    unittest.main()
