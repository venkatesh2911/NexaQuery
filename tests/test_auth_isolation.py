"""
Task 15 Identity, Authentication, RBAC, and Session Isolation tests.

Uses isolated synthetic test identities only.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import secrets
import sys
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
STREAMLIT_DIR = ROOT_DIR / "code" / "streamlit-app"

if str(LOCAL_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_RUNTIME_DIR))

from auth import (  # noqa: E402
    AuthConfigError,
    AuthenticationError,
    AuthorizationError,
    AuthService,
    MAX_PASSWORD_LENGTH,
    Permission,
    Role,
    SecurityMode,
    get_security_mode,
    hash_password,
    is_auth_required,
    provision_user_to_file,
    reset_auth_service_for_tests,
    verify_password,
)
from local_engine import get_local_health_status, process_local_query  # noqa: E402

_fb_spec = importlib.util.spec_from_file_location(
    "streamlit_feedback_auth_test", STREAMLIT_DIR / "feedback.py"
)
feedback = importlib.util.module_from_spec(_fb_spec)
assert _fb_spec and _fb_spec.loader
sys.modules["streamlit_feedback_auth_test"] = feedback
_fb_spec.loader.exec_module(feedback)  # noqa: E402

TEST_SECRET = secrets.token_urlsafe(36).encode("utf-8")


class TestTask15AuthAndRBAC(unittest.TestCase):
    """Authentication, password hashing, session lifecycle, and boundary RBAC."""

    def _build_service(self, ttl: int = 3600) -> tuple[AuthService, dict[str, str]]:
        svc = AuthService(session_secret=TEST_SECRET, session_ttl_seconds=ttl)
        # Bootstrap synthetic admin only in isolated test fixture
        admin_rec = svc.register_user("syn_admin", "AdminPass!123", Role.ADMIN, bootstrap=True)
        self.assertTrue(admin_rec.password_hash.startswith("scrypt$"))
        self.assertNotIn("AdminPass!123", admin_rec.password_hash)

        admin_tok = svc.authenticate("syn_admin", "AdminPass!123")
        svc.register_user("syn_lecturer", "LectPass!123", Role.LECTURER, actor_token=admin_tok)
        svc.register_user("syn_student", "StudPass!123", Role.STUDENT, actor_token=admin_tok)

        return svc, {
            "admin": admin_tok,
            "lecturer": svc.authenticate("syn_lecturer", "LectPass!123"),
            "student": svc.authenticate("syn_student", "StudPass!123"),
        }

    def test_missing_or_short_session_secret_fails_safely(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(AuthConfigError):
                AuthService()
        with patch.dict(os.environ, {"NEXAQUERY_SESSION_SECRET": "too-short"}, clear=True):
            with self.assertRaises(AuthConfigError):
                AuthService()

    def test_unauthenticated_and_invalid_credentials_rejected(self):
        svc, _ = self._build_service()
        with self.assertRaises(AuthenticationError) as ctx:
            svc.authenticate("syn_student", "WrongPassword!")
        self.assertNotIn("WrongPassword!", str(ctx.exception))
        self.assertNotIn("StudPass!123", str(ctx.exception))

        with self.assertRaises(AuthenticationError):
            process_local_query("What is t3.micro?", auth_token=None, auth_service=svc)

        with self.assertRaises(AuthenticationError):
            process_local_query("What is t3.micro?", auth_token="forged.token", auth_service=svc)

    def test_session_expiry_and_logout_invalidate_access(self):
        svc, tokens = self._build_service(ttl=10)
        # Logout invalidates immediately
        svc.logout(tokens["student"])
        with self.assertRaises(AuthenticationError):
            svc.validate_session(tokens["student"])
        with self.assertRaises(AuthenticationError):
            process_local_query("What is t3.micro?", auth_token=tokens["student"], auth_service=svc)

        # Expired session rejected
        with patch("auth.time.time", side_effect=[1000.0, 1020.0]):
            tok_exp = svc.authenticate("syn_lecturer", "LectPass!123")
            with self.assertRaises(AuthenticationError):
                svc.validate_session(tok_exp)

    def test_rbac_enforced_at_execution_boundaries(self):
        svc, tokens = self._build_service()

        # Student can query and submit feedback
        res = process_local_query(
            "What is the hourly price of t3.micro?",
            auth_token=tokens["student"],
            auth_service=svc,
        )
        self.assertIn("t3.micro", res["answer"])

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "rbac_fb.jsonl"
            rec = feedback.save_feedback(
                session_id="spoofed-ignored",
                question="What is t3.micro?",
                answer="0.0104",
                route="DATABASE",
                rating="helpful",
                log_path=log_path,
                auth_token=tokens["student"],
                auth_service=svc,
            )
            # Server bound session_id to authenticated user, not spoofed caller string
            self.assertTrue(rec.session_id.startswith("syn_student:"))

            # Student CANNOT review feedback or view diagnostics or administer users
            with self.assertRaises(AuthorizationError):
                feedback.update_review_status(
                    rec.feedback_id,
                    "reviewed_approved",
                    log_path=log_path,
                    auth_token=tokens["student"],
                    auth_service=svc,
                )
            with self.assertRaises(AuthorizationError):
                get_local_health_status(auth_token=tokens["student"], auth_service=svc)
            with self.assertRaises(AuthorizationError):
                svc.register_user("rogue", "RoguePass!1", Role.ADMIN, actor_token=tokens["student"])

            # Lecturer CAN review feedback & view diagnostics, CANNOT administer users
            self.assertTrue(
                feedback.update_review_status(
                    rec.feedback_id,
                    "reviewed_approved",
                    log_path=log_path,
                    auth_token=tokens["lecturer"],
                    auth_service=svc,
                )
            )
            health = get_local_health_status(auth_token=tokens["lecturer"], auth_service=svc)
            self.assertEqual(health["status"], "ready")
            with self.assertRaises(AuthorizationError):
                svc.register_user("rogue2", "RoguePass!1", Role.ADMIN, actor_token=tokens["lecturer"])

            # Admin CAN administer users
            new_u = svc.register_user("syn_student2", "Stud2Pass!123", Role.STUDENT, actor_token=tokens["admin"])
            self.assertEqual(new_u.role, Role.STUDENT)

    def test_concurrent_authenticated_requests_preserve_identity_isolation(self):
        svc, tokens = self._build_service()

        def _call(idx: int):
            tok = tokens["student"] if idx % 2 == 0 else tokens["lecturer"]
            with tempfile.TemporaryDirectory() as td:
                lp = Path(td) / "c.jsonl"
                rec = feedback.save_feedback(
                    session_id=f"attempt-spoof-{idx}",
                    question=f"q-{idx}",
                    answer="a",
                    route="DATABASE",
                    rating="helpful",
                    log_path=lp,
                    auth_token=tok,
                    auth_service=svc,
                )
                return idx, rec.session_id

        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(_call, range(12)))

        for idx, bound_sid in outcomes:
            expected_prefix = "syn_student:" if idx % 2 == 0 else "syn_lecturer:"
            self.assertTrue(bound_sid.startswith(expected_prefix))

    def test_streamlit_auth_gate_and_tampered_session_state_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            users_file = tmp / "users.json"
            from auth import hash_password
            import json

            users_file.write_text(
                json.dumps(
                    [
                        {
                            "username": "syn_stu",
                            "password_hash": hash_password("StudUiPass!123"),
                            "role": "student",
                            "active": True,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            reset_auth_service_for_tests()
            env = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_SESSION_SECRET": TEST_SECRET.decode("utf-8"),
                "NEXAQUERY_AUTH_USERS_FILE": str(users_file),
                "NEXAQUERY_FEEDBACK_PATH": str(tmp / "ui_fb.jsonl"),
            }
            try:
                with (
                    patch.dict(os.environ, env),
                    patch.object(sys, "path", [str(STREAMLIT_DIR), *sys.path]),
                ):
                    at1 = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                    at1.run()
                    # Unauthenticated session sees Sign In button and has no auth_token
                    self.assertTrue(any(b.label == "Sign In" for b in at1.button))
                    self.assertNotIn("auth_token", at1.session_state)

                    # Sign in as student
                    at1.text_input[0].input("syn_stu")
                    at1.text_input[1].input("StudUiPass!123")
                    at1.button[-1].click().run()
                    at1.run()
                    self.assertIn("auth_token", at1.session_state)
                    self.assertTrue(
                        any("Signed in as `syn_stu`" in c.value for c in at1.caption)
                    )

                    # Independent second session remains unauthenticated
                    at2 = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                    at2.run()
                    self.assertNotIn("auth_token", at2.session_state)
                    self.assertTrue(any(b.label == "Sign In" for b in at2.button))

                    # Even if student tampers with session_state["_auth_session"], backend RBAC still rejects lecturer actions
                    at1.session_state["_auth_session"] = "tampered"
                    with self.assertRaises(AuthorizationError):
                        get_local_health_status(auth_token=at1.session_state["auth_token"])
            finally:
                reset_auth_service_for_tests()


class TestTask151HardeningClosure(unittest.TestCase):
    """Task 15.1: security modes, lockout, weak secrets, provisioning, and full RBAC matrix."""

    def test_security_modes_and_fail_closed_config(self):
        with patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "LOCAL"}, clear=True):
            self.assertEqual(get_security_mode(), SecurityMode.DEVELOPMENT_DEMO)
            self.assertFalse(is_auth_required())

        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "LOCAL", "NEXAQUERY_AUTH_REQUIRED": "true"},
            clear=True,
        ):
            self.assertEqual(get_security_mode(), SecurityMode.PROTECTED_LOCAL)
            self.assertTrue(is_auth_required())

        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "AWS", "NEXAQUERY_AUTH_REQUIRED": "true"},
            clear=True,
        ):
            self.assertEqual(get_security_mode(), SecurityMode.CLOUD_FAIL_CLOSED)

        with patch.dict(os.environ, {"NEXAQUERY_AUTH_REQUIRED": "maybe"}, clear=True):
            with self.assertRaises(AuthConfigError):
                is_auth_required()

    def test_weak_secrets_and_multi_worker_rejected(self):
        with self.assertRaises(AuthConfigError):
            AuthService(session_secret=b"changeme-placeholder-secret-0123456789")
        with self.assertRaises(AuthConfigError):
            AuthService(session_secret=b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        with patch.dict(os.environ, {"NEXAQUERY_WORKERS": "4"}, clear=True):
            with self.assertRaises(AuthConfigError):
                AuthService(session_secret=TEST_SECRET)

    def test_password_limits_malformed_hashes_and_lockout(self):
        with self.assertRaises(ValueError):
            hash_password("short")
        with self.assertRaises(ValueError):
            hash_password("x" * (MAX_PASSWORD_LENGTH + 1))

        valid_hash = hash_password("GoodPass!123")
        self.assertFalse(verify_password("GoodPass!123", "malformed"))
        self.assertFalse(verify_password("GoodPass!123", "scrypt$16384$8$1$00$00"))
        self.assertFalse(verify_password("GoodPass!123", valid_hash[:-4] + "0000"))

        svc = AuthService(session_secret=TEST_SECRET)
        svc.register_user("syn_user", "GoodPass!123", Role.STUDENT, bootstrap=True)

        # Unknown user vs wrong password produce indistinguishable error
        with self.assertRaises(AuthenticationError) as e_unknown:
            svc.authenticate("no_such_user", "BadPass!123")
        with self.assertRaises(AuthenticationError) as e_wrong:
            svc.authenticate("syn_user", "BadPass!123")
        self.assertEqual(str(e_unknown.exception), str(e_wrong.exception))

        # 5 failed attempts trigger bounded lockout
        for _ in range(4):
            with self.assertRaises(AuthenticationError):
                svc.authenticate("syn_user", "BadPass!123")
        with self.assertRaises(AuthenticationError) as e_locked:
            svc.authenticate("syn_user", "GoodPass!123")
        self.assertIn("rate-limited", str(e_locked.exception).lower())

    def test_first_admin_provisioning_and_corrupt_user_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            uf = tmp / "users.json"
            rec = provision_user_to_file(uf, "syn_first_admin", "FirstAdmin!123", Role.ADMIN)
            self.assertEqual(rec.role, Role.ADMIN)
            with self.assertRaises(ValueError):
                provision_user_to_file(uf, "syn_first_admin", "Another!123", Role.ADMIN)

            svc = AuthService(session_secret=TEST_SECRET, users_file=uf)
            tok = svc.authenticate("syn_first_admin", "FirstAdmin!123")
            self.assertEqual(svc.validate_session(tok).role, Role.ADMIN)

            # Corrupt / duplicate / missing user files rejected
            corrupt = tmp / "corrupt.json"
            corrupt.write_text("{bad json", encoding="utf-8")
            with self.assertRaises(AuthConfigError):
                AuthService(session_secret=TEST_SECRET, users_file=corrupt)

            dup = tmp / "dup.json"
            dup.write_text(
                '[{"username":"u1","password_hash":"' + rec.password_hash + '","role":"student"},'
                '{"username":"u1","password_hash":"' + rec.password_hash + '","role":"admin"}]',
                encoding="utf-8",
            )
            with self.assertRaises(AuthConfigError):
                AuthService(session_secret=TEST_SECRET, users_file=dup)

            with self.assertRaises(AuthConfigError):
                AuthService(session_secret=TEST_SECRET, users_file=tmp / "missing.json")

    def test_complete_rbac_matrix_for_feedback_read_eval_and_aws_fail_closed(self):
        svc = AuthService(session_secret=TEST_SECRET)
        svc.register_user("syn_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
        adm_tok = svc.authenticate("syn_adm", "AdmPass!123")
        svc.register_user("syn_lec", "LecPass!123", Role.LECTURER, actor_token=adm_tok)
        svc.register_user("syn_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
        lec_tok = svc.authenticate("syn_lec", "LecPass!123")
        stu_tok = svc.authenticate("syn_stu", "StuPass!123")

        with tempfile.TemporaryDirectory() as tmpdir:
            lp = Path(tmpdir) / "fb.jsonl"
            feedback.save_feedback(
                "s", "q", "a", "DATABASE", "helpful", log_path=lp, auth_token=stu_tok, auth_service=svc
            )
            # Student cannot read/summarize feedback or run evaluation
            with self.assertRaises(AuthorizationError):
                feedback.summarize_feedback(log_path=lp, auth_token=stu_tok, auth_service=svc)
            with self.assertRaises(AuthorizationError):
                feedback.load_feedback(log_path=lp, auth_token=stu_tok, auth_service=svc)

            eval_dir = str(ROOT_DIR / "evaluation")
            if eval_dir not in sys.path:
                sys.path.insert(0, eval_dir)
            from run_eval import run_evaluation

            with self.assertRaises(AuthorizationError):
                run_evaluation(auth_token=stu_tok, auth_service=svc)

            # Lecturer can summarize feedback & view eval
            self.assertEqual(
                feedback.summarize_feedback(log_path=lp, auth_token=lec_tok, auth_service=svc)["total"],
                1,
            )

        # Protected-mode Streamlit with missing secret fails closed (no anonymous fallback)
        reset_auth_service_for_tests()
        clean_st_env = {
            k: v
            for k, v in os.environ.items()
            if k != "NEXAQUERY_SESSION_SECRET" and not k.startswith("AWS_")
        }
        clean_st_env["NEXAQUERY_EXECUTION_MODE"] = "LOCAL"
        clean_st_env["NEXAQUERY_AUTH_REQUIRED"] = "true"
        try:
            with (
                patch.dict(os.environ, clean_st_env, clear=True),
                patch.object(sys, "path", [str(STREAMLIT_DIR), *sys.path]),
            ):
                at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                at.run()
                self.assertTrue(len(at.error) > 0)
                self.assertNotIn("auth_token", at.session_state)
        finally:
            reset_auth_service_for_tests()

        # AWS invoke-lambda fails closed when NEXAQUERY_AUTH_REQUIRED=true without IdP
        spec = importlib.util.spec_from_file_location(
            "invoke_lambda_151_test", ROOT_DIR / "code" / "lambdas" / "invoke-lambda" / "index.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        with patch.dict(
            os.environ,
            {"NEXAQUERY_AUTH_REQUIRED": "true", "NEXAQUERY_CLOUD_IDP_CONFIGURED": "false"},
            clear=True,
        ):
            spec.loader.exec_module(mod)
            out = mod.lambda_handler({"body": {"query": "What is t3.micro?"}}, None)
            self.assertIn("fail closed", out["answer"].lower())


class TestTask152CloudModeAndCompleteRBAC(unittest.TestCase):
    """Task 15.2: 7-row cloud security table, 3x7 RBAC matrix, concurrent provisioning, and secret rotation."""

    def test_seven_row_security_mode_table(self):
        # 1. LOCAL + explicit demo -> DEVELOPMENT_DEMO
        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "LOCAL", "NEXAQUERY_AUTH_REQUIRED": "false"},
            clear=True,
        ):
            self.assertEqual(get_security_mode(), SecurityMode.DEVELOPMENT_DEMO)

        # 2. LOCAL + protected -> PROTECTED_LOCAL
        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "LOCAL", "NEXAQUERY_AUTH_REQUIRED": "true"},
            clear=True,
        ):
            self.assertEqual(get_security_mode(), SecurityMode.PROTECTED_LOCAL)

        # 3. LOCAL + invalid auth config -> AuthConfigError (fail closed)
        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "LOCAL", "NEXAQUERY_AUTH_REQUIRED": "invalid"},
            clear=True,
        ):
            with self.assertRaises(AuthConfigError):
                get_security_mode()

        # 4. AWS + valid approved IdP -> CLOUD_PROTECTED
        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_EXECUTION_MODE": "AWS",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_CLOUD_IDP_CONFIGURED": "true",
            },
            clear=True,
        ):
            self.assertEqual(get_security_mode(), SecurityMode.CLOUD_PROTECTED)

        # 5. AWS + missing IdP -> CLOUD_FAIL_CLOSED
        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "AWS", "NEXAQUERY_AUTH_REQUIRED": "true"},
            clear=True,
        ):
            self.assertEqual(get_security_mode(), SecurityMode.CLOUD_FAIL_CLOSED)

        # 6. AWS + missing authentication flag -> CLOUD_FAIL_CLOSED (never anonymous)
        with patch.dict(os.environ, {"NEXAQUERY_EXECUTION_MODE": "AWS"}, clear=True):
            self.assertEqual(get_security_mode(), SecurityMode.CLOUD_FAIL_CLOSED)

        # 7. AWS + invalid authentication flag -> AuthConfigError (fail closed)
        with patch.dict(
            os.environ,
            {"NEXAQUERY_EXECUTION_MODE": "AWS", "NEXAQUERY_AUTH_REQUIRED": "invalid"},
            clear=True,
        ):
            with self.assertRaises(AuthConfigError):
                get_security_mode()

        # Verify AppTest in AWS mode without IdP/auth flag fails closed (no chat_input)
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("AWS_") and k not in ("NEXAQUERY_AUTH_REQUIRED", "NEXAQUERY_CLOUD_IDP_CONFIGURED")
        }
        clean_env["NEXAQUERY_EXECUTION_MODE"] = "AWS"
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.object(sys, "path", [str(STREAMLIT_DIR), *sys.path]),
        ):
            at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
            at.run()
            self.assertTrue(any("Failing closed" in e.value for e in at.error))

    def test_complete_3_roles_by_7_permissions_matrix(self):
        svc = AuthService(session_secret=TEST_SECRET)
        svc.register_user("m_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
        adm_tok = svc.authenticate("m_adm", "AdmPass!123")
        svc.register_user("m_lec", "LecPass!123", Role.LECTURER, actor_token=adm_tok)
        svc.register_user("m_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
        tokens = {
            Role.STUDENT: svc.authenticate("m_stu", "StuPass!123"),
            Role.LECTURER: svc.authenticate("m_lec", "LecPass!123"),
            Role.ADMIN: adm_tok,
        }
        expected = {
            Role.STUDENT: {
                Permission.QUERY_SUBMIT: True,
                Permission.DATA_ACCESS: True,
                Permission.FEEDBACK_SUBMIT: True,
                Permission.EVAL_VIEW: False,
                Permission.FEEDBACK_REVIEW: False,
                Permission.DIAGNOSTICS_VIEW: False,
                Permission.USER_ADMIN: False,
            },
            Role.LECTURER: {
                Permission.QUERY_SUBMIT: True,
                Permission.DATA_ACCESS: True,
                Permission.FEEDBACK_SUBMIT: True,
                Permission.EVAL_VIEW: True,
                Permission.FEEDBACK_REVIEW: True,
                Permission.DIAGNOSTICS_VIEW: True,
                Permission.USER_ADMIN: False,
            },
            Role.ADMIN: {p: True for p in Permission},
        }
        for role, perm_map in expected.items():
            for perm, allowed in perm_map.items():
                with self.subTest(role=role.value, permission=perm.value):
                    if allowed:
                        sess = svc.authorize(tokens[role], perm)
                        self.assertEqual(sess.role, role)
                    else:
                        with self.assertRaises(AuthorizationError):
                            svc.authorize(tokens[role], perm)

    def test_concurrent_user_file_provisioning_and_secret_rotation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            uf = Path(tmpdir) / "concurrent_users.json"

            def _prov(i: int):
                return provision_user_to_file(
                    uf, f"syn_u_{i}", f"UserPass!{i:03d}", Role.STUDENT
                )

            with ThreadPoolExecutor(max_workers=6) as pool:
                recs = list(pool.map(_prov, range(10)))
            self.assertEqual(len(recs), 10)
            self.assertEqual(list(Path(tmpdir).glob("*.tmp.*")), [])

            svc1 = AuthService(session_secret=TEST_SECRET, users_file=uf)
            tok1 = svc1.authenticate("syn_u_0", "UserPass!000")

            # Simulated process restart / secret rotation invalidates old token
            rotated_secret = secrets.token_urlsafe(36).encode("utf-8")
            svc2 = AuthService(session_secret=rotated_secret, users_file=uf)
            with self.assertRaises(AuthenticationError):
                svc2.validate_session(tok1)
            # Re-authentication with rotated secret succeeds
            tok2 = svc2.authenticate("syn_u_0", "UserPass!000")
            self.assertEqual(svc2.validate_session(tok2).username, "syn_u_0")


class TestTask1521CloudClosureAndUserAdminRBAC(unittest.TestCase):
    """Task 15.2.1: lambda_handler/app fail-closed cloud checks, update_user_role RBAC, and concurrency."""

    def test_lambda_handler_fails_closed_for_missing_false_invalid_and_unverified_idp(self):
        spec = importlib.util.spec_from_file_location(
            "invoke_lambda_1521_test", ROOT_DIR / "code" / "lambdas" / "invoke-lambda" / "index.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader

        cases = (
            {},
            {"NEXAQUERY_AUTH_REQUIRED": "false"},
            {"NEXAQUERY_AUTH_REQUIRED": "invalid"},
            {"NEXAQUERY_AUTH_REQUIRED": "true"},
            {"NEXAQUERY_AUTH_REQUIRED": "true", "NEXAQUERY_CLOUD_IDP_CONFIGURED": "false"},
            {"NEXAQUERY_AUTH_REQUIRED": "true", "NEXAQUERY_CLOUD_IDP_CONFIGURED": "true"},
        )
        for env_cfg in cases:
            with self.subTest(env_cfg=env_cfg):
                with patch.dict(os.environ, env_cfg, clear=True):
                    spec.loader.exec_module(mod)
                    with patch.object(
                        mod,
                        "classify_query",
                        side_effect=AssertionError("classify_query must not run before auth passes"),
                    ):
                        out = mod.lambda_handler({"body": {"query": "What is t3.micro?"}}, None)
                self.assertIn("fail closed", out["answer"].lower())
                self.assertIsNone(out["route"])

    def test_app_cloud_protected_without_real_idp_still_fails_closed(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("AWS_")
        }
        clean_env["NEXAQUERY_EXECUTION_MODE"] = "AWS"
        clean_env["NEXAQUERY_AUTH_REQUIRED"] = "true"
        clean_env["NEXAQUERY_CLOUD_IDP_CONFIGURED"] = "true"
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.object(sys, "path", [str(STREAMLIT_DIR), *sys.path]),
        ):
            at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
            at.run()
            self.assertTrue(any("not implemented" in e.value.lower() for e in at.error))

    def test_update_user_role_rbac_and_invalid_sessions(self):
        svc = AuthService(session_secret=TEST_SECRET, session_ttl_seconds=10)
        svc.register_user("ua_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
        adm_tok = svc.authenticate("ua_adm", "AdmPass!123")
        svc.register_user("ua_lec", "LecPass!123", Role.LECTURER, actor_token=adm_tok)
        svc.register_user("ua_stu", "StuPass!123", Role.STUDENT, actor_token=adm_tok)
        lec_tok = svc.authenticate("ua_lec", "LecPass!123")
        stu_tok = svc.authenticate("ua_stu", "StuPass!123")

        # Student & Lecturer cannot update roles; target role stays STUDENT
        with self.assertRaises(AuthorizationError):
            svc.update_user_role("ua_stu", Role.ADMIN, actor_token=stu_tok)
        with self.assertRaises(AuthorizationError):
            svc.update_user_role("ua_stu", Role.ADMIN, actor_token=lec_tok)
        self.assertEqual(svc.validate_session(stu_tok).role, Role.STUDENT)

        # Missing, tampered, revoked, and expired sessions cannot update roles
        with self.assertRaises(AuthenticationError):
            svc.update_user_role("ua_stu", Role.LECTURER, actor_token=None)
        with self.assertRaises(AuthenticationError):
            svc.update_user_role("ua_stu", Role.LECTURER, actor_token="forged.sig")

        temp_adm = svc.authenticate("ua_adm", "AdmPass!123")
        svc.logout(temp_adm)
        with self.assertRaises(AuthenticationError):
            svc.update_user_role("ua_stu", Role.LECTURER, actor_token=temp_adm)

        with patch("auth.time.time", side_effect=[1000.0, 1020.0]):
            exp_adm = svc.authenticate("ua_adm", "AdmPass!123")
            with self.assertRaises(AuthenticationError):
                svc.update_user_role("ua_stu", Role.LECTURER, actor_token=exp_adm)

        # Invalid role name rejected
        with self.assertRaises(ValueError):
            svc.update_user_role("ua_stu", "superadmin", actor_token=adm_tok)  # type: ignore[arg-type]

        # Admin CAN update role, and existing target sessions are revoked
        updated = svc.update_user_role("ua_stu", Role.LECTURER, actor_token=adm_tok)
        self.assertEqual(updated.role, Role.LECTURER)
        with self.assertRaises(AuthenticationError):
            svc.validate_session(stu_tok)

    def test_concurrent_role_updates_and_failed_provision_cleanup(self):
        svc = AuthService(session_secret=TEST_SECRET)
        svc.register_user("ca_adm", "AdmPass!123", Role.ADMIN, bootstrap=True)
        adm_tok = svc.authenticate("ca_adm", "AdmPass!123")
        for i in range(6):
            svc.register_user(f"ca_u_{i}", f"PassWord!{i:02d}", Role.STUDENT, actor_token=adm_tok)

        def _promote(i: int):
            return svc.update_user_role(f"ca_u_{i}", Role.LECTURER, actor_token=adm_tok)

        with ThreadPoolExecutor(max_workers=4) as pool:
            res = list(pool.map(_promote, range(6)))
        self.assertTrue(all(r.role == Role.LECTURER for r in res))

        # Failed atomic replace during provision_user_to_file cleans up temp files
        with tempfile.TemporaryDirectory() as tmpdir:
            uf = Path(tmpdir) / "users.json"
            with patch("auth.os.replace", side_effect=PermissionError("disk locked")):
                with self.assertRaises(PermissionError):
                    provision_user_to_file(uf, "ca_fail", "FailPass!123", Role.STUDENT)
            self.assertFalse(uf.exists())
            self.assertEqual(list(Path(tmpdir).glob("*.tmp.*")), [])

    def test_ace03_persisted_auth_recovery_edge_cases_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            uf = Path(tmpdir) / "users.json"
            provision_user_to_file(uf, "rec_stu", "StuPass!123", Role.STUDENT)
            svc = AuthService(session_secret=TEST_SECRET, users_file=uf)
            incident = {
                "incident_type": "auth_consistency",
                "operation": "auth.update_user_role.rollback",
                "target_ref": "rec_stu",
                "expected_state": {"expected_role": "student"},
            }
            self.assertTrue(svc.verify_auth_recovery_incident(incident))

            # Malformed JSON -> fail closed
            uf.write_text("{not valid json", encoding="utf-8")
            self.assertFalse(svc.verify_auth_recovery_incident(incident))

            # Wrong schema (dict instead of list) -> fail closed
            uf.write_text('{"username": "rec_stu"}', encoding="utf-8")
            self.assertFalse(svc.verify_auth_recovery_incident(incident))

            # Invalid UTF-8 bytes -> fail closed
            uf.write_bytes(b"\xff\xfe\xfd")
            self.assertFalse(svc.verify_auth_recovery_incident(incident))

            # Missing users file -> fail closed
            uf.unlink()
            self.assertFalse(svc.verify_auth_recovery_incident(incident))

            # Unreadable users file (OSError) -> fail closed
            provision_user_to_file(uf, "rec_stu", "StuPass!123", Role.STUDENT)
            with patch.object(Path, "read_text", side_effect=OSError("permission denied")):
                self.assertFalse(svc.verify_auth_recovery_incident(incident))

    def test_ace03_provisioning_workflow_and_protected_local_access_control(self):
        from auth import get_auth_service
        import provision_local_auth as prov
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            uf = tmp / ".auth_users.json"
            sf = tmp / ".session_secret"
            fb = tmp / "fb.jsonl"

            # Mismatched passwords rejected without writing files
            with self.assertRaises(ValueError):
                prov.run_interactive_provisioning(
                    role="admin",
                    users_file=uf,
                    secret_file=sf,
                    input_fn=lambda _p: "ace_adm",
                    secret_input_fn=lambda prompt: "FirstPass!123" if "Confirm" not in prompt else "OtherPass!123",
                )
            self.assertFalse(uf.exists())

            # Provision admin + student via hidden input simulation (never plaintext stored)
            ephemeral_adm_pw = secrets.token_urlsafe(16)
            ephemeral_stu_pw = secrets.token_urlsafe(16)
            uname, rname = prov.run_interactive_provisioning(
                role="admin",
                users_file=uf,
                secret_file=sf,
                input_fn=lambda _p: "ace_adm",
                secret_input_fn=lambda _p: ephemeral_adm_pw,
            )
            self.assertEqual((uname, rname), ("ace_adm", "admin"))
            prov.run_interactive_provisioning(
                role="student",
                users_file=uf,
                secret_file=sf,
                input_fn=lambda _p: "ace_stu",
                secret_input_fn=lambda _p: ephemeral_stu_pw,
            )

            raw_users = uf.read_text(encoding="utf-8")
            self.assertNotIn(ephemeral_adm_pw, raw_users)
            self.assertIn("scrypt$", raw_users)
            loaded_secret = sf.read_text(encoding="utf-8").strip()
            self.assertGreaterEqual(len(loaded_secret.encode("utf-8")), 32)

            reset_auth_service_for_tests()
            env = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_SESSION_SECRET": loaded_secret,
                "NEXAQUERY_AUTH_USERS_FILE": str(uf),
                "NEXAQUERY_FEEDBACK_PATH": str(fb),
            }
            try:
                with (
                    patch.dict(os.environ, env),
                    patch.object(sys, "path", [str(STREAMLIT_DIR), *sys.path]),
                ):
                    # Unauthenticated user sees Sign In, cannot access chat/review/recovery
                    at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at.run()
                    self.assertTrue(any(b.key == "btn_signin" for b in at.button))
                    self.assertFalse(any(t.key == "input" for t in at.text_input))
                    self.assertFalse(any(b.key == "btn_run_recovery" for b in at.button))

                    # Incorrect password rejected
                    at.text_input("login_username").set_value("ace_stu").run()
                    at.text_input("login_password").set_value("WrongPassword!1").run()
                    [b for b in at.button if b.key == "btn_signin"][0].click().run()
                    self.assertTrue(any("Invalid" in e.value for e in at.error))
                    self.assertNotIn("auth_token", at.session_state)

                    # Student signs in -> chat works, review & recovery hidden
                    at.text_input("login_password").set_value(ephemeral_stu_pw).run()
                    [b for b in at.button if b.key == "btn_signin"][0].click().run()
                    self.assertIn("auth_token", at.session_state)
                    self.assertTrue(any(t.key == "input" for t in at.text_input))
                    self.assertFalse(any(b.key == "btn_run_recovery" for b in at.button))

                    # Separate session stays unauthenticated
                    at_other = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=15)
                    at_other.run()
                    self.assertNotIn("auth_token", at_other.session_state)
                    self.assertTrue(any(b.key == "btn_signin" for b in at_other.button))

                    # Logout invalidates session and returns to Sign In
                    stu_tok = at.session_state["auth_token"]
                    [b for b in at.button if b.key == "btn_logout"][0].click().run()
                    self.assertNotIn("auth_token", at.session_state)
                    self.assertTrue(any(b.key == "btn_signin" for b in at.button))
                    with self.assertRaises(AuthenticationError):
                        get_auth_service().validate_session(stu_tok)

                    # Admin signs in -> sees chat, recovery control, and review panel
                    at_adm = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at_adm.run()
                    at_adm.text_input("login_username").set_value("ace_adm").run()
                    at_adm.text_input("login_password").set_value(ephemeral_adm_pw).run()
                    [b for b in at_adm.button if b.key == "btn_signin"][0].click().run()
                    self.assertIn("auth_token", at_adm.session_state)
                    self.assertTrue(any(b.key == "btn_run_recovery" for b in at_adm.button))
                    self.assertTrue(
                        any("Human Review Summary" in exp.label for exp in at_adm.expander)
                    )
            finally:
                reset_auth_service_for_tests()

    def test_login_normalization_hot_reload_unknown_user_and_blank_ui(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            uf = tmp / "users.json"
            pw_admin = "DiagAdm!9988"
            pw_new = "DiagNew!7766"
            provision_user_to_file(uf, "diag_admin", pw_admin, Role.ADMIN)

            svc = AuthService(session_secret=TEST_SECRET, users_file=uf)

            # 1. Successful login with exact case, whitespace, and unique case-insensitive match
            tok_exact = svc.authenticate("diag_admin", pw_admin)
            self.assertEqual(svc.validate_session(tok_exact).username, "diag_admin")

            tok_ci = svc.authenticate("  Diag_Admin  ", pw_admin)
            sess_ci = svc.validate_session(tok_ci)
            self.assertEqual(sess_ci.username, "diag_admin")
            self.assertEqual(sess_ci.role, Role.ADMIN)

            # 2. Incorrect password rejected cleanly without exposing credentials
            with self.assertRaises(AuthenticationError) as ctx_bad_pw:
                svc.authenticate("diag_admin", "WrongPass!000")
            self.assertIn("Invalid username or password", str(ctx_bad_pw.exception))
            self.assertNotIn(pw_admin, str(ctx_bad_pw.exception))

            # 3. Unknown user rejected cleanly and never authenticates
            with self.assertRaises(AuthenticationError):
                svc.authenticate("unknown_ghost_user", pw_admin)

            # 4. Hot reload detects newly provisioned user without restarting AuthService
            provision_user_to_file(uf, "diag_new_stu", pw_new, Role.STUDENT)
            tok_new = svc.authenticate("diag_new_stu", pw_new)
            self.assertEqual(svc.validate_session(tok_new).role, Role.STUDENT)

            # 5. Streamlit UI warns cleanly on blank credentials without triggering lockout
            env = {
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "true",
                "NEXAQUERY_SESSION_SECRET": TEST_SECRET.decode("utf-8"),
                "NEXAQUERY_AUTH_USERS_FILE": str(uf),
                "NEXAQUERY_WORKSPACE_DB_PATH": str(tmp / "ws.db"),
            }
            reset_auth_service_for_tests()
            try:
                with patch.dict(os.environ, env):
                    at = AppTest.from_file(str(STREAMLIT_DIR / "app.py"), default_timeout=20)
                    at.run()
                    at.text_input("login_username").set_value("   ").run()
                    [b for b in at.button if b.key == "btn_signin"][0].click().run()
                    self.assertTrue(any("enter both" in w.value.lower() for w in at.warning))
                    self.assertNotIn("auth_token", at.session_state)

                    # Valid login still succeeds afterward
                    at.text_input("login_username").set_value("Diag_Admin").run()
                    at.text_input("login_password").set_value(pw_admin).run()
                    [b for b in at.button if b.key == "btn_signin"][0].click().run()
                    self.assertIn("auth_token", at.session_state)
            finally:
                reset_auth_service_for_tests()


if __name__ == "__main__":
    unittest.main()
