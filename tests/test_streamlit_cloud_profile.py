import importlib.metadata as md
import os
from pathlib import Path
import re
import secrets
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code" / "local_runtime"))

from auth import AuthError, AuthService, Role, reset_auth_service_for_tests  # noqa: E402
from cloud_profile import (  # noqa: E402
    apply_streamlit_secrets_to_env,
    resolve_native_streamlit_user_role,
    validate_native_auth_config,
    validate_neon_postgres_dsn,
    validate_streamlit_cloud_config,
)
from local_engine import process_local_query  # noqa: E402
from oidc_auth import OIDCAuthorizationError  # noqa: E402


class _FakeStUser(dict):
    def __init__(self, is_logged_in: bool, claims: dict | None = None) -> None:
        super().__init__(claims or {})
        self.is_logged_in = is_logged_in


class TestStreamlitCloudDeploymentProfile(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = dict(os.environ)
        reset_auth_service_for_tests()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)
        reset_auth_service_for_tests()

    def _valid_secrets(self) -> dict:
        return {
            "NEXAQUERY_DEPLOYMENT_PROFILE": "streamlit_cloud",
            "NEXAQUERY_EXECUTION_MODE": "LOCAL",
            "NEXAQUERY_SESSION_SECRET": secrets.token_urlsafe(48),
            "NEXAQUERY_DATABASE_URL": "postgresql://u:p@ep-real-123.us-east-2.aws.neon.tech/neondb?sslmode=require",
            "NEXAQUERY_PERSISTENCE_BACKEND": "postgres",
            "NEXAQUERY_REQUIRE_SHARED_PERSISTENCE": "true",
            "auth": {
                "redirect_uri": "https://nexaquery.streamlit.app/oauth2callback",
                "cookie_secret": secrets.token_urlsafe(32),
                "client_id": "auth0-real-client-id",
                "client_secret": "auth0-real-client-secret",
                "server_metadata_url": "https://nexaquery.us.auth0.com/.well-known/openid-configuration",
            },
        }

    def test_01_single_app_requirements_includes_authlib_and_no_heavy_ml(self) -> None:
        app_reqs_path = ROOT / "code" / "streamlit-app" / "requirements.txt"
        self.assertTrue(app_reqs_path.is_file())
        self.assertFalse((ROOT / "deploy" / "streamlit_cloud" / "requirements.txt").exists())

        lines = [
            l.strip()
            for l in app_reqs_path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        joined = "\n".join(lines).lower()
        self.assertIn("authlib==", joined)
        self.assertIn("streamlit==", joined)
        self.assertIn("pillow==", joined)
        self.assertIn("psycopg[binary]==", joined)
        for line in lines:
            pkg, ver = line.split("==", 1)
            self.assertEqual(md.version(pkg.split("[", 1)[0]), ver)
        for forbidden in ("aws-cdk", "onnxruntime", "torch", "transformers"):
            self.assertNotIn(forbidden, joined)

    def test_02_independent_auth0_and_neon_validation_and_example_placeholders(self) -> None:
        sec = self._valid_secrets()
        ok_auth, _ = validate_native_auth_config(sec)
        self.assertTrue(ok_auth)

        # Missing [auth] fails safely
        no_auth = {k: v for k, v in sec.items() if k != "auth"}
        bad_auth, msg = validate_native_auth_config(no_auth)
        self.assertFalse(bad_auth)
        self.assertIn("[auth]", msg)

        # Redirect URI must use /oauth2callback and HTTPS
        bad_redir = {**sec, "auth": {**sec["auth"], "redirect_uri": "https://nexaquery.streamlit.app/cb"}}
        ok_r, _ = validate_native_auth_config(bad_redir)
        self.assertFalse(ok_r)

        # Neon requires TLS
        self.assertTrue(validate_neon_postgres_dsn(sec["NEXAQUERY_DATABASE_URL"])[0])
        self.assertFalse(validate_neon_postgres_dsn("postgresql://u:p@ep-real-123.neon.tech/db")[0])
        self.assertFalse(validate_neon_postgres_dsn("postgresql://u:p@ep-real-123.neon.tech/db?sslmode=disable")[0])

        # secrets.toml.example contains placeholders only (with real public callback URL)
        ex_text = (ROOT / ".streamlit" / "secrets.toml.example").read_text(encoding="utf-8")
        self.assertIn("REPLACE_WITH", ex_text)
        self.assertIn("nexaquery-heitkpggbushmk9ezpypq4.streamlit.app/oauth2callback", ex_text)
        self.assertIn("@cf/meta/llama-3.2-3b-instruct", ex_text)

    def test_03_apptest_missing_cloud_config_and_unreachable_neon_fail_closed(self) -> None:
        os.environ["NEXAQUERY_DEPLOYMENT_PROFILE"] = "streamlit_cloud"
        os.environ["NEXAQUERY_EXECUTION_MODE"] = "LOCAL"
        os.environ.pop("NEXAQUERY_SESSION_SECRET", None)
        os.environ.pop("NEXAQUERY_DATABASE_URL", None)

        at = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
        at.run(timeout=20)
        self.assertTrue(any("failing closed" in e.value.lower() for e in at.error))
        self.assertEqual(len(at.chat_input), 0)

        # Valid config shape but unreachable Neon DB must NOT fall back to memory-only
        sec = self._valid_secrets()
        sec["NEXAQUERY_DATABASE_URL"] = "postgresql://u:p@127.0.0.1:15998/neondb?sslmode=require"
        apply_streamlit_secrets_to_env(sec)
        ok_cfg, _ = validate_streamlit_cloud_config(sec)
        self.assertTrue(ok_cfg)

        with patch("streamlit.secrets", sec):
            at2 = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at2.run(timeout=20)
        self.assertTrue(any("unavailable" in e.value.lower() or "failing closed" in e.value.lower() for e in at2.error))
        self.assertEqual(len(at2.chat_input), 0)

    def test_04_native_oidc_rbac_default_deny_and_logout_invalidation(self) -> None:
        # Explicit namespaced role claim mapped; email/profile cannot elevate
        sub, role = resolve_native_streamlit_user_role(
            {"sub": "auth0|adm1", "email": "user@example.com", "https://nexaquery.app/roles": ["admin"]}
        )
        self.assertEqual((sub, role), ("auth0|adm1", Role.ADMIN))

        sub2, role2 = resolve_native_streamlit_user_role(
            {"sub": "auth0|stu1", "https://nexaquery.app/roles": ["student"]}
        )
        self.assertEqual((sub2, role2), ("auth0|stu1", Role.STUDENT))

        with self.assertRaises(OIDCAuthorizationError):
            resolve_native_streamlit_user_role(
                {"sub": "auth0|bad", "email": "admin@example.com", "profile": "admin"}
            )
        with self.assertRaises(OIDCAuthorizationError):
            resolve_native_streamlit_user_role(
                {"sub": "auth0|bad2", "https://nexaquery.app/roles": ["unknown_role"]}
            )

        # Shared session issuance + logout invalidation
        class FakeSharedStore:
            def __init__(self) -> None:
                self.sessions = {}

            def save_session(self, **kw) -> None:
                self.sessions[kw["session_id"]] = {**kw, "revoked": False}

            def get_session(self, sid: str):
                return self.sessions.get(sid)

            def revoke_session(self, sid: str) -> bool:
                if sid in self.sessions and not self.sessions[sid]["revoked"]:
                    self.sessions[sid]["revoked"] = True
                    return True
                return False

        fake_store = FakeSharedStore()
        svc = AuthService(session_secret=secrets.token_urlsafe(48).encode("utf-8"), shared_store=fake_store)

        sec = self._valid_secrets()
        apply_streamlit_secrets_to_env(sec)

        # 1. Unauthenticated user -> sees Sign in with Auth0 button, no chat
        with (
            patch("streamlit.secrets", sec),
            patch("auth.get_auth_service", return_value=svc),
            patch("streamlit.user", _FakeStUser(False)),
            patch("streamlit.login") as mock_login,
        ):
            at_anon = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at_anon.run(timeout=20)
            self.assertEqual(len(at_anon.chat_input), 0)
            login_btns = [b for b in at_anon.button if b.key == "btn_native_oidc_login"]
            self.assertEqual(len(login_btns), 1)
            login_btns[0].click().run(timeout=20)
            self.assertTrue(mock_login.called)

        # 2. Authenticated student -> chat available, admin human review hidden; Logout revokes shared session
        student_user = _FakeStUser(True, {"sub": "auth0|stu1", "https://nexaquery.app/roles": ["student"]})
        with (
            patch("streamlit.secrets", sec),
            patch("auth.get_auth_service", return_value=svc),
            patch("streamlit.user", student_user),
            patch("streamlit.logout") as mock_logout,
        ):
            at_stu = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at_stu.run(timeout=20)
            self.assertEqual(len(at_stu.error), 0)
            self.assertGreaterEqual(len(at_stu.text_input), 1)
            self.assertEqual(len(fake_store.sessions), 1)
            tok = at_stu.session_state["auth_token"]
            self.assertEqual(svc.validate_session(tok).role, Role.STUDENT)

            logout_btns = [b for b in at_stu.button if b.key == "btn_logout"]
            self.assertEqual(len(logout_btns), 1)
            logout_btns[0].click().run(timeout=20)
            self.assertTrue(mock_logout.called)
            with self.assertRaises(AuthError):
                svc.validate_session(tok)

        # 3. Revoked or expired server-side session MUST NOT silently re-issue even if st.user.is_logged_in is True
        with (
            patch("streamlit.secrets", sec),
            patch("auth.get_auth_service", return_value=svc),
            patch("streamlit.user", student_user),
        ):
            at_tab1 = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at_tab1.run(timeout=20)
            self.assertGreaterEqual(len(at_tab1.text_input), 1)
            tok1 = at_tab1.session_state["auth_token"]

            at_tab2 = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at_tab2.run(timeout=20)
            self.assertGreaterEqual(len(at_tab2.text_input), 1)
            tok2 = at_tab2.session_state["auth_token"]
            self.assertNotEqual(tok1, tok2)

            # Revoke tab1's server-side session while st.user.is_logged_in stays True
            svc.logout(tok1)
            at_tab1.run(timeout=20)
            self.assertEqual(len(at_tab1.text_input), 0)
            self.assertTrue(at_tab1.session_state["_oidc_session_terminated"])
            self.assertNotIn("auth_token", at_tab1.session_state)

            # Tab2 remains independently valid until revoked/expired
            at_tab2.run(timeout=20)
            self.assertGreaterEqual(len(at_tab2.text_input), 1)

    def test_05_grounded_retrieval_pricing_rejection_and_extractive_fallback(self) -> None:
        os.environ["NEXAQUERY_DEPLOYMENT_PROFILE"] = "streamlit_cloud"
        os.environ["NEXAQUERY_LOCAL_LLM_PROVIDER"] = "extractive"
        os.environ["NEXAQUERY_NLI_ENABLED"] = "false"

        doc_res = process_local_query("How do EC2 security groups work?")
        self.assertEqual(doc_res["route"]["route"], "DOCUMENT")
        self.assertTrue(doc_res.get("source") and doc_res.get("evidence"))

        db_res = process_local_query("What is the hourly price of t3.micro?")
        self.assertEqual(db_res["route"]["route"], "DATABASE")
        self.assertIn("t3.micro", db_res["answer"].lower())
        self.assertEqual(db_res.get("pricing_region"), "us-east-1")

        unsup_res = process_local_query("What is the spot price of t3.micro?")
        self.assertEqual(unsup_res["route"]["route"], "UNSUPPORTED")

        destr_res = process_local_query("Drop the EC2 pricing table")
        self.assertEqual(destr_res["route"]["route"], "UNSUPPORTED")

    def test_06_no_hardcoded_windows_paths_in_cloud_modules(self) -> None:
        win_re = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\|/(?!/))")
        for rel in (
            "code/local_runtime/cloud_profile.py",
            "code/local_runtime/oidc_auth.py",
            "code/local_runtime/shared_store.py",
            "code/streamlit-app/app.py",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(win_re.search(txt), f"Hardcoded Windows path found in {rel}")

    def test_07_auth0_free_plan_app_metadata_rbac_tampering_and_downgrade(self) -> None:
        # 1. Exact allowed roles
        for expected_str, expected_role in (
            ("admin", Role.ADMIN),
            ("lecturer", Role.LECTURER),
            ("student", Role.STUDENT),
        ):
            sub, role = resolve_native_streamlit_user_role(
                {"sub": f"auth0|{expected_str}", "https://nexaquery.app/roles": [expected_str]}
            )
            self.assertEqual(sub, f"auth0|{expected_str}")
            self.assertEqual(role, expected_role)

        # 2. Missing, malformed, invalid, and tampered profile/user_metadata claims must fail closed
        tamper_payloads = [
            {"sub": "auth0|u1"},
            {"sub": "auth0|u2", "https://nexaquery.app/roles": []},
            {"sub": "auth0|u3", "https://nexaquery.app/roles": ["superuser"]},
            {"sub": "auth0|u4", "https://nexaquery.app/roles": {"role": "admin"}},
            {
                "sub": "auth0|u5",
                "email": "admin@example.com",
                "name": "admin",
                "user_metadata": {"nexaquery_role": "admin"},
                "roles": ["admin"],
            },
        ]
        for claims in tamper_payloads:
            with self.assertRaises(OIDCAuthorizationError):
                resolve_native_streamlit_user_role(claims)

        # 3. Role downgrade/removal immediately invalidates stale admin server-side session
        class FakeSharedStore:
            def __init__(self) -> None:
                self.sessions = {}

            def save_session(self, **kw) -> None:
                self.sessions[kw["session_id"]] = {**kw, "revoked": False}

            def get_session(self, sid: str):
                return self.sessions.get(sid)

            def revoke_session(self, sid: str) -> bool:
                if sid in self.sessions and not self.sessions[sid]["revoked"]:
                    self.sessions[sid]["revoked"] = True
                    return True
                return False

        fake_store = FakeSharedStore()
        svc = AuthService(session_secret=secrets.token_urlsafe(48).encode("utf-8"), shared_store=fake_store)
        sec = self._valid_secrets()
        apply_streamlit_secrets_to_env(sec)

        admin_user = _FakeStUser(True, {"sub": "auth0|user1", "https://nexaquery.app/roles": ["admin"]})
        with (
            patch("streamlit.secrets", sec),
            patch("auth.get_auth_service", return_value=svc),
            patch("streamlit.user", admin_user),
        ):
            at = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at.run(timeout=20)
            old_admin_tok = at.session_state["auth_token"]
            self.assertEqual(svc.validate_session(old_admin_tok).role, Role.ADMIN)

            # Downgrade user to student in new claims -> stale admin token must be revoked & blocked
            student_user = _FakeStUser(True, {"sub": "auth0|user1", "https://nexaquery.app/roles": ["student"]})
            with patch("streamlit.user", student_user):
                at.run(timeout=20)
                with self.assertRaises(AuthError):
                    svc.validate_session(old_admin_tok)
                self.assertTrue(at.session_state["_oidc_session_terminated"])
                self.assertEqual(len(at.text_input), 0)

        # 4. Verify Auth0 Post-Login Action JS file uses app_metadata.nexaquery_role only
        js_text = (ROOT / "deploy" / "streamlit_cloud" / "auth0_post_login_action.js").read_text(encoding="utf-8")
        self.assertIn("app_metadata", js_text)
        self.assertIn("nexaquery_role", js_text)
        self.assertIn("https://nexaquery.app/roles", js_text)
        self.assertNotIn("event.authorization", js_text)
        self.assertNotIn("event.user.user_metadata", js_text)

    def test_07_hosted_streamlit_cloud_autodetect_fails_closed_without_secrets(self) -> None:
        os.environ.pop("NEXAQUERY_DEPLOYMENT_PROFILE", None)
        os.environ.pop("NEXAQUERY_AUTH_REQUIRED", None)
        os.environ.pop("NEXAQUERY_SESSION_SECRET", None)
        os.environ.pop("NEXAQUERY_DATABASE_URL", None)

        with patch.dict(os.environ, {"STREAMLIT_SHARING_MODE": "streamlit"}):
            at = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at.run(timeout=20)
            self.assertFalse(at.exception)
            err_txt = " ".join(e.value for e in at.error)
            self.assertIn("failing closed", err_txt.lower())
            self.assertIn("NEXAQUERY_SESSION_SECRET", err_txt)
            self.assertIn("NEXAQUERY_DATABASE_URL", err_txt)
            self.assertIn("[auth].redirect_uri", err_txt)
            md_txt = " ".join(m.value for m in at.markdown)
            self.assertIn(
                "NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying.",
                md_txt,
            )
            self.assertEqual(len(at.text_input), 0)

    def test_08_cloudflare_workers_ai_provider_grounded_hybrid_and_quota_handling(self) -> None:
        import io
        import json
        import urllib.error
        import answer_generator as ag
        from cloud_profile import list_missing_cloud_secret_names

        cf_env = {
            "CLOUDFLARE_ACCOUNT_ID": "cf-acc-001",
            "CLOUDFLARE_API_TOKEN": "cf-dummy-secret-token-xyz",
            "NEXAQUERY_CLOUD_LLM_PROVIDER": "cloudflare_workers_ai",
            "NEXAQUERY_CLOUD_LLM_MODEL": "@cf/meta/llama-3.2-3b-instruct",
            "NEXAQUERY_CLOUD_LLM_ENDPOINT": "https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/v1",
        }
        with patch.dict(os.environ, cf_env):
            cfg = ag.get_cloud_llm_config()
            self.assertTrue(cfg["configured"])
            self.assertEqual(cfg["provider"], "cloudflare_workers_ai")
            self.assertEqual(cfg["model"], "@cf/meta/llama-3.2-3b-instruct")
            self.assertEqual(cfg["endpoint_host"], "api.cloudflare.com")
            self.assertEqual(cfg["missing_keys"], [])
            # Verify token never appears in config output
            self.assertNotIn("cf-dummy-secret-token-xyz", json.dumps(cfg))

            # 1. Transient HTTP 503 retry succeeds once, preserves multi-turn + metadata
            calls = {"n": 0}

            class _Resp:
                def __init__(self, payload: dict) -> None:
                    self._raw = json.dumps(payload).encode("utf-8")

                def read(self) -> bytes:
                    return self._raw

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            def _fake_urlopen_retry(req, timeout=30):
                calls["n"] += 1
                self.assertIn("/client/v4/accounts/cf-acc-001/ai/v1/chat/completions", req.full_url)
                if calls["n"] == 1:
                    raise urllib.error.HTTPError(
                        req.full_url, 503, "Service Unavailable", hdrs=None, fp=io.BytesIO(b"upstream busy")
                    )
                return _Resp(
                    {
                        "model": "@cf/meta/llama-3.2-3b-instruct",
                        "choices": [
                            {
                                "message": {
                                    "content": "Security groups act as virtual firewalls for EC2 instances [local-doc-1], and t3.micro is priced hourly [local-sql-1]."
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 18},
                    }
                )

            with patch("urllib.request.urlopen", side_effect=_fake_urlopen_retry), patch("time.sleep"):
                chat_res = ag.generate_general_chat_answer(
                    query="Explain Python decorators briefly.",
                    conversation_history=[{"role": "user", "content": "Hi"}],
                    provider_override="cloudflare_workers_ai",
                )
                self.assertTrue(chat_res["ai_provider"]["real_model_executed"])
                self.assertEqual(chat_res["ai_provider"]["provider_invoked"], "cloudflare_workers_ai")
                self.assertEqual(chat_res["ai_provider"]["model"], "@cf/meta/llama-3.2-3b-instruct")
                self.assertEqual(calls["n"], 2)

                # Hybrid DOC + DB grounded pipeline using Cloudflare provider
                hybrid_res = process_local_query(
                    "What is the hourly price of t3.micro and how do EC2 security groups work?",
                    provider_override="cloudflare_workers_ai",
                )
                self.assertEqual(hybrid_res["route"]["route"], "HYBRID")
                self.assertTrue(hybrid_res["ai_provider"]["real_model_executed"])
                self.assertEqual(hybrid_res["ai_provider"]["provider_invoked"], "cloudflare_workers_ai")
                self.assertNotIn("bedrock", str(hybrid_res["ai_provider"]["active_provider"]).lower())

            # 2. HTTP 429 quota exhaustion (10,000 neurons/day) must NOT retry and must show exact message
            quota_calls = {"n": 0}

            def _fake_quota_429(req, timeout=30):
                quota_calls["n"] += 1
                err_payload = b'{"errors":[{"code":3036,"message":"AiError: daily free allocation of 10,000 neurons used up"}]}'
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", hdrs=None, fp=io.BytesIO(err_payload)
                )

            with patch("urllib.request.urlopen", side_effect=_fake_quota_429):
                q_res = process_local_query(
                    "How do EC2 security groups work?",
                    provider_override="cloudflare_workers_ai",
                )
                self.assertEqual(quota_calls["n"], 1)
                self.assertEqual(q_res["answer"], ag.CLOUD_QUOTA_EXCEEDED_MESSAGE)
                self.assertFalse(q_res["ai_provider"]["real_model_executed"])
                self.assertTrue(q_res["ai_provider"]["quota_exhausted"])

        # 3. Missing credentials produce exact secret name list without exposing secrets
        with patch.dict(os.environ, {}, clear=True):
            miss = list_missing_cloud_secret_names({})
            self.assertIn("NEXAQUERY_SESSION_SECRET", miss["missing_required"])
            self.assertIn("NEXAQUERY_DATABASE_URL", miss["missing_required"])
            self.assertIn("[auth].redirect_uri", miss["missing_required"])


if __name__ == "__main__":
    unittest.main()
