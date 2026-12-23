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
        self.assertIn("httpx==", joined)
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
        os.environ["NEXAQUERY_PUBLIC_GUEST_MODE"] = "false"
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

        # Missing namespaced claim receives least-privileged STUDENT (email/profile cannot elevate)
        bad_sub, bad_role = resolve_native_streamlit_user_role(
            {"sub": "auth0|bad", "email": "admin@example.com", "profile": "admin"}
        )
        self.assertEqual((bad_sub, bad_role), ("auth0|bad", Role.STUDENT))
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
        sec["NEXAQUERY_PUBLIC_GUEST_MODE"] = "false"
        os.environ["NEXAQUERY_PUBLIC_GUEST_MODE"] = "false"
        apply_streamlit_secrets_to_env(sec)

        import tempfile
        with tempfile.TemporaryDirectory() as ws_tmp:
            ws_file = str(Path(ws_tmp) / "t04_ws.db")
            # 1. Unauthenticated user -> sees Sign in with Auth0 button, no chat
            with (
                patch.dict(os.environ, {"NEXAQUERY_WORKSPACE_DB_PATH": ws_file}),
                patch("streamlit.secrets", sec),
                patch("auth.get_auth_service", return_value=svc),
                patch("workspace_store.create_shared_store_from_env", return_value=None),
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
                patch.dict(os.environ, {"NEXAQUERY_WORKSPACE_DB_PATH": ws_file}),
                patch("streamlit.secrets", sec),
                patch("auth.get_auth_service", return_value=svc),
                patch("workspace_store.create_shared_store_from_env", return_value=None),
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
                patch.dict(os.environ, {"NEXAQUERY_WORKSPACE_DB_PATH": ws_file}),
                patch("streamlit.secrets", sec),
                patch("auth.get_auth_service", return_value=svc),
                patch("workspace_store.create_shared_store_from_env", return_value=None),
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

        # 2. Missing/empty/spoofed-metadata claims default safely to STUDENT (never elevate);
        # unrecognized or malformed role payloads fail closed.
        default_student_payloads = [
            {"sub": "auth0|u1"},
            {"sub": "auth0|u2", "https://nexaquery.app/roles": []},
            {
                "sub": "auth0|u5",
                "email": "admin@example.com",
                "name": "admin",
                "user_metadata": {"nexaquery_role": "admin"},
                "roles": ["admin"],
            },
        ]
        for claims in default_student_payloads:
            _sub, _role = resolve_native_streamlit_user_role(claims)
            self.assertEqual(_role, Role.STUDENT)

        for bad_claims in (
            {"sub": "auth0|u3", "https://nexaquery.app/roles": ["superuser"]},
            {"sub": "auth0|u4", "https://nexaquery.app/roles": {"role": "admin"}},
        ):
            with self.assertRaises(OIDCAuthorizationError):
                resolve_native_streamlit_user_role(bad_claims)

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
        sec["NEXAQUERY_PUBLIC_GUEST_MODE"] = "false"
        os.environ["NEXAQUERY_PUBLIC_GUEST_MODE"] = "false"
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

        # 4. Verify Auth0 Post-Login Action JS file uses event.authorization.roles, canonical claim, and ID + Access tokens
        js_text = (ROOT / "deploy" / "streamlit_cloud" / "auth0_post_login_action.js").read_text(encoding="utf-8")
        self.assertIn("event.authorization", js_text)
        self.assertIn("roles", js_text)
        self.assertIn("https://nexaquery.app/roles", js_text)
        self.assertIn("api.idToken.setCustomClaim", js_text)
        self.assertIn("api.accessToken.setCustomClaim", js_text)
        js_nocomment = re.sub(r"/\*[\s\S]*?\*/|//.*", "", js_text)
        self.assertNotIn("user_metadata", js_nocomment)

    def test_07_hosted_streamlit_cloud_autodetect_fails_closed_without_secrets(self) -> None:
        os.environ.pop("NEXAQUERY_DEPLOYMENT_PROFILE", None)
        os.environ.pop("NEXAQUERY_AUTH_REQUIRED", None)
        os.environ.pop("NEXAQUERY_SESSION_SECRET", None)
        os.environ.pop("NEXAQUERY_DATABASE_URL", None)

        with patch.dict(os.environ, {"STREAMLIT_SHARING_MODE": "streamlit", "NEXAQUERY_PUBLIC_GUEST_MODE": "false"}):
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

    def test_09_neon_pooler_connections_avoid_startup_options_and_redact_secrets(self) -> None:
        import shared_store
        import workspace_db

        captured_calls = []

        class _FakeCursor:
            def __init__(self, sql_log):
                self._sql_log = sql_log

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                self._sql_log.append((str(sql), params))

            def fetchone(self):
                return (3,)

            def fetchall(self):
                return []

        class _FakeConn:
            def __init__(self):
                self.closed = False
                self.sql_log = []

            def cursor(self):
                return _FakeCursor(self.sql_log)

            def execute(self, sql, params=None):
                self.sql_log.append((str(sql), params))
                return self

            def commit(self):
                return None

            def rollback(self):
                return None

            def close(self):
                self.closed = True

        fake_conn = _FakeConn()

        def _fake_connect(dsn, **kwargs):
            captured_calls.append((dsn, kwargs))
            return fake_conn

        pooler_dsn = "postgresql://neondb_owner:SuperSecretPw99@ep-demo-pooler.us-east-2.aws.neon.tech/neondb"
        with patch.object(shared_store.psycopg, "connect", side_effect=_fake_connect):
            store = shared_store.PostgresSharedStore(pooler_dsn)
            with store._connection():
                pass
            store.close()

        self.assertGreaterEqual(len(captured_calls), 1)
        used_dsn, used_kwargs = captured_calls[0]
        self.assertNotIn("options", used_kwargs)
        self.assertIn("sslmode=require", used_dsn)
        sql_texts = [s for s, _ in fake_conn.sql_log]
        self.assertTrue(any("SET LOCAL statement_timeout = 5000;" in s for s in sql_texts))

        def _failing_connect(dsn, **kwargs):
            raise shared_store.psycopg.OperationalError(
                f"connection failed for {dsn} password=AnotherSecret123"
            )

        with patch.object(shared_store.psycopg, "connect", side_effect=_failing_connect):
            with self.assertRaises(shared_store.PersistenceUnavailableError) as ctx:
                shared_store.PostgresSharedStore(pooler_dsn)
            err_msg = str(ctx.exception)
            self.assertNotIn("SuperSecretPw99", err_msg)
            self.assertNotIn("AnotherSecret123", err_msg)

        # Verify read-only workspace Postgres connection also avoids PgBouncer-rejected options
        ro_calls = []
        ro_conn = _FakeConn()
        with patch("psycopg.connect", side_effect=lambda dsn, **kw: (ro_calls.append((dsn, kw)), ro_conn)[1]):
            conn = workspace_db._open_readonly_postgres(pooler_dsn)
            self.assertIs(conn, ro_conn)
        self.assertNotIn("options", ro_calls[0][1])
        self.assertIn("sslmode=require", ro_calls[0][0])
        ro_sqls = [s for s, _ in ro_conn.sql_log]
        self.assertIn("SET TRANSACTION READ ONLY", ro_sqls)
        self.assertIn("SET LOCAL statement_timeout = 5000", ro_sqls)

    def test_10_postgres_ec2_pricing_adapter_and_freshness_labeling(self) -> None:
        from datetime import datetime, timezone
        from local_db import PostgresEC2Database, compute_pricing_freshness, generate_local_sql
        from local_engine import process_local_query

        now_iso = datetime.now(timezone.utc).isoformat()
        self.assertEqual(compute_pricing_freshness(now_iso), "current")
        self.assertEqual(compute_pricing_freshness("2020-01-01T00:00:00+00:00"), "stale")
        self.assertEqual(compute_pricing_freshness("UNKNOWN"), "unknown")

        class _FakePricingStore:
            def get_active_ec2_pricing_metadata(self):
                return {
                    "schema_version": "1.0.0",
                    "source_publisher": "Amazon Web Services",
                    "source_name": "AWS Price List Bulk API - AmazonEC2",
                    "source_urls": {
                        "offer_json": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json"
                    },
                    "offer_version": "20261217000000",
                    "publication_or_effective_date": now_iso,
                    "fetch_timestamp": now_iso,
                    "activated_at": now_iso,
                    "region": "us-east-1",
                    "pricing_location": "US East (N. Virginia)",
                    "currency": "USD",
                    "checksum": "sha256:" + ("a" * 64),
                    "record_count": 1288,
                    "quality": {"missing_reserved_count": 544, "unpopulated_spot_count": 1288, "duplicate_count": 0},
                    "spot_pricing_available": False,
                    "validation_status": "VALID_WITH_WARNINGS",
                    "storage_backend": "POSTGRESQL",
                }

            def execute_readonly_ec2_sql(self, sql, max_rows=100):
                return (
                    [
                        {
                            "instance_name": "t3.micro",
                            "number_vcpus": 2,
                            "instance_memory_gib": 1.0,
                            "on_demand_hourly_price": 0.0104,
                            "linux_reserved_cost_1_year_hourly": None,
                            "network_performance": "Low to Moderate",
                        }
                    ],
                    False,
                )

        pg_db = PostgresEC2Database(_FakePricingStore())
        # AthenaGuard rejects DDL, system catalogs, SELECT *, and excluded Spot column
        self.assertEqual(pg_db.execute_sql("DROP TABLE ec2_pricing;").execution_status, "blocked")
        self.assertEqual(pg_db.execute_sql("SELECT * FROM pg_catalog.pg_tables LIMIT 5;").execution_status, "blocked")
        self.assertEqual(
            pg_db.execute_sql("SELECT linux_spot_minimum_cost_hourly FROM ec2_pricing LIMIT 5;").execution_status,
            "blocked",
        )

        safe_sql = generate_local_sql("What is the hourly price of t3.micro?")
        self.assertIsNotNone(safe_sql)
        sql_res = pg_db.execute_sql(safe_sql)
        self.assertEqual(sql_res.execution_status, "success")
        self.assertEqual(sql_res.backend, "POSTGRESQL")
        self.assertEqual(sql_res.freshness_status, "current")
        self.assertIn("Reserved pricing unavailable in source", sql_res.returned_information)

        q_out = process_local_query(
            "What is the hourly price of t3.micro?",
            local_db=pg_db,
        )
        self.assertEqual(q_out["sql_backend"], "POSTGRESQL")
        self.assertNotEqual(q_out["sql_backend"], "ATHENA")
        self.assertEqual(q_out["pricing_region"], "us-east-1")
        self.assertEqual(q_out["evidence"][0]["source_name"], "POSTGRESQL")
        self.assertIn("0.0104", q_out["answer"])
        self.assertIn("POSTGRESQL", q_out["answer"])

    def test_11_sync_active_pricing_to_postgres_verifies_checksum(self) -> None:
        import json
        import tempfile
        import sys
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import refresh_ec2_pricing as rp

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "ec2_pricing_refreshed.csv"
            man_path = tmp / "active_manifest.json"
            csv_path.write_text(
                "Instance_Name_Alias,Instance_Name,Instance_Memory_GiB,Number_vCPUs,"
                "Instance_Storage_Type_and_Capacity,Network_Performance,On_Demand_hourly_price,"
                "Linux_Reserved_Cost_1_Year_Hourly,Linux_Spot_Minimum_Cost_Hourly\n"
                "t3.micro,t3.micro,1.0,2,EBS only,Low to Moderate,0.0104,0.0063,\n",
                encoding="utf-8",
            )
            checksum = rp.compute_sha256_file(csv_path)
            man_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0.0",
                        "region": "us-east-1",
                        "pricing_location": "US East (N. Virginia)",
                        "checksum": checksum,
                        "source_urls": {
                            "offer_json": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json"
                        },
                        "quality": {"missing_reserved_count": 0, "unpopulated_spot_count": 1},
                    }
                ),
                encoding="utf-8",
            )

            synced_payload = {}

            class _FakeSyncStore:
                def __init__(self, dsn):
                    synced_payload["dsn"] = dsn

                def sync_ec2_pricing_snapshot(self, rows, manifest):
                    synced_payload["count"] = len(rows)
                    synced_payload["region"] = manifest.get("region")
                    return len(rows)

                def close(self):
                    synced_payload["closed"] = True

            import shared_store
            with patch.object(shared_store, "PostgresSharedStore", _FakeSyncStore):
                cnt = rp.sync_active_pricing_to_postgres(
                    active_csv_path=csv_path,
                    active_manifest_path=man_path,
                    dsn="postgresql://user:pass@ep-demo-pooler.us-east-2.aws.neon.tech/neondb",
                )
            self.assertEqual(cnt, 1)
            self.assertEqual(synced_payload["count"], 1)
            self.assertEqual(synced_payload["region"], "us-east-1")
            self.assertTrue(synced_payload["closed"])

    def test_12_oauth_starlette_client_and_httpx_dependency_present(self) -> None:
        """
        Regression test for Streamlit Cloud OIDC startup failure:
        `authlib.integrations.starlette_client` and Streamlit OIDC routes import `httpx`,
        which must be declared in `code/streamlit-app/requirements.txt` and importable.
        """
        app_reqs_path = ROOT / "code" / "streamlit-app" / "requirements.txt"
        req_lines = [
            l.strip()
            for l in app_reqs_path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        httpx_lines = [l for l in req_lines if l.lower().startswith("httpx==")]
        self.assertEqual(
            len(httpx_lines),
            1,
            f"Expected explicit pinned httpx==... in {app_reqs_path}, found: {httpx_lines}",
        )
        ver_parts = tuple(int(p) for p in httpx_lines[0].split("==", 1)[1].split(".")[:3])
        self.assertGreaterEqual(ver_parts, (0, 24, 1))
        self.assertLess(ver_parts, (1, 0, 0))

        import httpx
        from authlib.integrations.starlette_client import OAuth
        from authlib.integrations.starlette_client.apps import StarletteOAuth2App
        from streamlit.web.server.starlette import starlette_auth_routes

        self.assertTrue(hasattr(httpx, "__version__"))
        self.assertTrue(hasattr(starlette_auth_routes, "create_oauth_redirect_route") or hasattr(starlette_auth_routes, "create_auth_routes"))
        oauth = OAuth()
        oauth.register(
            name="auth0_check",
            client_id="cid",
            client_secret="csec",
            server_metadata_url="https://example.invalid/.well-known/openid-configuration",
            client_kwargs={"scope": "openid email profile"},
        )
        self.assertIsInstance(oauth.auth0_check, StarletteOAuth2App)

    def test_13_auth0_rbac_claim_cases_action_and_permission_enforcement(self) -> None:
        from auth import AuthError, AuthService, Permission
        from cloud_profile import resolve_native_streamlit_user_role_with_status
        from oidc_auth import OIDCAuthorizationError

        # 1. Valid canonical arrays, single-string claims, and mixed-case normalization
        valid_cases = [
            ({"sub": "auth0|a1", "https://nexaquery.app/roles": ["admin"]}, Role.ADMIN, "assigned"),
            ({"sub": "auth0|l1", "https://nexaquery.app/roles": ["lecturer"]}, Role.LECTURER, "assigned"),
            ({"sub": "auth0|s1", "https://nexaquery.app/roles": ["student"]}, Role.STUDENT, "assigned"),
            ({"sub": "auth0|str1", "https://nexaquery.app/roles": "lecturer"}, Role.LECTURER, "assigned"),
            ({"sub": "auth0|mix1", "https://nexaquery.app/roles": ["  AdMiN  "]}, Role.ADMIN, "assigned"),
            ({"sub": "auth0|mix2", "https://nexaquery.app/roles": "  Student , LECTURER "}, Role.LECTURER, "assigned"),
            ({"sub": "auth0|miss", "email": "admin@example.com"}, Role.STUDENT, "default_missing_claim"),
            ({"sub": "auth0|empty", "https://nexaquery.app/roles": []}, Role.STUDENT, "default_empty_claim"),
            ({"sub": "auth0|emptystr", "https://nexaquery.app/roles": "   "}, Role.STUDENT, "default_empty_claim"),
        ]
        for claims, expected, expected_status in valid_cases:
            sub, resolved, r_status = resolve_native_streamlit_user_role_with_status(claims)
            self.assertEqual(sub, claims["sub"])
            self.assertEqual(resolved, expected)
            self.assertEqual(r_status, expected_status)

        # 2. Unknown role and malformed types still fail closed with safe messages (never grant elevated access)
        with self.assertRaises(OIDCAuthorizationError) as c_unknown:
            resolve_native_streamlit_user_role(
                {"sub": "auth0|unk", "https://nexaquery.app/roles": ["super_owner"]}
            )
        self.assertIn("unrecognized", str(c_unknown.exception).lower())
        self.assertNotIn("super_owner", str(c_unknown.exception))

        for bad_claim in ({"role": "admin"}, 42, True, ["admin", 123]):
            with self.assertRaises(OIDCAuthorizationError) as c_malformed:
                resolve_native_streamlit_user_role({"sub": "auth0|bad", "https://nexaquery.app/roles": bad_claim})
            self.assertIn("malformed", str(c_malformed.exception).lower())

        # 3. Missing OIDC / Auth0 configuration fails closed
        ok_cfg, msg_cfg = validate_native_auth_config({})
        self.assertFalse(ok_cfg)
        self.assertIn("[auth]", msg_cfg)

        with patch.dict(os.environ, {"NEXAQUERY_OIDC_GROUP_MAP": "{invalid-json"}):
            with self.assertRaises(OIDCAuthorizationError):
                resolve_native_streamlit_user_role(
                    {"sub": "auth0|x", "https://nexaquery.app/roles": ["admin"]}
                )

        # 4. Admin-only features allowed for admin, denied for lecturer and student
        class _FakeSharedStore:
            def __init__(self) -> None:
                self.sessions = {}

            def save_session(self, **kw) -> None:
                self.sessions[kw["session_id"]] = {**kw, "revoked": False}

            def get_session(self, sid: str):
                return self.sessions.get(sid)

            def revoke_session(self, sid: str) -> bool:
                rec = self.sessions.get(sid)
                if not rec or rec["revoked"]:
                    return False
                rec["revoked"] = True
                return True

        class _FakeStUser:
            def __init__(self, logged_in: bool, claims=None) -> None:
                self.is_logged_in = logged_in
                self._claims = dict(claims or {})

            def keys(self):
                return self._claims.keys()

            def __iter__(self):
                return iter(self._claims)

            def __getitem__(self, key):
                return self._claims[key]

        import secrets as _secrets
        svc = AuthService(session_secret=_secrets.token_bytes(48), shared_store=_FakeSharedStore())
        adm_tok = svc.issue_external_session("auth0|adm", Role.ADMIN)
        lec_tok = svc.issue_external_session("auth0|lec", Role.LECTURER)
        stu_tok = svc.issue_external_session("auth0|stu", Role.STUDENT)

        self.assertEqual(svc.authorize(adm_tok, Permission.USER_ADMIN).role, Role.ADMIN)
        self.assertEqual(svc.authorize(adm_tok, Permission.FEEDBACK_REVIEW).role, Role.ADMIN)
        self.assertEqual(svc.authorize(lec_tok, Permission.FEEDBACK_REVIEW).role, Role.LECTURER)
        with self.assertRaises(AuthError):
            svc.authorize(lec_tok, Permission.USER_ADMIN)
        with self.assertRaises(AuthError):
            svc.authorize(stu_tok, Permission.FEEDBACK_REVIEW)
        with self.assertRaises(AuthError):
            svc.authorize(stu_tok, Permission.USER_ADMIN)

        # Verify UI enforces admin vs lecturer vs student vs default-restricted-student controls end-to-end
        # when Auth0 login mode is explicitly restored (NEXAQUERY_PUBLIC_GUEST_MODE=false)
        sec = self._valid_secrets()
        sec["NEXAQUERY_PUBLIC_GUEST_MODE"] = "false"
        from streamlit.testing.v1 import AppTest
        import tempfile
        with tempfile.TemporaryDirectory() as ws_tmp13:
            ws_f13 = str(Path(ws_tmp13) / "t13_ws.db")
            for claims, expect_user_admin, expect_feedback_review, expect_restricted_badge in (
                ({"sub": "auth0|adm", "https://nexaquery.app/roles": ["Admin"]}, True, True, False),
                ({"sub": "auth0|lec", "https://nexaquery.app/roles": ["Lecturer"]}, False, True, False),
                ({"sub": "auth0|stu", "https://nexaquery.app/roles": ["Student"]}, False, False, False),
                ({"sub": "auth0|defmiss", "email": "admin@example.com"}, False, False, True),
                ({"sub": "auth0|defemp", "https://nexaquery.app/roles": []}, False, False, True),
            ):
                with (
                    patch.dict(os.environ, {"NEXAQUERY_PUBLIC_GUEST_MODE": "false", "NEXAQUERY_WORKSPACE_DB_PATH": ws_f13}),
                    patch("streamlit.secrets", sec),
                    patch("auth.get_auth_service", return_value=svc),
                    patch("workspace_store.create_shared_store_from_env", return_value=None),
                    patch("streamlit.user", _FakeStUser(True, claims)),
                ):
                    at = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
                    at.run(timeout=20)
                    self.assertEqual(len(at.error), 0)
                    self.assertGreaterEqual(len(at.text_input), 1)
                    admin_btns = [b for b in at.button if getattr(b, "key", "") == "btn_run_recovery"]
                    review_exps = [e for e in at.expander if "Human Review Summary" in getattr(e, "label", "")]
                    captions_txt = " ".join(c.value for c in at.caption)
                    self.assertEqual(len(admin_btns), 1 if expect_user_admin else 0)
                    if expect_feedback_review:
                        self.assertGreaterEqual(len(review_exps), 1)
                    else:
                        self.assertEqual(len(review_exps), 0)
                    if expect_restricted_badge:
                        self.assertIn("restricted default access", captions_txt)
                        self.assertIn("student", captions_txt)
                    self.assertNotIn("admin@example.com", captions_txt)

        # 5. Auth0 Action JS file enforces event.authorization.roles -> both ID and Access token arrays
        js_text = (ROOT / "deploy" / "streamlit_cloud" / "auth0_post_login_action.js").read_text(encoding="utf-8")
        self.assertIn("event.authorization.roles", js_text)
        self.assertIn('const ROLE_CLAIM = "https://nexaquery.app/roles"', js_text)
        self.assertIn("api.idToken.setCustomClaim(ROLE_CLAIM, normalizedRoles)", js_text)
        self.assertIn("api.accessToken.setCustomClaim(ROLE_CLAIM, normalizedRoles)", js_text)
        self.assertIn(".trim().toLowerCase()", js_text)
        self.assertIn("Array.from(normalizedSet)", js_text)

    def test_14_public_guest_mode_access_isolation_and_restorable_auth(self) -> None:
        from auth import AuthError, AuthService, Permission
        from cloud_profile import is_public_guest_mode_enabled
        from workspace_store import WorkspaceAccessError, WorkspaceStore

        class _FakeSharedStore:
            def __init__(self) -> None:
                self.sessions = {}

            def save_session(self, **kw) -> None:
                self.sessions[kw["session_id"]] = {**kw, "revoked": False}

            def get_session(self, sid: str):
                return self.sessions.get(sid)

            def revoke_session(self, sid: str) -> bool:
                rec = self.sessions.get(sid)
                if not rec or rec["revoked"]:
                    return False
                rec["revoked"] = True
                return True

        class _FakeStUser:
            def __init__(self, logged_in: bool, claims=None) -> None:
                self.is_logged_in = logged_in
                self._claims = dict(claims or {})

            def keys(self):
                return self._claims.keys()

            def __iter__(self):
                return iter(self._claims)

            def __getitem__(self, key):
                return self._claims[key]

        svc = AuthService(session_secret=secrets.token_bytes(48), shared_store=_FakeSharedStore())
        sec = self._valid_secrets()
        sec["NEXAQUERY_PUBLIC_GUEST_MODE"] = "true"

        import tempfile
        with tempfile.TemporaryDirectory() as ws_tmp14:
            ws_f14 = str(Path(ws_tmp14) / "t14_ws.db")
            # 1. Anonymous visitor opens public URL -> reaches UI directly WITHOUT Auth0 redirect
            with (
                patch.dict(os.environ, {"STREAMLIT_SHARING_MODE": "streamlit", "NEXAQUERY_PUBLIC_GUEST_MODE": "true", "NEXAQUERY_WORKSPACE_DB_PATH": ws_f14}),
                patch("streamlit.secrets", sec),
                patch("auth.get_auth_service", return_value=svc),
                patch("workspace_store.create_shared_store_from_env", return_value=None),
                patch("streamlit.user", _FakeStUser(False)),
                patch("streamlit.login") as mock_login,
            ):
                self.assertTrue(is_public_guest_mode_enabled())
                at_guest = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
                at_guest.run(timeout=20)
                self.assertFalse(at_guest.exception)
                self.assertEqual(len(at_guest.error), 0)
                self.assertFalse(mock_login.called)
                login_btns = [b for b in at_guest.button if getattr(b, "key", "") == "btn_native_oidc_login"]
                self.assertEqual(len(login_btns), 0)

                # Main interface & public chat input render cleanly
                self.assertGreaterEqual(len(at_guest.text_input), 1)
                captions = " ".join(c.value for c in at_guest.caption)
                self.assertIn("Public Guest Mode", captions)
                self.assertIn("Role: `student`", captions)

                # Guest gets strict STUDENT role and cannot access USER_ADMIN / FEEDBACK_REVIEW / DIAGNOSTICS_VIEW
                guest_tok = at_guest.session_state["auth_token"]
                guest_sess = svc.validate_session(guest_tok)
                self.assertEqual(guest_sess.role, Role.STUDENT)
                self.assertTrue(guest_sess.username.startswith("guest-"))
                self.assertEqual(svc.authorize(guest_tok, Permission.QUERY_SUBMIT).role, Role.STUDENT)
                self.assertEqual(svc.authorize(guest_tok, Permission.DATA_ACCESS).role, Role.STUDENT)
                for forbidden_perm in (Permission.USER_ADMIN, Permission.FEEDBACK_REVIEW, Permission.DIAGNOSTICS_VIEW):
                    with self.assertRaises(AuthError):
                        svc.authorize(guest_tok, forbidden_perm)

                # Privileged UI panels & custom DB form must NOT be rendered for guests
                self.assertEqual([b for b in at_guest.button if getattr(b, "key", "") == "btn_run_recovery"], [])
                self.assertEqual(
                    [e for e in at_guest.expander if "Human Review Summary" in getattr(e, "label", "")],
                    [],
                )
                self.assertEqual(
                    [e for e in at_guest.expander if "Diagnostics & Execution Details" in getattr(e, "label", "")],
                    [],
                )
                info_txt = " ".join(i.value for i in at_guest.info)
                self.assertIn("Custom external database registration is disabled in Public Guest Mode", info_txt)

                # Permitted public EC2 pricing query works cleanly as guest
                at_guest.text_input(key="input").set_value("What is the hourly price of t3.micro?").run(timeout=20)
                self.assertFalse(at_guest.exception)
                self.assertEqual(at_guest.session_state["last_route"], "DATABASE")
                self.assertIn("0.0104", " ".join(at_guest.session_state["answers"]))

                # 2. Cross-user workspace & private data isolation for ephemeral guest identity
                ws_store = WorkspaceStore(db_path=Path(ws_tmp14) / "ws.db")
                priv_ws = ws_store.create_workspace("auth0|private_admin", "Private Admin WS")
                priv_conv = ws_store.create_conversation("auth0|private_admin", priv_ws["workspace_id"], title="Secret Notes")
                ws_store.append_message("auth0|private_admin", priv_conv["conversation_id"], "user", "internal memo")
                self.assertEqual(ws_store.list_workspaces(guest_sess.username), [])
                with self.assertRaises(WorkspaceAccessError):
                    ws_store.list_conversations(guest_sess.username, priv_ws["workspace_id"])

            # 3. Switching NEXAQUERY_PUBLIC_GUEST_MODE=false immediately restores mandatory Auth0 + admin RBAC
            sec_restored = {**sec, "NEXAQUERY_PUBLIC_GUEST_MODE": "false"}
            with (
                patch.dict(os.environ, {"STREAMLIT_SHARING_MODE": "streamlit", "NEXAQUERY_PUBLIC_GUEST_MODE": "false", "NEXAQUERY_WORKSPACE_DB_PATH": ws_f14}),
                patch("streamlit.secrets", sec_restored),
                patch("auth.get_auth_service", return_value=svc),
                patch("workspace_store.create_shared_store_from_env", return_value=None),
                patch("streamlit.user", _FakeStUser(False)),
            ):
                self.assertFalse(is_public_guest_mode_enabled())
                at_locked = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
                at_locked.run(timeout=20)
                self.assertEqual(len(at_locked.chat_input), 0)
                self.assertEqual(len([b for b in at_locked.button if getattr(b, "key", "") == "btn_native_oidc_login"]), 1)

            with (
                patch.dict(os.environ, {"STREAMLIT_SHARING_MODE": "streamlit", "NEXAQUERY_PUBLIC_GUEST_MODE": "false", "NEXAQUERY_WORKSPACE_DB_PATH": ws_f14}),
                patch("streamlit.secrets", sec_restored),
                patch("auth.get_auth_service", return_value=svc),
                patch("workspace_store.create_shared_store_from_env", return_value=None),
                patch("streamlit.user", _FakeStUser(True, {"sub": "auth0|adm", "https://nexaquery.app/roles": ["admin"]})),
            ):
                at_adm = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
                at_adm.run(timeout=20)
                self.assertEqual(len([b for b in at_adm.button if getattr(b, "key", "") == "btn_run_recovery"]), 1)

        # 4. AWS mode ALWAYS fails closed even when public guest mode is enabled
        with patch.dict(
            os.environ,
            {
                "NEXAQUERY_DEPLOYMENT_PROFILE": "streamlit_cloud",
                "NEXAQUERY_PUBLIC_GUEST_MODE": "true",
                "NEXAQUERY_EXECUTION_MODE": "AWS",
            },
        ):
            self.assertFalse(is_public_guest_mode_enabled())
            at_aws = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
            at_aws.run(timeout=20)
            self.assertEqual(len(at_aws.chat_input), 0)
            self.assertGreaterEqual(len(at_aws.error), 1)

    def test_15_neon_pooler_stale_connection_autocommit_guest_persistence_and_safe_failure(self) -> None:
        import psycopg
        from psycopg.rows import dict_row
        import shared_store

        class _TxCursor:
            def __init__(self, conn) -> None:
                self._conn = conn

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None) -> None:
                sql_str = str(sql)
                if self._conn.fail_on_set_local and "SET LOCAL statement_timeout" in sql_str:
                    raise psycopg.OperationalError(
                        "SSL connection has been closed unexpectedly SecretNeonPw99"
                    )
                if "SET LOCAL statement_timeout" in sql_str and self._conn.autocommit:
                    raise RuntimeError("SET LOCAL executed with autocommit=True")
                self._conn.sql_log.append((sql_str, params))

            def fetchone(self):
                return (3,)

            def fetchall(self):
                return []

        class _TxConn:
            def __init__(self, *, fail_on_set_local: bool = False, autocommit: bool = False) -> None:
                self.closed = False
                self.broken = False
                self.autocommit = autocommit
                self.row_factory = None
                self.fail_on_set_local = fail_on_set_local
                self.sql_log = []
                self.commits = 0
                self.rollbacks = 0

            def cursor(self):
                return _TxCursor(self)

            def execute(self, sql, params=None):
                self.sql_log.append((str(sql), params))
                return self

            def commit(self) -> None:
                self.commits += 1

            def rollback(self) -> None:
                self.rollbacks += 1

            def close(self) -> None:
                self.closed = True

        pooler_dsn = (
            "postgresql://neondb_owner:SecretNeonPw99@"
            "ep-demo-pooler.us-east-2.aws.neon.tech/neondb"
        )
        connect_calls = []
        created_conns = []
        attempt_state = {"n": 0}

        def _fake_connect_with_recovery(dsn, **kwargs):
            connect_calls.append((dsn, kwargs))
            attempt_state["n"] += 1
            if attempt_state["n"] == 1:
                raise psycopg.OperationalError("connection timeout during scale-to-zero wake")
            # Second fresh connection starts with autocommit=True to verify reset before SET LOCAL
            conn = _TxConn(autocommit=(attempt_state["n"] >= 3))
            created_conns.append(conn)
            return conn

        with (
            patch.object(shared_store.psycopg, "connect", side_effect=_fake_connect_with_recovery),
            patch("shared_store.time.sleep"),
        ):
            store = shared_store.PostgresSharedStore(pooler_dsn)
            try:
                # 1. Verify -pooler flags, timeout, no startup options, and cold-wake retry succeeded
                self.assertEqual(attempt_state["n"], 2)
                dsn_used, kwargs_used = connect_calls[1]
                self.assertIn("sslmode=require", dsn_used)
                self.assertNotIn("options", kwargs_used)
                self.assertIsNone(kwargs_used.get("prepare_threshold"))
                self.assertEqual(kwargs_used.get("connect_timeout"), 10)
                self.assertFalse(kwargs_used.get("autocommit"))

                # 2. Replace pooled socket with a silently dead socket failing at SET LOCAL (shared_store:376)
                while True:
                    try:
                        store._pool.get_nowait()
                    except Exception:
                        break
                stale_conn = _TxConn(fail_on_set_local=True)
                store._pool.put_nowait((stale_conn, shared_store.time.monotonic()))

                store.save_session(
                    session_id="sess-guest-1",
                    username="guest-abc123",
                    role="student",
                    issued_at=1000.0,
                    expires_at=4600.0,
                )
                self.assertTrue(stale_conn.closed)
                self.assertEqual(attempt_state["n"], 3)
                fresh_conn = created_conns[-1]
                self.assertFalse(fresh_conn.autocommit)
                self.assertEqual(fresh_conn.commits, 1)
                self.assertTrue(
                    any("SET LOCAL statement_timeout = 5000;" in sql for sql, _ in fresh_conn.sql_log)
                )
                self.assertTrue(
                    any("INSERT INTO shared_sessions" in sql for sql, _ in fresh_conn.sql_log)
                )

                # 3. Verify WorkspaceStore compatibility: ensure_schema() + _connect() sets/restores dict_row
                store.ensure_schema()
                seen_factories = []
                with store._connect() as wconn:
                    seen_factories.append(wconn.row_factory)
                self.assertEqual(seen_factories[0], dict_row)
                self.assertIsNone(fresh_conn.row_factory)
            finally:
                store.close()

        # 4. Stateful persistence test: guest STUDENT + existing ADMIN isolation
        import secrets
        from auth import AuthError, AuthService, Permission, Role, reset_auth_service_for_tests
        from streamlit.testing.v1 import AppTest

        class _MemSharedStore:
            def __init__(self) -> None:
                self.sessions = {}

            def save_session(self, **kw) -> None:
                self.sessions[kw["session_id"]] = dict(kw, revoked=False)

            def get_session(self, session_id: str):
                return self.sessions.get(session_id)

            def revoke_session(self, session_id: str) -> bool:
                rec = self.sessions.get(session_id)
                if not rec or rec.get("revoked"):
                    return False
                rec["revoked"] = True
                return True

        mem_store = _MemSharedStore()
        auth_svc = AuthService(session_secret=secrets.token_bytes(32), shared_store=mem_store)
        admin_tok = auth_svc.issue_external_session("auth0|admin-user", Role.ADMIN)
        guest_tok = auth_svc.issue_external_session("guest-isolation1", Role.STUDENT)
        self.assertEqual(auth_svc.validate_session(admin_tok).role, Role.ADMIN)
        self.assertEqual(auth_svc.validate_session(guest_tok).role, Role.STUDENT)
        with self.assertRaises(AuthError):
            auth_svc.authorize(guest_tok, Permission.USER_ADMIN)
        self.assertEqual(len(mem_store.sessions), 2)

        # 5. PostgreSQL unavailable when Neon IS configured fails safely without secret leakage or SQLite fallback
        def _always_fail_connect(dsn, **kwargs):
            raise psycopg.OperationalError(
                "password authentication failed for neondb_owner SecretNeonPw99"
            )

        reset_auth_service_for_tests()
        try:
            with (
                patch.dict(
                    os.environ,
                    {
                        "STREAMLIT_SHARING_MODE": "streamlit",
                        "NEXAQUERY_PUBLIC_GUEST_MODE": "true",
                        "NEXAQUERY_DATABASE_URL": pooler_dsn,
                        "NEXAQUERY_SESSION_SECRET": secrets.token_urlsafe(36),
                    },
                ),
                patch("streamlit.secrets", {}),
                patch.object(shared_store.psycopg, "connect", side_effect=_always_fail_connect),
            ):
                at_fail = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
                at_fail.run(timeout=60)
                self.assertFalse(at_fail.exception)
                self.assertGreaterEqual(len(at_fail.error), 1)
                err_text = " ".join(e.value for e in at_fail.error)
                self.assertIn("PostgreSQL persistence is unavailable", err_text)
                self.assertNotIn("SecretNeonPw99", err_text)
                self.assertNotIn(pooler_dsn, err_text)
                self.assertNotIn("auth_token", at_fail.session_state)
                self.assertEqual(len(at_fail.text_input), 0)
        finally:
            reset_auth_service_for_tests()

    def test_16_guest_concurrency_expiration_failed_tx_and_sample_pdf_rag_isolation(self) -> None:
        import concurrent.futures
        import secrets
        import tempfile
        import threading
        import psycopg
        import shared_store
        from auth import AuthService, AuthenticationError, Role
        from workspace_docs import DocumentIngestionError, WorkspaceDocumentManager
        from workspace_store import WorkspaceAccessError, WorkspaceStore

        # 1. Failed transaction rolls back, discards poisoned connection, and pool recovers cleanly
        class _PoisonCursor:
            def __init__(self, conn) -> None:
                self._conn = conn

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None) -> None:
                sql_str = str(sql)
                if "RAISE_TX_ERROR" in sql_str:
                    raise psycopg.ProgrammingError("simulated invalid query")
                self._conn.sql_log.append(sql_str)

            def fetchone(self):
                return (3,)

            def fetchall(self):
                return []

        class _PoolConn:
            def __init__(self) -> None:
                self.closed = False
                self.broken = False
                self.autocommit = False
                self.sql_log = []
                self.rollbacks = 0
                self.commits = 0

            def cursor(self):
                return _PoisonCursor(self)

            def execute(self, sql, params=None):
                sql_str = str(sql)
                if "RAISE_TX_ERROR" in sql_str:
                    raise psycopg.ProgrammingError("simulated invalid query")
                self.sql_log.append(sql_str)
                return self

            def rollback(self) -> None:
                self.rollbacks += 1

            def commit(self) -> None:
                self.commits += 1

            def close(self) -> None:
                self.closed = True

        pooler_dsn = "postgresql://neondb_owner:SafeTestPw123@ep-demo-pooler.us-east-2.aws.neon.tech/neondb"
        created_pool_conns = []
        with patch.object(shared_store.psycopg, "connect", side_effect=lambda *a, **kw: (created_pool_conns.append(_PoolConn()) or created_pool_conns[-1])):
            store = shared_store.PostgresSharedStore(pooler_dsn)
            try:
                # Failed transaction inside _connection()
                with self.assertRaises(shared_store.PersistenceUnavailableError):
                    with store._connection() as bad_conn:
                        bad_conn.execute("SELECT RAISE_TX_ERROR")
                failed_conn = created_pool_conns[-1]
                self.assertEqual(failed_conn.rollbacks, 1)
                self.assertTrue(failed_conn.closed)

                # Subsequent transaction allocates clean connection (never reuses rolled-back poisoned conn)
                store.save_session(
                    session_id="sess-after-err",
                    username="guest-ok",
                    role="student",
                    issued_at=100.0,
                    expires_at=500.0,
                )
                clean_conn = created_pool_conns[-1]
                self.assertIsNot(clean_conn, failed_conn)
                self.assertEqual(clean_conn.commits, 1)
                self.assertTrue(
                    any("SET LOCAL statement_timeout = 5000;" in s for s in clean_conn.sql_log)
                )
            finally:
                store.close()

        # 2. Session expiration + concurrent guest sessions against thread-safe shared store
        class _ThreadSafeMemStore:
            def __init__(self) -> None:
                self._lock = threading.Lock()
                self.sessions = {}

            def save_session(self, **kw) -> None:
                with self._lock:
                    self.sessions[kw["session_id"]] = dict(kw, revoked=False)

            def get_session(self, session_id: str):
                with self._lock:
                    rec = self.sessions.get(session_id)
                    return dict(rec) if rec else None

            def revoke_session(self, session_id: str) -> bool:
                with self._lock:
                    rec = self.sessions.get(session_id)
                    if not rec or rec.get("revoked"):
                        return False
                    rec["revoked"] = True
                    return True

        mem_store = _ThreadSafeMemStore()
        svc_exp = AuthService(session_secret=secrets.token_bytes(32), shared_store=mem_store, session_ttl_seconds=10)
        tok_exp = svc_exp.issue_external_session("guest-exp-1", Role.STUDENT)
        sess_exp = svc_exp.validate_session(tok_exp)
        with patch("auth.time.time", return_value=sess_exp.expires_at + 1.0):
            with self.assertRaises(AuthenticationError):
                svc_exp.validate_session(tok_exp)
        self.assertTrue(mem_store.get_session(sess_exp.session_id)["revoked"])

        def _spawn_guest(i: int):
            t = svc_exp.issue_external_session(f"guest-conc-{i}", Role.STUDENT)
            s = svc_exp.validate_session(t)
            return s.session_id, s.username, s.role

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            conc_results = list(ex.map(_spawn_guest, range(8)))
        self.assertEqual(len({r[0] for r in conc_results}), 8)
        self.assertTrue(all(r[2] == Role.STUDENT for r in conc_results))

        # 3. Harmless sample PDF generation, ingestion, grounded Q&A, invalid/empty file rejection & guest isolation
        def _build_pdf(lines):
            stream_lines = ["BT", "/F1 12 Tf", "50 750 Td"]
            for idx, txt in enumerate(lines):
                esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                if idx > 0:
                    stream_lines.append("0 -18 Td")
                stream_lines.append(f"({esc}) Tj")
            stream_lines.append("ET")
            stream = "\n".join(stream_lines).encode("latin-1")
            objs = [
                b"<< /Type /Catalog /Pages 2 0 R >>",
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
                f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream",
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            ]
            buf = bytearray(b"%PDF-1.4\n")
            offs = []
            for idx, body in enumerate(objs, 1):
                offs.append(len(buf))
                buf.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
            xp = len(buf)
            buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
            for off in offs:
                buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
            buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xp}\n%%EOF\n".encode("ascii"))
            return bytes(buf)

        os.environ["NEXAQUERY_LOCAL_LLM_PROVIDER"] = "extractive"
        os.environ["NEXAQUERY_NLI_ENABLED"] = "false"
        uid_tag = "NQ-ACCEPT-UNIT-20261217"
        pdf_bytes = _build_pdf(
            [
                "NexaQuery Acceptance Test",
                "NexaQuery supports document retrieval and evidence-based question answering.",
                f"Test ID: {uid_tag}",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ws_store = WorkspaceStore(db_path=Path(tmpdir) / "ws_pdf.db")
            doc_mgr = WorkspaceDocumentManager(ws_store)
            g1 = "guest-doc-owner"
            g2 = "guest-other-visitor"
            ws1 = ws_store.create_workspace(g1, "Guest 1 Docs")
            conv1 = ws_store.create_conversation(g1, ws1["workspace_id"], title="PDF Q&A Chat")
            ws_store.append_message(g1, conv1["conversation_id"], "user", "Confidential guest 1 prompt")

            ing = doc_mgr.ingest_document(g1, ws1["workspace_id"], "nexaquery_acceptance.pdf", pdf_bytes)
            self.assertGreaterEqual(ing["chunk_count"], 1)

            qa = process_local_query(
                f"What does NexaQuery support according to the NexaQuery Acceptance Test {uid_tag}?",
                workspace_id=ws1["workspace_id"],
                user_id=g1,
                workspace_store=ws_store,
            )
            self.assertEqual(qa["route"]["route"], "DOCUMENT")
            self.assertIn("evidence-based question answering", qa["answer"].lower())
            self.assertIn("nexaquery_acceptance.pdf", qa.get("source", "").lower())

            # Invalid file type & empty file rejection
            with self.assertRaises(DocumentIngestionError):
                doc_mgr.ingest_document(g1, ws1["workspace_id"], "bad.exe", b"MZ\x90\x00")
            with self.assertRaises(DocumentIngestionError):
                doc_mgr.ingest_document(g1, ws1["workspace_id"], "fake.pdf", b"NOT_A_PDF")
            with self.assertRaises(DocumentIngestionError):
                doc_mgr.ingest_document(g1, ws1["workspace_id"], "empty.pdf", b"")

            # Cross-guest document, workspace & conversation isolation
            self.assertEqual(ws_store.list_workspaces(g2), [])
            with self.assertRaises(WorkspaceAccessError):
                ws_store.list_documents(g2, ws1["workspace_id"])
            with self.assertRaises(WorkspaceAccessError):
                ws_store.list_conversations(g2, ws1["workspace_id"])
            g2_qa = process_local_query(
                f"What is Test ID {uid_tag}?",
                workspace_id=ws1["workspace_id"],
                user_id=g2,
                workspace_store=ws_store,
            )
            self.assertNotIn(uid_tag, g2_qa.get("answer", ""))

    def test_17_document_search_sql_runner_and_single_doc_bm25_routing(self) -> None:
        import secrets
        import tempfile
        from workspace_docs import WorkspaceDocumentManager
        from workspace_store import WorkspaceStore

        def _build_pdf(lines):
            stream_lines = ["BT", "/F1 12 Tf", "50 750 Td"]
            for idx, txt in enumerate(lines):
                esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                if idx > 0:
                    stream_lines.append("0 -18 Td")
                stream_lines.append(f"({esc}) Tj")
            stream_lines.append("ET")
            stream = "\n".join(stream_lines).encode("latin-1")
            objs = [
                b"<< /Type /Catalog /Pages 2 0 R >>",
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
                f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream",
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            ]
            buf = bytearray(b"%PDF-1.4\n")
            offs = []
            for idx, body in enumerate(objs, 1):
                offs.append(len(buf))
                buf.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
            xp = len(buf)
            buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
            for off in offs:
                buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
            buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xp}\n%%EOF\n".encode("ascii"))
            return bytes(buf)

        uid_tag = "M14-" + secrets.token_hex(4).upper()
        pdf_bytes = _build_pdf(
            [
                "NexaQuery Cloud Verification",
                "NexaQuery verifies document upload and citation retrieval cleanly.",
                f"Verification ID: {uid_tag}",
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ws_file = str(Path(tmpdir) / "t17_ws.db")
            clean_env = {
                "USERPROFILE": os.environ.get("USERPROFILE", ""),
                "HOMEDRIVE": os.environ.get("HOMEDRIVE", "C:"),
                "HOMEPATH": os.environ.get("HOMEPATH", "\\Users\\User"),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"),
                "NEXAQUERY_EXECUTION_MODE": "LOCAL",
                "NEXAQUERY_AUTH_REQUIRED": "false",
                "NEXAQUERY_WORKSPACE_DB_PATH": ws_file,
                "NEXAQUERY_LOCAL_LLM_PROVIDER": "extractive",
                "NEXAQUERY_NLI_ENABLED": "false",
            }
            with patch.dict(os.environ, clean_env, clear=True):
                at = AppTest.from_file(str(ROOT / "code" / "streamlit-app" / "app.py"))
                at.run(timeout=30)
                self.assertFalse(at.exception)
                ws_store = at.session_state["_workspace_store"]
                ws_id = at.session_state["active_workspace_id"]
                actor_id = f"demo-{at.session_state['session_id']}"

                # 1. Ingest single-chunk non-EC2 PDF and test Document Intelligence search button
                doc_mgr = WorkspaceDocumentManager(ws_store)
                doc_mgr.ingest_document(actor_id, ws_id, "m14_verify.pdf", pdf_bytes)
                at.text_input(key="ws_doc_search_q").set_value(uid_tag).run(timeout=20)
                at.button(key="ws_doc_search_btn").click().run(timeout=20)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)

                # 2. Single-chunk uploaded document routes to DOCUMENT & returns PDF evidence
                at.text_input(key="input").set_value(f"What does NexaQuery verify in {uid_tag}?").run(timeout=20)
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["last_route"], "DOCUMENT")
                self.assertIn("citation retrieval", at.session_state["answers"][-1].lower())

                # 3. Database Intelligence Read-Only SQL Runner handles LocalSQLResult & blocks DROP TABLE
                at.button(key="db_sql_run_btn").click().run(timeout=20)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)
                at.text_input(key="db_sql_input").set_value("DROP TABLE ec2_pricing").run(timeout=20)
                at.button(key="db_sql_run_btn").click().run(timeout=20)
                self.assertFalse(at.exception)
                self.assertTrue(any("SQL_VALIDATION_ERROR" in e.value for e in at.error))

        # 4. auth.get_active_shared_store() exposes shared store so get_local_database() activates PostgresEC2Database
        import auth as _auth
        import local_engine as _le

        class _FakePGPricingStore:
            _closed = False

            def get_active_ec2_pricing_metadata(self):
                return {
                    "region": "us-east-1",
                    "pricing_location": "US East (N. Virginia)",
                    "publication_or_effective_date": "2026-12-01",
                    "fetch_timestamp": "2026-12-17T00:00:00+00:00",
                    "activated_at": "2026-12-17T00:00:00+00:00",
                    "record_count": 1288,
                    "validation_status": "VALID_WITH_WARNINGS",
                    "quality": {"unpopulated_spot_count": 1288, "duplicate_count": 0},
                    "source_urls": {},
                }

        _auth.reset_auth_service_for_tests()
        _le._PG_EC2_DB_CACHE = None
        try:
            fake_pg_store = _FakePGPricingStore()
            fake_svc = _auth.AuthService(session_secret=secrets.token_bytes(32), shared_store=fake_pg_store)
            with patch.object(_auth, "_AUTH_SERVICE", fake_svc):
                self.assertIs(_auth.get_active_shared_store(), fake_pg_store)
                sel_db = _le.get_local_database()
                self.assertEqual(sel_db.backend, "POSTGRESQL")
                self.assertEqual(sel_db.row_count, 1288)
        finally:
            _le._PG_EC2_DB_CACHE = None
            _auth.reset_auth_service_for_tests()


if __name__ == "__main__":
    unittest.main()
