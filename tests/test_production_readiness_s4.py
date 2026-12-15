import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
import unittest

from cryptography.hazmat.primitives.asymmetric import rsa
import jwt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code" / "local_runtime"))
sys.path.insert(0, str(ROOT / "scripts"))

from auth import Role, verify_cloud_identity  # noqa: E402
from backup_restore_staging import (  # noqa: E402
    create_backup,
    restore_backup,
    verify_backup,
)
from observability import get_readiness_status  # noqa: E402
from oidc_auth import (  # noqa: E402
    OIDCAuthenticationError,
    OIDCAuthorizationError,
    OIDCClient,
    OIDCConfig,
    OIDCConfigError,
    OIDCUnavailableError,
    compute_pkce_s256_challenge,
    get_cookie_security_attributes,
)
from secrets_manager import (  # noqa: E402
    AwsSecretsManagerProvider,
    SecretDomain,
    SecretError,
    SecretMissingError,
    decode_backup_key,
    generate_backup_key_b64,
)
from shared_store import PersistenceConfigError, create_shared_store_from_env  # noqa: E402


def _make_rsa_jwk(kid: str):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    pub_jwk["kid"] = kid
    pub_jwk["use"] = "sig"
    pub_jwk["alg"] = "RS256"
    return priv, pub_jwk


class TestPart2OIDCAndCookies(unittest.TestCase):
    def setUp(self) -> None:
        self.issuer = "https://idp.example.test/oauth2"
        self.client_id = "nexaquery-test-client"
        self.redirect_uri = "https://app.example.test/oauth2/callback"
        self.priv1, self.jwk1 = _make_rsa_jwk("key-1")
        self.priv2, self.jwk2 = _make_rsa_jwk("key-2")
        self.jwks_keys = [self.jwk1]
        self.cfg = OIDCConfig(
            issuer=self.issuer,
            client_id=self.client_id,
            redirect_uri=self.redirect_uri,
        )

    def _make_client(self, token_claims_fn, *, fail_discovery: bool = False):
        def http_get(url: str, _timeout: float):
            if fail_discovery:
                raise OIDCUnavailableError("Simulated IdP outage")
            if url.endswith("/.well-known/openid-configuration"):
                return {
                    "issuer": self.issuer,
                    "authorization_endpoint": f"{self.issuer}/authorize",
                    "token_endpoint": f"{self.issuer}/token",
                    "jwks_uri": f"{self.issuer}/jwks.json",
                    "end_session_endpoint": f"{self.issuer}/logout",
                }
            if url.endswith("/jwks.json"):
                return {"keys": list(self.jwks_keys)}
            raise OIDCUnavailableError(f"Unexpected GET {url}")

        def http_post(url: str, form: dict, _timeout: float):
            assert url == f"{self.issuer}/token"
            return token_claims_fn(form)

        return OIDCClient(self.cfg, http_get_json=http_get, http_post_form=http_post)

    def test_pkce_s256_valid_callback_key_rotation_and_logout_url(self) -> None:
        captured = {}

        def issue_token(form: dict):
            captured["form"] = form
            now = int(time.time())
            claims = {
                "iss": self.issuer,
                "aud": self.client_id,
                "sub": "user-123",
                "iat": now,
                "exp": now + 300,
                "nonce": captured["nonce"],
                "cognito:groups": ["nexaquery_admin"],
                "email": "admin@example.test",
            }
            tok = jwt.encode(claims, self.priv1, algorithm="RS256", headers={"kid": "key-1"})
            return {"id_token": tok, "access_token": "opaque"}

        client = self._make_client(issue_token)
        auth_url, req_state = client.create_authorization_url()
        captured["nonce"] = req_state.nonce
        self.assertIn("code_challenge_method=S256", auth_url)
        self.assertIn(compute_pkce_s256_challenge(req_state.code_verifier), auth_url)

        ident = client.handle_callback(code="auth-code-1", state=req_state.state)
        self.assertEqual(ident.subject, "user-123")
        self.assertEqual(ident.role, Role.ADMIN)

        # Replay of same state must be rejected
        with self.assertRaises(OIDCAuthenticationError):
            client.handle_callback(code="auth-code-1", state=req_state.state)

        # Key rotation to key-2
        self.jwks_keys = [self.jwk2]
        auth_url2, req_state2 = client.create_authorization_url()
        self.assertTrue(auth_url2.startswith(f"{self.issuer}/authorize"))
        now = int(time.time())
        rotated_tok = jwt.encode(
            {
                "iss": self.issuer,
                "aud": self.client_id,
                "sub": "user-456",
                "iat": now,
                "exp": now + 300,
                "nonce": req_state2.nonce,
                "cognito:groups": ["student"],
            },
            self.priv2,
            algorithm="RS256",
            headers={"kid": "key-2"},
        )
        ident2 = client.validate_id_token(rotated_tok, expected_nonce=req_state2.nonce)
        self.assertEqual(ident2.role, Role.STUDENT)

        logout_url = client.build_logout_url(post_logout_redirect_uri="https://app.example.test/")
        self.assertIn("/logout", logout_url)

    def test_rejects_bad_sig_issuer_aud_exp_nbf_nonce_and_untrusted_email_role(self) -> None:
        client = self._make_client(lambda _f: {})
        now = int(time.time())
        base = {
            "iss": self.issuer,
            "aud": self.client_id,
            "sub": "u1",
            "iat": now,
            "exp": now + 300,
            "nonce": "n1",
            "cognito:groups": ["student"],
        }

        # Bad signature (signed by priv2 while JWKS only has key-1)
        bad_sig = jwt.encode(base, self.priv2, algorithm="RS256", headers={"kid": "key-1"})
        with self.assertRaises(OIDCAuthenticationError):
            client.validate_id_token(bad_sig, expected_nonce="n1")

        # Wrong issuer
        wrong_iss = jwt.encode({**base, "iss": "https://evil.example"}, self.priv1, algorithm="RS256", headers={"kid": "key-1"})
        with self.assertRaises(OIDCAuthenticationError):
            client.validate_id_token(wrong_iss, expected_nonce="n1")

        # Wrong audience
        wrong_aud = jwt.encode({**base, "aud": "other-client"}, self.priv1, algorithm="RS256", headers={"kid": "key-1"})
        with self.assertRaises(OIDCAuthenticationError):
            client.validate_id_token(wrong_aud, expected_nonce="n1")

        # Expired token
        expired = jwt.encode({**base, "exp": now - 120}, self.priv1, algorithm="RS256", headers={"kid": "key-1"})
        with self.assertRaises(OIDCAuthenticationError):
            client.validate_id_token(expired, expected_nonce="n1")

        # Future nbf
        future_nbf = jwt.encode({**base, "nbf": now + 300}, self.priv1, algorithm="RS256", headers={"kid": "key-1"})
        with self.assertRaises(OIDCAuthenticationError):
            client.validate_id_token(future_nbf, expected_nonce="n1")

        # Wrong nonce
        valid_tok = jwt.encode(base, self.priv1, algorithm="RS256", headers={"kid": "key-1"})
        with self.assertRaises(OIDCAuthenticationError):
            client.validate_id_token(valid_tok, expected_nonce="wrong-nonce")

        # Email alone + untrusted profile role must default-deny
        email_only = jwt.encode(
            {
                "iss": self.issuer,
                "aud": self.client_id,
                "sub": "u2",
                "iat": now,
                "exp": now + 300,
                "nonce": "n1",
                "email": "boss@example.test",
                "email_verified": True,
                "profile": "admin",
                "cognito:groups": ["unknown_group"],
            },
            self.priv1,
            algorithm="RS256",
            headers={"kid": "key-1"},
        )
        with self.assertRaises(OIDCAuthorizationError):
            client.validate_id_token(email_only, expected_nonce="n1")

    def test_unavailable_discovery_and_cookie_attributes(self) -> None:
        down_client = self._make_client(lambda _f: {}, fail_discovery=True)
        with self.assertRaises(OIDCUnavailableError):
            down_client.create_authorization_url()

        with self.assertRaises(OIDCConfigError):
            OIDCConfig(
                issuer="http://remote-insecure.example.com",
                client_id="cid",
                redirect_uri="https://app.example.test/cb",
            )

        attrs = get_cookie_security_attributes(https_enforced=True)
        self.assertTrue(attrs["httponly"])
        self.assertTrue(attrs["secure"])
        self.assertEqual(attrs["samesite"], "Lax")

        # verify_cloud_identity fails closed when unconfigured
        ok, _, _ = verify_cloud_identity("dummy.jwt.token")
        self.assertFalse(ok)


class TestPart4And5SecretsAndEncryptedBackups(unittest.TestCase):
    def test_fake_aws_secrets_manager_adapter(self) -> None:
        class FakeSMClient:
            def __init__(self) -> None:
                self.calls = []

            def get_secret_value(self, SecretId: str, VersionStage: str = "AWSCURRENT"):
                self.calls.append((SecretId, VersionStage))
                if SecretId == "nexaquery/prod/session_secret":
                    return {"SecretString": json.dumps({"session_secret": "aws-sm-secret-value-123456"})}
                if SecretId == "nexaquery/prod/empty":
                    return {"SecretString": "   "}
                raise RuntimeError("ResourceNotFoundException")

        fake = FakeSMClient()
        provider = AwsSecretsManagerProvider(client=fake, prefix="nexaquery/prod/")
        val = provider.get_secret("session_secret", domain=SecretDomain.SESSION_SIGNING)
        self.assertEqual(val, "aws-sm-secret-value-123456")
        self.assertEqual(fake.calls[0], ("nexaquery/prod/session_secret", "AWSCURRENT"))

        with self.assertRaises(SecretMissingError):
            provider.get_secret("empty")
        with self.assertRaises(SecretError):
            provider.get_secret("missing_secret")

    def test_encrypted_backup_wrong_key_corrupt_ciphertext_and_missing_manifest(self) -> None:
        key_b64 = generate_backup_key_b64()
        key = decode_backup_key(key_b64)
        wrong_key = decode_backup_key(generate_backup_key_b64())

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "src"
            bkp_root = td_path / "backups"
            restore_dst = td_path / "restored"

            (src / "code" / "streamlit-app").mkdir(parents=True)
            (src / "code" / "streamlit-app" / "feedback_log.jsonl").write_text('{"id":"fb-enc"}\n', encoding="utf-8")

            bkp_dir = create_backup(src, bkp_root, label="enc", encryption_key=key)
            self.assertFalse((bkp_dir / "files").exists())
            self.assertTrue((bkp_dir / "backup_payload.enc").is_file())

            # Correct key verifies and restores
            ok, msg = verify_backup(bkp_dir, encryption_key=key)
            self.assertTrue(ok, msg)
            res = restore_backup(bkp_dir, restore_dst, live_root=src, encryption_key=key)
            self.assertEqual(res["restored_count"], 1)

            # Wrong key fails closed
            ok_wrong, _ = verify_backup(bkp_dir, encryption_key=wrong_key)
            self.assertFalse(ok_wrong)
            with self.assertRaises(RuntimeError):
                restore_backup(bkp_dir, restore_dst, live_root=src, encryption_key=wrong_key)

            # Corrupted ciphertext fails closed and leaves restored file untouched
            enc_file = bkp_dir / "backup_payload.enc"
            raw = bytearray(enc_file.read_bytes())
            raw[-1] ^= 0xFF
            enc_file.write_bytes(bytes(raw))
            ok_corrupt, _ = verify_backup(bkp_dir, encryption_key=key)
            self.assertFalse(ok_corrupt)

            # Missing manifest fails closed
            (bkp_dir / "backup_manifest.json").unlink()
            ok_nomani, _ = verify_backup(bkp_dir, encryption_key=key)
            self.assertFalse(ok_nomani)

    def test_readiness_fails_when_required_shared_persistence_missing(self) -> None:
        orig_req = os.environ.get("NEXAQUERY_REQUIRE_SHARED_PERSISTENCE")
        orig_dsn = os.environ.pop("NEXAQUERY_DATABASE_URL", None)
        try:
            os.environ["NEXAQUERY_REQUIRE_SHARED_PERSISTENCE"] = "true"
            with self.assertRaises(PersistenceConfigError):
                create_shared_store_from_env()
            status = get_readiness_status()
            self.assertFalse(status["ready"])
            self.assertFalse(status["checks"]["persistence"]["ready"])
        finally:
            os.environ.pop("NEXAQUERY_REQUIRE_SHARED_PERSISTENCE", None)
            if orig_req is not None:
                os.environ["NEXAQUERY_REQUIRE_SHARED_PERSISTENCE"] = orig_req
            if orig_dsn is not None:
                os.environ["NEXAQUERY_DATABASE_URL"] = orig_dsn


if __name__ == "__main__":
    unittest.main()
