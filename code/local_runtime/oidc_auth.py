"""
OpenID Connect (OIDC) Authorization Code + PKCE (S256) Integration for NexaQuery (Part 2).

Designed for AWS Cognito or any standard OIDC provider:
- Authorization Code Flow with PKCE S256
- Cryptographic state + nonce generation, single-use consumption (CSRF & replay protection)
- Redirect URI allowlist validation
- Discovery + JWKS retrieval with safe key-rotation refresh
- Strict RS256/ES256 signature, issuer, audience, exp, nbf, and nonce validation
- Explicit RBAC role/group mapping with default-deny (never trusts email or profile fields)
- Fail-closed behavior when IdP discovery/JWKS/token endpoints are unavailable
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

import jwt
from jwt import PyJWK
from jwt.exceptions import InvalidTokenError

from auth import Role


class OIDCError(Exception):
    """Base error for OIDC authentication/configuration failures."""


class OIDCConfigError(OIDCError):
    """Raised when OIDC configuration is missing or unsafe."""


class OIDCUnavailableError(OIDCError):
    """Raised when the OIDC provider (discovery, JWKS, token endpoint) is unreachable."""


class OIDCAuthenticationError(OIDCError):
    """Raised when OIDC state, nonce, code exchange, or ID token validation fails."""


class OIDCAuthorizationError(OIDCError):
    """Raised when an authenticated OIDC identity lacks an explicitly mapped RBAC role."""


def _base64url_nopad(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def compute_pkce_s256_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return _base64url_nopad(digest)


def _is_loopback_http(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1")


def validate_oidc_url(url: str, *, label: str) -> str:
    clean = (url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme == "https" and parsed.netloc:
        return clean.rstrip("/")
    if _is_loopback_http(clean) and parsed.netloc:
        return clean.rstrip("/")
    raise OIDCConfigError(f"{label} must use HTTPS (or loopback HTTP for local testing).")


def get_cookie_security_attributes(*, https_enforced: bool, max_age_seconds: int = 3600) -> Dict[str, Any]:
    """Return hardened session cookie attributes."""
    return {
        "httponly": True,
        "secure": bool(https_enforced),
        "samesite": "Lax",
        "path": "/",
        "max_age": max(60, int(max_age_seconds)),
    }


@dataclass(frozen=True)
class OIDCConfig:
    issuer: str
    client_id: str
    redirect_uri: str
    allowed_redirect_uris: Tuple[str, ...] = ()
    client_secret: Optional[str] = None
    scopes: Tuple[str, ...] = ("openid", "profile")
    role_claim: str = "cognito:groups"
    group_role_map: Dict[str, Role] = field(
        default_factory=lambda: {
            "admin": Role.ADMIN,
            "nexaquery_admin": Role.ADMIN,
            "lecturer": Role.LECTURER,
            "nexaquery_lecturer": Role.LECTURER,
            "student": Role.STUDENT,
            "nexaquery_student": Role.STUDENT,
        }
    )
    timeout_seconds: float = 5.0
    state_ttl_seconds: int = 300

    def __post_init__(self) -> None:
        if not self.client_id or not self.client_id.strip():
            raise OIDCConfigError("OIDC client_id must be configured.")
        validate_oidc_url(self.issuer, label="OIDC issuer")
        validate_oidc_url(self.redirect_uri, label="OIDC redirect_uri")
        allowed = set(self.allowed_redirect_uris) or {self.redirect_uri}
        for uri in allowed:
            validate_oidc_url(uri, label="OIDC allowed_redirect_uri")
        if self.redirect_uri not in allowed:
            raise OIDCConfigError("OIDC redirect_uri is not in allowed_redirect_uris.")

    @classmethod
    def from_env(cls) -> "OIDCConfig":
        issuer = (os.environ.get("NEXAQUERY_OIDC_ISSUER") or "").strip()
        client_id = (os.environ.get("NEXAQUERY_OIDC_CLIENT_ID") or "").strip()
        redirect_uri = (os.environ.get("NEXAQUERY_OIDC_REDIRECT_URI") or "").strip()
        if not issuer or not client_id or not redirect_uri:
            raise OIDCConfigError(
                "NEXAQUERY_OIDC_ISSUER, NEXAQUERY_OIDC_CLIENT_ID, and NEXAQUERY_OIDC_REDIRECT_URI are required."
            )
        allowed_raw = (os.environ.get("NEXAQUERY_OIDC_ALLOWED_REDIRECT_URIS") or redirect_uri).strip()
        allowed = tuple(u.strip() for u in allowed_raw.split(",") if u.strip())
        role_claim = (os.environ.get("NEXAQUERY_OIDC_ROLE_CLAIM") or "cognito:groups").strip()

        group_map = {
            "admin": Role.ADMIN,
            "nexaquery_admin": Role.ADMIN,
            "lecturer": Role.LECTURER,
            "nexaquery_lecturer": Role.LECTURER,
            "student": Role.STUDENT,
            "nexaquery_student": Role.STUDENT,
        }
        custom_map_raw = (os.environ.get("NEXAQUERY_OIDC_GROUP_MAP") or "").strip()
        if custom_map_raw:
            try:
                parsed_map = json.loads(custom_map_raw)
            except json.JSONDecodeError as exc:
                raise OIDCConfigError("Invalid NEXAQUERY_OIDC_GROUP_MAP JSON.") from exc
            if not isinstance(parsed_map, dict):
                raise OIDCConfigError("NEXAQUERY_OIDC_GROUP_MAP must be a JSON object.")
            group_map = {}
            for grp, role_name in parsed_map.items():
                try:
                    group_map[str(grp).strip()] = Role(str(role_name).strip().lower())
                except ValueError as exc:
                    raise OIDCConfigError(f"Unsupported role '{role_name}' in NEXAQUERY_OIDC_GROUP_MAP.") from exc

        client_secret = (os.environ.get("NEXAQUERY_OIDC_CLIENT_SECRET") or "").strip() or None
        return cls(
            issuer=issuer.rstrip("/"),
            client_id=client_id,
            redirect_uri=redirect_uri,
            allowed_redirect_uris=allowed,
            client_secret=client_secret,
            role_claim=role_claim,
            group_role_map=group_map,
        )


@dataclass(frozen=True)
class OIDCAuthRequestState:
    state: str
    nonce: str
    code_verifier: str
    redirect_uri: str
    created_at: float
    expires_at: float


@dataclass(frozen=True)
class OIDCDiscoveryDoc:
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    end_session_endpoint: Optional[str] = None


@dataclass(frozen=True)
class OIDCIdentity:
    subject: str
    role: Role
    groups: Tuple[str, ...]
    issuer: str
    expires_at: float


def _default_http_get_json(url: str, timeout: float) -> Dict[str, Any]:
    validate_oidc_url(url, label="OIDC endpoint")
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise OIDCUnavailableError(f"OIDC endpoint returned HTTP {resp.status}.")
            return json.loads(resp.read().decode("utf-8"))
    except OIDCError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise OIDCUnavailableError(f"OIDC endpoint unavailable ({type(exc).__name__}).") from exc


def _default_http_post_form(url: str, data: Dict[str, str], timeout: float) -> Dict[str, Any]:
    validate_oidc_url(url, label="OIDC token endpoint")
    body = urllib.parse.urlencode(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise OIDCAuthenticationError(f"OIDC token endpoint returned HTTP {resp.status}.")
            return json.loads(resp.read().decode("utf-8"))
    except OIDCError:
        raise
    except urllib.error.HTTPError as exc:
        raise OIDCAuthenticationError(f"OIDC token exchange rejected (HTTP {exc.code}).") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise OIDCUnavailableError(f"OIDC token endpoint unavailable ({type(exc).__name__}).") from exc


class JWKSCache:
    """Thread-safe JWKS cache with key-rotation refresh."""

    def __init__(
        self,
        jwks_uri: str,
        *,
        http_get_json: Callable[[str, float], Dict[str, Any]] = _default_http_get_json,
        timeout_seconds: float = 5.0,
        ttl_seconds: float = 300.0,
    ) -> None:
        self._jwks_uri = validate_oidc_url(jwks_uri, label="jwks_uri")
        self._http_get_json = http_get_json
        self._timeout = timeout_seconds
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._keys: Dict[str, PyJWK] = {}
        self._fetched_at: float = 0.0

    def _refresh_unlocked(self) -> None:
        payload = self._http_get_json(self._jwks_uri, self._timeout)
        raw_keys = payload.get("keys") if isinstance(payload, dict) else None
        if not isinstance(raw_keys, list) or not raw_keys:
            raise OIDCUnavailableError("JWKS response contained no keys.")
        parsed: Dict[str, PyJWK] = {}
        for jwk_dict in raw_keys:
            if not isinstance(jwk_dict, dict):
                continue
            kid = str(jwk_dict.get("kid") or "")
            if not kid:
                continue
            parsed[kid] = PyJWK.from_dict(jwk_dict)
        if not parsed:
            raise OIDCUnavailableError("JWKS response contained no valid keyed entries.")
        self._keys = parsed
        self._fetched_at = time.time()

    def get_signing_key(self, kid: Optional[str]) -> PyJWK:
        if not kid:
            raise OIDCAuthenticationError("ID token header missing 'kid'.")
        with self._lock:
            now = time.time()
            if not self._keys or (now - self._fetched_at) > self._ttl:
                self._refresh_unlocked()
            if kid in self._keys:
                return self._keys[kid]
            # Key rotation fallback: force refresh once when kid is unknown
            self._refresh_unlocked()
            if kid in self._keys:
                return self._keys[kid]
            raise OIDCAuthenticationError("ID token signing key 'kid' not found in JWKS.")


class OIDCClient:
    """
    Stateful OIDC Authorization Code + PKCE client.
    Supports pluggable state store (in-memory default or shared DB store) and HTTP callables.
    """

    def __init__(
        self,
        config: OIDCConfig,
        *,
        http_get_json: Callable[[str, float], Dict[str, Any]] = _default_http_get_json,
        http_post_form: Callable[[str, Dict[str, str], float], Dict[str, Any]] = _default_http_post_form,
        state_store: Optional[Any] = None,
    ) -> None:
        self.config = config
        self._http_get_json = http_get_json
        self._http_post_form = http_post_form
        self._state_store = state_store
        self._lock = threading.Lock()
        self._states: Dict[str, OIDCAuthRequestState] = {}
        self._discovery: Optional[OIDCDiscoveryDoc] = None
        self._jwks_cache: Optional[JWKSCache] = None

    def get_discovery(self, *, force_refresh: bool = False) -> OIDCDiscoveryDoc:
        with self._lock:
            if self._discovery is not None and not force_refresh:
                return self._discovery
            disc_url = f"{self.config.issuer.rstrip('/')}/.well-known/openid-configuration"
            raw = self._http_get_json(disc_url, self.config.timeout_seconds)
            if not isinstance(raw, dict):
                raise OIDCUnavailableError("Invalid OIDC discovery document.")
            disc_issuer = str(raw.get("issuer") or "").rstrip("/")
            if disc_issuer != self.config.issuer.rstrip("/"):
                raise OIDCAuthenticationError("OIDC discovery issuer mismatch.")
            auth_ep = validate_oidc_url(str(raw.get("authorization_endpoint") or ""), label="authorization_endpoint")
            token_ep = validate_oidc_url(str(raw.get("token_endpoint") or ""), label="token_endpoint")
            jwks_uri = validate_oidc_url(str(raw.get("jwks_uri") or ""), label="jwks_uri")
            end_ep_raw = str(raw.get("end_session_endpoint") or "").strip()
            end_ep = validate_oidc_url(end_ep_raw, label="end_session_endpoint") if end_ep_raw else None
            doc = OIDCDiscoveryDoc(
                issuer=disc_issuer,
                authorization_endpoint=auth_ep,
                token_endpoint=token_ep,
                jwks_uri=jwks_uri,
                end_session_endpoint=end_ep,
            )
            self._discovery = doc
            self._jwks_cache = JWKSCache(
                jwks_uri,
                http_get_json=self._http_get_json,
                timeout_seconds=self.config.timeout_seconds,
            )
            return doc

    def _save_state(self, req_state: OIDCAuthRequestState) -> None:
        if self._state_store is not None:
            self._state_store.save_oidc_state(req_state)
            return
        with self._lock:
            now = time.time()
            expired = [k for k, v in self._states.items() if v.expires_at <= now]
            for k in expired:
                self._states.pop(k, None)
            self._states[req_state.state] = req_state

    def _consume_state(self, state: str) -> OIDCAuthRequestState:
        if not state:
            raise OIDCAuthenticationError("Missing OIDC state parameter.")
        if self._state_store is not None:
            rec = self._state_store.consume_oidc_state(state)
            if rec is None:
                raise OIDCAuthenticationError("Invalid, expired, or replayed OIDC state.")
            return rec
        with self._lock:
            rec = self._states.pop(state, None)
        if rec is None:
            raise OIDCAuthenticationError("Invalid or replayed OIDC state.")
        if rec.expires_at <= time.time():
            raise OIDCAuthenticationError("OIDC state has expired.")
        return rec

    def create_authorization_url(self, *, redirect_uri: Optional[str] = None) -> Tuple[str, OIDCAuthRequestState]:
        target_redirect = (redirect_uri or self.config.redirect_uri).strip()
        allowed = set(self.config.allowed_redirect_uris) or {self.config.redirect_uri}
        if target_redirect not in allowed:
            raise OIDCConfigError("Requested redirect_uri is not allowlisted.")

        disc = self.get_discovery()
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        code_verifier = secrets.token_urlsafe(64)
        challenge = compute_pkce_s256_challenge(code_verifier)
        now = time.time()
        req_state = OIDCAuthRequestState(
            state=state,
            nonce=nonce,
            code_verifier=code_verifier,
            redirect_uri=target_redirect,
            created_at=now,
            expires_at=now + self.config.state_ttl_seconds,
        )
        self._save_state(req_state)

        params = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": self.config.client_id,
                "redirect_uri": target_redirect,
                "scope": " ".join(self.config.scopes),
                "state": state,
                "nonce": nonce,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        sep = "&" if "?" in disc.authorization_endpoint else "?"
        return f"{disc.authorization_endpoint}{sep}{params}", req_state

    def map_claims_to_role(self, claims: Dict[str, Any]) -> Tuple[Role, Tuple[str, ...]]:
        """
        Explicitly map trusted group/role claim to Role.
        Default-deny: never trusts email or untrusted profile attributes.
        """
        raw_val = claims.get(self.config.role_claim)
        if isinstance(raw_val, str):
            groups = [g.strip() for g in raw_val.split(",") if g.strip()]
        elif isinstance(raw_val, (list, tuple)):
            if not all(isinstance(g, str) for g in raw_val):
                raise OIDCAuthorizationError(
                    "Malformed OIDC RBAC role/group claim; expected an array of role strings."
                )
            groups = [g.strip() for g in raw_val if g.strip()]
        else:
            groups = []

        norm_map = {str(k).strip().lower(): v for k, v in self.config.group_role_map.items()}
        mapped: List[Role] = []
        matched_groups: List[str] = []
        for g in groups:
            role = norm_map.get(g.lower())
            if role is not None:
                mapped.append(role)
                matched_groups.append(g.lower())

        if not mapped:
            raise OIDCAuthorizationError(
                "Authenticated OIDC user does not belong to an explicitly authorized role/group."
            )

        # Deterministic precedence if multiple groups exist
        for candidate in (Role.ADMIN, Role.LECTURER, Role.STUDENT):
            if candidate in mapped:
                return candidate, tuple(matched_groups)
        raise OIDCAuthorizationError("No valid RBAC role mapped.")

    def validate_id_token(self, id_token: str, *, expected_nonce: Optional[str]) -> OIDCIdentity:
        if not id_token or not isinstance(id_token, str):
            raise OIDCAuthenticationError("Missing ID token.")
        disc = self.get_discovery()
        assert self._jwks_cache is not None
        try:
            header = jwt.get_unverified_header(id_token)
            alg = str(header.get("alg") or "")
            if alg not in ("RS256", "ES256"):
                raise OIDCAuthenticationError(f"Unsupported ID token algorithm '{alg}'.")
            signing_key = self._jwks_cache.get_signing_key(header.get("kid"))
            claims = jwt.decode(
                id_token,
                signing_key.key,
                algorithms=[alg],
                audience=self.config.client_id,
                issuer=disc.issuer,
                leeway=30,
                options={
                    "require": ["exp", "iat", "iss", "aud", "sub"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_nbf": True,
                    "verify_iat": True,
                    "verify_aud": True,
                    "verify_iss": True,
                },
            )
        except OIDCError:
            raise
        except InvalidTokenError as exc:
            raise OIDCAuthenticationError(f"ID token validation failed ({type(exc).__name__}).") from exc

        sub = str(claims.get("sub") or "").strip()
        if not sub:
            raise OIDCAuthenticationError("ID token missing subject 'sub'.")

        if expected_nonce is not None:
            tok_nonce = str(claims.get("nonce") or "")
            if not tok_nonce or not hmac.compare_digest(tok_nonce, expected_nonce):
                raise OIDCAuthenticationError("ID token nonce mismatch.")

        role, groups = self.map_claims_to_role(claims)
        return OIDCIdentity(
            subject=sub,
            role=role,
            groups=groups,
            issuer=disc.issuer,
            expires_at=float(claims["exp"]),
        )

    def handle_callback(
        self,
        *,
        code: str,
        state: str,
        redirect_uri: Optional[str] = None,
    ) -> OIDCIdentity:
        if not code or not code.strip():
            raise OIDCAuthenticationError("Missing authorization code.")
        req_state = self._consume_state(state)
        eff_redirect = (redirect_uri or req_state.redirect_uri).strip()
        if eff_redirect != req_state.redirect_uri:
            raise OIDCAuthenticationError("Callback redirect_uri does not match authorization request.")

        disc = self.get_discovery()
        form = {
            "grant_type": "authorization_code",
            "code": code.strip(),
            "redirect_uri": req_state.redirect_uri,
            "client_id": self.config.client_id,
            "code_verifier": req_state.code_verifier,
        }
        if self.config.client_secret:
            form["client_secret"] = self.config.client_secret

        token_resp = self._http_post_form(disc.token_endpoint, form, self.config.timeout_seconds)
        id_token = token_resp.get("id_token") if isinstance(token_resp, dict) else None
        return self.validate_id_token(str(id_token or ""), expected_nonce=req_state.nonce)

    def build_logout_url(self, *, post_logout_redirect_uri: Optional[str] = None) -> Optional[str]:
        disc = self.get_discovery()
        if not disc.end_session_endpoint:
            return None
        params: Dict[str, str] = {"client_id": self.config.client_id}
        if post_logout_redirect_uri:
            validate_oidc_url(post_logout_redirect_uri, label="post_logout_redirect_uri")
            params["logout_uri"] = post_logout_redirect_uri
        sep = "&" if "?" in disc.end_session_endpoint else "?"
        return f"{disc.end_session_endpoint}{sep}{urllib.parse.urlencode(params)}"
