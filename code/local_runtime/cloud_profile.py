"""
Streamlit Community Cloud Deployment Profile & Secrets Bridge (Phase 2 / Gap Closure).

- Bridges `st.secrets` -> `os.environ` safely (never overwriting explicit env vars and
  never logging secret values).
- Validates native Streamlit `[auth]` OIDC configuration (for Auth0 + `st.login()` /
  `st.user` / `st.logout()`) and Neon PostgreSQL SSL (`sslmode=require`) independently.
- Enforces explicit RBAC on the namespaced Auth0 role claim (`https://nexaquery.app/roles`)
  with default-deny behavior (never grants privileges from email or profile fields).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from auth import Role


STREAMLIT_CLOUD_PROFILE = "streamlit_cloud"
DEFAULT_AUTH0_ROLE_CLAIM = "https://nexaquery.app/roles"
# Temporary public access switch for Streamlit Cloud; set NEXAQUERY_PUBLIC_GUEST_MODE=false
# (or change this default) to restore mandatory Auth0 login immediately.
DEFAULT_CLOUD_PUBLIC_GUEST_MODE = True
REQUIRED_NATIVE_AUTH_KEYS: Tuple[str, ...] = (
    "redirect_uri",
    "cookie_secret",
    "client_id",
    "client_secret",
    "server_metadata_url",
)


def is_hosted_streamlit_cloud_environment() -> bool:
    """
    Detect hosted Streamlit Community Cloud Linux runtime automatically when
    deployed on share.streamlit.io (even if NEXAQUERY_DEPLOYMENT_PROFILE was omitted).
    """
    return bool(
        (os.environ.get("STREAMLIT_SHARING_MODE") or "").strip()
        or (os.environ.get("STREAMLIT_CLOUD") or "").strip()
        or os.path.exists("/mount/src")
    )


def is_streamlit_cloud_profile() -> bool:
    explicit = (os.environ.get("NEXAQUERY_DEPLOYMENT_PROFILE") or "").strip().lower()
    if explicit:
        return explicit == STREAMLIT_CLOUD_PROFILE
    return is_hosted_streamlit_cloud_environment()


def is_public_guest_mode_enabled() -> bool:
    """
    Determine whether temporary unauthenticated public guest mode is active
    for the Streamlit Community Cloud profile in LOCAL mode.
    Never applies to AWS execution mode or non-cloud local/protected deployments.
    """
    exec_mode = (os.environ.get("NEXAQUERY_EXECUTION_MODE") or "LOCAL").strip().upper()
    if exec_mode == "AWS":
        return False
    if not is_streamlit_cloud_profile():
        return False
    raw = os.environ.get("NEXAQUERY_PUBLIC_GUEST_MODE")
    if raw is None or not raw.strip():
        return DEFAULT_CLOUD_PUBLIC_GUEST_MODE
    cleaned = raw.strip().lower()
    if cleaned in ("true", "1", "yes", "on"):
        return True
    if cleaned in ("false", "0", "no", "off"):
        return False
    return False


def apply_streamlit_secrets_to_env(secrets_mapping: Optional[Mapping[str, Any]] = None) -> int:
    """
    Populate `os.environ` from Streamlit `st.secrets` without overwriting existing env vars.
    Skips `[auth]` so Streamlit's native OIDC section remains intact in `st.secrets`.
    Returns count of keys applied (never logs values).
    """
    source = secrets_mapping
    if source is None:
        try:
            import streamlit as st

            source = st.secrets
        except Exception:
            return 0

    applied = 0
    try:
        items = list(source.items())
    except Exception:
        return 0

    for key, val in items:
        k_top = str(key).strip()
        if k_top == "auth":
            continue
        if isinstance(val, Mapping):
            for sub_k, sub_v in val.items():
                k_str = str(sub_k).strip()
                if k_str and k_str not in os.environ and sub_v is not None:
                    os.environ[k_str] = str(sub_v)
                    applied += 1
        else:
            if k_top and k_top not in os.environ and val is not None:
                os.environ[k_top] = str(val)
                applied += 1
    return applied


def get_native_auth_config(secrets_mapping: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """Read native Streamlit `[auth]` section from `st.secrets` or provided mapping."""
    source = secrets_mapping
    if source is None:
        try:
            import streamlit as st

            source = st.secrets
        except Exception:
            return {}
    try:
        auth_sec = source.get("auth")
    except Exception:
        auth_sec = None
    if not isinstance(auth_sec, Mapping):
        return {}
    return {str(k): str(v).strip() for k, v in auth_sec.items() if v is not None}


def validate_native_auth_config(secrets_mapping: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """Validate Streamlit native `[auth]` OIDC settings for Auth0."""
    auth_cfg = get_native_auth_config(secrets_mapping)
    if not auth_cfg:
        return (
            False,
            "Native Streamlit `[auth]` secrets section is missing. Configure redirect_uri, "
            "cookie_secret, client_id, client_secret, and server_metadata_url.",
        )
    missing = [k for k in REQUIRED_NATIVE_AUTH_KEYS if not auth_cfg.get(k)]
    if missing:
        return False, f"Native `[auth]` configuration is missing required keys: {', '.join(missing)}."
    for k in REQUIRED_NATIVE_AUTH_KEYS:
        if "REPLACE_WITH" in auth_cfg[k] or "YOUR_" in auth_cfg[k]:
            return False, f"Native `[auth].{k}` still contains a placeholder value."

    redir = urlparse(auth_cfg["redirect_uri"])
    if redir.scheme != "https" or not redir.netloc or not redir.path.endswith("/oauth2callback"):
        return (
            False,
            "Native `[auth].redirect_uri` must use HTTPS and end with `/oauth2callback` "
            "(e.g., https://<app>.streamlit.app/oauth2callback).",
        )
    meta = urlparse(auth_cfg["server_metadata_url"])
    if meta.scheme != "https" or not meta.netloc:
        return False, "Native `[auth].server_metadata_url` must be an HTTPS OIDC discovery URL."
    if len(auth_cfg["cookie_secret"]) < 32:
        return False, "Native `[auth].cookie_secret` must be at least 32 characters."
    return True, "Native Streamlit Auth0 `[auth]` configuration valid."


def validate_neon_postgres_dsn(dsn: Optional[str]) -> Tuple[bool, str]:
    """Validate Neon/cloud PostgreSQL DSN requires SSL (`sslmode=require` or `verify-full`)."""
    clean = (dsn or "").strip()
    if not clean:
        return False, "NEXAQUERY_DATABASE_URL is not configured."
    if "USER:PASSWORD@" in clean or "ep-example" in clean:
        return False, "NEXAQUERY_DATABASE_URL still contains placeholder values."
    parsed = urlparse(clean)
    if parsed.scheme not in ("postgresql", "postgres") or not parsed.hostname:
        return False, "NEXAQUERY_DATABASE_URL must be a valid postgresql:// URL."
    qs = parse_qs(parsed.query)
    ssl_modes = [m.lower() for m in qs.get("sslmode", [])]
    is_local = parsed.hostname in ("127.0.0.1", "localhost", "::1")
    if not is_local and not any(m in ("require", "verify-ca", "verify-full") for m in ssl_modes):
        return False, "Cloud PostgreSQL DSN must include sslmode=require (or verify-full)."
    return True, "PostgreSQL DSN configuration valid."


def list_missing_cloud_secret_names(
    secrets_mapping: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Identify missing required and optional Streamlit Cloud secret NAMES only
    without reading or logging secret values.
    """
    from auth import AuthError, get_session_secret_from_env
    from shared_store import get_database_dsn_from_env

    missing_required: list[str] = []
    try:
        get_session_secret_from_env()
    except AuthError:
        missing_required.append("NEXAQUERY_SESSION_SECRET")

    ok_dsn, _ = validate_neon_postgres_dsn(get_database_dsn_from_env())
    if not ok_dsn:
        missing_required.append("NEXAQUERY_DATABASE_URL")

    auth_cfg = get_native_auth_config(secrets_mapping)
    for k in REQUIRED_NATIVE_AUTH_KEYS:
        val = auth_cfg.get(k, "")
        if not val or "REPLACE_WITH" in val or "YOUR_" in val:
            missing_required.append(f"[auth].{k}")

    missing_cloudflare: list[str] = []
    try:
        from answer_generator import get_cloud_llm_config

        cloud_cfg = get_cloud_llm_config()
        if not cloud_cfg.get("configured"):
            missing_cloudflare.extend(cloud_cfg.get("missing_keys") or [])
    except Exception:
        missing_cloudflare.extend(["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"])

    return {
        "missing_required": missing_required,
        "missing_cloudflare_ai": missing_cloudflare,
    }


def validate_streamlit_cloud_config(secrets_mapping: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """
    Fail-closed validation for Streamlit Community Cloud deployment profile.
    Checks session secret, Neon PostgreSQL DSN, and native `[auth]` Auth0 OIDC config.
    """
    from auth import AuthError, get_session_secret_from_env
    from shared_store import get_database_dsn_from_env

    try:
        get_session_secret_from_env()
    except AuthError as exc:
        return False, f"Session secret error: {exc}"

    dsn = get_database_dsn_from_env()
    ok_dsn, dsn_msg = validate_neon_postgres_dsn(dsn)
    if not ok_dsn:
        return False, dsn_msg

    ok_auth, auth_msg = validate_native_auth_config(secrets_mapping)
    if not ok_auth:
        return False, auth_msg

    return True, "Streamlit Community Cloud configuration valid."


def resolve_native_streamlit_user_role_with_status(
    user_claims: Mapping[str, Any],
) -> Tuple[str, Role, str]:
    """
    Resolve subject, RBAC Role, and role provenance status from native Streamlit `st.user` claims.
    Policy:
    - Valid `admin`, `lecturer`, or `student` claim -> assigned Role (`"assigned"`).
    - Missing or empty role claim on an authenticated OIDC identity -> least-privileged `Role.STUDENT`
      (`"default_missing_claim"` / `"default_empty_claim"`).
    - Unknown role values or malformed claim types -> fail closed (`OIDCAuthorizationError`); NEVER
      grant elevated privileges from email, username, profile, user_metadata, or malformed data.
    """
    from oidc_auth import OIDCAuthorizationError

    if not isinstance(user_claims, Mapping):
        raise OIDCAuthorizationError("Access denied: invalid authenticated OIDC user claims.")

    subject = str(user_claims.get("sub") or "").strip()
    if not subject:
        raise OIDCAuthorizationError("Authenticated OIDC user is missing required 'sub' claim.")

    role_claim = (os.environ.get("NEXAQUERY_OIDC_ROLE_CLAIM") or DEFAULT_AUTH0_ROLE_CLAIM).strip()
    if not role_claim:
        raise OIDCAuthorizationError("Access denied: NEXAQUERY_OIDC_ROLE_CLAIM configuration is missing or empty.")

    role_map: Dict[str, Role] = {
        "admin": Role.ADMIN,
        "lecturer": Role.LECTURER,
        "student": Role.STUDENT,
    }
    custom_raw = (os.environ.get("NEXAQUERY_OIDC_GROUP_MAP") or "").strip()
    if custom_raw:
        try:
            parsed = json.loads(custom_raw)
            if not isinstance(parsed, dict) or not parsed:
                raise ValueError("NEXAQUERY_OIDC_GROUP_MAP must be a non-empty JSON object.")
            role_map = {
                str(k).strip().lower(): Role(str(v).strip().lower())
                for k, v in parsed.items()
                if str(k).strip()
            }
            if not role_map:
                raise ValueError("NEXAQUERY_OIDC_GROUP_MAP resolved to an empty mapping.")
        except Exception as exc:
            raise OIDCAuthorizationError("Invalid NEXAQUERY_OIDC_GROUP_MAP configuration.") from exc

    if role_claim not in user_claims or user_claims.get(role_claim) is None:
        return subject, Role.STUDENT, "default_missing_claim"

    raw_val = user_claims.get(role_claim)
    if isinstance(raw_val, str):
        roles_raw = [r.strip().lower() for r in raw_val.split(",") if r.strip()]
    elif isinstance(raw_val, (list, tuple)):
        if not all(isinstance(item, str) for item in raw_val):
            raise OIDCAuthorizationError(
                f"Access denied: malformed RBAC claim '{role_claim}'; expected an array of role strings."
            )
        roles_raw = [item.strip().lower() for item in raw_val if item.strip()]
    else:
        raise OIDCAuthorizationError(
            f"Access denied: malformed RBAC claim '{role_claim}'; expected a role array or role string."
        )

    if not roles_raw:
        return subject, Role.STUDENT, "default_empty_claim"

    mapped = [role_map[r] for r in roles_raw if r in role_map]
    if not mapped:
        raise OIDCAuthorizationError(
            f"Access denied: RBAC claim '{role_claim}' contains only unrecognized roles; "
            "expected an allowed role (admin, lecturer, or student)."
        )

    for candidate in (Role.ADMIN, Role.LECTURER, Role.STUDENT):
        if candidate in mapped:
            return subject, candidate, "assigned"
    raise OIDCAuthorizationError("Access denied: no valid RBAC role mapped.")


def resolve_native_streamlit_user_role(user_claims: Mapping[str, Any]) -> Tuple[str, Role]:
    """Resolve subject and RBAC Role from native Streamlit `st.user` claims."""
    subject, role, _status = resolve_native_streamlit_user_role_with_status(user_claims)
    return subject, role
