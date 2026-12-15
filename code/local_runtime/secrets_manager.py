"""
Production Secrets & Key Management Abstraction for NexaQuery (Part 4).

Separates secret domains:
1. Application runtime secrets (session signing key, DB DSN, OIDC client secret)
2. Backup encryption keys (AES-256-GCM keys stored separately from backup archives)

Supports:
- LocalFileSecretProvider (env var or *_FILE for local / Docker Compose staging)
- AwsSecretsManagerProvider (IAM role / workload identity via boto3, zero static keys)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from enum import Enum
import json
import os
from pathlib import Path
import secrets
from typing import Any, Dict, Optional


class SecretDomain(str, Enum):
    APP_RUNTIME = "app_runtime"
    SESSION_SIGNING = "session_signing"
    BACKUP_ENCRYPTION = "backup_encryption"
    DATABASE_CREDENTIAL = "database_credential"


class SecretError(RuntimeError):
    """Base error for secret retrieval or validation failures (never exposes secret values)."""


class SecretMissingError(SecretError):
    """Raised when a mandatory secret is absent or empty."""


class SecretProvider(ABC):
    @abstractmethod
    def get_secret(self, name: str, *, domain: SecretDomain = SecretDomain.APP_RUNTIME) -> str:
        """Retrieve a secret string; fail closed if missing or unreadable."""


class LocalFileSecretProvider(SecretProvider):
    """Reads secrets from explicit env vars or mounted *_FILE paths."""

    def get_secret(self, name: str, *, domain: SecretDomain = SecretDomain.APP_RUNTIME) -> str:
        env_val = os.environ.get(name)
        if isinstance(env_val, str) and env_val.strip():
            return env_val.strip()

        file_env = os.environ.get(f"{name}_FILE")
        if isinstance(file_env, str) and file_env.strip():
            p = Path(file_env.strip())
            try:
                if not p.is_file():
                    raise SecretMissingError(f"Secret file for '{name}' ({domain.value}) not found.")
                val = p.read_text(encoding="utf-8").strip()
            except SecretError:
                raise
            except OSError as exc:
                raise SecretError(
                    f"Unable to read secret file for '{name}' ({type(exc).__name__})."
                ) from exc
            if not val:
                raise SecretMissingError(f"Secret file for '{name}' is empty.")
            return val

        raise SecretMissingError(f"Mandatory secret '{name}' ({domain.value}) is not configured.")


class AwsSecretsManagerProvider(SecretProvider):
    """
    AWS Secrets Manager adapter using IAM workload identity (no static AWS access keys).
    Supports secret rotation via VersionStage='AWSCURRENT' and JSON key extraction.
    """

    def __init__(
        self,
        *,
        region_name: Optional[str] = None,
        client: Optional[Any] = None,
        prefix: str = "nexaquery/prod/",
    ) -> None:
        self._prefix = prefix
        if client is not None:
            self._client = client
        else:
            import boto3

            self._client = boto3.client("secretsmanager", region_name=region_name)

    def get_secret(self, name: str, *, domain: SecretDomain = SecretDomain.APP_RUNTIME) -> str:
        secret_id = f"{self._prefix}{name}" if not name.startswith(self._prefix) else name
        try:
            resp = self._client.get_secret_value(SecretId=secret_id, VersionStage="AWSCURRENT")
        except Exception as exc:
            raise SecretError(
                f"AWS Secrets Manager lookup failed for '{name}' ({domain.value}, {type(exc).__name__})."
            ) from exc

        raw = resp.get("SecretString") if isinstance(resp, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            raise SecretMissingError(f"AWS secret '{name}' returned empty SecretString.")
        val = raw.strip()
        if val.startswith("{"):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict) and name in parsed and isinstance(parsed[name], str):
                    val = parsed[name].strip()
            except json.JSONDecodeError:
                pass
        if not val:
            raise SecretMissingError(f"AWS secret '{name}' resolved to empty value.")
        return val


def get_secret_provider(client: Optional[Any] = None) -> SecretProvider:
    backend = (os.environ.get("NEXAQUERY_SECRETS_PROVIDER") or "local_file").strip().lower()
    if backend == "aws_secrets_manager":
        prefix = (os.environ.get("NEXAQUERY_AWS_SECRET_PREFIX") or "nexaquery/prod/").strip()
        region = (os.environ.get("AWS_REGION") or "").strip() or None
        return AwsSecretsManagerProvider(region_name=region, client=client, prefix=prefix)
    if backend in ("local_file", "local", ""):
        return LocalFileSecretProvider()
    raise SecretError(f"Unsupported NEXAQUERY_SECRETS_PROVIDER '{backend}'.")


def generate_backup_key_b64() -> str:
    """Generate a fresh 256-bit AES-GCM key encoded as URL-safe base64."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")


def decode_backup_key(raw_key: str) -> bytes:
    """Decode and validate a 32-byte AES-256 backup encryption key."""
    clean = (raw_key or "").strip()
    if not clean:
        raise SecretMissingError("Backup encryption key is empty.")
    try:
        key_bytes = base64.urlsafe_b64decode(clean.encode("ascii"))
    except Exception as exc:
        raise SecretError("Backup encryption key is not valid base64.") from exc
    if len(key_bytes) != 32:
        raise SecretError("Backup encryption key must decode to exactly 32 bytes (256 bits).")
    return key_bytes


def get_secrets_health_summary() -> Dict[str, Any]:
    """Return non-sensitive metadata about configured secret providers (never values)."""
    provider_name = (os.environ.get("NEXAQUERY_SECRETS_PROVIDER") or "local_file").strip().lower()
    return {
        "provider": provider_name,
        "session_secret_configured": bool(
            os.environ.get("NEXAQUERY_SESSION_SECRET") or os.environ.get("NEXAQUERY_SESSION_SECRET_FILE")
        ),
        "backup_key_configured": bool(
            os.environ.get("NEXAQUERY_BACKUP_KEY") or os.environ.get("NEXAQUERY_BACKUP_KEY_FILE")
        ),
    }
