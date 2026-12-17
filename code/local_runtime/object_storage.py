"""
ObjectStorageProvider interface and Profile A/B adapters (Local S3-Compatible
Filesystem Storage & Amazon S3).

LocalObjectStorageProvider operates solely inside a controlled project data
directory (default: `<repo>/data/local_object_store`), enforces path-traversal
containment, computes SHA-256 checksums, and persists structured sidecar metadata
without requiring AWS credentials.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_OBJECT_STORE_DIR = PROJECT_ROOT / "data" / "local_object_store"
_SAFE_KEY_PART_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ObjectStorageError(RuntimeError):
    """Raised on object storage validation, containment, or I/O failure."""


class ObjectStorageProvider(ABC):
    """Shared interface for object storage across LOCAL_AWS_COMPATIBLE and AWS profiles."""

    provider_id: str = "object_storage_base"
    backend_label: str = "Object Storage"
    is_live_aws: bool = False

    @abstractmethod
    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        document_id: Optional[str] = None,
        content_type: str = "application/octet-stream",
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Store object bytes and return metadata including checksum and document_id."""

    @abstractmethod
    def get_object(self, key: str) -> Dict[str, Any]:
        """Retrieve object bytes and metadata for `key`."""

    @abstractmethod
    def head_object(self, key: str) -> Optional[Dict[str, Any]]:
        """Return object metadata without body if present, else None."""

    @abstractmethod
    def list_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        """List stored object descriptors matching `prefix`."""

    @abstractmethod
    def delete_object(self, key: str) -> bool:
        """Delete object and its metadata for `key`. Return True if removed."""


def _sanitize_object_key(key: str) -> str:
    raw = str(key or "").replace("\\", "/").strip("/")
    if not raw:
        raise ObjectStorageError("Object key must not be empty.")
    parts = [p for p in raw.split("/") if p]
    clean_parts: List[str] = []
    for part in parts:
        if part in (".", ".."):
            raise ObjectStorageError("Invalid object key traversal segment.")
        cleaned = _SAFE_KEY_PART_RE.sub("_", part).strip("_")
        if not cleaned or cleaned.endswith(".meta.json"):
            raise ObjectStorageError("Invalid object key segment.")
        clean_parts.append(cleaned)
    return "/".join(clean_parts)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalObjectStorageProvider(ObjectStorageProvider):
    """
    Controlled local filesystem S3 alternative.
    NEVER calls boto3 and strictly prevents reads/writes outside `root_dir`.
    """

    provider_id = "local_object_storage"
    backend_label = "Local Object Storage Adapter (Controlled Directory)"
    is_live_aws = False

    def __init__(self, root_dir: Optional[Path | str] = None) -> None:
        env_dir = (os.environ.get("NEXAQUERY_LOCAL_OBJECT_STORE_DIR") or "").strip()
        target = Path(root_dir) if root_dir is not None else (
            Path(env_dir) if env_dir else DEFAULT_LOCAL_OBJECT_STORE_DIR
        )
        self.root_dir = target.expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_paths(self, key: str) -> tuple[str, Path, Path]:
        norm_key = _sanitize_object_key(key)
        obj_path = (self.root_dir / norm_key).resolve()
        try:
            obj_path.relative_to(self.root_dir)
        except ValueError as exc:
            raise ObjectStorageError("Resolved object path escapes controlled storage root.") from exc
        meta_path = Path(f"{obj_path}.meta.json")
        return norm_key, obj_path, meta_path

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        document_id: Optional[str] = None,
        content_type: str = "application/octet-stream",
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        if not isinstance(data, (bytes, bytearray)):
            raise ObjectStorageError("Object payload must be bytes.")
        payload = bytes(data)
        norm_key, obj_path, meta_path = self._resolve_paths(key)
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        digest = _sha256_hex(payload)
        doc_id = str(document_id or f"obj-{uuid.uuid4().hex[:12]}")
        now_iso = datetime.now(timezone.utc).isoformat()
        safe_meta = {
            str(k): str(v)
            for k, v in (metadata or {}).items()
            if str(k).strip()
        }
        descriptor = {
            "key": norm_key,
            "document_id": doc_id,
            "content_type": str(content_type or "application/octet-stream"),
            "size_bytes": len(payload),
            "sha256": digest,
            "created_at": now_iso,
            "metadata": safe_meta,
            "storage_provider": self.provider_id,
        }
        obj_path.write_bytes(payload)
        meta_path.write_text(json.dumps(descriptor, indent=2), encoding="utf-8")
        return descriptor

    def get_object(self, key: str) -> Dict[str, Any]:
        norm_key, obj_path, meta_path = self._resolve_paths(key)
        if not obj_path.exists() or not obj_path.is_file():
            raise ObjectStorageError(f"Object not found: '{norm_key}'.")
        body = obj_path.read_bytes()
        meta = self.head_object(norm_key) or {
            "key": norm_key,
            "document_id": "",
            "content_type": "application/octet-stream",
            "size_bytes": len(body),
            "sha256": _sha256_hex(body),
            "metadata": {},
            "storage_provider": self.provider_id,
        }
        if meta.get("sha256") and _sha256_hex(body) != meta["sha256"]:
            raise ObjectStorageError(f"Checksum mismatch for object '{norm_key}'.")
        return {**meta, "body": body}

    def head_object(self, key: str) -> Optional[Dict[str, Any]]:
        norm_key, obj_path, meta_path = self._resolve_paths(key)
        if not obj_path.exists() or not obj_path.is_file():
            return None
        if meta_path.exists():
            try:
                parsed = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    return parsed
            except (OSError, json.JSONDecodeError):
                pass
        body = obj_path.read_bytes()
        return {
            "key": norm_key,
            "document_id": "",
            "content_type": "application/octet-stream",
            "size_bytes": len(body),
            "sha256": _sha256_hex(body),
            "metadata": {},
            "storage_provider": self.provider_id,
        }

    def list_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        clean_prefix = prefix.replace("\\", "/").strip("/") if prefix else ""
        items: List[Dict[str, Any]] = []
        for path in sorted(self.root_dir.rglob("*")):
            if not path.is_file() or path.name.endswith(".meta.json"):
                continue
            rel = path.relative_to(self.root_dir).as_posix()
            if clean_prefix and not rel.startswith(clean_prefix):
                continue
            head = self.head_object(rel)
            if head is not None:
                items.append(head)
        return items

    def delete_object(self, key: str) -> bool:
        _, obj_path, meta_path = self._resolve_paths(key)
        deleted = False
        if obj_path.exists() and obj_path.is_file():
            obj_path.unlink()
            deleted = True
        if meta_path.exists() and meta_path.is_file():
            meta_path.unlink()
        return deleted


class S3ObjectStorageProvider(ObjectStorageProvider):
    """Profile B Amazon S3 adapter (only active when AWS profile & bucket are configured)."""

    provider_id = "aws_s3"
    backend_label = "Amazon S3"
    is_live_aws = True

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        *,
        s3_client: Any = None,
        region_name: Optional[str] = None,
        server_side_encryption: Optional[str] = None,
    ) -> None:
        self.bucket_name = (
            bucket_name or os.environ.get("NEXAQUERY_S3_BUCKET") or ""
        ).strip()
        if not self.bucket_name:
            raise ObjectStorageError("AWS S3 bucket is not configured (NEXAQUERY_S3_BUCKET).")
        self._s3_client = s3_client
        self._region_name = (region_name or os.environ.get("AWS_REGION") or "").strip() or None
        sse_val = server_side_encryption if server_side_encryption is not None else os.environ.get("NEXAQUERY_S3_SSE", "")
        self.server_side_encryption = str(sse_val).strip() or None

    def _client(self):
        if self._s3_client is None:
            import boto3

            self._s3_client = (
                boto3.client("s3", region_name=self._region_name)
                if self._region_name
                else boto3.client("s3")
            )
        return self._s3_client

    def put_object(
        self,
        key: str,
        data: bytes,
        *,
        document_id: Optional[str] = None,
        content_type: str = "application/octet-stream",
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        norm_key = _sanitize_object_key(key)
        digest = _sha256_hex(data)
        doc_id = str(document_id or f"s3-{uuid.uuid4().hex[:12]}")
        s3_meta = {"document_id": doc_id, "sha256": digest, **{str(k): str(v) for k, v in (metadata or {}).items()}}
        put_kwargs: Dict[str, Any] = {
            "Bucket": self.bucket_name,
            "Key": norm_key,
            "Body": data,
            "ContentType": content_type,
            "Metadata": s3_meta,
        }
        if self.server_side_encryption:
            put_kwargs["ServerSideEncryption"] = self.server_side_encryption
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            resp = self._client().put_object(**put_kwargs)
        except (ClientError, BotoCoreError) as exc:
            raise ObjectStorageError(f"S3 upload failed ({type(exc).__name__}).") from exc
        return {
            "key": norm_key,
            "bucket": self.bucket_name,
            "document_id": doc_id,
            "sha256": digest,
            "size_bytes": len(data),
            "etag": str(resp.get("ETag") or ""),
            "storage_provider": self.provider_id,
        }

    def get_object(self, key: str) -> Dict[str, Any]:
        norm_key = _sanitize_object_key(key)
        resp = self._client().get_object(Bucket=self.bucket_name, Key=norm_key)
        body = resp["Body"].read()
        meta = resp.get("Metadata") or {}
        return {
            "key": norm_key,
            "bucket": self.bucket_name,
            "document_id": meta.get("document_id", ""),
            "sha256": meta.get("sha256") or _sha256_hex(body),
            "size_bytes": len(body),
            "content_type": resp.get("ContentType", "application/octet-stream"),
            "metadata": meta,
            "body": body,
            "storage_provider": self.provider_id,
        }

    def head_object(self, key: str) -> Optional[Dict[str, Any]]:
        from botocore.exceptions import ClientError

        norm_key = _sanitize_object_key(key)
        try:
            resp = self._client().head_object(Bucket=self.bucket_name, Key=norm_key)
        except ClientError as exc:
            code = str((exc.response.get("Error") or {}).get("Code") or "")
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        meta = resp.get("Metadata") or {}
        return {
            "key": norm_key,
            "bucket": self.bucket_name,
            "document_id": meta.get("document_id", ""),
            "sha256": meta.get("sha256", ""),
            "size_bytes": int(resp.get("ContentLength") or 0),
            "content_type": resp.get("ContentType", "application/octet-stream"),
            "metadata": meta,
            "storage_provider": self.provider_id,
        }

    def list_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        clean_prefix = prefix.replace("\\", "/").strip("/") if prefix else ""
        kwargs: Dict[str, Any] = {"Bucket": self.bucket_name}
        if clean_prefix:
            kwargs["Prefix"] = clean_prefix
        resp = self._client().list_objects_v2(**kwargs)
        out: List[Dict[str, Any]] = []
        for obj in resp.get("Contents") or []:
            out.append(
                {
                    "key": obj.get("Key", ""),
                    "bucket": self.bucket_name,
                    "size_bytes": int(obj.get("Size") or 0),
                    "etag": str(obj.get("ETag") or ""),
                    "storage_provider": self.provider_id,
                }
            )
        return out

    def delete_object(self, key: str) -> bool:
        norm_key = _sanitize_object_key(key)
        self._client().delete_object(Bucket=self.bucket_name, Key=norm_key)
        return True

