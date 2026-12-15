"""
Safe Backup, Integrity Verification, and Isolated Restore for NexaQuery Staging (Phase S3).

Protects persistent application state with timestamped backups and SHA-256 manifests,
strictly excludes secrets/tokens/.env/caches/.venv, prevents partial backups from
succeeding, and verifies all hashes before committing a restore.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from typing import Any, Dict, List, Optional, Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

PERSISTENT_RELATIVE_PATHS: Tuple[str, ...] = (
    "code/local_runtime/.auth_users.json",
    "code/local_runtime/audit_log.jsonl",
    "code/local_runtime/audit_log.incidents.jsonl",
    "code/streamlit-app/feedback_log.jsonl",
    "code/streamlit-app/approved_examples.jsonl",
    "assets/data_query_data_source/ec2_pricing/active_manifest.json",
    "assets/data_query_data_source/ec2_pricing/ec2_pricing_refreshed.csv",
    "assets/data_query_data_source/ec2_pricing/ec2_pricing_762.csv",
)

FORBIDDEN_SECRET_NAMES: frozenset[str] = frozenset(
    {
        ".session_secret",
        ".env",
        ".protected_local.env",
    }
)

FORBIDDEN_SUFFIXES: Tuple[str, ...] = (
    ".secret",
    ".key",
    ".pem",
    ".token",
    ".lock",
    ".pyc",
)

EXCLUDED_COMPONENTS: Tuple[str, ...] = (
    ".venv",
    ".git",
    ".models",
    "__pycache__",
    "cdk.out",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_forbidden_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if any(part in EXCLUDED_COMPONENTS for part in parts):
        return True
    name = parts[-1] if parts else ""
    if name in FORBIDDEN_SECRET_NAMES or name.startswith(".env."):
        return True
    if any(name.endswith(sfx) for sfx in FORBIDDEN_SUFFIXES):
        return True
    return False


def _discover_persistent_files(source_root: Path) -> List[Path]:
    found: List[Path] = []
    seen: set[str] = set()
    for rel in PERSISTENT_RELATIVE_PATHS:
        if _is_forbidden_path(rel):
            continue
        candidate = source_root / rel
        if candidate.is_file():
            norm = rel.replace("\\", "/")
            seen.add(norm)
            found.append(candidate)

    for search_dir in (source_root / "code", source_root / "assets"):
        if not search_dir.is_dir():
            continue
        for ext in ("*.db", "*.sqlite", "*.sqlite3"):
            for p in search_dir.rglob(ext):
                if not p.is_file():
                    continue
                rel = p.relative_to(source_root).as_posix()
                if _is_forbidden_path(rel) or rel in seen:
                    continue
                seen.add(rel)
                found.append(p)
    return sorted(found, key=lambda p: p.relative_to(source_root).as_posix())


def create_backup(
    source_root: Path,
    backup_root: Path,
    label: Optional[str] = None,
    *,
    encryption_key: Optional[bytes] = None,
) -> Path:
    source_root = source_root.resolve()
    backup_root = backup_root.resolve()
    backup_root.mkdir(parents=True, exist_ok=True)
    if encryption_key is not None and len(encryption_key) != 32:
        raise ValueError("Encryption key must be exactly 32 bytes for AES-256-GCM.")

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    suffix = f"_{label}" if label else ""
    final_dir = backup_root / f"nexaquery_backup_{stamp}{suffix}"
    if final_dir.exists():
        final_dir = backup_root / f"nexaquery_backup_{stamp}_{os.getpid()}{suffix}"

    tmp_dir = backup_root / f".tmp_backup_{stamp}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        files = _discover_persistent_files(source_root)
        if not files:
            raise RuntimeError("No persistent files found to back up.")

        entries: List[Dict[str, Any]] = []
        total_bytes = 0
        files_root = tmp_dir / "files"
        files_root.mkdir(parents=True, exist_ok=True)

        for src in files:
            rel = src.relative_to(source_root).as_posix()
            if _is_forbidden_path(rel):
                raise RuntimeError(f"Refusing to back up forbidden secret/temp path: {rel}")
            dst = files_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

            src_hash = _sha256_file(src)
            dst_hash = _sha256_file(dst)
            if src_hash != dst_hash:
                raise RuntimeError(f"Checksum mismatch during backup copy for {rel}")
            size = dst.stat().st_size
            total_bytes += size
            mtime_utc = datetime.fromtimestamp(
                src.stat().st_mtime, tz=timezone.utc
            ).isoformat()
            entries.append(
                {
                    "relative_path": rel,
                    "size_bytes": size,
                    "sha256": dst_hash,
                    "mtime_utc": mtime_utc,
                }
            )

        manifest: Dict[str, Any] = {
            "schema_version": "1.1.0",
            "created_at_utc": now.isoformat(),
            "file_count": len(entries),
            "total_bytes": total_bytes,
            "encrypted": encryption_key is not None,
            "cipher": "AES-256-GCM" if encryption_key is not None else None,
            "excluded_secrets": sorted(FORBIDDEN_SECRET_NAMES),
            "excluded_suffixes": list(FORBIDDEN_SUFFIXES),
            "excluded_components": list(EXCLUDED_COMPONENTS),
            "files": entries,
        }

        if encryption_key is not None:
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
                for entry in entries:
                    rel = entry["relative_path"]
                    tf.add(files_root / rel, arcname=rel)
            nonce = os.urandom(12)
            aad = f"nexaquery-backup:{manifest['created_at_utc']}:{len(entries)}".encode("utf-8")
            ciphertext = AESGCM(encryption_key).encrypt(nonce, tar_buf.getvalue(), aad)
            enc_path = tmp_dir / "backup_payload.enc"
            enc_path.write_bytes(nonce + ciphertext)
            manifest["payload_file"] = "backup_payload.enc"
            manifest["payload_sha256"] = _sha256_file(enc_path)
            manifest["aad"] = aad.decode("utf-8")
            shutil.rmtree(files_root)

        manifest_path = tmp_dir / "backup_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        ok, msg = verify_backup(tmp_dir, encryption_key=encryption_key)
        if not ok:
            raise RuntimeError(f"Backup self-verification failed: {msg}")

        tmp_dir.rename(final_dir)
        return final_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _decrypt_payload_to_tar_bytes(
    backup_dir: Path, manifest: Dict[str, Any], encryption_key: Optional[bytes]
) -> bytes:
    if encryption_key is None or len(encryption_key) != 32:
        raise RuntimeError("Valid 32-byte encryption key required to verify/restore encrypted backup.")
    enc_path = backup_dir / str(manifest.get("payload_file") or "backup_payload.enc")
    if not enc_path.is_file():
        raise RuntimeError("Missing encrypted backup payload.")
    if _sha256_file(enc_path) != manifest.get("payload_sha256"):
        raise RuntimeError("Encrypted payload SHA-256 mismatch.")
    blob = enc_path.read_bytes()
    if len(blob) < 13:
        raise RuntimeError("Corrupted encrypted backup payload.")
    nonce, ciphertext = blob[:12], blob[12:]
    aad = str(manifest.get("aad") or "").encode("utf-8")
    try:
        return AESGCM(encryption_key).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
        raise RuntimeError("Backup decryption failed: incorrect key or corrupted ciphertext.") from exc


def verify_backup(
    backup_dir: Path, *, encryption_key: Optional[bytes] = None
) -> Tuple[bool, str]:
    backup_dir = backup_dir.resolve()
    manifest_path = backup_dir / "backup_manifest.json"
    if not manifest_path.is_file():
        return False, "Missing backup_manifest.json."

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Unreadable backup manifest ({type(exc).__name__})."

    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        return False, "Backup manifest contains no file entries."

    if manifest.get("encrypted"):
        try:
            tar_bytes = _decrypt_payload_to_tar_bytes(backup_dir, manifest, encryption_key)
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
                members = {m.name: m for m in tf.getmembers() if m.isfile()}
                for entry in entries:
                    rel = str(entry.get("relative_path") or "")
                    if not rel or _is_forbidden_path(rel) or ".." in Path(rel).parts:
                        return False, f"Invalid or forbidden path in manifest: {rel}"
                    m = members.get(rel)
                    if m is None:
                        return False, f"Missing encrypted member: {rel}"
                    extracted = tf.extractfile(m)
                    assert extracted is not None
                    data = extracted.read()
                    if len(data) != entry.get("size_bytes"):
                        return False, f"Size mismatch for {rel}"
                    if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
                        return False, f"SHA-256 mismatch for {rel}"
            return True, f"Verified {len(entries)} encrypted file(s) successfully."
        except Exception as exc:
            return False, str(exc)

    files_root = backup_dir / "files"
    if not files_root.is_dir():
        return False, "Missing files directory."

    expected_rels: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            return False, "Malformed file entry in backup manifest."
        rel = str(entry.get("relative_path") or "")
        expected_hash = str(entry.get("sha256") or "")
        expected_size = entry.get("size_bytes")
        if not rel or _is_forbidden_path(rel) or ".." in Path(rel).parts:
            return False, f"Invalid or forbidden path in manifest: {rel}"
        expected_rels.add(rel)
        target = files_root / rel
        if not target.is_file():
            return False, f"Missing backed-up file: {rel}"
        if target.stat().st_size != expected_size:
            return False, f"Size mismatch for {rel}"
        if _sha256_file(target) != expected_hash:
            return False, f"SHA-256 mismatch for {rel}"

    for p in files_root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(files_root).as_posix()
            if _is_forbidden_path(rel):
                return False, f"Forbidden file present in backup: {rel}"
            if rel not in expected_rels:
                return False, f"Unlisted file present in backup: {rel}"

    return True, f"Verified {len(entries)} file(s) successfully."


def restore_backup(
    backup_dir: Path,
    target_root: Path,
    *,
    allow_live_overwrite: bool = False,
    live_root: Path = DEFAULT_REPO_ROOT,
    encryption_key: Optional[bytes] = None,
) -> Dict[str, Any]:
    backup_dir = backup_dir.resolve()
    target_root = target_root.resolve()
    if target_root == live_root.resolve() and not allow_live_overwrite:
        raise RuntimeError(
            "Refusing destructive restore into live repository root without --allow-live-overwrite."
        )

    ok, msg = verify_backup(backup_dir, encryption_key=encryption_key)
    if not ok:
        raise RuntimeError(f"Backup verification failed before restore: {msg}")

    manifest = json.loads((backup_dir / "backup_manifest.json").read_text(encoding="utf-8"))
    files_root = backup_dir / "files"
    target_root.mkdir(parents=True, exist_ok=True)
    stage_dir = target_root / f".restore_stage_{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=False)

    restored: List[Dict[str, Any]] = []
    try:
        if manifest.get("encrypted"):
            tar_bytes = _decrypt_payload_to_tar_bytes(backup_dir, manifest, encryption_key)
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
                for entry in manifest["files"]:
                    rel = entry["relative_path"]
                    m = tf.getmember(rel)
                    data = tf.extractfile(m).read()  # type: ignore[union-attr]
                    staged = stage_dir / rel
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    staged.write_bytes(data)
                    if _sha256_file(staged) != entry["sha256"]:
                        raise RuntimeError(f"Staged restore SHA-256 mismatch for {rel}")
        else:
            for entry in manifest["files"]:
                rel = entry["relative_path"]
                src = files_root / rel
                staged = stage_dir / rel
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, staged)
                actual_hash = _sha256_file(staged)
                if actual_hash != entry["sha256"]:
                    raise RuntimeError(f"Staged restore SHA-256 mismatch for {rel}")

        for entry in manifest["files"]:
            rel = entry["relative_path"]
            staged = stage_dir / rel
            dest = target_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged, dest)
            restored.append({"relative_path": rel, "sha256": entry["sha256"]})
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "restored_count": len(restored),
        "target_root": str(target_root),
        "files": restored,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safe backup, verification, and isolated restore for NexaQuery."
    )
    parser.add_argument("--backup", action="store_true", help="Create a timestamped backup.")
    parser.add_argument("--verify", type=Path, help="Verify an existing backup directory.")
    parser.add_argument("--restore", type=Path, help="Restore from a verified backup directory.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--backup-root", type=Path, default=DEFAULT_REPO_ROOT / "backups")
    parser.add_argument("--target-root", type=Path, help="Destination root for --restore.")
    parser.add_argument(
        "--allow-live-overwrite",
        action="store_true",
        help="Explicitly allow restoring over the live repository root.",
    )
    args = parser.parse_args(argv)

    if args.backup:
        out_dir = create_backup(args.source_root, args.backup_root)
        manifest = json.loads((out_dir / "backup_manifest.json").read_text(encoding="utf-8"))
        print(
            json.dumps(
                {
                    "status": "backup_created",
                    "backup_dir": str(out_dir),
                    "file_count": manifest["file_count"],
                    "total_bytes": manifest["total_bytes"],
                },
                indent=2,
            )
        )
        return 0

    if args.verify:
        ok, msg = verify_backup(args.verify)
        print(json.dumps({"verified": ok, "message": msg}, indent=2))
        return 0 if ok else 1

    if args.restore:
        if not args.target_root:
            parser.error("--restore requires --target-root")
        res = restore_backup(
            args.restore,
            args.target_root,
            allow_live_overwrite=args.allow_live_overwrite,
            live_root=args.source_root,
        )
        print(json.dumps({"status": "restored", **res}, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
