"""
Secure CLI workflow to provision local NexaQuery user accounts and a
cryptographically strong session secret for PROTECTED_LOCAL mode.

Security guarantees:
- Collects passwords strictly via hidden getpass input (never CLI args or echo).
- Hashes passwords with scrypt via provision_user_to_file().
- Never stores plaintext passwords or hardcodes default credentials.
- Never prints passwords, password hashes, or session secrets.
- Targets Git-ignored paths under code/local_runtime/.
"""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import secrets
import sys
from typing import Callable, Optional

LOCAL_RUNTIME_DIR = Path(__file__).resolve().parent
if str(LOCAL_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_RUNTIME_DIR))

from auth import Role, _validate_secret_bytes, provision_user_to_file  # noqa: E402

DEFAULT_USERS_FILE = LOCAL_RUNTIME_DIR / ".auth_users.json"
DEFAULT_SECRET_FILE = LOCAL_RUNTIME_DIR / ".session_secret"


def ensure_session_secret_file(secret_file: Path = DEFAULT_SECRET_FILE) -> Path:
    """
    Ensure a cryptographically strong session secret file exists without
    printing or logging its contents.
    """
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.exists():
        raw = secret_file.read_text(encoding="utf-8").strip().encode("utf-8")
        _validate_secret_bytes(raw)
        return secret_file

    generated = secrets.token_urlsafe(48)
    _validate_secret_bytes(generated.encode("utf-8"))
    tmp_path = secret_file.with_suffix(f".tmp.{secrets.token_hex(6)}")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(generated + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, secret_file)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return secret_file


def run_interactive_provisioning(
    username: Optional[str] = None,
    role: str = "admin",
    users_file: Path = DEFAULT_USERS_FILE,
    secret_file: Path = DEFAULT_SECRET_FILE,
    input_fn: Callable[[str], str] = input,
    secret_input_fn: Callable[[str], str] = getpass.getpass,
) -> tuple[str, str]:
    """
    Collect username and hidden password, hash/persist via provision_user_to_file,
    and ensure a strong session secret exists. Never returns or prints secrets.
    """
    clean_user = (username if username is not None else input_fn("Admin username: ")).strip()
    if not clean_user or len(clean_user) > 64:
        raise ValueError("Username must be 1..64 characters.")

    parsed_role = Role(role.strip().lower())
    pw1 = secret_input_fn("Password (8..128 chars, hidden): ")
    pw2 = secret_input_fn("Confirm password (hidden): ")
    if pw1 != pw2:
        raise ValueError("Passwords do not match.")

    ensure_session_secret_file(secret_file)
    rec = provision_user_to_file(users_file, clean_user, pw1, parsed_role)
    return rec.username, rec.role.value


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Provision a local NexaQuery user for PROTECTED_LOCAL mode."
    )
    parser.add_argument("--username", help="Username to provision (1..64 chars)")
    parser.add_argument(
        "--role",
        default="admin",
        choices=[r.value for r in Role],
        help="Role to assign (default: admin)",
    )
    parser.add_argument(
        "--users-file",
        type=Path,
        default=DEFAULT_USERS_FILE,
        help="Target Git-ignored JSON users file",
    )
    parser.add_argument(
        "--secret-file",
        type=Path,
        default=DEFAULT_SECRET_FILE,
        help="Target Git-ignored session secret file",
    )
    args = parser.parse_args(argv)

    try:
        uname, assigned_role = run_interactive_provisioning(
            username=args.username,
            role=args.role,
            users_file=args.users_file,
            secret_file=args.secret_file,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Provisioning failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Provisioned user '{uname}' (role={assigned_role}). "
        "Start PROTECTED_LOCAL mode with: code\\local_runtime\\start_protected_local.ps1"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
