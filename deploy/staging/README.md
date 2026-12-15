# NexaQuery Staging Operations (Phase S3)

## 1. Secrets Management (Local Staging vs. Cloud)
Staging never embeds secrets in `docker-compose.yml`, source control, or Docker images.
Docker Compose mounts two host files via `secrets:` into `/run/secrets/`:
- `NEXAQUERY_SESSION_SECRET_FILE` -> `/run/secrets/nexaquery_session_secret` (validated by `auth.py`)
- `NEXAQUERY_STAGING_USERS_FILE` -> `/run/secrets/nexaquery_auth_users` (scrypt-hashed user accounts)

> **Important**: Docker Compose file-backed secrets on this local Windows environment are a **local staging mechanism only** — they are **not** equivalent to AWS Secrets Manager, KMS-encrypted cloud secrets, or managed IAM secret rotation.

### Create & Rotate Local Staging Secrets
Create a new local staging session secret (do not commit):
```powershell
New-Item -ItemType Directory -Force deploy\staging\secrets | Out-Null
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))" | Set-Content -NoNewline deploy\staging\secrets\session_secret.secret
```
To **rotate** the staging session secret, overwrite `deploy\staging\secrets\session_secret.secret` with a fresh `secrets.token_urlsafe(48)` value and restart the Compose stack (`docker compose -f deploy\staging\docker-compose.yml up -d --force-recreate`). Existing in-memory sessions are invalidated automatically on restart.

Reuse your existing `code\local_runtime\.auth_users.json` (or provision a separate staging file with `.\.venv\Scripts\python.exe code\local_runtime\provision_local_auth.py`). Both `NEXAQUERY_SESSION_SECRET_FILE` and `NEXAQUERY_STAGING_USERS_FILE` fail closed if missing, empty, unreadable, or weak.

## 2. Backup & Isolated Restore
Create a timestamped backup with SHA-256 manifest (excludes `.session_secret`, `.env*`, `.venv`, `.git`, `.models`, `*.lock`):
```powershell
.\.venv\Scripts\python.exe scripts\backup_restore_staging.py --backup
```
Verify backup integrity:
```powershell
.\.venv\Scripts\python.exe scripts\backup_restore_staging.py --verify backups\<backup_dir>
```
Perform an isolated restore test (never overwrites live data without `--allow-live-overwrite`):
```powershell
.\.venv\Scripts\python.exe scripts\backup_restore_staging.py --restore backups\<backup_dir> --target-root $env:TEMP\nexaquery_restore_test
```
**Retention proposal (manual, no automatic deletion)**: Retain the last **7 daily** backups and **4 weekly** backups in `backups/` (gitignored) or external encrypted storage. Never delete old backups automatically; prune only manually after verifying newer backups pass `--verify`.

## 3. EC2 Pricing Refresh & Scheduling (Disabled by Default)
`deploy\staging\schedule_pricing_refresh.ps1` supports two non-activating operations and a disabled-by-default Task Scheduler template (`NexaQuery-PricingDryRunCheck`). Neither operation ever passes `--activate`, and concurrent refresh jobs are blocked by an exclusive lock file.

- **Offline pricing check (no network calls, no active changes)**:
  ```powershell
  .\deploy\staging\schedule_pricing_refresh.ps1 -RunDryCheck
  ```
- **Fetch-to-staging refresh (official AWS Bulk Price List -> `staging/` only, never activates)**:
  ```powershell
  .\deploy\staging\schedule_pricing_refresh.ps1 -RunFetchToStaging
  ```
- **Explicit separate activation (manual developer step after reviewing `staging/refresh_manifest.json`)**:
  ```powershell
  .\.venv\Scripts\python.exe scripts\refresh_ec2_pricing.py --activate
  ```
- **Register / disable / unregister scheduled task**:
  - Register (created **disabled by default**): `.\deploy\staging\schedule_pricing_refresh.ps1 -Register -Mode FetchToStaging`
  - Disable if enabled later: `Disable-ScheduledTask -TaskName NexaQuery-PricingDryRunCheck`
  - Unregister: `.\deploy\staging\schedule_pricing_refresh.ps1 -Unregister`
