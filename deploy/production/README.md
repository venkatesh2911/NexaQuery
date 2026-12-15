# NexaQuery Production Deployment & Operations Guide (Phase S4)

> **Status**: Configuration and local/simulated verification complete; live cloud/domain/OIDC deployment has **not** been executed.

## 1. OIDC / AWS Cognito Configuration
Configure Authorization Code + PKCE (`S256`) using environment variables:
- `NEXAQUERY_CLOUD_IDP_CONFIGURED=true`
- `NEXAQUERY_OIDC_ISSUER=https://cognito-idp.<region>.amazonaws.com/<user_pool_id>`
- `NEXAQUERY_OIDC_CLIENT_ID=<app_client_id>`
- `NEXAQUERY_OIDC_REDIRECT_URI=https://<domain>/oauth2/callback`
- `NEXAQUERY_OIDC_ROLE_CLAIM=cognito:groups` (default-deny for unrecognized or missing groups; never trusts email alone)

## 2. Secrets & Key Separation
1. **Application & DB Secrets**: Use `NEXAQUERY_SECRETS_PROVIDER=aws_secrets_manager` (IAM task role, zero static access keys) in AWS, or mounted `/run/secrets/*` files in Docker Compose.
2. **Session-Signing Key Rotation**: Store a new >=32-byte random secret under `VersionStage=AWSCURRENT` (or rotate the mounted secret file) and perform a rolling restart. Existing sessions signed with the old key fail closed cleanly.
3. **Backup Encryption Keys**: Stored separately from backup archives (`NEXAQUERY_BACKUP_KEY_FILE` or KMS). Never store the key inside `backups/`.

## 3. Data Retention, RPO/RTO & Off-Site Backups
- **RPO**: <= 24 hours (daily encrypted backup + PostgreSQL WAL/snapshot).
- **RTO**: <= 30 minutes (provision DB, run `restore_backup` into isolated verification target, validate SHA-256 hashes, promote).
- **Retention**: 7 daily, 4 weekly, 3 monthly encrypted backups; never auto-delete without verifying newer backups first.
- **Off-Site Strategy**: Replicate AES-256-GCM encrypted backup bundles (`backup_payload.enc` + `backup_manifest.json`) to an S3 bucket with Versioning, Object Lock (WORM), SSE-KMS, and Public Access Block enabled.

## 4. Rollback Procedure
1. **Application**: Re-deploy previous immutable image tag (`nexaquery-ui:<prev_tag>`).
2. **Pricing Dataset**: Run `scripts/refresh_ec2_pricing.py --activate` only from a verified backup/staged CSV, or restore `ec2_pricing_refreshed.csv` + `active_manifest.json` from the latest verified backup.
3. **Database**: Restore PostgreSQL snapshot/dump and verify `schema_migrations` version.
