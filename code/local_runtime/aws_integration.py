"""
Real AWS Service Integration Layer for NexaQuery.

Provides production-oriented boto3 adapters and diagnostics across:
- AWS STS: caller identity verification (account/ARN masked in diagnostics)
- Amazon Bedrock: configurable Converse synthesis + Knowledge Base retrieval
- Amazon S3: bucket security checks and workspace-scoped document storage
- AWS Glue Data Catalog: allowlisted database/table schema discovery
- Amazon Athena: AthenaGuard-enforced read-only SQL execution with polling & timeout

Follows aws-sdk-python-usage patterns:
- Never hardcodes AWS credentials or model IDs without configuration
- Uses typed client exceptions and top-level ClientError handling with secret redaction
- Never silently labels local fallback as AWS/Bedrock execution
- Never makes network calls unless AWS verification or AWS execution is requested
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, PartialCredentialsError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTION_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "action-lambda"
INVOKE_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "invoke-lambda"
for _p in (ACTION_LAMBDA_DIR, INVOKE_LAMBDA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from athena_guard import (  # noqa: E402
    DEFAULT_ALLOWED_COLUMNS,
    DEFAULT_ALLOWED_TABLE,
    AthenaGuard,
    AthenaGuardConfig,
    AthenaGuardError,
    ErrorCategory,
    ValidationResult,
)
from security import (  # noqa: E402
    get_operating_profile,
    inspect_aws_runtime_status,
    redact_error_details,
)


MODE_LOCAL_DEVELOPMENT = "LOCAL_DEVELOPMENT"
MODE_CURRENT_CLOUD_HOSTING = "CURRENT_CLOUD_HOSTING"
MODE_AWS_PRODUCTION = "AWS_PRODUCTION"

VALID_DETAILED_MODES: frozenset[str] = frozenset(
    {MODE_LOCAL_DEVELOPMENT, MODE_CURRENT_CLOUD_HOSTING, MODE_AWS_PRODUCTION}
)


class AWSIntegrationError(RuntimeError):
    """Raised when an AWS configuration, permission, or service check fails."""


def get_configured_bedrock_model_id() -> str:
    """Return configured Bedrock model ID from environment/secrets, or empty string."""
    for env_key in ("BEDROCK_MODEL_ID", "NEXAQUERY_BEDROCK_MODEL_ID"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    return ""


def get_detailed_operating_mode() -> Dict[str, Any]:
    """
    Resolve which of the three operating modes is active:
    1. LOCAL_DEVELOPMENT: Local runtime, no AWS calls, no AWS claims.
    2. CURRENT_CLOUD_HOSTING: Streamlit Community Cloud + Neon PostgreSQL,
       supporting optional AWS credentials from env without exposing secrets.
    3. AWS_PRODUCTION: Explicit NEXAQUERY_EXECUTION_MODE=AWS with live boto3 adapters.
    """
    profile = get_operating_profile()
    from cloud_profile import is_streamlit_cloud_profile

    is_cloud_host = is_streamlit_cloud_profile()
    aws_stat = inspect_aws_runtime_status()
    model_id = get_configured_bedrock_model_id()
    s3_bucket = (os.environ.get("NEXAQUERY_S3_BUCKET") or "").strip()
    glue_db = (os.environ.get("GLUE_DATABASE_NAME") or os.environ.get("TEXT2SQL_DATABASE") or "").strip()
    athena_wg = (os.environ.get("ATHENA_WORKGROUP") or "").strip()
    kb_id = (os.environ.get("KNOWLEDGEBASE_ID") or "").strip()
    lambda_fn = (os.environ.get("LAMBDA_FUNCTION_NAME") or "").strip()

    if profile == "AWS":
        mode_id = MODE_AWS_PRODUCTION
        label = "AWS Production Mode"
        description = (
            "Uses configured AWS boto3 integrations (Bedrock, S3, Glue, Athena) and "
            "fails closed when credentials or permissions are missing."
        )
    elif is_cloud_host:
        mode_id = MODE_CURRENT_CLOUD_HOSTING
        label = "Current Cloud Hosting (Streamlit Cloud + Neon)"
        description = (
            "Runs on Streamlit Community Cloud with Neon PostgreSQL persistence. "
            "Supports AWS credentials via environment/secrets when switched to AWS mode."
        )
    else:
        mode_id = MODE_LOCAL_DEVELOPMENT
        label = "Local Development Mode"
        description = (
            "Runs offline with local SQLite/Duck/BM25 and optional local Ollama/NLI. "
            "Does not require or pretend AWS services are connected."
        )

    return {
        "mode_id": mode_id,
        "label": label,
        "description": description,
        "profile": profile,
        "is_aws_mode": profile == "AWS",
        "is_cloud_host": is_cloud_host,
        "aws_credentials_present": bool(aws_stat.get("aws_credentials_present")),
        "credential_source": aws_stat.get("credential_source", "none"),
        "region": aws_stat.get("region", "NOT SET"),
        "bedrock_model_configured": bool(model_id),
        "bedrock_model_id": model_id or "NOT SET",
        "knowledge_base_configured": bool(kb_id),
        "s3_bucket_configured": bool(s3_bucket),
        "glue_database_configured": bool(glue_db),
        "athena_workgroup_configured": bool(athena_wg),
        "lambda_configured": bool(lambda_fn),
    }


def _classify_aws_client_error(exc: Exception) -> Tuple[str, str]:
    """Return safe (status_code, non_secret_message) for botocore/AWS exceptions."""
    if isinstance(exc, (NoCredentialsError, PartialCredentialsError)):
        return "MISSING_CREDENTIALS", "AWS credentials are missing or incomplete."
    if isinstance(exc, ClientError):
        err = exc.response.get("Error") or {}
        code = str(err.get("Code") or "ClientError")
        msg = redact_error_details(err.get("Message") or str(exc), max_chars=180)
        low = code.lower()
        if any(k in low for k in ("accessdenied", "unauthorized", "invalidclienttoken", "expiredtoken")):
            return "PERMISSION_DENIED", f"{code}: {msg}"
        if "throttl" in low or "tooManyRequests" in code:
            return "THROTTLED", f"{code}: {msg}"
        if any(k in low for k in ("notfound", "nosuchbucket", "entitynotfound", "resourcenotfound")):
            return "NOT_FOUND", f"{code}: {msg}"
        return "AWS_ERROR", f"{code}: {msg}"
    if isinstance(exc, BotoCoreError):
        return "CONNECTION_ERROR", redact_error_details(exc, max_chars=180)
    return "ERROR", redact_error_details(exc, max_chars=180)


def verify_aws_service_connections(
    *,
    region_name: Optional[str] = None,
    sts_client: Any = None,
    s3_client: Any = None,
    glue_client: Any = None,
    athena_client: Any = None,
    bedrock_client: Any = None,
    bedrock_agent_runtime_client: Any = None,
) -> Dict[str, Any]:
    """
    Perform live verification of AWS identity and configured AWS services.
    Only invoked when explicitly requested or when AWS mode is active.
    Never exposes access keys, session tokens, or full account numbers.
    """
    mode_info = get_detailed_operating_mode()
    region = (
        region_name
        or os.environ.get("AWS_REGION")
        or os.environ.get("REGION_NAME")
        or os.environ.get("AWS_DEFAULT_REGION")
        or ""
    ).strip()
    checked_at = datetime.now(timezone.utc).isoformat()

    services: Dict[str, Dict[str, Any]] = {}

    if not region:
        return {
            "checked_at": checked_at,
            "mode_id": mode_info["mode_id"],
            "region": "NOT SET",
            "identity_verified": False,
            "all_required_connected": False,
            "services": {
                "sts": {"status": "NOT_CONFIGURED", "connected": False, "detail": "AWS_REGION is not configured."}
            },
        }

    # 1. STS Caller Identity
    identity_verified = False
    account_masked = "UNAVAILABLE"
    try:
        c_sts = sts_client or boto3.client("sts", region_name=region)
        ident = c_sts.get_caller_identity()
        acct = str(ident.get("Account") or "")
        if len(acct) >= 4:
            account_masked = f"****{acct[-4:]}"
        identity_verified = True
        services["sts"] = {
            "status": "CONNECTED",
            "connected": True,
            "detail": f"Identity verified (account {account_masked}, region {region}).",
        }
    except Exception as exc:
        st_code, st_msg = _classify_aws_client_error(exc)
        services["sts"] = {"status": st_code, "connected": False, "detail": st_msg}

    # 2. Amazon S3 (bucket reachability + BlockPublicAccess enforcement)
    s3_bucket = (os.environ.get("NEXAQUERY_S3_BUCKET") or os.environ.get("ATHENA_BUCKET_NAME") or "").strip()
    if not s3_bucket:
        services["s3"] = {
            "status": "NOT_CONFIGURED",
            "connected": False,
            "detail": "NEXAQUERY_S3_BUCKET is not set.",
        }
    elif not identity_verified and s3_client is None:
        services["s3"] = {
            "status": "BLOCKED_NO_IDENTITY",
            "connected": False,
            "detail": "Skipped live S3 check because STS identity failed.",
        }
    else:
        try:
            c_s3 = s3_client or boto3.client("s3", region_name=region)
            c_s3.head_bucket(Bucket=s3_bucket)
            public_block_note = "public access block unverified"
            try:
                pab = c_s3.get_public_access_block(Bucket=s3_bucket)
                cfg = pab.get("PublicAccessBlockConfiguration") or {}
                if all(
                    bool(cfg.get(k))
                    for k in (
                        "BlockPublicAcls",
                        "IgnorePublicAcls",
                        "BlockPublicPolicy",
                        "RestrictPublicBuckets",
                    )
                ):
                    public_block_note = "BlockPublicAccess enforced"
            except ClientError:
                pass
            services["s3"] = {
                "status": "CONNECTED",
                "connected": True,
                "detail": f"Bucket '{s3_bucket}' reachable ({public_block_note}).",
            }
        except Exception as exc:
            st_code, st_msg = _classify_aws_client_error(exc)
            services["s3"] = {"status": st_code, "connected": False, "detail": st_msg}

    # 3. AWS Glue Data Catalog
    glue_db = (os.environ.get("GLUE_DATABASE_NAME") or os.environ.get("TEXT2SQL_DATABASE") or "").strip()
    if not glue_db:
        services["glue"] = {
            "status": "NOT_CONFIGURED",
            "connected": False,
            "detail": "GLUE_DATABASE_NAME is not set.",
        }
    elif not identity_verified and glue_client is None:
        services["glue"] = {
            "status": "BLOCKED_NO_IDENTITY",
            "connected": False,
            "detail": "Skipped live Glue check because STS identity failed.",
        }
    else:
        try:
            c_glue = glue_client or boto3.client("glue", region_name=region)
            c_glue.get_database(Name=glue_db)
            tbl_resp = c_glue.get_tables(DatabaseName=glue_db)
            tbl_count = len(tbl_resp.get("TableList") or [])
            services["glue"] = {
                "status": "CONNECTED",
                "connected": True,
                "detail": f"Database '{glue_db}' accessible ({tbl_count} table(s)).",
            }
        except Exception as exc:
            st_code, st_msg = _classify_aws_client_error(exc)
            services["glue"] = {"status": st_code, "connected": False, "detail": st_msg}

    # 4. Amazon Athena
    wg_name = (os.environ.get("ATHENA_WORKGROUP") or "").strip()
    if not wg_name:
        services["athena"] = {
            "status": "NOT_CONFIGURED",
            "connected": False,
            "detail": "ATHENA_WORKGROUP is not set.",
        }
    elif not identity_verified and athena_client is None:
        services["athena"] = {
            "status": "BLOCKED_NO_IDENTITY",
            "connected": False,
            "detail": "Skipped live Athena check because STS identity failed.",
        }
    else:
        try:
            c_ath = athena_client or boto3.client("athena", region_name=region)
            wg_resp = c_ath.get_work_group(WorkGroup=wg_name)
            wg_state = ((wg_resp.get("WorkGroup") or {}).get("State") or "UNKNOWN").upper()
            services["athena"] = {
                "status": "CONNECTED" if wg_state == "ENABLED" else "DISABLED",
                "connected": wg_state == "ENABLED",
                "detail": f"WorkGroup '{wg_name}' state: {wg_state}.",
            }
        except Exception as exc:
            st_code, st_msg = _classify_aws_client_error(exc)
            services["athena"] = {"status": st_code, "connected": False, "detail": st_msg}

    # 5. Amazon Bedrock
    model_id = get_configured_bedrock_model_id()
    kb_id = (os.environ.get("KNOWLEDGEBASE_ID") or "").strip()
    if not model_id:
        services["bedrock"] = {
            "status": "NOT_CONFIGURED",
            "connected": False,
            "detail": "BEDROCK_MODEL_ID is not set (never hardcoded).",
        }
    elif not identity_verified and bedrock_client is None:
        services["bedrock"] = {
            "status": "BLOCKED_NO_IDENTITY",
            "connected": False,
            "detail": "Skipped live Bedrock check because STS identity failed.",
        }
    else:
        try:
            c_br = bedrock_client or boto3.client("bedrock", region_name=region)
            if ":" in model_id and model_id.startswith("us."):
                # Cross-region inference profile ID; validate Bedrock control plane access
                c_br.list_inference_profiles(maxResults=5)
            else:
                c_br.get_foundation_model(modelIdentifier=model_id)
            services["bedrock"] = {
                "status": "CONNECTED",
                "connected": True,
                "detail": f"Bedrock accessible for configured model '{model_id}'.",
            }
        except Exception as exc:
            st_code, st_msg = _classify_aws_client_error(exc)
            services["bedrock"] = {"status": st_code, "connected": False, "detail": st_msg}

    if kb_id:
        if not identity_verified and bedrock_agent_runtime_client is None:
            services["bedrock_kb"] = {
                "status": "BLOCKED_NO_IDENTITY",
                "connected": False,
                "detail": "Skipped Knowledge Base check because STS identity failed.",
            }
        elif bedrock_agent_runtime_client is not None:
            services["bedrock_kb"] = {
                "status": "CONFIGURED",
                "connected": True,
                "detail": f"Knowledge Base ID configured ({kb_id[:6]}...).",
            }
        else:
            services["bedrock_kb"] = {
                "status": "CONFIGURED",
                "connected": identity_verified,
                "detail": f"Knowledge Base ID '{kb_id}' configured (verified at query time).",
            }

    all_ok = bool(identity_verified and services.get("bedrock", {}).get("connected"))
    return {
        "checked_at": checked_at,
        "mode_id": mode_info["mode_id"],
        "region": region,
        "account_masked": account_masked,
        "identity_verified": identity_verified,
        "all_required_connected": all_ok,
        "services": services,
    }


def build_workspace_s3_key(user_id: str, workspace_id: str, filename: str) -> str:
    """Build deterministic user/workspace-isolated S3 object key without exposing raw user IDs."""
    user_digest = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:16]
    safe_ws = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(workspace_id))
    safe_name = "".join(ch if ch.isalnum() or ch in (".", "_", "-") else "_" for ch in Path(filename).name)
    if not safe_name:
        safe_name = "document.bin"
    return f"workspaces/{user_digest}/{safe_ws}/docs/{safe_name}"


class DirectAthenaExecutor:
    """
    Direct boto3 Amazon Athena read-only SQL executor protected by AthenaGuard.

    Enforces:
    - AthenaGuard AST read-only validation, table/column allowlisting, LIMIT <= max_limit
    - Glue/database allowlist restriction
    - Bounded polling timeout with automatic cancel (`stop_query_execution`)
    - Clear distinction for permission denied, throttling, timeout, and empty results
    """

    def __init__(
        self,
        *,
        database_name: Optional[str] = None,
        workgroup: Optional[str] = None,
        output_location: Optional[str] = None,
        region_name: Optional[str] = None,
        guard: Optional[AthenaGuard] = None,
        athena_client: Any = None,
        timeout_seconds: float = 15.0,
        poll_interval_seconds: float = 0.5,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.database_name = (
            database_name
            or os.environ.get("GLUE_DATABASE_NAME")
            or os.environ.get("TEXT2SQL_DATABASE")
            or "ec2_pricing"
        ).strip()
        self.workgroup = (workgroup or os.environ.get("ATHENA_WORKGROUP") or "nexaquery-workgroup").strip()
        self.output_location = (
            output_location
            or os.environ.get("ATHENA_OUTPUT_LOCATION")
            or (
                f"s3://{os.environ['ATHENA_BUCKET_NAME'].strip()}/athena-results/"
                if (os.environ.get("ATHENA_BUCKET_NAME") or "").strip()
                else ""
            )
        ).strip()
        self.region_name = (
            region_name
            or os.environ.get("AWS_REGION")
            or os.environ.get("REGION_NAME")
            or ""
        ).strip() or None
        self.guard = guard or AthenaGuard(
            AthenaGuardConfig(
                allowed_tables=frozenset({DEFAULT_ALLOWED_TABLE}),
                allowed_columns_by_table={DEFAULT_ALLOWED_TABLE: DEFAULT_ALLOWED_COLUMNS},
                allowed_schemas=frozenset({self.database_name.lower()}) if self.database_name else frozenset(),
                max_limit=100,
            )
        )
        self._client_obj = athena_client
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._sleep = sleep_fn or time.sleep

    def _client(self):
        if self._client_obj is None:
            self._client_obj = (
                boto3.client("athena", region_name=self.region_name)
                if self.region_name
                else boto3.client("athena")
            )
        return self._client_obj

    def validate_sql(self, sql: str) -> ValidationResult:
        return self.guard.validate_and_prepare(sql)

    def execute_query(self, sql: str) -> Dict[str, Any]:
        """Validate with AthenaGuard and execute read-only SQL via Amazon Athena."""
        validation = self.validate_sql(sql)
        if not validation.is_valid:
            return {
                "success": False,
                "execution_status": "blocked",
                "sql_executed": None,
                "rows": [],
                "columns": [],
                "row_count": 0,
                "athena_query_id": None,
                "error_category": (
                    validation.error_category.value
                    if validation.error_category
                    else ErrorCategory.SQL_VALIDATION_ERROR.value
                ),
                "error_message": validation.error_message or "Blocked by AthenaGuard.",
                "backend": "aws_athena_direct",
                "is_live_aws": True,
            }

        safe_sql = validation.normalized_sql or sql
        client = self._client()
        start_kwargs: Dict[str, Any] = {
            "QueryString": safe_sql,
            "QueryExecutionContext": {"Database": self.database_name},
            "WorkGroup": self.workgroup,
        }
        if self.output_location:
            start_kwargs["ResultConfiguration"] = {"OutputLocation": self.output_location}

        query_id: Optional[str] = None
        try:
            start_resp = client.start_query_execution(**start_kwargs)
            query_id = str(start_resp.get("QueryExecutionId") or "")
            if not query_id:
                raise AWSIntegrationError("Athena did not return a QueryExecutionId.")

            deadline = time.monotonic() + self.timeout_seconds
            state = "QUEUED"
            status_obj: Dict[str, Any] = {}
            stats_obj: Dict[str, Any] = {}
            while True:
                exec_resp = client.get_query_execution(QueryExecutionId=query_id)
                q_exec = exec_resp.get("QueryExecution") or {}
                status_obj = q_exec.get("Status") or {}
                stats_obj = q_exec.get("Statistics") or {}
                state = str(status_obj.get("State") or "UNKNOWN").upper()
                if state in ("SUCCEEDED", "FAILED", "CANCELLED"):
                    break
                if time.monotonic() >= deadline:
                    try:
                        client.stop_query_execution(QueryExecutionId=query_id)
                    except Exception:
                        pass
                    return {
                        "success": False,
                        "execution_status": "timeout",
                        "sql_executed": safe_sql,
                        "rows": [],
                        "columns": [],
                        "row_count": 0,
                        "athena_query_id": query_id,
                        "error_category": ErrorCategory.ATHENA_TIMEOUT.value,
                        "error_message": f"Athena query timed out after {self.timeout_seconds:.1f}s.",
                        "backend": "aws_athena_direct",
                        "is_live_aws": True,
                    }
                self._sleep(self.poll_interval_seconds)

            if state != "SUCCEEDED":
                reason = redact_error_details(
                    status_obj.get("StateChangeReason") or f"Athena query ended in state {state}."
                )
                return {
                    "success": False,
                    "execution_status": "failed",
                    "sql_executed": safe_sql,
                    "rows": [],
                    "columns": [],
                    "row_count": 0,
                    "athena_query_id": query_id,
                    "error_category": ErrorCategory.ATHENA_EXECUTION_ERROR.value,
                    "error_message": reason,
                    "backend": "aws_athena_direct",
                    "is_live_aws": True,
                }

            res_resp = client.get_query_results(QueryExecutionId=query_id)
            raw_rows = ((res_resp.get("ResultSet") or {}).get("Rows")) or []
            columns: List[str] = []
            dict_rows: List[Dict[str, Any]] = []
            if raw_rows:
                columns = [str(cell.get("VarCharValue") or "") for cell in (raw_rows[0].get("Data") or [])]
                for row_entry in raw_rows[1:]:
                    vals = [cell.get("VarCharValue") for cell in (row_entry.get("Data") or [])]
                    dict_rows.append(
                        {
                            columns[idx] if idx < len(columns) else f"col_{idx}": vals[idx] if idx < len(vals) else None
                            for idx in range(max(len(columns), len(vals)))
                        }
                    )

            return {
                "success": True,
                "execution_status": "success",
                "sql_executed": safe_sql,
                "rows": dict_rows,
                "columns": columns,
                "row_count": len(dict_rows),
                "empty_result": len(dict_rows) == 0,
                "athena_query_id": query_id,
                "data_scanned_bytes": stats_obj.get("DataScannedInBytes"),
                "execution_time_ms": stats_obj.get("EngineExecutionTimeInMillis"),
                "error_category": None,
                "error_message": None,
                "backend": "aws_athena_direct",
                "is_live_aws": True,
            }
        except (ClientError, BotoCoreError, NoCredentialsError, PartialCredentialsError) as exc:
            err_code, err_msg = _classify_aws_client_error(exc)
            cat = (
                ErrorCategory.ATHENA_PERMISSION_ERROR.value
                if err_code in ("PERMISSION_DENIED", "MISSING_CREDENTIALS")
                else ErrorCategory.ATHENA_EXECUTION_ERROR.value
            )
            return {
                "success": False,
                "execution_status": "failed",
                "sql_executed": safe_sql,
                "rows": [],
                "columns": [],
                "row_count": 0,
                "athena_query_id": query_id,
                "error_category": cat,
                "error_message": err_msg,
                "backend": "aws_athena_direct",
                "is_live_aws": True,
            }


def _collect_workspace_evidence(
    *,
    query: str,
    user_id: Optional[str],
    workspace_id: Optional[str],
    workspace_store: Any,
    object_storage: Any = None,
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    """Retrieve workspace-isolated document passages (and verify S3 object storage metadata if active)."""
    if not (user_id and workspace_id and workspace_store is not None):
        return []
    from workspace_docs import WorkspaceDocumentManager

    doc_mgr = WorkspaceDocumentManager(workspace_store, object_store=object_storage)
    hits = doc_mgr.search_workspace_documents(user_id, workspace_id, query, top_k=top_k)
    items: List[Dict[str, Any]] = []
    for idx, hit in enumerate(hits, start=1):
        items.append(
            {
                "evidence_id": f"ws-doc-{idx}",
                "evidence_type": "document",
                "source_name": hit.get("filename") or "Workspace Document",
                "source_url": f"workspace://{workspace_id}/documents/{hit.get('doc_id')}#chunk-{hit.get('chunk_index', 0)}",
                "document_id": hit.get("doc_id") or "",
                "content": str(hit.get("text") or ""),
                "validation_status": "VALID",
                "freshness_status": "current",
                "source_type": "workspace_document_s3" if getattr(object_storage, "is_live_aws", False) else "workspace_document",
            }
        )
    return items


def execute_aws_mode_query(
    *,
    query: str,
    session_id: str,
    user_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    workspace_store: Any = None,
    clarification_state: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[Sequence[Dict[str, str]]] = None,
    bedrock_runtime_client: Any = None,
    bedrock_agent_runtime_client: Any = None,
    s3_client: Any = None,
    glue_client: Any = None,
    athena_client: Any = None,
    lambda_client: Any = None,
) -> Dict[str, Any]:
    """
    Execute a user query cleanly in AWS_PRODUCTION mode.

    - Fails closed if AWS region/credentials or required configuration are missing.
    - Combines workspace documents (backed by S3 when NEXAQUERY_S3_BUCKET is set) and
      Bedrock Knowledge Bases for DOCUMENT/HYBRID queries.
    - Executes SQL safely via Action Lambda or DirectAthenaExecutor (both guarded by AthenaGuard).
    - Synthesizes answers via BedrockModelProvider with explicit fallback disclosure if
      Bedrock Converse encounters throttling, permission, or model availability errors.
    """
    from flow_router import classify_query
    from evidence import EvidenceItem, EvidenceType, FreshnessStatus, ValidationStatus
    from local_db import LocalEC2Database, generate_local_sql
    from object_storage import S3ObjectStorageProvider
    from service_interfaces import (
        BedrockKnowledgeRetrievalProvider,
        BedrockModelProvider,
    )

    aws_stat = inspect_aws_runtime_status()
    if not aws_stat.get("configured"):
        raise AWSIntegrationError(str(aws_stat.get("reason") or "AWS mode is not configured."))

    model_id = get_configured_bedrock_model_id()
    if not model_id:
        raise AWSIntegrationError(
            "BEDROCK_MODEL_ID must be configured in AWS mode (model IDs are never hardcoded)."
        )

    region = str(aws_stat.get("region") or os.environ.get("AWS_REGION") or "us-east-1")
    decision = classify_query(query, session_context=clarification_state)
    route_name = str(decision.route)

    if route_name in ("UNSUPPORTED", "CLARIFICATION"):
        msg = (
            decision.clarification_question
            if route_name == "CLARIFICATION" and decision.clarification_question
            else decision.reason
            or "This request cannot be answered within the configured NexaQuery scope."
        )
        return {
            "route": decision.to_dict(),
            "answer": msg,
            "source": "No AWS calls required for unsupported or clarification routing.",
            "evidence": [],
            "clarification_state": (
                decision.to_dict() if route_name == "CLARIFICATION" else None
            ),
            "execution_summary": {
                "execution_mode": "AWS",
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "failed_sources": [],
            },
            "ai_provider": {
                "active_provider": "aws_bedrock",
                "configured_provider": "aws_bedrock",
                "provider_invoked": None,
                "model": model_id,
                "inference_executed": False,
                "llm_answer_accepted": False,
                "final_answer_source": "routing_guard",
                "real_model_executed": False,
                "fallback_used": False,
            },
        }

    kb_id = (os.environ.get("KNOWLEDGEBASE_ID") or "").strip()
    action_lambda = (os.environ.get("ACTION_LAMBDA_NAME") or "").strip()
    s3_bucket = (os.environ.get("NEXAQUERY_S3_BUCKET") or "").strip()
    athena_wg = (os.environ.get("ATHENA_WORKGROUP") or "").strip()
    glue_db = (os.environ.get("GLUE_DATABASE_NAME") or os.environ.get("TEXT2SQL_DATABASE") or "ec2_pricing").strip()

    s3_provider = (
        S3ObjectStorageProvider(bucket_name=s3_bucket, s3_client=s3_client, region_name=region)
        if s3_bucket
        else None
    )

    evidence_dicts: List[Dict[str, Any]] = []
    source_statuses = {"knowledge_base": "not_requested", "athena_sql": "not_requested"}
    failed_sources: List[str] = []
    sql_meta: Dict[str, Any] = {}

    if route_name in ("DOCUMENT", "HYBRID"):
        ws_hits = _collect_workspace_evidence(
            query=query,
            user_id=user_id,
            workspace_id=workspace_id,
            workspace_store=workspace_store,
            object_storage=s3_provider,
            top_k=4,
        )
        evidence_dicts.extend(ws_hits)

        if kb_id:
            try:
                kb_prov = BedrockKnowledgeRetrievalProvider(
                    knowledge_base_id=kb_id,
                    bedrock_agent_runtime_client=bedrock_agent_runtime_client
                    or boto3.client("bedrock-agent-runtime", region_name=region),
                )
                kb_hits = kb_prov.retrieve(query, top_k=4)
                for h in kb_hits:
                    evidence_dicts.append(
                        {
                            "evidence_id": h["evidence_id"],
                            "evidence_type": "document",
                            "source_name": h.get("title") or "Bedrock Knowledge Base",
                            "source_url": h.get("source_uri") or "",
                            "document_id": h.get("source_uri") or h["evidence_id"],
                            "content": h.get("text") or "",
                            "validation_status": h.get("validation_status", "VALID"),
                            "freshness_status": "current",
                            "source_type": "bedrock_kb",
                        }
                    )
                source_statuses["knowledge_base"] = "complete" if (kb_hits or ws_hits) else "empty"
            except Exception as exc:
                _, err_msg = _classify_aws_client_error(exc)
                if ws_hits:
                    source_statuses["knowledge_base"] = "partial"
                else:
                    source_statuses["knowledge_base"] = "failed"
                    failed_sources.append(f"knowledge_base ({err_msg})")
        elif ws_hits:
            source_statuses["knowledge_base"] = "complete"
        else:
            source_statuses["knowledge_base"] = "failed"
            failed_sources.append("knowledge_base (KNOWLEDGEBASE_ID not configured and no matching workspace docs)")

    if route_name in ("DATABASE", "HYBRID"):
        if action_lambda:
            from service_interfaces import AthenaSQLExecutionProvider

            ath_prov = AthenaSQLExecutionProvider(
                action_lambda_name=action_lambda,
                lambda_client=lambda_client or boto3.client("lambda", region_name=region),
            )
            sql_res = ath_prov.execute_query(query)
            sql_meta = sql_res
            if sql_res.get("success"):
                source_statuses["athena_sql"] = "complete" if sql_res.get("answer_text") else "empty"
                evidence_dicts.append(
                    {
                        "evidence_id": "aws-sql-1",
                        "evidence_type": "database",
                        "source_name": "Amazon Athena (Action Lambda)",
                        "sql_query_reference": sql_res.get("sql_executed"),
                        "athena_query_id": sql_res.get("athena_query_id"),
                        "content": sql_res.get("answer_text") or "Query returned zero rows.",
                        "validation_status": "VALID",
                        "freshness_status": "current",
                        "source_type": "athena_sql",
                    }
                )
            else:
                source_statuses["athena_sql"] = "failed"
                failed_sources.append(f"athena_sql ({sql_res.get('error_message') or 'failed'})")
        elif athena_wg:
            local_sql = generate_local_sql(query)
            if not local_sql:
                source_statuses["athena_sql"] = "failed"
                failed_sources.append("athena_sql (Unable to translate question into safe read-only SQL)")
            else:
                executor = DirectAthenaExecutor(
                    database_name=glue_db,
                    workgroup=athena_wg,
                    region_name=region,
                    athena_client=athena_client,
                )
                sql_res = executor.execute_query(local_sql)
                sql_meta = sql_res
                if sql_res.get("success"):
                    rows = sql_res.get("rows") or []
                    source_statuses["athena_sql"] = "complete" if rows else "empty"
                    formatted_rows = (
                        "; ".join(
                            ", ".join(f"{k}={v}" for k, v in r.items())
                            for r in rows[:10]
                        )
                        if rows
                        else "Athena read-only query returned 0 matching rows."
                    )
                    evidence_dicts.append(
                        {
                            "evidence_id": "aws-sql-1",
                            "evidence_type": "database",
                            "source_name": f"Amazon Athena ({glue_db})",
                            "sql_query_reference": sql_res.get("sql_executed"),
                            "athena_query_id": sql_res.get("athena_query_id"),
                            "content": formatted_rows,
                            "validation_status": "VALID",
                            "freshness_status": "current",
                            "source_type": "athena_sql",
                        }
                    )
                else:
                    source_statuses["athena_sql"] = "failed"
                    failed_sources.append(f"athena_sql ({sql_res.get('error_message') or 'failed'})")
        else:
            source_statuses["athena_sql"] = "failed"
            failed_sources.append("athena_sql (Neither ACTION_LAMBDA_NAME nor ATHENA_WORKGROUP is configured)")

    # Bedrock Converse grounded synthesis with explicit non-Bedrock fallback
    now_iso = datetime.now(timezone.utc).isoformat()
    valid_ev = [e for e in evidence_dicts if str(e.get("validation_status", "")).upper() in ("VALID", "PARTIAL")]

    bedrock_prov = BedrockModelProvider(
        model_id=model_id,
        bedrock_runtime_client=bedrock_runtime_client or boto3.client("bedrock-runtime", region_name=region),
        region_name=region,
        require_env_model=True,
    )

    if not valid_ev and route_name != "GENERAL_CHAT":
        answer_text = (
            "AWS retrieval completed without validated evidence from Bedrock Knowledge Bases, "
            "S3 workspace documents, or Amazon Athena. "
            + (f"Source details: {'; '.join(failed_sources)}" if failed_sources else "")
        ).strip()
        ai_meta = {
            "active_provider": "aws_bedrock",
            "configured_provider": "aws_bedrock",
            "provider_invoked": "aws_bedrock",
            "model": model_id,
            "inference_executed": False,
            "llm_answer_accepted": False,
            "final_answer_source": "extractive_abstention",
            "real_model_executed": False,
            "is_bedrock": False,
            "fallback_used": False,
            "fallback_reason": "No validated evidence available for Bedrock synthesis.",
        }
    else:
        ev_block = "\n".join(
            f"[{e['evidence_id']}] ({e['source_name']}): {e['content']}" for e in valid_ev
        )
        prompt = (
            "Answer the user question concisely using ONLY the validated evidence below.\n"
            "Cite exact bracketed evidence IDs like [ws-doc-1], [aws-kb-1], or [aws-sql-1].\n"
            "Never invent prices, Spot prices, or citations.\n\n"
            f"Question: {query}\n\n"
            f"Evidence:\n{ev_block or '(General conversation turn — no private workspace evidence required.)'}"
        )
        gen_out = bedrock_prov.generate_with_fallback(
            prompt,
            evidence_items=valid_ev,
            conversation_history=conversation_history,
        )
        answer_text = str(gen_out.get("answer") or "")
        is_bedrock = bool(gen_out.get("is_bedrock"))
        ai_meta = {
            "active_provider": "aws_bedrock" if is_bedrock else "extractive_fallback",
            "configured_provider": "aws_bedrock",
            "provider_invoked": "aws_bedrock",
            "model": model_id if is_bedrock else None,
            "inference_executed": is_bedrock,
            "llm_answer_accepted": is_bedrock,
            "final_answer_source": "bedrock_converse" if is_bedrock else "extractive_fallback",
            "real_model_executed": is_bedrock,
            "is_bedrock": is_bedrock,
            "fallback_used": bool(gen_out.get("fallback_used")),
            "fallback_reason": gen_out.get("fallback_reason"),
        }

    src_lines = []
    for idx, ev in enumerate(valid_ev, start=1):
        ref = ev.get("source_url") or ev.get("sql_query_reference") or ev.get("source_name")
        src_lines.append(f"{idx}. [{ev['evidence_id']}] {ev['source_name']} ({ref})")

    return {
        "route": decision.to_dict(),
        "answer": answer_text,
        "source": "\n".join(src_lines) if src_lines else "No validated AWS source citations returned.",
        "evidence": valid_ev,
        "clarification_state": None,
        "execution_summary": {
            "execution_mode": "AWS",
            "athena_query_id": sql_meta.get("athena_query_id"),
            "sql_executed": sql_meta.get("sql_executed"),
            "row_count": sql_meta.get("row_count"),
            "source_statuses": source_statuses,
            "failed_sources": failed_sources,
            "checked_at": now_iso,
        },
        "ai_provider": ai_meta,
    }
