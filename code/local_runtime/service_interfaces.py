"""
Shared Service Interfaces and Dual-Profile Provider Registry for NexaQuery.

Separates:
  - Profile A: LOCAL_AWS_COMPATIBLE (Ollama/Qwen, LocalObjectStorage,
    LocalDocumentRetriever + WorkspaceBM25, LocalSchemaCatalog,
    LocalSQLite/Postgres + AthenaGuard, NexaQuery Flow)
  - Profile B: AWS (Bedrock Converse/Retrieve, Amazon S3, AWS Glue Catalog,
    Amazon Athena + Action Lambda, AWS Direct Bedrock Orchestrator)

Switching profiles never rewrites routing, AthenaGuard, or verification logic,
and Profile A strictly prohibits implicit live AWS execution.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

LOCAL_RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = LOCAL_RUNTIME_DIR.parent.parent
INVOKE_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "invoke-lambda"
ACTION_LAMBDA_DIR = PROJECT_ROOT / "code" / "lambdas" / "action-lambda"

for _p in (str(LOCAL_RUNTIME_DIR), str(INVOKE_LAMBDA_DIR), str(ACTION_LAMBDA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from athena_guard import AthenaGuard, ExecutionRecord, ValidationResult  # noqa: E402
from object_storage import (  # noqa: E402
    LocalObjectStorageProvider,
    ObjectStorageProvider,
    S3ObjectStorageProvider,
)
from security import (  # noqa: E402
    PROFILE_AWS,
    PROFILE_LOCAL_AWS_COMPATIBLE,
    get_operating_profile,
    get_profile_banner,
    inspect_aws_runtime_status,
)


class ProfileBoundaryError(RuntimeError):
    """Raised when an operation attempts to cross an active profile boundary."""


class AWSNotConfiguredError(RuntimeError):
    """Raised when AWS profile is selected without valid AWS config/credentials."""


# ---------------------------------------------------------------------------
# 1. ModelProvider
# ---------------------------------------------------------------------------
class ModelProvider(ABC):
    provider_id: str
    backend_label: str
    is_live_aws: bool

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        conversation_history: Optional[Sequence[Dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Run text inference and return {answer, model, provider_id, is_live_aws, metadata}."""


class LocalOllamaModelProvider(ModelProvider):
    """Profile A ModelProvider wrapping localhost Ollama (Qwen) with safe fallback metadata."""

    provider_id = "local_ollama"
    backend_label = "Local Ollama Inference (Loopback Qwen)"
    is_live_aws = False

    def __init__(self, endpoint: Optional[str] = None, default_model: Optional[str] = None) -> None:
        from answer_generator import DEFAULT_OLLAMA_MODEL, OllamaLocalProvider, inspect_local_llm_runtime

        self._runtime = inspect_local_llm_runtime(probe_localhost=False)
        self._provider = OllamaLocalProvider(
            model_name=default_model or str(self._runtime.get("model") or DEFAULT_OLLAMA_MODEL),
            endpoint=endpoint or str(self._runtime.get("endpoint") or "http://127.0.0.1:11434"),
        )

    def generate(
        self,
        prompt: str,
        *,
        conversation_history: Optional[Sequence[Dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        from answer_generator import OllamaLocalProvider, generate_general_chat_answer

        provider = (
            OllamaLocalProvider(model_name=model, endpoint=self._provider.endpoint)
            if model
            else self._provider
        )
        res = generate_general_chat_answer(
            query=prompt,
            conversation_history=list(conversation_history or []),
            provider_override="ollama",
            model_override=provider.model_name,
            temperature=temperature,
        )
        ai_meta = res.get("ai_provider") or {}
        return {
            "answer": str(res.get("answer") or ""),
            "model": str(ai_meta.get("model") or provider.model_name),
            "provider_id": self.provider_id,
            "backend_label": self.backend_label,
            "is_live_aws": False,
            "metadata": {
                "answer_mode": res.get("answer_mode"),
                "inference_executed": bool(ai_meta.get("inference_executed")),
                "real_model_executed": bool(ai_meta.get("real_model_executed")),
                "fallback_used": bool(ai_meta.get("fallback_used")),
                "fallback_reason": ai_meta.get("fallback_reason"),
                "eval_count": ai_meta.get("eval_count"),
                "prompt_eval_count": ai_meta.get("prompt_eval_count"),
                "latency_ms": ai_meta.get("latency_ms"),
            },
        }


def _read_cdk_configured_model_id() -> str:
    """Load configured default Bedrock model ID from cdk.json without hardcoding in code."""
    cdk_path = PROJECT_ROOT / "cdk.json"
    try:
        data = json.loads(cdk_path.read_text(encoding="utf-8"))
        return str(
            ((data.get("context") or {}).get("config") or {})
            .get("models", {})
            .get("bedrock_agent_foundation_model")
            or ""
        ).strip()
    except Exception:
        return ""


class BedrockModelProvider(ModelProvider):
    """Profile B Amazon Bedrock Converse model provider (never substitutes local Ollama)."""

    provider_id = "aws_bedrock"
    backend_label = "Amazon Bedrock Converse"
    is_live_aws = True

    def __init__(
        self,
        *,
        model_id: Optional[str] = None,
        bedrock_runtime_client: Any = None,
        region_name: Optional[str] = None,
        require_env_model: bool = False,
    ) -> None:
        resolved = (
            model_id
            or os.environ.get("BEDROCK_MODEL_ID")
            or os.environ.get("NEXAQUERY_BEDROCK_MODEL_ID")
            or ""
        ).strip()
        if not resolved:
            if require_env_model:
                raise AWSNotConfiguredError(
                    "BEDROCK_MODEL_ID is not configured (model IDs are never hardcoded)."
                )
            resolved = _read_cdk_configured_model_id()
        if not resolved:
            raise AWSNotConfiguredError(
                "BEDROCK_MODEL_ID is not configured and no cdk.json model configuration was found."
            )
        self.model_id = resolved
        self._client_obj = bedrock_runtime_client
        self._region_name = (region_name or os.environ.get("AWS_REGION") or "").strip() or None

    def _client(self):
        if self._client_obj is None:
            import boto3

            self._client_obj = (
                boto3.client("bedrock-runtime", region_name=self._region_name)
                if self._region_name
                else boto3.client("bedrock-runtime")
            )
        return self._client_obj

    def generate(
        self,
        prompt: str,
        *,
        conversation_history: Optional[Sequence[Dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        from botocore.exceptions import BotoCoreError, ClientError

        target_model = (model or self.model_id).strip()
        if not target_model:
            raise AWSNotConfiguredError("Bedrock modelId must not be empty.")
        messages = []
        for turn in conversation_history or []:
            role = "assistant" if str(turn.get("role", "")).lower() == "assistant" else "user"
            content = str(turn.get("content") or "").strip()
            if content:
                messages.append({"role": role, "content": [{"text": content}]})
        messages.append({"role": "user", "content": [{"text": str(prompt)}]})

        try:
            resp = self._client().converse(
                modelId=target_model,
                messages=messages,
                inferenceConfig={"maxTokens": 700, "temperature": float(temperature)},
            )
        except ClientError as exc:
            err = exc.response.get("Error") or {}
            code = str(err.get("Code") or "ClientError")
            raise RuntimeError(f"Bedrock Converse error ({code}): {err.get('Message') or type(exc).__name__}") from exc
        except BotoCoreError as exc:
            raise RuntimeError(f"Bedrock Converse transport error ({type(exc).__name__}).") from exc

        blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
        text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict)).strip()
        return {
            "answer": text,
            "model": target_model,
            "provider_id": self.provider_id,
            "backend_label": self.backend_label,
            "is_live_aws": True,
            "is_bedrock": True,
            "fallback_used": False,
            "metadata": {
                "usage": resp.get("usage") or {},
                "stop_reason": resp.get("stopReason"),
            },
        }

    def generate_with_fallback(
        self,
        prompt: str,
        *,
        evidence_items: Optional[Sequence[Dict[str, Any]]] = None,
        conversation_history: Optional[Sequence[Dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Attempt Bedrock Converse inference and fall back safely to extractive evidence
        summary on throttling, unavailable models, or permission errors.
        Never labels fallback output as Bedrock inference.
        """
        try:
            out = self.generate(
                prompt,
                conversation_history=conversation_history,
                model=model,
                temperature=temperature,
            )
            if out.get("answer"):
                return out
            reason = "Bedrock returned empty response content."
        except Exception as exc:
            reason = str(exc)

        valid_lines = [
            f"- {str(ev.get('content') or '').strip()} [{ev.get('evidence_id', 'ev')}]"
            for ev in (evidence_items or [])
            if str(ev.get("content") or "").strip()
        ]
        fallback_answer = (
            f"Amazon Bedrock unavailable ({reason}); verified extractive summary:\n"
            + ("\n".join(valid_lines[:6]) if valid_lines else "No validated evidence snippets available.")
        )
        return {
            "answer": fallback_answer,
            "model": None,
            "provider_id": "extractive_fallback",
            "backend_label": "Grounded Extractive Fallback (Not Bedrock)",
            "is_live_aws": False,
            "is_bedrock": False,
            "fallback_used": True,
            "fallback_reason": reason,
            "metadata": {},
        }


# ---------------------------------------------------------------------------
# 2. KnowledgeRetrievalProvider
# ---------------------------------------------------------------------------
class KnowledgeRetrievalProvider(ABC):
    provider_id: str
    backend_label: str
    is_live_aws: bool

    @abstractmethod
    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve ranked grounded passages with citations and provenance."""


class LocalKnowledgeRetrievalProvider(KnowledgeRetrievalProvider):
    """Profile A retrieval wrapping LocalDocumentRetriever + WorkspaceDocumentManager."""

    provider_id = "local_lexical_bm25"
    backend_label = "Local EC2 Lexical Retriever & Workspace BM25"
    is_live_aws = False

    def __init__(
        self,
        doc_retriever: Any = None,
        workspace_doc_manager: Any = None,
    ) -> None:
        from document_retriever import LocalDocumentRetriever

        self._doc_retriever = doc_retriever or LocalDocumentRetriever()
        self._ws_docs = workspace_doc_manager

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if self._ws_docs is not None and user_id and workspace_id:
            for hit in self._ws_docs.search_workspace_documents(
                user_id, workspace_id, query, top_k=top_k
            ):
                results.append(
                    {
                        "evidence_id": hit.get("chunk_id") or hit.get("doc_id") or "ws-doc",
                        "title": hit.get("filename", "Workspace Document"),
                        "text": hit.get("snippet") or hit.get("text") or "",
                        "source_uri": f"workspace://{workspace_id}/{hit.get('filename', '')}",
                        "score": hit.get("score", 0.0),
                        "retrieval_provider": self.provider_id,
                        "is_live_aws": False,
                    }
                )
        remaining = max(1, top_k - len(results)) if results else top_k
        for idx, hit in enumerate(self._doc_retriever.retrieve(query, top_k=remaining), start=1):
            results.append(
                {
                    "evidence_id": hit.document_id or f"local-doc-{idx}",
                    "title": hit.topic,
                    "text": hit.excerpt or hit.text,
                    "source_uri": hit.url,
                    "score": hit.score,
                    "retrieval_provider": self.provider_id,
                    "is_live_aws": False,
                }
            )
        return results[:top_k]


class BedrockKnowledgeRetrievalProvider(KnowledgeRetrievalProvider):
    """Profile B Amazon Bedrock Knowledge Base retriever (calls bedrock_orchestrator)."""

    provider_id = "aws_bedrock_kb"
    backend_label = "Amazon Bedrock Knowledge Base (OpenSearch Serverless)"
    is_live_aws = True

    def __init__(
        self,
        knowledge_base_id: Optional[str] = None,
        *,
        bedrock_agent_runtime_client: Any = None,
    ) -> None:
        self.knowledge_base_id = (
            knowledge_base_id or os.environ.get("KNOWLEDGEBASE_ID") or ""
        ).strip()
        self._client = bedrock_agent_runtime_client

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self.knowledge_base_id:
            raise AWSNotConfiguredError("KNOWLEDGEBASE_ID is not configured for AWS Knowledge Base retrieval.")
        import bedrock_orchestrator

        items, meta = bedrock_orchestrator.retrieve_kb_evidence(
            query,
            knowledge_base_id=self.knowledge_base_id,
            bedrock_agent_runtime_client=self._client,
            max_results=top_k,
        )
        if meta.get("failed"):
            raise RuntimeError(str(meta.get("error") or "Bedrock KB retrieve failed."))
        return [
            {
                "evidence_id": item.evidence_id,
                "title": item.source_name or "AWS KB Document",
                "text": item.content or "",
                "source_uri": item.source_url or item.document_id or "",
                "validation_status": item.validation_status,
                "retrieval_provider": self.provider_id,
                "is_live_aws": True,
            }
            for item in items
            if item.validation_status != "INVALID"
        ]


# ---------------------------------------------------------------------------
# 3. SchemaCatalogProvider
# ---------------------------------------------------------------------------
class SchemaCatalogProvider(ABC):
    provider_id: str
    backend_label: str
    is_live_aws: bool

    @abstractmethod
    def list_tables(
        self,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[str]:
        """List discoverable tables in the active catalog."""

    @abstractmethod
    def get_table_schema(
        self,
        table_name: str,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        conn_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return columns, types, and provenance metadata for `table_name`."""

    @abstractmethod
    def describe_catalog(
        self,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return full catalog summary across available tables."""


class LocalSchemaCatalogProvider(SchemaCatalogProvider):
    """Profile A local Glue-equivalent schema catalog from SQLite PRAGMA & workspace DB discovery."""

    provider_id = "local_schema_catalog"
    backend_label = "Local Schema Catalog (SQLite / Workspace Discovery)"
    is_live_aws = False

    def __init__(self, local_db: Any = None, workspace_store: Any = None) -> None:
        from local_db import LocalEC2Database

        self._local_db = local_db or LocalEC2Database()
        self._ws_store = workspace_store

    def list_tables(
        self,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[str]:
        tables = ["ec2_pricing"]
        if self._ws_store is not None and user_id and workspace_id:
            for conn in self._ws_store.list_db_connections(user_id, workspace_id):
                for tbl in conn.get("allowed_tables") or []:
                    if tbl not in tables:
                        tables.append(tbl)
        return tables

    def get_table_schema(
        self,
        table_name: str,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        conn_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean = (table_name or "").strip().lower()
        if clean == "ec2_pricing":
            with self._local_db._lock:
                cur = self._local_db._conn.execute("PRAGMA table_info(ec2_pricing)")
                cols = [
                    {"name": r["name"], "type": r["type"] or "TEXT", "notnull": bool(r["notnull"])}
                    for r in cur.fetchall()
                ]
            return {
                "table_name": "ec2_pricing",
                "database": "local_sqlite",
                "columns": cols,
                "row_count": self._local_db.row_count,
                "pricing_region": self._local_db.pricing_region,
                "dataset_name": self._local_db.dataset_name,
                "spot_column_excluded": True,
                "catalog_provider": self.provider_id,
                "is_live_aws": False,
            }

        if self._ws_store is not None and user_id and workspace_id:
            for conn in self._ws_store.list_db_connections(user_id, workspace_id):
                if conn_id and conn.get("conn_id") != conn_id:
                    continue
                schema_meta = conn.get("schema_metadata") or {}
                if clean in schema_meta:
                    return {
                        "table_name": clean,
                        "database": conn.get("name"),
                        "db_type": conn.get("db_type"),
                        "columns": [
                            {"name": c, "type": t}
                            for c, t in (schema_meta[clean].get("column_types") or {}).items()
                        ]
                        or [{"name": c, "type": "UNKNOWN"} for c in schema_meta[clean].get("columns", [])],
                        "catalog_provider": self.provider_id,
                        "is_live_aws": False,
                    }
        raise KeyError(f"Table '{table_name}' not found in local schema catalog.")

    def describe_catalog(
        self,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        tables = []
        for tbl in self.list_tables(user_id=user_id, workspace_id=workspace_id):
            try:
                tables.append(self.get_table_schema(tbl, user_id=user_id, workspace_id=workspace_id))
            except KeyError:
                continue
        return {
            "catalog_provider": self.provider_id,
            "backend_label": self.backend_label,
            "is_live_aws": False,
            "tables": tables,
        }


class GlueSchemaCatalogProvider(SchemaCatalogProvider):
    """Profile B AWS Glue Data Catalog discovery provider."""

    provider_id = "aws_glue_catalog"
    backend_label = "AWS Glue Data Catalog"
    is_live_aws = True

    def __init__(
        self,
        database_name: Optional[str] = None,
        *,
        glue_client: Any = None,
        region_name: Optional[str] = None,
        allowed_tables: Optional[Sequence[str]] = None,
    ) -> None:
        self.database_name = (
            database_name or os.environ.get("GLUE_DATABASE_NAME") or "ec2_pricing"
        ).strip()
        self._glue_client = glue_client
        self._region_name = (region_name or os.environ.get("AWS_REGION") or "").strip() or None
        env_allowed = (os.environ.get("GLUE_ALLOWED_TABLES") or "").strip()
        if allowed_tables is not None:
            self.allowed_tables: Optional[frozenset[str]] = frozenset(
                str(t).strip().lower() for t in allowed_tables if str(t).strip()
            )
        elif env_allowed:
            self.allowed_tables = frozenset(
                t.strip().lower() for t in env_allowed.split(",") if t.strip()
            )
        else:
            self.allowed_tables = None

    def _client(self):
        if self._glue_client is None:
            import boto3

            self._glue_client = (
                boto3.client("glue", region_name=self._region_name)
                if self._region_name
                else boto3.client("glue")
            )
        return self._glue_client

    def list_tables(
        self,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[str]:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            resp = self._client().get_tables(DatabaseName=self.database_name)
        except (ClientError, BotoCoreError) as exc:
            raise RuntimeError(f"Glue list_tables failed ({type(exc).__name__}).") from exc
        names = [t["Name"] for t in (resp.get("TableList") or []) if "Name" in t]
        if self.allowed_tables is not None:
            names = [n for n in names if n.lower() in self.allowed_tables]
        return names

    def get_table_schema(
        self,
        table_name: str,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        conn_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        from botocore.exceptions import BotoCoreError, ClientError

        if self.allowed_tables is not None and table_name.strip().lower() not in self.allowed_tables:
            raise PermissionError(
                f"Glue table '{table_name}' is not in the allowlisted tables."
            )
        try:
            resp = self._client().get_table(DatabaseName=self.database_name, Name=table_name)
        except (ClientError, BotoCoreError) as exc:
            raise RuntimeError(f"Glue get_table failed ({type(exc).__name__}).") from exc
        tbl = resp.get("Table") or {}
        cols = ((tbl.get("StorageDescriptor") or {}).get("Columns")) or []
        return {
            "table_name": tbl.get("Name", table_name),
            "database": self.database_name,
            "columns": [{"name": c.get("Name"), "type": c.get("Type")} for c in cols],
            "catalog_provider": self.provider_id,
            "is_live_aws": True,
        }

    def describe_catalog(
        self,
        *,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            db_resp = self._client().get_database(Name=self.database_name)
        except (ClientError, BotoCoreError) as exc:
            raise RuntimeError(f"Glue get_database failed ({type(exc).__name__}).") from exc
        tbl_names = self.list_tables()
        return {
            "catalog_provider": self.provider_id,
            "backend_label": self.backend_label,
            "is_live_aws": True,
            "database": (db_resp.get("Database") or {}).get("Name", self.database_name),
            "tables": tbl_names,
        }


# ---------------------------------------------------------------------------
# 4. SQLExecutionProvider
# ---------------------------------------------------------------------------
class SQLExecutionProvider(ABC):
    provider_id: str
    backend_label: str
    is_live_aws: bool

    @abstractmethod
    def validate_sql(self, sql: str, *, guard: Optional[AthenaGuard] = None) -> ValidationResult:
        """Run AthenaGuard validation prior to execution."""

    @abstractmethod
    def execute_query(self, sql: str, *, repair_fn: Any = None) -> Dict[str, Any]:
        """Validate, execute read-only SQL, and return {success, rows, sql_executed, error_category, ...}."""


class LocalSQLExecutionProvider(SQLExecutionProvider):
    """Profile A read-only SQLite + AthenaGuard execution adapter."""

    provider_id = "local_sqlite"
    backend_label = "Local Read-Only SQLite + AthenaGuard"
    is_live_aws = False

    def __init__(self, local_db: Any = None) -> None:
        from local_db import LocalEC2Database

        self._local_db = local_db or LocalEC2Database()

    def validate_sql(self, sql: str, *, guard: Optional[AthenaGuard] = None) -> ValidationResult:
        active_guard = guard or self._local_db.guard
        return active_guard.validate_and_prepare(sql)

    def execute_query(self, sql: str, *, repair_fn: Any = None) -> Dict[str, Any]:
        res = self._local_db.execute_sql(sql, repair_fn=repair_fn)
        return {
            "success": bool(res.success),
            "sql_executed": res.sql_executed,
            "rows": res.rows,
            "columns": res.columns,
            "row_count": len(res.rows),
            "error_category": res.error_category,
            "error_message": res.error_message,
            "repair_attempted": bool(res.repair_attempted),
            "backend": res.backend,
            "is_live_aws": False,
        }


class AthenaSQLExecutionProvider(SQLExecutionProvider):
    """Profile B Amazon Athena adapter (supports Action Lambda or direct boto3 Athena)."""

    provider_id = "aws_athena_action_lambda"
    backend_label = "Amazon Athena via AthenaGuard"
    is_live_aws = True

    def __init__(
        self,
        action_lambda_name: Optional[str] = None,
        *,
        lambda_client: Any = None,
        athena_client: Any = None,
        database_name: Optional[str] = None,
        workgroup: Optional[str] = None,
        output_location: Optional[str] = None,
        guard: Optional[AthenaGuard] = None,
    ) -> None:
        self.action_lambda_name = (
            action_lambda_name or os.environ.get("ACTION_LAMBDA_NAME") or ""
        ).strip()
        self._lambda_client = lambda_client
        self._athena_client = athena_client
        self._database_name = (
            database_name
            or os.environ.get("GLUE_DATABASE_NAME")
            or os.environ.get("TEXT2SQL_DATABASE")
            or "ec2_pricing"
        ).strip()
        self._workgroup = (workgroup or os.environ.get("ATHENA_WORKGROUP") or "").strip()
        self._output_location = (output_location or os.environ.get("ATHENA_OUTPUT_LOCATION") or "").strip()
        self._guard = guard or AthenaGuard()

    def validate_sql(self, sql: str, *, guard: Optional[AthenaGuard] = None) -> ValidationResult:
        return (guard or self._guard).validate_and_prepare(sql)

    def execute_query(self, sql: str, *, repair_fn: Any = None) -> Dict[str, Any]:
        if self._athena_client is not None or (not self.action_lambda_name and self._workgroup):
            from aws_integration import DirectAthenaExecutor

            executor = DirectAthenaExecutor(
                database_name=self._database_name,
                workgroup=self._workgroup or "nexaquery-workgroup",
                output_location=self._output_location,
                guard=self._guard,
                athena_client=self._athena_client,
            )
            return executor.execute_query(sql)

        if not self.action_lambda_name:
            raise AWSNotConfiguredError(
                "Neither ACTION_LAMBDA_NAME nor ATHENA_WORKGROUP is configured for AWS Athena execution."
            )
        import bedrock_orchestrator

        items, obs = bedrock_orchestrator.invoke_action_sql(
            sql,
            action_lambda_name=self.action_lambda_name,
            lambda_client=self._lambda_client,
        )
        first_text = items[0].content if items else ""
        return {
            "success": bool(obs.get("returned_usable_evidence") or obs.get("executed_successfully")),
            "sql_executed": obs.get("sql_query"),
            "rows": [],
            "row_count": obs.get("row_count"),
            "athena_query_id": obs.get("athena_query_id"),
            "error_category": "LAMBDA_ERROR" if obs.get("failed") else None,
            "error_message": obs.get("error"),
            "answer_text": first_text,
            "backend": self.provider_id,
            "is_live_aws": True,
        }


# ---------------------------------------------------------------------------
# 5. OrchestrationProvider
# ---------------------------------------------------------------------------
class OrchestrationProvider(ABC):
    provider_id: str
    backend_label: str
    is_live_aws: bool

    @abstractmethod
    def route_query(self, query: str, clarification_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Classify query deterministically via NexaQuery Flow."""

    @abstractmethod
    def orchestrate(self, query: str, session_id: str, **kwargs: Any) -> Dict[str, Any]:
        """Execute full NexaQuery Flow + Guard + Verify pipeline."""


class LocalOrchestrationProvider(OrchestrationProvider):
    """Profile A orchestrator delegating to flow_router + local_engine."""

    provider_id = "local_nexaquery_flow"
    backend_label = "NexaQuery Flow (LOCAL_AWS_COMPATIBLE)"
    is_live_aws = False

    def route_query(self, query: str, clarification_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from flow_router import classify_query

        return classify_query(query, clarification_state=clarification_state).to_dict()

    def orchestrate(self, query: str, session_id: str, **kwargs: Any) -> Dict[str, Any]:
        from local_engine import process_local_query

        return process_local_query(query=query, session_id=session_id, **kwargs)


class AWSOrchestrationProvider(OrchestrationProvider):
    """Profile B orchestrator delegating to direct Bedrock KB + Converse + Action Lambda."""

    provider_id = "aws_direct_bedrock"
    backend_label = "AWS Direct Bedrock KB + Converse + Action Lambda"
    is_live_aws = True

    def route_query(self, query: str, clarification_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from flow_router import classify_query

        return classify_query(query, clarification_state=clarification_state).to_dict()

    def orchestrate(self, query: str, session_id: str, **kwargs: Any) -> Dict[str, Any]:
        status = inspect_aws_runtime_status()
        if not status.get("configured"):
            raise AWSNotConfiguredError(f"AWS NOT CONFIGURED: {status.get('reason')}")
        import bedrock_orchestrator

        kb_id = (kwargs.get("knowledge_base_id") or os.environ.get("KNOWLEDGEBASE_ID") or "").strip()
        action_name = (kwargs.get("action_lambda_name") or os.environ.get("ACTION_LAMBDA_NAME") or "").strip()
        model_id = (kwargs.get("model_id") or os.environ.get("BEDROCK_MODEL_ID") or "").strip() or None
        decision = kwargs.get("route_decision") or self.route_query(query, kwargs.get("clarification_state"))
        return bedrock_orchestrator.orchestrate_direct_aws(
            user_input=query,
            session_id=session_id,
            decision=decision,
            knowledge_base_id=kb_id,
            action_lambda_name=action_name,
            model_id=model_id,
        )


# ---------------------------------------------------------------------------
# 6. Dual-Profile Registry Factory
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProfileRegistry:
    profile: str
    banner: str
    is_live_aws: bool
    aws_status: Dict[str, Any]
    model_provider: ModelProvider
    object_storage: ObjectStorageProvider
    knowledge_retrieval: KnowledgeRetrievalProvider
    schema_catalog: SchemaCatalogProvider
    sql_execution: SQLExecutionProvider
    orchestration: OrchestrationProvider

    def assert_not_aws_when_local(self) -> None:
        if self.profile == PROFILE_LOCAL_AWS_COMPATIBLE and any(
            getattr(p, "is_live_aws", False)
            for p in (
                self.model_provider,
                self.object_storage,
                self.knowledge_retrieval,
                self.schema_catalog,
                self.sql_execution,
                self.orchestration,
            )
        ):
            raise ProfileBoundaryError(
                "AWS adapters must never run when LOCAL_AWS_COMPATIBLE profile is active."
            )

    def describe_providers(self) -> Dict[str, Dict[str, Any]]:
        pairs = (
            ("model_provider", self.model_provider),
            ("object_storage", self.object_storage),
            ("knowledge_retrieval", self.knowledge_retrieval),
            ("schema_catalog", self.schema_catalog),
            ("sql_execution", self.sql_execution),
            ("orchestration", self.orchestration),
        )
        return {
            name: {
                "provider_id": impl.provider_id,
                "backend_label": impl.backend_label,
                "is_live_aws": impl.is_live_aws,
            }
            for name, impl in pairs
        }


def resolve_profile_registry(
    profile: Optional[str] = None,
    *,
    local_db: Any = None,
    workspace_store: Any = None,
    workspace_doc_manager: Any = None,
    local_object_store_dir: Optional[Path | str] = None,
    allow_unconfigured_aws_inspect: bool = False,
) -> ProfileRegistry:
    """
    Build the configured dual-profile adapter registry cleanly.
    Prevents accidental execution of AWS adapters in LOCAL_AWS_COMPATIBLE profile
    and fails closed on AWS profile if AWS config/credentials are missing (unless
    inspecting status explicitly).
    """
    active_profile = get_operating_profile(profile)
    banner = get_profile_banner(active_profile)

    if active_profile == PROFILE_LOCAL_AWS_COMPATIBLE:
        obj_store = LocalObjectStorageProvider(root_dir=local_object_store_dir)
        registry = ProfileRegistry(
            profile=PROFILE_LOCAL_AWS_COMPATIBLE,
            banner=banner,
            is_live_aws=False,
            aws_status={"status": "DISABLED_IN_LOCAL_PROFILE", "configured": False},
            model_provider=LocalOllamaModelProvider(),
            object_storage=obj_store,
            knowledge_retrieval=LocalKnowledgeRetrievalProvider(
                workspace_doc_manager=workspace_doc_manager,
            ),
            schema_catalog=LocalSchemaCatalogProvider(
                local_db=local_db, workspace_store=workspace_store
            ),
            sql_execution=LocalSQLExecutionProvider(local_db=local_db),
            orchestration=LocalOrchestrationProvider(),
        )
        registry.assert_not_aws_when_local()
        return registry

    aws_status = inspect_aws_runtime_status()
    if not aws_status.get("configured") and not allow_unconfigured_aws_inspect:
        raise AWSNotConfiguredError(f"AWS NOT CONFIGURED: {aws_status.get('reason')}")

    return ProfileRegistry(
        profile=PROFILE_AWS,
        banner=banner,
        is_live_aws=True,
        aws_status=aws_status,
        model_provider=BedrockModelProvider(),
        object_storage=S3ObjectStorageProvider(
            bucket_name=(os.environ.get("NEXAQUERY_S3_BUCKET") or "unconfigured-bucket"),
        ),
        knowledge_retrieval=BedrockKnowledgeRetrievalProvider(),
        schema_catalog=GlueSchemaCatalogProvider(),
        sql_execution=AthenaSQLExecutionProvider(),
        orchestration=AWSOrchestrationProvider(),
    )
