"""Direct Amazon Bedrock + Knowledge Bases + Action Lambda Orchestrator.

Compatible with Amazon Bedrock AgentCore / direct AWS SDK orchestration without
relying on deprecated Bedrock Agents Classic onboarding (closed to new customers
from 30 July 2026). Executes DOCUMENT (Bedrock Knowledge Bases retrieve + S3),
DATABASE (Action Lambda /uc2 -> LlamaIndex + AthenaGuard + Athena + Glue), and
parallel HYBRID orchestration followed by Bedrock Converse synthesis and
NexaQuery Verify evidence grounding.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import boto3

from evidence import (
    EvidenceItem,
    EvidenceType,
    FreshnessStatus,
    ValidationStatus,
    evaluate_freshness,
)


def _extract_s3_uri(item: Dict[str, Any]) -> str:
    loc = item.get("location") or {}
    if isinstance(loc, dict):
        s3_loc = loc.get("s3Location") or {}
        if isinstance(s3_loc, dict) and s3_loc.get("uri"):
            return str(s3_loc["uri"])
    return ""


def retrieve_kb_evidence(
    query: str,
    *,
    knowledge_base_id: str,
    bedrock_agent_runtime_client: Any,
    resolve_kb_metadata_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    max_results: int = 4,
) -> Tuple[List[EvidenceItem], Dict[str, Any]]:
    """Retrieve passages and source citations from Amazon Bedrock Knowledge Bases."""
    now_iso = datetime.now(timezone.utc).isoformat()
    meta_summary: Dict[str, Any] = {
        "invocation_attempted": True,
        "executed_successfully": False,
        "returned_usable_evidence": False,
        "failed": False,
        "returned_empty_result": False,
        "error": "",
    }
    try:
        resp = bedrock_agent_runtime_client.retrieve(
            knowledgeBaseId=knowledge_base_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={
                "vectorSearchConfiguration": {"numberOfResults": max(1, int(max_results))}
            },
        )
    except Exception as exc:  # noqa: BLE001
        meta_summary["failed"] = True
        meta_summary["error"] = f"Bedrock Knowledge Base retrieval failed ({type(exc).__name__})."
        return [
            EvidenceItem(
                evidence_id="aws-kb-err",
                evidence_type=EvidenceType.DOCUMENT.value,
                source_name="AmazonBedrockKnowledgeBase",
                content=meta_summary["error"],
                retrieved_at=now_iso,
                freshness_status=FreshnessStatus.UNKNOWN.value,
                validation_status=ValidationStatus.INVALID.value,
                validation_notes=meta_summary["error"],
                source_type="bedrock_kb",
            )
        ], meta_summary

    meta_summary["executed_successfully"] = True
    results = resp.get("retrievalResults") or []
    if not results:
        meta_summary["returned_empty_result"] = True
        return [], meta_summary

    items: List[EvidenceItem] = []
    for idx, res in enumerate(results, start=1):
        if not isinstance(res, dict):
            continue
        text = str((res.get("content") or {}).get("text") or "").strip()
        s3_uri = _extract_s3_uri(res)
        md = dict(res.get("metadata") or {})
        if resolve_kb_metadata_fn and s3_uri and ("Url" not in md or "Topic" not in md):
            try:
                md.update(resolve_kb_metadata_fn(s3_uri) or {})
            except Exception:
                pass
        url = str(md.get("Url") or md.get("x-amz-bedrock-kb-source-uri") or s3_uri or "").strip()
        topic = str(md.get("Topic") or md.get("title") or "Amazon EC2 Documentation").strip()
        valid = bool(text)
        freshness = evaluate_freshness(
            md.get("last_updated") or md.get("capture_date"),
            retrieved_at=now_iso,
            source_type="bedrock_kb",
        )
        items.append(
            EvidenceItem(
                evidence_id=f"aws-kb-{idx}",
                evidence_type=EvidenceType.DOCUMENT.value,
                source_name=topic,
                source_url=url or None,
                document_id=s3_uri or f"aws-kb-doc-{idx}",
                content=text[:1500],
                retrieved_at=now_iso,
                freshness_status=freshness,
                validation_status=ValidationStatus.VALID.value if valid else ValidationStatus.INVALID.value,
                validation_notes="Retrieved via Amazon Bedrock Knowledge Bases.",
                source_type="bedrock_kb",
            )
        )

    usable = any(
        i.validation_status in (ValidationStatus.VALID.value, ValidationStatus.PARTIAL.value)
        for i in items
    )
    meta_summary["returned_usable_evidence"] = usable
    if not usable:
        meta_summary["returned_empty_result"] = True
    return items, meta_summary


def invoke_action_sql(
    query: str,
    *,
    action_lambda_name: str,
    lambda_client: Any,
) -> Tuple[List[EvidenceItem], Dict[str, Any]]:
    """Invoke guarded /uc2 Action Lambda (LlamaIndex + AthenaGuard + Athena + Glue)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    sql_summary: Dict[str, Any] = {
        "invocation_attempted": True,
        "executed_successfully": False,
        "returned_usable_evidence": False,
        "failed": False,
        "returned_empty_result": False,
        "sql_query": "",
        "athena_query_id": None,
        "row_count": 0,
        "error": "",
    }
    payload = {
        "actionGroup": "ChatBotBedrockAgentActionGroup",
        "apiPath": "/uc2",
        "httpMethod": "POST",
        "parameters": [{"name": "query", "type": "string", "value": query}],
    }
    try:
        raw_resp = lambda_client.invoke(
            FunctionName=action_lambda_name,
            InvocationType="RequestResponse",
            Payload=json.dumps(payload).encode("utf-8"),
        )
        raw_bytes = raw_resp["Payload"].read()
        outer = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        body_str = (
            outer.get("response", {})
            .get("responseBody", {})
            .get("application/json", {})
            .get("body", "{}")
        )
        body = json.loads(body_str) if isinstance(body_str, str) else dict(body_str or {})
    except Exception as exc:  # noqa: BLE001
        sql_summary["failed"] = True
        sql_summary["error"] = f"Action Lambda SQL invocation failed ({type(exc).__name__})."
        return [
            EvidenceItem(
                evidence_id="aws-sql-err",
                evidence_type=EvidenceType.DATABASE.value,
                source_name="AthenaActionLambda",
                content=sql_summary["error"],
                retrieved_at=now_iso,
                freshness_status=FreshnessStatus.UNKNOWN.value,
                validation_status=ValidationStatus.INVALID.value,
                validation_notes=sql_summary["error"],
                source_type="athena_sql",
            )
        ], sql_summary

    exec_status = str(body.get("execution_status") or "failed").lower()
    sql_query = str(body.get("sql_query") or "").strip()
    ret_info = str(body.get("returned_information") or "").strip()
    athena_qid = body.get("athena_query_id")
    row_cnt = int(body.get("row_count") or 0) if str(body.get("row_count") or "").isdigit() else 0

    sql_summary["sql_query"] = sql_query
    sql_summary["athena_query_id"] = athena_qid
    sql_summary["row_count"] = row_cnt

    if exec_status != "success":
        sql_summary["failed"] = True
        sql_summary["error"] = str(body.get("error_message") or ret_info or "Athena SQL failed.")
        return [
            EvidenceItem(
                evidence_id="aws-sql-err",
                evidence_type=EvidenceType.DATABASE.value,
                source_name="AmazonAthena",
                sql_query_reference=sql_query or None,
                content=sql_summary["error"],
                retrieved_at=now_iso,
                freshness_status=FreshnessStatus.UNKNOWN.value,
                validation_status=ValidationStatus.INVALID.value,
                validation_notes=f"AthenaGuard/Athena {exec_status}: {body.get('error_code') or ''}".strip(),
                source_type="athena_sql",
            )
        ], sql_summary

    sql_summary["executed_successfully"] = True
    is_empty = (not ret_info) or ("returned 0 rows" in ret_info.lower()) or ("empty result" in ret_info.lower())
    if is_empty:
        sql_summary["returned_empty_result"] = True
    else:
        sql_summary["returned_usable_evidence"] = True

    meta_note = f"Amazon Athena SQL via AthenaGuard"
    if athena_qid:
        meta_note += f" (query_id={athena_qid})"
    return [
        EvidenceItem(
            evidence_id="aws-sql-1",
            evidence_type=EvidenceType.DATABASE.value,
            source_name="AmazonAthena_GlueCatalog",
            sql_query_reference=sql_query or None,
            content=ret_info or "Executed SQL query returned zero matching rows.",
            retrieved_at=now_iso,
            freshness_status=FreshnessStatus.CURRENT.value if not is_empty else FreshnessStatus.UNKNOWN.value,
            validation_status=ValidationStatus.VALID.value,
            validation_notes=meta_note,
            source_type="athena_sql",
        )
    ], sql_summary


def synthesize_grounded_answer(
    *,
    query: str,
    evidence_items: List[EvidenceItem],
    bedrock_runtime_client: Any,
    model_id: str,
    approved_context: str = "",
) -> Tuple[str, str]:
    """Generate a grounded response using Bedrock Converse from retrieved evidence only."""
    valid_items = [
        item
        for item in evidence_items
        if item.validation_status in (ValidationStatus.VALID.value, ValidationStatus.PARTIAL.value)
    ]
    if not valid_items:
        return (
            "No validated documentation or database evidence was returned to answer this question reliably.",
            "no_valid_evidence",
        )

    evidence_lines: List[str] = []
    for item in valid_items:
        sql_bit = f" | SQL: {item.sql_query_reference}" if item.sql_query_reference else ""
        url_bit = f" | URL: {item.source_url}" if item.source_url else ""
        evidence_lines.append(
            f"[{item.evidence_id}] ({item.evidence_type}) {item.content}{sql_bit}{url_bit}"
        )

    prompt_parts = [
        "Answer the user question using ONLY the validated evidence blocks below.",
        "Cite exact bracketed evidence IDs like [aws-kb-1] or [aws-sql-1] on factual claims.",
        "Never invent SQL outputs, prices, Spot prices (0.0 is unpopulated), or URLs.",
        f"Question: {query}",
        "",
        "EVIDENCE:",
        *evidence_lines,
    ]
    if approved_context:
        prompt_parts.extend(["", approved_context])

    try:
        resp = bedrock_runtime_client.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": "\n".join(prompt_parts)}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 512},
        )
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        answer = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict)).strip()
        if answer:
            return answer, "bedrock_converse"
    except Exception as exc:  # noqa: BLE001
        # Deterministic extractive fallback using strictly validated retrieved evidence
        fallback_lines = [
            f"- {item.content} [{item.evidence_id}]"
            for item in valid_items
        ]
        return (
            f"Direct Bedrock synthesis unavailable ({type(exc).__name__}); verified evidence summary:\n"
            + "\n".join(fallback_lines),
            "extractive_verified_fallback",
        )

    fallback_lines = [f"- {item.content} [{item.evidence_id}]" for item in valid_items]
    return "\n".join(fallback_lines), "extractive_verified_fallback"


def orchestrate_direct_aws(
    *,
    query: str,
    route: str,
    knowledge_base_id: str,
    action_lambda_name: str,
    model_id: str,
    approved_context: str = "",
    bedrock_agent_runtime_client: Optional[Any] = None,
    bedrock_runtime_client: Optional[Any] = None,
    lambda_client: Optional[Any] = None,
    resolve_kb_metadata_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute DOCUMENT, DATABASE, or parallel HYBRID retrieval & synthesis directly
    against AWS Bedrock Knowledge Bases, Action Lambda (Athena/Glue), and Bedrock Converse.
    """
    region = os.environ.get("REGION_NAME") or os.environ.get("AWS_REGION") or "us-east-1"
    kb_client = bedrock_agent_runtime_client or boto3.client("bedrock-agent-runtime", region_name=region)
    rt_client = bedrock_runtime_client or boto3.client("bedrock-runtime", region_name=region)
    lmb_client = lambda_client or boto3.client("lambda", region_name=region)

    need_kb = route in ("DOCUMENT", "HYBRID")
    need_sql = route in ("DATABASE", "HYBRID")

    kb_items: List[EvidenceItem] = []
    kb_meta: Dict[str, Any] = {
        "invocation_attempted": False,
        "executed_successfully": False,
        "returned_usable_evidence": False,
        "failed": False,
        "returned_empty_result": False,
    }
    sql_items: List[EvidenceItem] = []
    sql_meta: Dict[str, Any] = {
        "invocation_attempted": False,
        "executed_successfully": False,
        "returned_usable_evidence": False,
        "failed": False,
        "returned_empty_result": False,
        "sql_query": "",
        "athena_query_id": None,
        "row_count": 0,
    }

    if need_kb and need_sql:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_kb = pool.submit(
                retrieve_kb_evidence,
                query,
                knowledge_base_id=knowledge_base_id,
                bedrock_agent_runtime_client=kb_client,
                resolve_kb_metadata_fn=resolve_kb_metadata_fn,
            )
            f_sql = pool.submit(
                invoke_action_sql,
                query,
                action_lambda_name=action_lambda_name,
                lambda_client=lmb_client,
            )
            kb_items, kb_meta = f_kb.result()
            sql_items, sql_meta = f_sql.result()
    elif need_kb:
        kb_items, kb_meta = retrieve_kb_evidence(
            query,
            knowledge_base_id=knowledge_base_id,
            bedrock_agent_runtime_client=kb_client,
            resolve_kb_metadata_fn=resolve_kb_metadata_fn,
        )
    elif need_sql:
        sql_items, sql_meta = invoke_action_sql(
            query,
            action_lambda_name=action_lambda_name,
            lambda_client=lmb_client,
        )

    evidence_items = sql_items + kb_items
    answer_text, synth_mode = synthesize_grounded_answer(
        query=query,
        evidence_items=evidence_items,
        bedrock_runtime_client=rt_client,
        model_id=model_id,
        approved_context=approved_context,
    )
    return {
        "answer_text": answer_text,
        "synthesis_mode": synth_mode,
        "evidence_items": evidence_items,
        "kb_meta": kb_meta,
        "sql_meta": sql_meta,
    }
