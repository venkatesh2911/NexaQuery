import json
import logging
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import boto3

from evidence import (
    EvidenceItem,
    EvidenceType,
    ValidationStatus,
    extract_sql_query,
    extract_trace_observations,
    format_legacy_source_string,
)
from evidence_engine import (
    build_grounded_answer,
    fuse_evidence,
    verify_answer_claims,
    verify_claim_grounding,
)
from flow_router import (
    RouteDecision,
    RouteOutcome,
    build_clarification_state,
    build_hybrid_agent_input,
    classify_query,
    validate_clarification_state,
    validate_user_query,
)

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def log(message):
    logger.info(message)


_agent_client = None
_agent_runtime_client = None
_s3_resource = None

# Optional warm-container fallback ONLY for explicit non-empty session_ids
# when caller does not pass clarification_state. Never uses a shared "default" key.
_SESSION_CLARIFICATION_STATE: Dict[str, Dict[str, Any]] = {}


def _get_region() -> str:
    region = os.environ.get("REGION_NAME") or os.environ.get("AWS_REGION")
    if not region:
        raise RuntimeError("Missing required environment variable 'REGION_NAME'.")
    return region


def _get_agent_id() -> str:
    agent_id = os.environ.get("AGENT_ID")
    if not agent_id:
        raise RuntimeError("Missing required environment variable 'AGENT_ID'.")
    return agent_id


def _get_agent_client():
    global _agent_client
    if _agent_client is None:
        _agent_client = boto3.client("bedrock-agent", region_name=_get_region())
    return _agent_client


def _get_agent_runtime_client():
    global _agent_runtime_client
    if _agent_runtime_client is None:
        _agent_runtime_client = boto3.client(
            "bedrock-agent-runtime", region_name=_get_region()
        )
    return _agent_runtime_client


def _get_s3_resource():
    global _s3_resource
    if _s3_resource is None:
        _s3_resource = boto3.resource("s3", region_name=_get_region())
    return _s3_resource


def get_highest_agent_version_alias_id(response):
    """
    Find newest agent alias id.
    """
    highest_version = None
    highest_version_alias_id = None

    for alias_summary in response.get("agentAliasSummaries", []):
        if alias_summary.get("routingConfiguration"):
            agent_version = alias_summary["routingConfiguration"][0].get(
                "agentVersion", ""
            )
            if agent_version.isdigit() and (
                highest_version is None or int(agent_version) > highest_version
            ):
                highest_version = int(agent_version)
                highest_version_alias_id = alias_summary.get("agentAliasId")

    return highest_version_alias_id


def invoke_agent(user_input, session_id):
    """
    Invoke the Bedrock Agent using the highest numeric published alias.
    """
    agent_id = _get_agent_id()
    response = _get_agent_client().list_agent_aliases(agentId=agent_id)

    log(f"list_agent_aliases: {response}")
    agent_alias_id = get_highest_agent_version_alias_id(response)
    if not agent_alias_id:
        return "No agent published alias found - cannot invoke agent"
    streaming_response = _get_agent_runtime_client().invoke_agent(
        agentId=agent_id,
        agentAliasId=agent_alias_id,
        sessionId=session_id,
        enableTrace=True,
        inputText=user_input,
    )

    return streaming_response


def _fetch_s3_kb_metadata(s3_uri: str) -> Dict[str, Any]:
    """Read Url and Topic metadata from a Knowledge Base S3 JSON object."""
    if not isinstance(s3_uri, str) or not s3_uri.startswith("s3://"):
        return {}
    path_part = s3_uri.split("//", 1)[1]
    bucket, _, obj_key = path_part.partition("/")
    if not bucket or not obj_key:
        return {}
    file_obj = _get_s3_resource().Object(bucket, obj_key)
    body = file_obj.get()["Body"].read()
    return json.loads(body)


def get_agent_response_with_evidence(
    response: Any,
    resolve_kb_metadata_fn=None,
) -> Tuple[str, str, List[EvidenceItem], Dict[str, Any]]:
    """
    Parse Bedrock Agent streaming completion into answer text, legacy source string,
    and normalized EvidenceItems without uninitialized variables or overwrites.
    """
    if not isinstance(response, dict) or "completion" not in response:
        return (
            "No completion was returned by the agent.",
            "",
            [],
            {"sql_observations": 0, "kb_observations": 0, "invalid_observations": 0},
        )

    chunk_parts: List[str] = []
    trace_list: List[Dict[str, Any]] = []

    for event in response.get("completion") or []:
        if not isinstance(event, dict):
            continue
        if "trace" in event and isinstance(event["trace"], dict):
            trace_list.append(event["trace"])

        if "chunk" in event and isinstance(event["chunk"], dict):
            chunk_bytes = event["chunk"].get("bytes")
            if isinstance(chunk_bytes, (bytes, bytearray)):
                chunk_parts.append(chunk_bytes.decode("utf-8", errors="replace"))
            elif isinstance(chunk_bytes, str):
                chunk_parts.append(chunk_bytes)

    answer_text = "".join(chunk_parts).strip()
    if not answer_text:
        answer_text = "No response text was returned by the agent."

    resolver = (
        resolve_kb_metadata_fn
        if resolve_kb_metadata_fn is not None
        else _fetch_s3_kb_metadata
    )
    evidence_items, summary = extract_trace_observations(
        trace_list, resolve_kb_metadata_fn=resolver
    )
    legacy_source = format_legacy_source_string(evidence_items)

    return answer_text, legacy_source, evidence_items, summary


def get_agent_response(response) -> Tuple[str, str]:
    """
    Backward-compatible wrapper returning (answer_text, legacy_source_str).
    """
    answer_text, legacy_source, _, _ = get_agent_response_with_evidence(response)
    return answer_text, legacy_source


def extract_source_list_from_kb(trace_list) -> List[str]:
    """
    Extract all Knowledge Base S3 URIs across all trace observations without
    overwriting earlier lookups or raising UnboundLocalError.
    """
    ref_s3_list: List[str] = []
    if not isinstance(trace_list, list):
        return ref_s3_list

    for trace in trace_list:
        if not isinstance(trace, dict):
            continue
        inner = trace.get("trace")
        if not isinstance(inner, dict):
            continue
        orch = inner.get("orchestrationTrace")
        if not isinstance(orch, dict):
            continue
        obs = orch.get("observation")
        if not isinstance(obs, dict):
            continue
        kb_output = obs.get("knowledgeBaseLookupOutput")
        if not isinstance(kb_output, dict):
            continue
        ref_list = kb_output.get("retrievedReferences")
        if not isinstance(ref_list, list):
            continue
        for rl in ref_list:
            if not isinstance(rl, dict):
                continue
            loc = rl.get("location")
            s3_loc = loc.get("s3Location") if isinstance(loc, dict) else None
            uri = s3_loc.get("uri") if isinstance(s3_loc, dict) else None
            if isinstance(uri, str) and uri:
                ref_s3_list.append(uri)

    return ref_s3_list


def source_link(input_source_list):
    """
    Retrieve and format source URLs and titles from S3 bucket paths.
    """
    source_dict_list = []
    for input_source in input_source_list or []:
        res = _fetch_s3_kb_metadata(input_source)
        if "Url" in res and "Topic" in res:
            source_dict_list.append((res["Topic"], res["Url"]))

    unique_sources = list(OrderedDict.fromkeys(source_dict_list))

    refs_str = ""
    for i, (title, link) in enumerate(unique_sources, start=1):
        refs_str += f"{i}. [{title}]({link})\n\n"

    return refs_str


def _build_execution_summary(
    decision: RouteDecision,
    evidence_items: List[EvidenceItem],
    trace_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Distinguish requested sources, invoked sources, returned sources, per-source
    statuses (`complete`, `partial`, `failed`, `not_requested`), validated
    evidence count, invalid observation count, and 6-state execution details.
    """
    t_sum = trace_summary or {}
    has_valid_kb = False
    has_invalid_kb = False
    has_usable_kb = False
    has_valid_sql = False
    has_invalid_sql = False
    has_usable_sql = False
    validated_count = 0
    invalid_count = 0

    for item in evidence_items:
        if item.evidence_type == EvidenceType.DOCUMENT.value:
            if item.validation_status in (
                ValidationStatus.VALID.value,
                ValidationStatus.PARTIAL.value,
            ):
                has_valid_kb = True
                validated_count += 1
                if (item.content or "").strip():
                    has_usable_kb = True
            else:
                has_invalid_kb = True
                invalid_count += 1
        elif item.evidence_type == EvidenceType.DATABASE.value:
            if item.validation_status == ValidationStatus.VALID.value:
                has_valid_sql = True
                validated_count += 1
                if (item.content or "").strip():
                    has_usable_sql = True
            else:
                has_invalid_sql = True
                invalid_count += 1

    kb_invoked = bool(t_sum.get("kb_invoked")) or has_valid_kb or has_invalid_kb
    sql_invoked = bool(t_sum.get("sql_invoked")) or has_valid_sql or has_invalid_sql

    invoked_sources: List[str] = []
    if kb_invoked:
        invoked_sources.append("knowledge_base")
    if sql_invoked:
        invoked_sources.append("athena_sql")

    returned_sources: List[str] = []
    if has_valid_kb:
        returned_sources.append("knowledge_base")
    if has_valid_sql:
        returned_sources.append("athena_sql")

    def _status_for(source_name: str, valid_flag: bool, invalid_flag: bool) -> str:
        if source_name not in decision.requested_sources:
            return "not_requested"
        if valid_flag and invalid_flag:
            return "partial"
        if valid_flag:
            return "complete"
        return "failed"

    source_statuses = {
        "knowledge_base": _status_for("knowledge_base", has_valid_kb, has_invalid_kb),
        "athena_sql": _status_for("athena_sql", has_valid_sql, has_invalid_sql),
    }
    failed_sources = [
        src for src in decision.requested_sources if source_statuses.get(src) == "failed"
    ]

    empty_kb = bool(t_sum.get("empty_kb_observations")) or (
        has_valid_kb and not has_usable_kb
    )
    empty_sql = bool(t_sum.get("empty_sql_observations")) or (
        has_valid_sql and not has_usable_sql
    )

    source_execution_details = {
        "knowledge_base": {
            "requested": "knowledge_base" in decision.requested_sources,
            "invocation_attempted": kb_invoked,
            "executed_successfully": has_valid_kb or empty_kb,
            "returned_usable_evidence": has_usable_kb,
            "failed": has_invalid_kb or (
                "knowledge_base" in decision.requested_sources and not kb_invoked
            ),
            "returned_empty_result": empty_kb,
        },
        "athena_sql": {
            "requested": "athena_sql" in decision.requested_sources,
            "invocation_attempted": sql_invoked,
            "executed_successfully": has_valid_sql,
            "returned_usable_evidence": has_usable_sql,
            "failed": has_invalid_sql or (
                "athena_sql" in decision.requested_sources and not sql_invoked
            ),
            "returned_empty_result": empty_sql,
        },
    }

    return {
        "requested_sources": list(decision.requested_sources),
        "invoked_sources": invoked_sources,
        "returned_sources": returned_sources,
        "source_statuses": source_statuses,
        "source_execution_details": source_execution_details,
        "validated_evidence_count": validated_count,
        "invalid_observation_count": invalid_count,
        "failed_sources": failed_sources,
    }


def _append_hybrid_partial_warning(
    answer_text: str, execution_summary: Dict[str, Any]
) -> str:
    """Append an honest, factual warning when a HYBRID request has incomplete evidence."""
    failed = set(execution_summary.get("failed_sources") or [])
    returned = set(execution_summary.get("returned_sources") or [])
    if not failed:
        return answer_text

    if "knowledge_base" in failed and "athena_sql" in failed:
        warning = (
            "Note: Neither the Knowledge Base nor the structured SQL database "
            "returned validated evidence for this hybrid request."
        )
    elif "athena_sql" in failed and "knowledge_base" in returned:
        warning = (
            "Note: Official documentation was retrieved, but validated "
            "database/SQL pricing evidence was unavailable for this request."
        )
    elif "knowledge_base" in failed and "athena_sql" in returned:
        warning = (
            "Note: Structured database/SQL evidence was retrieved, but validated "
            "official documentation was unavailable for this request."
        )
    else:
        warning = (
            f"Note: Some requested evidence sources did not return validated results: "
            f"{', '.join(sorted(failed))}."
        )

    return f"{answer_text}\n\n{warning}"


def _verify_cloud_request_identity(event: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str], str]:
    """
    Enforce the same strict AWS security policy as Streamlit:
    - NEXAQUERY_AUTH_REQUIRED must be 'true' (missing, false, or invalid fails closed).
    - NEXAQUERY_CLOUD_IDP_CONFIGURED must be 'true'.
    - A real trusted IdP verification boundary must validate the principal
      (always fails closed in this local repo unless mocked in isolated tests).
    """
    raw_auth = os.environ.get("NEXAQUERY_AUTH_REQUIRED")
    if not isinstance(raw_auth, str) or raw_auth.strip().lower() not in ("true", "1", "yes", "on"):
        return False, None, "Authentication required: invalid or missing NEXAQUERY_AUTH_REQUIRED (fail closed)."
    raw_idp = os.environ.get("NEXAQUERY_CLOUD_IDP_CONFIGURED")
    if not isinstance(raw_idp, str) or raw_idp.strip().lower() not in ("true", "1", "yes", "on"):
        return False, None, "Authentication required: AWS identity provider is not configured (fail closed)."
    return (
        False,
        None,
        "Authentication required: cloud identity-provider verification is not implemented (fail closed).",
    )


def lambda_handler(event, context):
    """
    Lambda handler: enforce fail-closed cloud authentication before any routing
    or Bedrock execution, validate stateless client-carried clarification_state,
    route deterministically via Flow Router, short-circuit CLARIFICATION and
    UNSUPPORTED without executing SQL/KB, send explicit HYBRID directive when
    required, and preserve all validated evidence.
    """
    log("Event received.")
    auth_ok, _principal, auth_err = _verify_cloud_request_identity(event)
    if not auth_ok:
        return {
            "answer": auth_err,
            "source": "",
            "evidence": [],
            "evidence_summary": {
                "sql_observations": 0,
                "kb_observations": 0,
                "invalid_observations": 0,
            },
            "route": None,
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {
                    "knowledge_base": "not_requested",
                    "athena_sql": "not_requested",
                },
                "validated_evidence_count": 0,
                "invalid_observation_count": 0,
                "failed_sources": [],
            },
            "clarification_state": None,
        }
    raw_body = (event or {}).get("body")
    if isinstance(raw_body, str):
        try:
            raw_body = json.loads(raw_body)
        except json.JSONDecodeError:
            raw_body = {}
    body = raw_body if isinstance(raw_body, dict) else {}
    query = body.get("query")
    raw_sid = body.get("session_id")
    cleaned_query, query_err = validate_user_query(query, session_id=raw_sid)
    if query_err is not None or cleaned_query is None:
        return {
            "answer": query_err or "Invalid query request.",
            "source": "",
            "evidence": [],
            "evidence_summary": {
                "sql_observations": 0,
                "kb_observations": 0,
                "invalid_observations": 0,
            },
            "route": None,
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {
                    "knowledge_base": "not_requested",
                    "athena_sql": "not_requested",
                },
                "validated_evidence_count": 0,
                "invalid_observation_count": 0,
                "failed_sources": [],
            },
            "clarification_state": None,
        }
    query = cleaned_query
    has_explicit_session = isinstance(raw_sid, str) and bool(raw_sid.strip())
    session_id = raw_sid.strip() if has_explicit_session else ""

    raw_clar_state = body.get("clarification_state")
    validated_state, state_err = validate_clarification_state(raw_clar_state)
    if state_err is not None:
        return {
            "answer": f"Invalid clarification state provided: {state_err}",
            "source": "",
            "evidence": [],
            "evidence_summary": {
                "sql_observations": 0,
                "kb_observations": 0,
                "invalid_observations": 0,
            },
            "route": None,
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {
                    "knowledge_base": "not_requested",
                    "athena_sql": "not_requested",
                },
                "validated_evidence_count": 0,
                "invalid_observation_count": 0,
                "failed_sources": [],
            },
            "clarification_state": None,
        }

    # Prefer stateless client-carried state; only fall back to per-session RAM if
    # an explicit non-empty session_id was supplied and client sent no state.
    session_ctx = validated_state
    if session_ctx is None and has_explicit_session:
        session_ctx = _SESSION_CLARIFICATION_STATE.get(session_id)

    decision = classify_query(query, session_context=session_ctx)

    if decision.route == RouteOutcome.CLARIFICATION.value:
        new_clar_state = build_clarification_state(
            decision, query, existing_state=session_ctx
        )
        if has_explicit_session:
            _SESSION_CLARIFICATION_STATE[session_id] = new_clar_state
        return {
            "answer": decision.clarification_question
            or "Could you please clarify your question?",
            "source": "",
            "evidence": [],
            "evidence_summary": {
                "sql_observations": 0,
                "kb_observations": 0,
                "invalid_observations": 0,
            },
            "route": decision.to_dict(),
            "execution_summary": _build_execution_summary(decision, []),
            "clarification_state": new_clar_state,
        }

    # Clarification resolved (or unsupported): clear any in-memory entry and return null state
    if has_explicit_session:
        _SESSION_CLARIFICATION_STATE.pop(session_id, None)

    if decision.route == RouteOutcome.UNSUPPORTED.value:
        return {
            "answer": (
                "I cannot answer that request with the currently configured data sources. "
                f"Reason: {decision.reason}"
            ),
            "source": "",
            "evidence": [],
            "evidence_summary": {
                "sql_observations": 0,
                "kb_observations": 0,
                "invalid_observations": 0,
            },
            "route": decision.to_dict(),
            "execution_summary": _build_execution_summary(decision, []),
            "clarification_state": None,
        }

    if decision.route == RouteOutcome.GENERAL_CHAT.value:
        return {
            "answer": (
                "General conversational chat requires LOCAL AI mode (Ollama) or an interactive "
                "conversational model endpoint. This AWS Lambda endpoint is scoped to grounded "
                "Amazon EC2 documentation and database queries."
            ),
            "source": "",
            "evidence": [],
            "evidence_summary": {
                "sql_observations": 0,
                "kb_observations": 0,
                "invalid_observations": 0,
            },
            "route": decision.to_dict(),
            "execution_summary": _build_execution_summary(decision, []),
            "clarification_state": None,
        }

    effective_query = decision.routing_metadata.get("merged_query") or query
    approved_provenance: List[Dict[str, Any]] = []
    approved_context = ""
    approved_examples_status = "available"
    approved_examples_diagnostics: Dict[str, Any] = {
        "status": "unknown",
        "storage_available": False,
        "eligible_count": 0,
        "rejected_count": 0,
        "matched_count": 0,
        "reason": "Not evaluated.",
    }
    try:
        from approved_examples import (
            format_approved_examples_context,
            retrieve_approved_examples_with_diagnostics,
        )

        approved_matches, ae_diag = retrieve_approved_examples_with_diagnostics(
            effective_query, top_k=2
        )
        approved_provenance = [
            {
                "example_id": m["example_id"],
                "source_feedback_id": m["source_feedback_id"],
                "approved_by": m["approved_by"],
                "approved_at": m["approved_at"],
                "match_score": m["match_score"],
            }
            for m in approved_matches
        ]
        approved_examples_status = str(ae_diag.get("status") or "unknown")
        approved_examples_diagnostics = {
            **ae_diag,
            "retrieved": approved_provenance,
        }
        approved_context = format_approved_examples_context(approved_matches)
    except ImportError:
        log("Approved examples module unavailable in Lambda package.")
        approved_provenance = []
        approved_examples_status = "unavailable"
        approved_examples_diagnostics = {
            "status": "unavailable",
            "storage_available": False,
            "eligible_count": 0,
            "rejected_count": 0,
            "matched_count": 0,
            "reason": "Approved examples module unavailable in Lambda package.",
            "retrieved": [],
        }
    agent_input = (
        build_hybrid_agent_input(effective_query)
        if decision.route == RouteOutcome.HYBRID.value
        else effective_query
    )
    if approved_context:
        agent_input = f"{agent_input}\n\n{approved_context}"
    bedrock_session_id = session_id or "ephemeral-session"

    try:
        orch_mode = (os.environ.get("ORCHESTRATION_MODE") or "").strip().lower()
        if orch_mode in ("direct", "agentcore", "agentcore_compatible"):
            from bedrock_orchestrator import orchestrate_direct_aws

            kb_id = (os.environ.get("KNOWLEDGEBASE_ID") or "").strip()
            act_name = (os.environ.get("ACTION_LAMBDA_NAME") or "").strip()
            model_id = (
                os.environ.get("BEDROCK_MODEL_ID") or "us.anthropic.claude-opus-4-8"
            ).strip()
            direct_res = orchestrate_direct_aws(
                query=effective_query,
                route=decision.route,
                knowledge_base_id=kb_id,
                action_lambda_name=act_name,
                model_id=model_id,
                approved_context=approved_context,
                resolve_kb_metadata_fn=_fetch_s3_kb_metadata,
            )
            answer_text = direct_res["answer_text"]
            evidence_items = direct_res["evidence_items"]
            legacy_source = format_legacy_source_string(evidence_items)
            summary = {
                "sql_observations": sum(
                    1 for e in evidence_items if e.evidence_type == EvidenceType.DATABASE.value
                ),
                "kb_observations": sum(
                    1 for e in evidence_items if e.evidence_type == EvidenceType.DOCUMENT.value
                ),
                "invalid_observations": sum(
                    1 for e in evidence_items if e.validation_status == ValidationStatus.INVALID.value
                ),
                "synthesis_mode": direct_res["synthesis_mode"],
                "athena_query_id": direct_res["sql_meta"].get("athena_query_id"),
                "sql_row_count": direct_res["sql_meta"].get("row_count", 0),
            }
        else:
            streaming_response = invoke_agent(agent_input, bedrock_session_id)
            if isinstance(streaming_response, str):
                exec_summary = _build_execution_summary(decision, [])
                ans = (
                    _append_hybrid_partial_warning(streaming_response, exec_summary)
                    if decision.route == RouteOutcome.HYBRID.value
                    else streaming_response
                )
                return {
                    "answer": ans,
                    "source": "",
                    "evidence": [],
                    "evidence_summary": {
                        "sql_observations": 0,
                        "kb_observations": 0,
                        "invalid_observations": 0,
                    },
                    "route": decision.to_dict(),
                    "execution_summary": exec_summary,
                    "clarification_state": None,
                }

            answer_text, legacy_source, evidence_items, summary = (
                get_agent_response_with_evidence(streaming_response)
            )
    except Exception as e:
        log(f"Error invoking agent: {e}")
        return {
            "answer": f"An error occurred while processing your request: {str(e)}",
            "source": "",
            "evidence": [],
            "evidence_summary": {
                "sql_observations": 0,
                "kb_observations": 0,
                "invalid_observations": 0,
            },
            "route": decision.to_dict(),
            "execution_summary": _build_execution_summary(decision, []),
            "clarification_state": None,
        }

    exec_summary = _build_execution_summary(decision, evidence_items, summary)
    exec_summary["approved_examples_status"] = approved_examples_status
    if decision.route == RouteOutcome.HYBRID.value:
        answer_text = _append_hybrid_partial_warning(answer_text, exec_summary)

    fusion_report = fuse_evidence(evidence_items)
    grounded_answer = build_grounded_answer(
        raw_answer_text=answer_text,
        evidence_items=evidence_items,
        fusion_report=fusion_report,
        execution_summary=exec_summary,
    )
    refs_ok, bad_refs = verify_claim_grounding(grounded_answer.claims, evidence_items)
    verification_report = verify_answer_claims(
        grounded_answer.claims, evidence_items, fusion_report=fusion_report
    )
    if grounded_answer.warnings:
        for warn in grounded_answer.warnings:
            if warn not in answer_text:
                answer_text = f"{answer_text}\n\n{warn}"

    return {
        "answer": answer_text,
        "source": legacy_source or "",
        "evidence": [item.to_dict() for item in evidence_items],
        "evidence_summary": summary,
        "route": decision.to_dict(),
        "execution_summary": exec_summary,
        "clarification_state": None,
        "fusion": fusion_report.to_dict(),
        "approved_examples": approved_provenance,
        "approved_examples_diagnostics": approved_examples_diagnostics,
        "grounding": {
            **grounded_answer.to_dict(),
            "references_verified": refs_ok,
            "invalid_refs": bad_refs,
            "verification": verification_report,
        },
    }
