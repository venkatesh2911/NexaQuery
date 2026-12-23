"""
Starting script of streamlit app.
"""

from datetime import datetime
import importlib
import logging
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
LOCAL_RUNTIME_DIR = APP_DIR.parent / "local_runtime"
if str(LOCAL_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_RUNTIME_DIR))

# from streamlit_chat import message
from utils import clear_input, show_empty_container, show_footer  # noqa: E402
from feedback import save_feedback, summarize_feedback  # noqa: E402

from answer_generator import (  # noqa: E402
    get_cloud_llm_config,
    inspect_local_llm_runtime,
    list_installed_ollama_models,
)
from auth import (  # noqa: E402
    AuthError,
    Permission,
    ROLE_PERMISSIONS,
    SecurityMode,
    get_auth_service,
    get_security_mode,
    is_auth_required,
    verify_cloud_identity,
)
from shared_store import (  # noqa: E402
    PersistenceError,
    PostgresSharedStore,
    get_database_dsn_from_env,
    is_shared_persistence_required,
)

try:  # noqa: E402
    import psycopg

    _PSYCOPG_ERROR: type[BaseException] = psycopg.Error
except Exception:  # pragma: no cover - optional in pure-local environments
    _PSYCOPG_ERROR = PersistenceError
from security import (  # noqa: E402
    PROFILE_AWS,
    PROFILE_LOCAL_AWS_COMPATIBLE,
    get_operating_profile,
    get_profile_banner,
    get_validated_execution_mode,
    inspect_aws_runtime_status,
    redact_error_details,
    validate_aws_runtime_config,
)
from aws_integration import (  # noqa: E402
    AWSIntegrationError,
    DirectAthenaExecutor,
    execute_aws_mode_query,
    get_detailed_operating_mode,
    verify_aws_service_connections,
)
from object_storage import (  # noqa: E402
    LocalObjectStorageProvider,
    ObjectStorageError,
    S3ObjectStorageProvider,
)
from service_interfaces import (  # noqa: E402
    GlueSchemaCatalogProvider,
    LocalSchemaCatalogProvider,
    resolve_profile_registry,
)
from cloud_profile import (  # noqa: E402
    apply_streamlit_secrets_to_env,
    is_public_guest_mode_enabled,
    is_streamlit_cloud_profile,
    list_missing_cloud_secret_names,
    resolve_native_streamlit_user_role,
    resolve_native_streamlit_user_role_with_status,
    validate_streamlit_cloud_config,
)
from workspace_db import WorkspaceDatabaseError, WorkspaceDatabaseManager  # noqa: E402
from workspace_docs import DocumentIngestionError, WorkspaceDocumentManager  # noqa: E402
from workspace_store import (  # noqa: E402
    WorkspaceAccessError,
    WorkspaceStore,
    WorkspaceValidationError,
)

apply_streamlit_secrets_to_env()


logger = logging.getLogger()
logger.setLevel(logging.INFO)


def log(message):
    logger.info(message)


def get_execution_mode() -> str:
    """Return explicit execution mode: 'LOCAL' (default) or 'AWS'."""
    return get_validated_execution_mode()


def _load_local_engine_attr(attr_name: str):
    """
    Resolve an attribute from canonical code/local_runtime/local_engine.py.
    Detects shadowed modules cleanly and reloads canonical local_engine once
    if a long-running Streamlit process holds a stale pre-edit module object.
    """
    rt_dir = str(LOCAL_RUNTIME_DIR)
    if rt_dir not in sys.path:
        sys.path.insert(0, rt_dir)
    expected_file = (LOCAL_RUNTIME_DIR / "local_engine.py").resolve()
    mod = sys.modules.get("local_engine")
    if mod is None:
        mod = importlib.import_module("local_engine")
    mod_file = getattr(mod, "__file__", None)
    if mod_file and Path(mod_file).resolve() != expected_file:
        raise ImportError(
            f"Unexpected local_engine module source: {Path(mod_file).name}"
        )
    if not hasattr(mod, attr_name) and mod_file and Path(mod_file).resolve() == expected_file:
        mod = importlib.reload(mod)
    if not hasattr(mod, attr_name):
        raise ImportError(f"cannot import name '{attr_name}' from 'local_engine'")
    return getattr(mod, attr_name)


def get_response(user_input, session_id):
    """
    Dispatch user query according to explicit execution mode ('LOCAL' or 'AWS').
    LOCAL mode never imports or instantiates boto3 / AWS clients.
    AWS mode never silently falls back to LOCAL mode.
    """
    mode = get_execution_mode()
    clar_state = st.session_state.get("clarification_state")

    if mode == "LOCAL":
        process_local_query = _load_local_engine_attr("process_local_query")

        ws_store = _get_workspace_store()
        actor_id = _current_actor_id()
        ws_id = st.session_state.get("active_workspace_id")
        db_conn_id = st.session_state.get("active_workspace_db_conn_id") or None
        user_settings = st.session_state.get("user_settings") or {}
        history: List[Dict[str, str]] = []
        past_q = st.session_state.get("questions") or []
        past_a = st.session_state.get("answers") or []
        max_turns = int(user_settings.get("max_history_turns", 6) or 6)
        for q_item, a_item in list(zip(past_q, past_a))[-max_turns:]:
            history.append({"role": "user", "content": str(q_item)})
            history.append({"role": "assistant", "content": str(a_item)[:500]})

        kwargs = {
            "query": user_input,
            "session_id": session_id,
            "clarification_state": clar_state,
            "conversation_history": history,
            "workspace_id": ws_id,
            "user_id": actor_id,
            "workspace_store": ws_store,
            "workspace_db_conn_id": db_conn_id,
            "provider_override": user_settings.get("preferred_provider") or None,
            "model_override": user_settings.get("preferred_model") or None,
            "temperature_override": user_settings.get("temperature"),
        }
        if _is_rbac_enforced():
            kwargs["auth_token"] = st.session_state.get("auth_token")
        response_output = process_local_query(**kwargs)
        st.session_state.clarification_state = response_output.get(
            "clarification_state"
        )
        return response_output

    ok, cfg_err = validate_aws_runtime_config()
    if not ok:
        raise ValueError(cfg_err or "Invalid AWS runtime configuration.")

    existing_conn = sys.modules.get("connections")
    has_mock_conn = existing_conn is not None and hasattr(
        getattr(existing_conn, "Connections", None), "lambda_client"
    )
    lambda_fn_env = (os.environ.get("LAMBDA_FUNCTION_NAME") or "").strip()

    if has_mock_conn or lambda_fn_env:
        if has_mock_conn:
            Connections = existing_conn.Connections
        else:
            import importlib.util

            conn_spec = importlib.util.spec_from_file_location(
                "streamlit_connections", APP_DIR / "connections.py"
            )
            assert conn_spec and conn_spec.loader
            conn_mod = importlib.util.module_from_spec(conn_spec)
            conn_spec.loader.exec_module(conn_mod)
            Connections = conn_mod.Connections

        payload = {
            "body": {
                "query": user_input,
                "session_id": session_id,
                "clarification_state": clar_state,
            }
        }
        lambda_function_name = Connections.lambda_function_name
        response = Connections.lambda_client.invoke(
            FunctionName=lambda_function_name,
            InvocationType="RequestResponse",
            Payload=json.dumps(payload),
        )
        response_output = json.loads(response["Payload"].read().decode("utf-8"))
        st.session_state.clarification_state = response_output.get("clarification_state")
        return response_output

    # Direct boto3 AWS orchestration (Bedrock Converse + KB/S3 + Glue/Athena + AthenaGuard)
    ws_store = _get_workspace_store()
    actor_id = _current_actor_id()
    ws_id = st.session_state.get("active_workspace_id")
    history: List[Dict[str, str]] = []
    past_q = st.session_state.get("questions") or []
    past_a = st.session_state.get("answers") or []
    for q_item, a_item in list(zip(past_q, past_a))[-6:]:
        history.append({"role": "user", "content": str(q_item)})
        history.append({"role": "assistant", "content": str(a_item)[:500]})

    response_output = execute_aws_mode_query(
        query=user_input,
        session_id=session_id,
        user_id=actor_id,
        workspace_id=ws_id,
        workspace_store=ws_store,
        clarification_state=clar_state,
        conversation_history=history,
    )
    st.session_state.clarification_state = response_output.get("clarification_state")
    return response_output


def header():
    """
    App Header setting
    """
    # --- Set up the page ---
    st.set_page_config(
        page_title="NexaQuery — Hybrid Document & Guarded SQL Chatbot",
        page_icon=":sparkles:",
        layout="centered",
    )

    col1, col2 = st.columns([1, 6])
    with col1:
        st.markdown("### NexaQuery")
    with col2:
        st.markdown(
            "# NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying."
        )

    st.write(
        "#### Enterprise Document Knowledge Base · AthenaGuard Read-Only SQL · NexaQuery Verify"
    )
    try:
        mode = get_execution_mode()
        active_profile = get_operating_profile()
        banner = get_profile_banner(active_profile)
    except ValueError as exc:
        st.error(f"Configuration error: {exc}")
        return
    if mode == "LOCAL":
        runtime_ai = inspect_local_llm_runtime(
            probe_localhost=not is_streamlit_cloud_profile()
        )
        cloud_ai = get_cloud_llm_config()
        model_lbl = runtime_ai.get("model") or "qwen3.5:0.8b"
        if cloud_ai.get("configured") and (
            is_streamlit_cloud_profile()
            or cloud_ai.get("provider") == "cloudflare_workers_ai"
            or runtime_ai.get("configured_provider") in ("cloudflare_workers_ai", "cloud_openai_compatible")
        ):
            prov_title = (
                "Cloudflare Workers AI Free Tier"
                if cloud_ai.get("is_cloudflare")
                else "Cloud HTTPS LLM"
            )
            provider_note = f"Active Model Provider: **{prov_title}** (`{cloud_ai.get('model')}`, never Bedrock)"
        elif is_streamlit_cloud_profile():
            miss_cf = ", ".join(cloud_ai.get("missing_keys") or []) or "CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN"
            provider_note = (
                f"Active Model Provider: **Cloud AI Not Configured** (missing `{miss_cf}` — "
                "using grounded extractive mode only; loopback Ollama unreachable on Streamlit Cloud)"
            )
        elif runtime_ai.get("effective_provider") == "ollama":
            provider_note = f"Active Model Provider: Local Ollama (`{model_lbl}`, not Bedrock)"
        elif runtime_ai.get("configured_provider") == "ollama":
            provider_note = (
                f"Active Model Provider: Extractive Fallback "
                f"(configured Ollama `{model_lbl}` is unreachable or unavailable)"
            )
        else:
            provider_note = (
                f"Active Model Provider: Local Ollama (`{model_lbl}` auto-connect) / Extractive Fallback"
            )
        st.info(
            f"**{banner}**  \n"
            f"{provider_note} | Document Retrieval: `Built-in EC2 Sample KB + Workspace BM25` | "
            f"SQL Backend: `AthenaGuard Read-Only SQLite/PostgreSQL`"
        )
    else:
        aws_stat = inspect_aws_runtime_status()
        st.info(
            f"**{banner}**  \n"
            f"AWS Status: **{aws_stat['status']}** (`{aws_stat['region']}`) | "
            f"Architecture: Direct Bedrock KB + Converse + AthenaGuard Action Lambda"
        )
        if not aws_stat.get("configured"):
            warn_fn = getattr(st, "warning", st.info)
            warn_fn(f"AWS **NOT CONFIGURED**: {aws_stat['reason']}")
    st.caption(
        "Built-in Sample Dataset: AWS EC2 User Guide & Static snapshot dataset (Linux On-Demand/Reserved EC2 pricing; "
        "dataset license/capture date: UNKNOWN). Zero Spot prices (0.0) are unpopulated/unverified, not free. "
        "Upload custom documents in Knowledge Base or connect SQLite/PostgreSQL in Databases."
    )
    with st.expander("Sample Prompts & Capabilities"):
        st.markdown(
            "- **General AI & Coding:** `Explain Python decorators with a simple example.`\n"
            "- **Workspace Documents:** Upload PDF/DOCX/TXT/MD/CSV in **Knowledge Base** and ask questions.\n"
            "- **Sample EC2 Guide (Document):** `How do EC2 security groups work?`\n"
            "- **Guarded Pricing SQL (Database):** `What is the hourly price of t3.micro?` | `Count EC2 instances by network performance`\n"
            "- **Hybrid (Docs + SQL):** `What is the hourly price of t3.micro and how do security groups work?`\n"
            "- **Clarification / Safety Refusal:** `What is the price of an EC2 instance?` | `What is the spot price of t3.micro?`"
        )
    st.write("-----")


def initialization():
    """
    Initialize sesstion_state variablesß
    """
    # --- Initialize session_state ---
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(datetime.now()).replace(" ", "_")
        st.session_state.questions = []
        st.session_state.answers = []

    if "answer_details" not in st.session_state:
        st.session_state.answer_details = []
    if len(st.session_state.answer_details) < len(st.session_state.answers):
        st.session_state.answer_details.extend(
            [[] for _ in range(len(st.session_state.answers) - len(st.session_state.answer_details))]
        )

    if "temp" not in st.session_state:
        st.session_state.temp = ""

    # Initialize cache and clarification_state in session state
    if "cache" not in st.session_state:
        st.session_state.cache = {}
    if "clarification_state" not in st.session_state:
        st.session_state.clarification_state = None
    if "last_route" not in st.session_state:
        st.session_state.last_route = "UNKNOWN"
    if "latest_diagnostics" not in st.session_state:
        st.session_state.latest_diagnostics = None


def _extract_approved_examples_diagnostics(response_output: Any) -> Dict[str, Any]:
    """
    Build sanitized approved-example provenance & availability diagnostics
    from backend response_output without exposing SQL, secrets, or PII.
    """
    if not isinstance(response_output, dict):
        return {
            "status": "unavailable",
            "storage_available": False,
            "eligible_count": 0,
            "rejected_count": 0,
            "matched_count": 0,
            "retrieved": [],
            "reason": "Unavailable response payload.",
        }

    raw_diag = response_output.get("approved_examples_diagnostics")
    raw_list = response_output.get("approved_examples")
    exec_sum = response_output.get("execution_summary")
    exec_status = (
        str(exec_sum.get("approved_examples_status") or "").strip()
        if isinstance(exec_sum, dict)
        else ""
    )

    retrieved: List[Dict[str, Any]] = []
    candidate_items = (
        raw_diag.get("retrieved")
        if isinstance(raw_diag, dict) and isinstance(raw_diag.get("retrieved"), list)
        else raw_list
    )
    if isinstance(candidate_items, list):
        for item in candidate_items:
            if not isinstance(item, dict):
                continue
            ex_id = str(item.get("example_id") or "").strip()
            fb_id = str(item.get("source_feedback_id") or "").strip()
            if not ex_id or not fb_id:
                continue
            retrieved.append(
                {
                    "example_id": ex_id,
                    "source_feedback_id": fb_id,
                    "approved_by": str(item.get("approved_by") or "unknown"),
                    "approved_at": str(item.get("approved_at") or ""),
                    "match_score": item.get("match_score"),
                }
            )

    if isinstance(raw_diag, dict) and raw_diag.get("status"):
        return {
            "status": str(raw_diag.get("status")),
            "storage_available": bool(raw_diag.get("storage_available", False)),
            "eligible_count": int(raw_diag.get("eligible_count", 0) or 0),
            "rejected_count": int(raw_diag.get("rejected_count", 0) or 0),
            "matched_count": int(raw_diag.get("matched_count", len(retrieved)) or 0),
            "retrieved": retrieved,
            "reason": str(raw_diag.get("reason") or ""),
        }

    if exec_status in ("unavailable", "storage_unavailable"):
        return {
            "status": exec_status,
            "storage_available": False,
            "eligible_count": 0,
            "rejected_count": 0,
            "matched_count": 0,
            "retrieved": [],
            "reason": "Approved examples unavailable.",
        }

    if retrieved:
        return {
            "status": "retrieved",
            "storage_available": True,
            "eligible_count": len(retrieved),
            "rejected_count": 0,
            "matched_count": len(retrieved),
            "retrieved": retrieved,
            "reason": f"Retrieved {len(retrieved)} approved example(s).",
        }

    if isinstance(raw_list, list):
        return {
            "status": "available_no_matches",
            "storage_available": True,
            "eligible_count": 0,
            "rejected_count": 0,
            "matched_count": 0,
            "retrieved": [],
            "reason": "No matching approved examples.",
        }

    return {
        "status": "unavailable",
        "storage_available": False,
        "eligible_count": 0,
        "rejected_count": 0,
        "matched_count": 0,
        "retrieved": [],
        "reason": "Approved-example provenance unavailable.",
    }


def _queue_user_question() -> None:
    """Move submitted question into one-shot pending state and clear input widget."""
    raw = str(st.session_state.get("input") or "")
    st.session_state.pop("_last_widget_input", None)
    if raw.strip():
        st.session_state["_pending_question"] = raw.strip()
        st.session_state["input"] = ""
    elif raw:
        st.session_state["input"] = ""


def _summarize_excerpt(text: str, max_chars: int = 480) -> str:
    """Create a concise extractive summary without fabricating facts."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    # Try cutting cleanly at sentence boundary
    cut = cleaned[:max_chars]
    last_period = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_period >= 80:
        return cut[: last_period + 1].strip()
    last_space = cut.rfind(" ")
    return (cut[:last_space] if last_space > 60 else cut).strip() + "..."


def _format_answer_and_sources(response_output: Dict[str, Any]) -> tuple[str, str, List[Dict[str, Any]]]:
    """
    Format extractive LOCAL / AWS answers into concise readable sections with
    deduplicated document summaries and clear source titles, preserving full
    evidence items for the expandable detailed view.
    """
    raw_answer = str(response_output.get("answer", "No response received.") or "No response received.")
    evidence_list = response_output.get("evidence") or []
    detail_items = [e for e in evidence_list if isinstance(e, dict)] if isinstance(evidence_list, list) else []

    route_info = response_output.get("route") or {}
    route_name = route_info.get("route", "UNKNOWN") if isinstance(route_info, dict) else "UNKNOWN"

    # For GENERAL_CHAT, present conversational model answer without misleading EC2 source warnings
    if route_name == "GENERAL_CHAT":
        ai_prov = response_output.get("ai_provider") or {}
        if ai_prov.get("inference_executed") and ai_prov.get("model"):
            src_note = (
                f"\n\n**Model Response:** `{ai_prov.get('active_provider')}` / `{ai_prov.get('model')}` "
                "(direct conversational AI; no external document or SQL sources invoked)"
            )
        else:
            src_note = "\n\n**Model Status:** Conversational AI model unavailable."
        return "**Answer:**\n\n" + raw_answer, src_note, detail_items

    # For CLARIFICATION / UNSUPPORTED or answers without structured evidence, show clean answer directly
    if route_name in ("CLARIFICATION", "UNSUPPORTED") or not detail_items:
        source = str(response_output.get("source", "") or "")
        if source.startswith("SELECT"):
            source = f"_{source}_"
        source_block = (
            "\n\n**Sources:**\n" + source
            if source
            else "\n\n**Sources:** No validated source citations returned."
        )
        return "**Answer:**\n\n" + raw_answer, source_block, detail_items

    # Group valid evidence items while deduplicating repeated doc topics/URLs
    db_lines: List[str] = []
    doc_bullets: List[str] = []
    source_entries: List[str] = []
    seen_doc_keys: set[tuple[str, str]] = set()
    seen_sources: set[str] = set()

    for item in detail_items:
        ev_type = str(item.get("evidence_type") or "").lower()
        val_status = str(item.get("validation_status") or "").lower()
        content = str(item.get("content") or "").strip()
        if ev_type == "database":
            if val_status in ("valid", "partial") and content:
                for line in content.splitlines():
                    s_line = line.strip()
                    if s_line and s_line not in db_lines:
                        db_lines.append(s_line)
            sql_ref = str(item.get("sql_query_reference") or "").strip()
            src_name = str(item.get("source_name") or "Database")
            if sql_ref:
                src_label = f"- **{src_name} Query:** `{sql_ref}`"
                if src_label not in seen_sources:
                    seen_sources.add(src_label)
                    source_entries.append(src_label)
        elif ev_type == "document":
            if val_status not in ("valid", "partial"):
                continue
            url = str(item.get("source_url") or "").strip()
            doc_id = " ".join(str(item.get("document_id") or "").split())
            raw_topic = " ".join(
                str(item.get("topic") or item.get("source_name") or "").split()
            )
            topic = raw_topic or (doc_id or "AWS EC2 Documentation")
            # Derive readable title from filename-like document_id if topic is generic
            if topic == doc_id and "/" in doc_id:
                topic = doc_id.rsplit("/", 1)[-1].replace(".txt", "").strip()
            dedup_key = (topic.lower(), url.lower() or _summarize_excerpt(content, 80).lower())
            if dedup_key in seen_doc_keys:
                continue
            seen_doc_keys.add(dedup_key)
            if content and len(doc_bullets) < 2:
                doc_bullets.append(f"- **{topic}:** {_summarize_excerpt(content, max_chars=560)}")
            if url:
                src_label = f"- **{topic}** — {url}"
            elif doc_id:
                src_label = f"- **{topic}** (`{doc_id}`)"
            else:
                src_label = f"- **{topic}**"
            if src_label not in seen_sources:
                seen_sources.add(src_label)
                source_entries.append(src_label)

    # Preserve fallback to raw_answer if evidence items yielded no display text
    ai_info = response_output.get("ai_provider")
    ai_dict = ai_info if isinstance(ai_info, dict) else {}
    real_llm = bool(ai_dict.get("real_model_executed"))

    if not db_lines and not doc_bullets:
        formatted_answer = "**Answer:**\n\n" + raw_answer
    else:
        sections: List[str] = []
        if response_output.get("execution_mode") == "LOCAL":
            if real_llm:
                prov_name = str(ai_dict.get("active_provider") or "local_llm")
                model_name = ai_dict.get("model") or "unknown"
                sections.append(f"_Local AI Synthesis (`{prov_name}` / `{model_name}` — Grounded & Verified)_")
                sections.append(raw_answer)
            elif ai_dict.get("fallback_used") and ai_dict.get("fallback_reason"):
                sections.append(
                    f"_Local Extractive Fallback — Static Snapshots ({ai_dict['fallback_reason']})_"
                )
            else:
                sections.append("_Local Extractive Mode — Static Snapshots (No active LLM)_")
        if db_lines:
            p_reg = str(response_output.get("pricing_region") or "UNKNOWN")
            p_loc = str(response_output.get("pricing_location") or "UNKNOWN")
            db_backend_lbl = "POSTGRESQL" if "POSTGRESQL" in raw_answer else "LOCAL_SQLITE"
            reg_banner = (
                f"Region: `{p_reg}` ({p_loc}) — single-region snapshot pricing, not global or live"
                if p_reg != "UNKNOWN"
                else "Region: `UNKNOWN` — static snapshot, not global AWS pricing"
            )
            sections.append(
                f"**Pricing / Database Facts (`{db_backend_lbl}` | {reg_banner}):**\n"
                + "\n".join(f"- {l}" for l in db_lines)
            )
        if doc_bullets:
            sections.append("**Documentation Summary (`ec2_dg.zip`):**\n" + "\n".join(doc_bullets))
        # Preserve any inline incomplete-evidence or truncation warnings from backend answer
        if not real_llm:
            for line in raw_answer.splitlines():
                if "Incomplete Evidence Warning" in line or "TRUNCATED" in line or "zero matching rows" in line.lower():
                    sections.append(line.strip())
        formatted_answer = "**Answer:**\n\n" + "\n\n".join(sections)

    if source_entries:
        source_block = "\n\n**Sources:**\n" + "\n".join(source_entries)
    else:
        raw_src = str(response_output.get("source", "") or "")
        source_block = (
            "\n\n**Sources:**\n" + (f"_{raw_src}_" if raw_src.startswith("SELECT") else raw_src)
            if raw_src
            else "\n\n**Sources:** No validated source citations returned."
        )
    return formatted_answer, source_block, detail_items


def _explain_freshness(fresh_vals: List[str]) -> str:
    joined = ", ".join(fresh_vals)
    if "stale" in fresh_vals:
        return f"Freshness: `{joined}` *(static snapshot may be outdated; not live AWS data)*"
    if "historical" in fresh_vals:
        return f"Freshness: `{joined}` *(point-in-time snapshot with verified publication date; not live AWS data)*"
    if "unknown" in fresh_vals:
        return f"Freshness: `{joined}` *(static bundled snapshot; capture date unknown, not live AWS data)*"
    return f"Freshness: `{joined}`"


def _explain_approved_examples(ae_diag: Dict[str, Any]) -> str:
    status = ae_diag["status"]
    if status == "retrieved" and ae_diag["retrieved"]:
        ids = ", ".join(item["example_id"] for item in ae_diag["retrieved"][:3])
        return f"ApprovedExamples: `retrieved ({len(ae_diag['retrieved'])})` [{ids}]"
    if status == "available_empty":
        return (
            "ApprovedExamples: `available_empty` "
            "*(local store ready; 0 promoted examples yet)*"
        )
    if status == "storage_unavailable":
        return (
            "ApprovedExamples: `storage_unavailable` "
            "*(approved-examples storage is unavailable or unconfigured)*"
        )
    if ae_diag.get("rejected_count", 0) > 0:
        return f"ApprovedExamples: `{status}` (rejected={ae_diag['rejected_count']})"
    return f"ApprovedExamples: `{status}`"


def show_message():
    """
    Show user question and answers
    """

    # --- Start the session when there is user input ---
    widget_val = st.text_input(
        "# **Question:** 👇",
        "",
        key="input",
        on_change=_queue_user_question,
    )

    if "answer_details" not in st.session_state:
        st.session_state["answer_details"] = []

    # Start a new conversation
    new_conversation = st.button(
        "New Conversation", key="clear", on_click=clear_input)
    if new_conversation:
        st.session_state.session_id = str(datetime.now()).replace(" ", "_")
        st.session_state.user_input = ""
        st.session_state.pop("_pending_question", None)
        st.session_state.pop("_last_widget_input", None)
        st.session_state.clarification_state = None
        st.session_state.last_route = "UNKNOWN"
        st.session_state.latest_diagnostics = None
        st.session_state.answer_details = []

    user_input = str(st.session_state.pop("_pending_question", "") or "").strip()
    if not user_input and isinstance(widget_val, str) and widget_val.strip():
        # Support mocked st.text_input stubs in unit tests that return a string
        # without invoking on_change, while still blocking duplicate reruns.
        candidate = widget_val.strip()
        if candidate != st.session_state.get("_last_widget_input"):
            user_input = candidate
            st.session_state["_last_widget_input"] = candidate
    if user_input:
        if len(user_input) > 2000:
            st.warning("Question is too long (max 2,000 characters). Please shorten your question.")
            return
        session_id = st.session_state.session_id
        with st.spinner("Gathering info ..."):
            vertical_space = show_empty_container()
            vertical_space.empty()
            try:
                response_output = get_response(user_input, session_id)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Error processing query in %s mode: %s",
                    os.environ.get("NEXAQUERY_EXECUTION_MODE", "LOCAL"),
                    redact_error_details(exc),
                )
                st.error(
                    f"Unable to process your request ({type(exc).__name__}). "
                    "Please check your question or click 'New Conversation' to reset."
                )
                return

            st.write("-------")
            answer, source_title, detail_items = _format_answer_and_sources(response_output)

            meta_bullets: List[str] = []
            route_info = response_output.get("route") or {}
            st.session_state.last_route = (
                route_info.get("route", "UNKNOWN")
                if isinstance(route_info, dict)
                else "UNKNOWN"
            )
            exec_sum = response_output.get("execution_summary") or {}
            route_parts: List[str] = []
            if isinstance(route_info, dict) and route_info.get("route"):
                route_parts.append(f"Route: `{route_info['route']}`")
            if isinstance(exec_sum, dict) and exec_sum.get("source_statuses"):
                statuses = ", ".join(
                    f"{k}={v}" for k, v in exec_sum["source_statuses"].items()
                )
                route_parts.append(f"Sources: {statuses}")
            if route_parts:
                meta_bullets.append("- **Routing & Sources:** " + " | ".join(route_parts))

            issue_parts: List[str] = []
            if isinstance(exec_sum, dict) and exec_sum.get("failed_sources"):
                failed_text = ", ".join(str(s) for s in exec_sum["failed_sources"])
                issue_parts.append(f"Failed Sources: `{failed_text}`")
            if isinstance(exec_sum, dict) and isinstance(
                exec_sum.get("source_execution_details"), dict
            ):
                empty_srcs = [
                    src
                    for src, det in exec_sum["source_execution_details"].items()
                    if isinstance(det, dict) and det.get("returned_empty_result")
                ]
                if empty_srcs:
                    issue_parts.append(f"Empty Result: `{', '.join(empty_srcs)}`")
            if isinstance(exec_sum, dict) and exec_sum.get("warnings"):
                warn_text = "; ".join(str(w) for w in exec_sum["warnings"])
                issue_parts.append(f"Warnings: {warn_text}")
            if issue_parts:
                meta_bullets.append("- **Source Alerts:** " + " | ".join(issue_parts))

            fusion_info = response_output.get("fusion") or {}
            fusion_parts: List[str] = []
            if isinstance(fusion_info, dict) and fusion_info.get("overall_status"):
                fusion_parts.append(f"Fusion: `{fusion_info['overall_status']}`")
            if isinstance(fusion_info, dict) and fusion_info.get("conflicts_detected"):
                expl = fusion_info.get("explanation") or "Conflicting values detected."
                fusion_parts.append(f"Conflicts: `DETECTED` ({expl})")

            evidence_list = response_output.get("evidence") or []
            if isinstance(evidence_list, list) and evidence_list:
                fresh_vals = sorted(
                    {
                        str(e.get("freshness_status", "unknown"))
                        for e in evidence_list
                        if isinstance(e, dict)
                    }
                )
                if fresh_vals:
                    fusion_parts.append(_explain_freshness(fresh_vals))
            if fusion_parts:
                meta_bullets.append("- **Evidence & Freshness:** " + " | ".join(fusion_parts))

            src_prov = response_output.get("source_provenance")
            if isinstance(src_prov, dict) and evidence_list:
                used_types = {
                    str(e.get("evidence_type") or "").lower()
                    for e in evidence_list
                    if isinstance(e, dict)
                    and str(e.get("validation_status") or "").lower() in ("valid", "partial")
                }
                prov_labels: List[str] = []
                if "database" in used_types and isinstance(src_prov.get("ec2_pricing_csv"), dict):
                    cp = src_prov["ec2_pricing_csv"]
                    p_reg = str(response_output.get("pricing_region") or cp.get("pricing_region") or "UNKNOWN")
                    pub_owner = str(cp.get("publisher_owner") or "UNKNOWN")
                    pub_date = str(cp.get("publication_or_effective_date") or "UNKNOWN")
                    orig_url = str(cp.get("original_url") or "UNKNOWN")
                    prov_labels.append(
                        f"Database: `{cp.get('source_name', 'ec2_pricing_762.csv')}` "
                        f"(`{cp.get('freshness_status', 'static_snapshot')}`, "
                        f"publisher=`{pub_owner}`, "
                        f"region=`{p_reg}`, "
                        f"pub=`{pub_date}`, "
                        f"refresh=`{cp.get('retrieval_timestamp', 'UNKNOWN')}`, "
                        f"license=`{cp.get('license_terms', 'UNKNOWN')}`, "
                        f"source=`{orig_url}`)"
                    )
                if "document" in used_types and isinstance(src_prov.get("ec2_dg_zip"), dict):
                    zp = src_prov["ec2_dg_zip"]
                    prov_labels.append(
                        f"Docs: `{zp.get('source_name', 'ec2_dg.zip')}` "
                        f"(`{zp.get('freshness_status', 'static_snapshot')}`, "
                        f"capture=`{zp.get('retrieval_timestamp', 'UNKNOWN')}`, "
                        f"license=`{zp.get('license_terms', 'UNKNOWN')}`)"
                    )
                if prov_labels:
                    meta_bullets.append("- **Dataset Provenance:** " + " | ".join(prov_labels))

            grounding_info = response_output.get("grounding") or {}
            ver_info = grounding_info.get("verification") if isinstance(grounding_info, dict) else None
            if isinstance(ver_info, dict) and ver_info.get("verdict"):
                ver_parts: List[str] = [f"Verification: `{ver_info['verdict']}`"]
                cit_label = "valid" if ver_info.get("citation_valid") else "INVALID"
                ver_parts.append(f"Citations: `{cit_label}`")
                sup_c = int(ver_info.get("supported_claims", 0) or 0)
                tot_c = int(ver_info.get("total_claims", 0) or 0)
                unsup_c = int(ver_info.get("unsupported_claims", 0) or 0)
                con_c = int(ver_info.get("contradictory_claims", 0) or 0)
                claim_parts = [f"{sup_c}/{tot_c} supported"]
                if unsup_c > 0:
                    claim_parts.append(f"{unsup_c} unsupported")
                if con_c > 0:
                    claim_parts.append(f"{con_c} contradictory")
                ver_parts.append("Claims: `" + ", ".join(claim_parts) + "` *(deterministic rule check)*")
                if ver_info.get("semantic_verification_performed") is True:
                    nli_meta = ver_info.get("nli") or {}
                    nli_m = nli_meta.get("model") or "local NLI"
                    chk_c = int(nli_meta.get("checked_claims", nli_meta.get("executed_claims", 0)) or 0)
                    ent_c = int(nli_meta.get("entailment_count", 0) or 0)
                    con_c = int(nli_meta.get("contradiction_count", 0) or 0)
                    neu_c = int(nli_meta.get("neutral_count", 0) or 0)
                    una_c = int(nli_meta.get("unavailable_count", 0) or 0)
                    ver_parts.append(
                        f"Semantic NLI: `VERIFIED` (`{nli_m}` | checked `{chk_c}`: "
                        f"`{ent_c}` entailment, `{con_c}` contradiction, `{neu_c}` neutral, `{una_c}` unavailable)"
                    )
                elif ver_info.get("semantic_verification_performed") is False:
                    ver_parts.append(
                        "Semantic NLI: `NOT VERIFIED` *(no LLM/NLI entailment model active offline)*"
                    )
                meta_bullets.append("- **Answer Verification:** " + " | ".join(ver_parts))

            ae_diag = _extract_approved_examples_diagnostics(response_output)
            meta_bullets.append("- **Example Memory:** " + _explain_approved_examples(ae_diag))

            ai_prov = response_output.get("ai_provider")
            if isinstance(ai_prov, dict) and ai_prov.get("active_provider"):
                active_p = str(ai_prov.get("active_provider"))
                cfg_p = str(ai_prov.get("configured_provider") or active_p)
                inv_p = ai_prov.get("provider_invoked")
                model_p = ai_prov.get("model")
                prov_bits = [f"Source: `{ai_prov.get('final_answer_source') or active_p}`"]
                if inv_p:
                    prov_bits.append(f"Invoked: `{inv_p}`")
                if model_p:
                    prov_bits.append(f"Model: `{model_p}`")
                inf_exec = ai_prov.get("inference_executed")
                if inf_exec is not None:
                    prov_bits.append(f"Inference Executed: `{'true' if inf_exec else 'false'}`")
                llm_acc = ai_prov.get("llm_answer_accepted")
                if llm_acc is not None:
                    prov_bits.append(f"LLM Accepted: `{'true' if llm_acc else 'false'}`")
                else:
                    prov_bits.append(
                        f"Real LLM Executed: `{'true' if ai_prov.get('real_model_executed') else 'false'}`"
                    )
                if ai_prov.get("eval_count") is not None:
                    prov_bits.append(f"Tokens: `{ai_prov.get('eval_count')}`")
                if ai_prov.get("latency_ms") is not None:
                    prov_bits.append(f"Latency: `{ai_prov.get('latency_ms')}ms`")
                if ai_prov.get("quota_exhausted"):
                    prov_bits.append("Quota Status: `FREE_DAILY_QUOTA_EXCEEDED`")
                elif ai_prov.get("verification_rejected"):
                    prov_bits.append("Verification Gate: `REJECTED -> extractive fallback`")
                elif ai_prov.get("fallback_used"):
                    fb_msg = ai_prov.get("fallback_reason") or f"fallback from `{cfg_p}`"
                    prov_bits.append(f"Fallback: `true` ({fb_msg})")
                meta_bullets.append("- **Inference Provider:** " + " | ".join(prov_bits))

            meta_footer = (
                "\n\n**Verification Summary:**\n" + "\n".join(meta_bullets)
                if meta_bullets
                else ""
            )
            st.session_state.latest_diagnostics = {
                "execution_mode": response_output.get("execution_mode", get_execution_mode()),
                "answer_mode": response_output.get("answer_mode"),
                "ai_provider": ai_prov,
                "sql_backend": response_output.get("sql_backend"),
                "correlation_id": response_output.get("correlation_id"),
                "duration_ms": response_output.get("duration_ms"),
                "diagnostics": response_output.get("diagnostics"),
                "route": route_info,
                "execution_summary": exec_sum,
                "fusion": fusion_info,
                "approved_examples": ae_diag["retrieved"],
                "approved_examples_diagnostics": ae_diag,
                "grounding": response_output.get("grounding"),
            }
            st.session_state.questions.append(user_input)
            st.session_state.answers.append(answer + source_title + meta_footer)
            st.session_state.answer_details.append(detail_items)
            _persist_chat_turn(
                user_input=user_input,
                assistant_text=answer + source_title + meta_footer,
                response_output=response_output,
            )

    if st.session_state["answers"]:
        details_list = st.session_state.get("answer_details") or []
        for i in range(len(st.session_state["answers"]) - 1, -1, -1):
            with st.chat_message(
                name="human",
                avatar="🧑",
            ):
                st.markdown(st.session_state["questions"][i])

            with st.chat_message(
                name="ai",
                avatar="🤖",
            ):
                st.markdown(st.session_state["answers"][i])
                turn_details = details_list[i] if i < len(details_list) else []
                if turn_details and hasattr(st, "expander"):
                    with st.expander("Detailed Evidence & Raw Excerpts"):
                        for idx_e, ev in enumerate(turn_details, start=1):
                            ev_type = str(ev.get("evidence_type") or "evidence").upper()
                            title = str(
                                ev.get("topic")
                                or ev.get("source_name")
                                or ev.get("document_id")
                                or f"Evidence {idx_e}"
                            )
                            st.markdown(
                                f"**{idx_e}. [{ev_type}] {title}** "
                                f"(`{ev.get('validation_status', 'unknown')}`, freshness: `{ev.get('freshness_status', 'unknown')}`)"
                            )
                            if ev.get("source_url"):
                                st.caption(f"URL: {ev['source_url']}")
                            if ev.get("sql_query_reference"):
                                st.code(ev["sql_query_reference"], language="sql")
                            if ev.get("content"):
                                st.text(str(ev["content"])[:1200])

        # User feedback capture for the most recent response
        latest_idx = len(st.session_state["answers"]) - 1
        latest_details = details_list[latest_idx] if latest_idx < len(details_list) else []
        latest_sql = next(
            (
                str(ev.get("sql_query_reference") or "").strip()
                for ev in latest_details
                if isinstance(ev, dict)
                and str(ev.get("evidence_type") or "").lower() == "database"
                and str(ev.get("validation_status") or "").lower() in ("valid", "partial")
                and str(ev.get("sql_query_reference") or "").strip()
            ),
            None,
        )
        fb_comment = st.text_input(
            "Optional feedback comment for the latest answer:",
            "",
            key=f"fb_comment_{latest_idx}",
        )
        col_up, col_down = st.columns(2)
        with col_up:
            if st.button("Helpful", key=f"fb_up_{latest_idx}"):
                try:
                    fb_kwargs = {
                        "session_id": st.session_state.session_id,
                        "question": st.session_state["questions"][latest_idx],
                        "answer": st.session_state["answers"][latest_idx],
                        "route": st.session_state.get("last_route", "UNKNOWN"),
                        "rating": "helpful",
                        "comment": fb_comment,
                        "sql_query": latest_sql,
                    }
                    if _is_rbac_enforced():
                        fb_kwargs["auth_token"] = st.session_state.get("auth_token")
                    save_feedback(**fb_kwargs)
                    st.success("Feedback recorded (pending human review).")
                except (ValueError, OSError, AuthError) as exc:
                    st.error(f"Could not save feedback: {redact_error_details(exc)}")
        with col_down:
            if st.button("Not Helpful", key=f"fb_down_{latest_idx}"):
                try:
                    fb_kwargs = {
                        "session_id": st.session_state.session_id,
                        "question": st.session_state["questions"][latest_idx],
                        "answer": st.session_state["answers"][latest_idx],
                        "route": st.session_state.get("last_route", "UNKNOWN"),
                        "rating": "not_helpful",
                        "comment": fb_comment,
                        "sql_query": latest_sql,
                    }
                    if _is_rbac_enforced():
                        fb_kwargs["auth_token"] = st.session_state.get("auth_token")
                    save_feedback(**fb_kwargs)
                    st.info("Feedback recorded (flagged for human review).")
                except (ValueError, OSError, AuthError) as exc:
                    st.error(f"Could not save feedback: {redact_error_details(exc)}")

        can_view_diag = True
        if _is_rbac_enforced():
            auth_sess = st.session_state.get("_auth_session")
            can_view_diag = bool(
                auth_sess is not None
                and Permission.DIAGNOSTICS_VIEW in ROLE_PERMISSIONS.get(auth_sess.role, frozenset())
            )
        if can_view_diag and st.session_state.get("latest_diagnostics"):
            with st.expander("Diagnostics & Execution Details"):
                st.json(st.session_state["latest_diagnostics"])

    _render_human_review_panel()


def _is_rbac_enforced() -> bool:
    """Enforce session-token and RBAC permission checks in protected local or Streamlit Cloud OIDC mode."""
    return bool(get_security_mode() == SecurityMode.PROTECTED_LOCAL or is_streamlit_cloud_profile())


def _enter_public_guest_session() -> bool:
    """
    Admit an anonymous Streamlit Cloud visitor as an isolated least-privileged `student`
    guest without triggering an Auth0 login redirect. Preserves full Auth0 code & secrets
    for instant restoration via NEXAQUERY_PUBLIC_GUEST_MODE=false.
    """
    import secrets as _secrets
    from auth import AuthService, Role

    apply_streamlit_secrets_to_env()
    if (os.environ.get("NEXAQUERY_EXECUTION_MODE") or "LOCAL").strip().upper() == "AWS":
        return False

    if "_guest_actor_id" not in st.session_state:
        st.session_state["_guest_actor_id"] = f"guest-{_secrets.token_hex(12)}"
    guest_id = str(st.session_state["_guest_actor_id"])

    # If a real non-guest session was somehow left in state, clear it cleanly
    prev_sess = st.session_state.get("_auth_session")
    if prev_sess is not None and not str(getattr(prev_sess, "username", "")).startswith("guest-"):
        st.session_state.pop("auth_token", None)
        st.session_state.pop("_auth_session", None)

    db_dsn = get_database_dsn_from_env()
    persistence_required = bool(db_dsn is not None or is_shared_persistence_required())

    def _fail_closed_persistence(exc: BaseException) -> bool:
        st.session_state.pop("auth_token", None)
        st.session_state.pop("_guest_auth_service", None)
        detail = PostgresSharedStore.redact_postgres_error(exc, db_dsn)
        if db_dsn:
            from urllib.parse import unquote, urlparse

            parsed = urlparse(db_dsn)
            for secret_part in (parsed.password, unquote(parsed.password or "")):
                if secret_part and len(secret_part) >= 3:
                    detail = detail.replace(secret_part, "[REDACTED]")
        detail = redact_error_details(detail)
        st.error(
            "Shared Neon PostgreSQL persistence is unavailable (failing closed). "
            f"Detail: {detail}"
        )
        return False

    svc = None
    try:
        svc = get_auth_service()
    except (PersistenceError, _PSYCOPG_ERROR) as exc:
        return _fail_closed_persistence(exc)
    except Exception as exc:
        if persistence_required:
            return _fail_closed_persistence(exc)
        # Isolated/offline fallback guest AuthService ONLY when no Neon/shared DB
        # is configured (e.g., offline tests without NEXAQUERY_DATABASE_URL);
        # still enforces strict STUDENT permissions on all runtime boundaries.
        svc = st.session_state.get("_guest_auth_service")
        if svc is None:
            svc = AuthService(session_secret=_secrets.token_bytes(32))
            st.session_state["_guest_auth_service"] = svc

    token = st.session_state.get("auth_token")
    sess = None
    if token:
        try:
            sess = svc.validate_session(token)
            if sess.username != guest_id or sess.role != Role.STUDENT:
                sess = None
        except (PersistenceError, _PSYCOPG_ERROR) as exc:
            return _fail_closed_persistence(exc)
        except AuthError:
            sess = None

    if sess is None:
        try:
            token = svc.issue_external_session(guest_id, Role.STUDENT)
            sess = svc.validate_session(token)
        except (PersistenceError, _PSYCOPG_ERROR, AuthError) as exc:
            return _fail_closed_persistence(exc)
        st.session_state["auth_token"] = token

    st.session_state["_auth_session"] = sess
    st.session_state["_is_public_guest"] = True
    st.caption(
        f"Public Guest Mode | Session: `{guest_id}` | "
        "Role: `student` (restricted read-only query & chat access — admin/review actions locked)"
    )
    return True


def _enforce_streamlit_cloud_oidc() -> bool:
    """
    Enforce native Streamlit Auth0 OIDC (`st.login()`, `st.user`, `st.logout()`)
    with explicit RBAC and Neon PostgreSQL shared session persistence.
    """
    apply_streamlit_secrets_to_env()
    if st.session_state.pop("_is_public_guest", False):
        st.session_state.pop("auth_token", None)
        st.session_state.pop("_auth_session", None)
    ok_cfg, cfg_msg = validate_streamlit_cloud_config()
    if not ok_cfg:
        missing_info = list_missing_cloud_secret_names()
        req_miss = ", ".join(missing_info.get("missing_required") or [])
        cf_miss = ", ".join(missing_info.get("missing_cloudflare_ai") or [])
        diag_line = f" Missing required secret names: `{req_miss}`." if req_miss else ""
        cf_line = f" Missing optional Cloudflare AI secret names: `{cf_miss}`." if cf_miss else ""
        st.error(f"Streamlit Cloud setup required (failing closed): {cfg_msg}{diag_line}{cf_line}")
        return False

    try:
        svc = get_auth_service()
    except Exception as exc:
        st.error(
            f"Shared Neon PostgreSQL persistence unavailable (failing closed): {redact_error_details(exc)}"
        )
        return False

    from oidc_auth import OIDCAuthorizationError

    is_logged_in = bool(getattr(st.user, "is_logged_in", False))
    if not is_logged_in:
        token = st.session_state.pop("auth_token", None)
        if token:
            try:
                svc.logout(token)
            except Exception:
                pass
        st.session_state.pop("_auth_session", None)
        st.session_state.pop("_oidc_session_terminated", None)
        st.subheader("Sign In Required (Auth0 OIDC)")
        st.info("Sign in with Auth0 to access NexaQuery on Streamlit Community Cloud.")
        if st.button("Sign in with Auth0", key="btn_native_oidc_login", type="primary"):
            st.login()
        return False

    if st.session_state.get("_oidc_session_terminated"):
        st.warning("Your application session expired or was revoked. Please sign in again.")
        if st.button("Sign in again (Auth0)", key="btn_oidc_reauth"):
            st.session_state.pop("_oidc_session_terminated", None)
            st.logout()
        return False

    try:
        user_claims = dict(st.user)
    except Exception:
        user_claims = {}

    try:
        subject, role, role_source = resolve_native_streamlit_user_role_with_status(user_claims)
    except OIDCAuthorizationError as exc:
        stale_tok = st.session_state.pop("auth_token", None)
        if stale_tok:
            try:
                svc.logout(stale_tok)
            except Exception:
                pass
        st.session_state.pop("_auth_session", None)
        st.error(str(exc))
        if st.button("Logout", key="btn_oidc_denied_logout"):
            st.logout()
        return False

    token = st.session_state.get("auth_token")
    if not token:
        token = svc.issue_external_session(subject, role)
        st.session_state["auth_token"] = token

    try:
        sess = svc.validate_session(token)
        if sess.username != subject or sess.role != role:
            svc.logout(token)
            st.session_state.pop("auth_token", None)
            st.session_state.pop("_auth_session", None)
            st.session_state["_oidc_session_terminated"] = True
            st.warning("Session identity or role changed. Please sign in again.")
            return False
    except AuthError as exc:
        # Never silently re-issue a session when expired/revoked, even if st.user.is_logged_in is True
        st.session_state.pop("auth_token", None)
        st.session_state.pop("_auth_session", None)
        st.session_state["_oidc_session_terminated"] = True
        st.warning(f"Your application session expired or was revoked ({exc}). Please sign in again.")
        if st.button("Sign in again (Auth0)", key="btn_oidc_reauth"):
            st.session_state.pop("_oidc_session_terminated", None)
            st.logout()
        return False

    st.session_state["_auth_session"] = sess
    c_user, c_out = st.columns([4, 1])
    with c_user:
        if role_source in ("default_missing_claim", "default_empty_claim"):
            st.caption(
                f"Signed in via Auth0 OIDC as `{sess.username}` | "
                f"Effective role: `{sess.role.value}` (restricted default access — admin/review actions locked)"
            )
        else:
            st.caption(f"Signed in via Auth0 OIDC as `{sess.username}` (role: `{sess.role.value}`)")
    with c_out:
        if st.button("Logout", key="btn_logout"):
            svc.logout(token)
            st.session_state.pop("auth_token", None)
            st.session_state.pop("_auth_session", None)
            st.session_state.latest_diagnostics = None
            st.session_state.last_route = "UNKNOWN"
            clear_input()
            st.logout()
    return True


def _enforce_ui_authentication() -> bool:
    """When NEXAQUERY_AUTH_REQUIRED=true or cloud fail-closed, enforce auth gate."""
    try:
        exec_mode = get_execution_mode()
    except ValueError as exc:
        st.error(f"Execution mode configuration error: {exc}")
        return False

    if exec_mode == "AWS":
        try:
            sec_mode = get_security_mode()
        except AuthError as exc:
            st.error(f"Authentication configuration error: {exc}")
            return False
        if sec_mode == SecurityMode.CLOUD_FAIL_CLOSED:
            st.error(
                "AWS mode requires authentication and an approved cloud identity provider "
                "(NEXAQUERY_AUTH_REQUIRED=true and NEXAQUERY_CLOUD_IDP_CONFIGURED=true). Failing closed."
            )
            return False
        if sec_mode == SecurityMode.CLOUD_PROTECTED:
            ok, principal, err_msg = verify_cloud_identity()
            if not ok or not principal:
                st.error(err_msg or "Cloud identity verification failed (failing closed).")
                return False
            st.caption(f"Cloud principal: `{principal}` (mocked/verified IdP boundary)")
            return True
        st.error("AWS mode failed closed without verified cloud identity.")
        return False

    if is_streamlit_cloud_profile():
        apply_streamlit_secrets_to_env()
        if is_public_guest_mode_enabled():
            return _enter_public_guest_session()
        return _enforce_streamlit_cloud_oidc()

    try:
        sec_mode = get_security_mode()
    except AuthError as exc:
        st.error(f"Authentication configuration error: {exc}")
        return False

    if sec_mode == SecurityMode.CLOUD_FAIL_CLOSED:
        st.error(
            "AWS mode requires authentication and an approved cloud identity provider "
            "(NEXAQUERY_AUTH_REQUIRED=true and NEXAQUERY_CLOUD_IDP_CONFIGURED=true). Failing closed."
        )
        return False

    if sec_mode == SecurityMode.CLOUD_PROTECTED:
        ok, principal, err_msg = verify_cloud_identity()
        if not ok or not principal:
            st.error(err_msg or "Cloud identity verification failed (failing closed).")
            return False
        st.caption(f"Cloud principal: `{principal}` (mocked/verified IdP boundary)")
        return True

    if sec_mode == SecurityMode.DEVELOPMENT_DEMO:
        return True
    try:
        svc = get_auth_service()
    except AuthError as exc:
        st.error(f"Authentication configuration error: {exc}")
        return False

    token = st.session_state.get("auth_token")
    if token:
        try:
            sess = svc.validate_session(token)
            st.session_state["_auth_session"] = sess
            c_user, c_out = st.columns([4, 1])
            with c_user:
                st.caption(f"Signed in as `{sess.username}` (role: `{sess.role.value}`)")
            with c_out:
                if st.button("Logout", key="btn_logout"):
                    logout_res = svc.logout(token)
                    st.session_state.pop("auth_token", None)
                    st.session_state.pop("_auth_session", None)
                    st.session_state.latest_diagnostics = None
                    st.session_state.last_route = "UNKNOWN"
                    if not logout_res.audited:
                        dur_note = (
                            "queued durably for recovery"
                            if logout_res.pending_durable
                            else "NOT durably persisted (in-memory only)"
                        )
                        st.session_state["_logout_warning"] = (
                            f"Session revoked, but audit persistence failed ({dur_note})."
                        )
                    clear_input()
                    st.rerun()
            return True
        except AuthError as exc:
            st.session_state.pop("auth_token", None)
            st.session_state.pop("_auth_session", None)
            st.warning(str(exc))

    logout_warn = st.session_state.pop("_logout_warning", None)
    if logout_warn:
        st.warning(logout_warn)

    st.subheader("Sign In")
    username = st.text_input("Username", key="login_username")
    password = st.text_input("Password", type="password", key="login_password")
    submitted = st.button("Sign In", key="btn_signin")
    if submitted:
        if not (username or "").strip() or not password:
            st.warning("Please enter both username and password.")
            return False
        try:
            new_token = svc.authenticate(username, password)
            st.session_state["auth_token"] = new_token
            st.rerun()
        except AuthError as exc:
            st.error(str(exc))
    return False


def _render_human_review_panel() -> None:
    """Render RBAC-gated human feedback review & approved-example workflow."""
    rbac_enforced = _is_rbac_enforced()
    if rbac_enforced:
        auth_sess = st.session_state.get("_auth_session")
        if (
            auth_sess is None
            or Permission.FEEDBACK_REVIEW not in ROLE_PERMISSIONS.get(auth_sess.role, frozenset())
        ):
            return

    with st.expander("NexaQuery Verify – Human Review Summary"):
        try:
            auth_kwargs: Dict[str, Any] = {}
            if rbac_enforced:
                auth_kwargs["auth_token"] = st.session_state.get("auth_token")
                auth_kwargs["auth_service"] = get_auth_service()
            st.json(summarize_feedback(**auth_kwargs))
            if not hasattr(st, "selectbox"):
                return
            try:
                from feedback import (
                    load_approved_examples,
                    load_feedback_with_diagnostics,
                    promote_approved_example,
                    update_review_status,
                )
            except ImportError:
                return
            records, _malformed = load_feedback_with_diagnostics(**auth_kwargs)
            if records:
                options = [
                    f"{r.feedback_id} | {r.route} | {r.rating} | {r.review_status} | {r.question[:50]}"
                    for r in records
                ]
                selected_label = st.selectbox(
                    "Select submitted feedback record to inspect/review:",
                    options,
                    key="rev_record_select",
                )
                selected_idx = options.index(selected_label) if selected_label in options else 0
                selected_rec = records[selected_idx]
                st.caption(
                    f"Selected `{selected_rec.feedback_id}` | Route: `{selected_rec.route}` | "
                    f"Rating: `{selected_rec.rating}` | Status: `{selected_rec.review_status}`"
                )
                st.markdown(f"**Question:** {selected_rec.question}")
                if selected_rec.comment:
                    st.markdown(f"**User Comment:** {selected_rec.comment}")
                if hasattr(st, "text"):
                    st.text(str(selected_rec.answer or "")[:400])
                if getattr(selected_rec, "sql_query", None) and hasattr(st, "code"):
                    st.code(selected_rec.sql_query, language="sql")
                new_status = st.selectbox(
                    "New Review Status",
                    ["pending_review", "reviewed_approved", "reviewed_flagged"],
                    index=["pending_review", "reviewed_approved", "reviewed_flagged"].index(
                        selected_rec.review_status
                        if selected_rec.review_status in ("pending_review", "reviewed_approved", "reviewed_flagged")
                        else "pending_review"
                    ),
                    key="rev_status_select",
                )
                rev_notes = st.text_input(
                    "Reviewer Notes",
                    value=selected_rec.reviewer_notes or "",
                    key="rev_notes_input",
                )
                col_rev, col_prom = st.columns(2)
                with col_rev:
                    if st.button("Update Review Status", key="btn_update_review"):
                        try:
                            ok = update_review_status(
                                selected_rec.feedback_id,
                                new_status,
                                reviewer_notes=rev_notes,
                                **auth_kwargs,
                            )
                            if ok:
                                st.success(
                                    f"Updated `{selected_rec.feedback_id}` to `{new_status}`."
                                )
                            else:
                                st.warning("Feedback record not found.")
                        except (ValueError, OSError, AuthError, RuntimeError) as exc:
                            st.error(f"Could not update review status: {redact_error_details(exc)}")
                with col_prom:
                    if st.button("Promote Approved Example", key="btn_promote_example"):
                        try:
                            promoted = promote_approved_example(
                                selected_rec.feedback_id,
                                sql_query=getattr(selected_rec, "sql_query", None),
                                **auth_kwargs,
                            )
                            st.success(
                                f"Promoted approved example `{promoted['example_id']}` "
                                f"(source `{promoted['source_feedback_id']}`)."
                            )
                        except (ValueError, OSError, AuthError, RuntimeError) as exc:
                            st.error(f"Could not promote example: {redact_error_details(exc)}")

            approved_list = load_approved_examples(**auth_kwargs)
            storage_diag_msg = ""
            try:
                invoke_dir = str(Path(__file__).resolve().parent.parent / "lambdas" / "invoke-lambda")
                if invoke_dir not in sys.path:
                    sys.path.insert(0, invoke_dir)
                from approved_examples import load_validated_approved_examples_with_diagnostics

                validated_examples, store_diag = load_validated_approved_examples_with_diagnostics()
                if store_diag.get("storage_available"):
                    storage_diag_msg = (
                        f" | Storage: `ready` (validated `{len(validated_examples)}`, "
                        f"rejected `{store_diag.get('rejected_count', 0)}`)"
                    )
                else:
                    storage_diag_msg = (
                        f" | Storage: `unavailable` ({store_diag.get('reason', 'not readable')})"
                    )
            except Exception:  # noqa: BLE001
                storage_diag_msg = ""
            st.caption(f"Approved examples store count: `{len(approved_list)}`{storage_diag_msg}")
        except (OSError, AuthError, RuntimeError) as exc:
            st.error(f"Could not load feedback review panel: {redact_error_details(exc)}")


def _render_data_sources_panel() -> None:
    """Render transparent Data Sources, Freshness, License & Quality Status section."""
    if not hasattr(st, "expander"):
        return
    try:
        mode = get_execution_mode()
    except ValueError:
        return

    with st.expander("Data Sources, Freshness & Quality Status"):
        if mode != "LOCAL":
            st.info(
                "AWS Execution Mode is selected. Live Amazon Bedrock Knowledge Base and Amazon Athena "
                "freshness cannot be verified locally without AWS credentials."
            )
            return
        try:
            get_local_data_status = _load_local_engine_attr("get_local_data_status")
            status = get_local_data_status()
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            st.error(f"Could not inspect local dataset status: {redact_error_details(exc)}")
            return

        if not status.get("is_live_data"):
            mode_label = (
                "REFRESHED PRICING SNAPSHOT + STATIC DOCS SNAPSHOT (NOT LIVE AWS DATA)"
                if status.get("freshness_status") == "refreshed_snapshot"
                else "STATIC BUNDLED SNAPSHOTS (NOT LIVE AWS DATA)"
            )
            st.warning(
                f"Data Mode: **{mode_label}** | "
                f"Last Successful Refresh Date: `{status.get('last_successful_refresh_date', 'UNKNOWN')}` | "
                f"License: `{status.get('license_summary', 'UNKNOWN')}`"
            )

        datasets = status.get("datasets") or {}
        for key in ("ec2_pricing_csv", "ec2_dg_zip"):
            ds = datasets.get(key)
            if not isinstance(ds, dict):
                continue
            q = ds.get("quality") or {}
            state_badge = ds.get("validation_status", "UNKNOWN")
            st.markdown(
                f"**{ds.get('dataset_role', key)} — `{ds.get('source_name', key)}`** (`{state_badge}`)"
            )
            st.caption(
                f"Publisher: `{ds.get('publisher_owner', 'UNKNOWN')}` | "
                f"Original URL: `{ds.get('original_url', 'UNKNOWN')}` | "
                f"License: `{ds.get('license_terms', 'UNKNOWN')}`"
            )
            st.caption(
                f"Upstream Refresh / Capture Date: `{ds.get('last_successful_refresh_date', 'UNKNOWN')}` | "
                f"Publication Date: `{ds.get('publication_or_effective_date', 'UNKNOWN')}` | "
                f"Local Import Time (UTC): `{ds.get('local_import_timestamp', 'UNKNOWN')}`"
            )
            st.caption(
                f"Schema: `{ds.get('schema_status', 'UNKNOWN')}` | "
                f"Records: `{q.get('record_count', 0)}` | "
                f"Checksum: `{ds.get('dataset_version_or_checksum', 'UNAVAILABLE')}`"
            )
            if key == "ec2_pricing_csv":
                unpop_spot = q.get("unpopulated_spot_rows", q.get("zero_spot_rows", 0))
                miss_res = q.get("missing_reserved_rows", 0)
                st.caption(
                    f"Pricing Region: `{ds.get('pricing_region', 'UNKNOWN')}` | "
                    f"Location: `{ds.get('pricing_location', 'UNKNOWN')}` | "
                    f"Scope: `{ds.get('pricing_scope', 'single_snapshot')}`"
                )
                st.caption(
                    f"Quality: duplicates=`{q.get('duplicate_instance_names', 0)}`, "
                    f"missing_reserved_rows=`{miss_res}`, "
                    f"zero_spot_rows=`{q.get('zero_spot_rows', 0)}`, "
                    f"unpopulated_spot_rows=`{unpop_spot}` "
                    f"(excluded column: `linux_spot_minimum_cost_hourly`)"
                )
            else:
                sample_urls = ds.get("sample_reference_urls") or []
                urls_preview = ", ".join(sample_urls[:2]) if sample_urls else "none"
                st.caption(
                    f"Quality: unique_urls=`{q.get('unique_url_count', 0)}`, "
                    f"skipped_checkpoints=`{q.get('skipped_checkpoints', 0)}`, "
                    f"typo_Concent_key=`{q.get('typo_concent_key_count', 0)}`, "
                    f"malformed=`{q.get('malformed_docs_skipped', 0)}` | "
                    f"Sample URLs: {urls_preview}"
                )
            for err in q.get("errors") or []:
                st.error(f"Dataset error: {err}")
            for warn in q.get("warnings") or []:
                st.warning(f"Dataset warning: {warn}")


def _render_operator_recovery_panel() -> None:
    """Render operator-only recovery verification controls in LOCAL mode."""
    if get_execution_mode() != "LOCAL":
        return
    rbac_enforced = _is_rbac_enforced()
    if rbac_enforced:
        auth_sess = st.session_state.get("_auth_session")
        if auth_sess is None or Permission.USER_ADMIN not in ROLE_PERMISSIONS.get(auth_sess.role, frozenset()):
            return
    with st.expander("System Health & Recovery (Operator)"):
        if st.button("Run Recovery Verification", key="btn_run_recovery"):
            try:
                reconcile_local_recovery = _load_local_engine_attr("reconcile_local_recovery")

                rec_kwargs: Dict[str, Any] = {}
                if rbac_enforced:
                    rec_kwargs["auth_token"] = st.session_state.get("auth_token")
                    rec_kwargs["auth_service"] = get_auth_service()
                rec_summary = reconcile_local_recovery(**rec_kwargs)
                st.json(rec_summary)
            except (AuthError, OSError, RuntimeError) as exc:
                st.error(f"Recovery verification failed: {redact_error_details(exc)}")


def _current_actor_id() -> str:
    sess = st.session_state.get("_auth_session")
    if sess is not None and getattr(sess, "username", None):
        return str(sess.username)
    sid = str(st.session_state.get("session_id") or "local").strip()
    return f"demo-{sid}"


def _get_workspace_store() -> WorkspaceStore:
    configured_path = os.environ.get("NEXAQUERY_WORKSPACE_DB_PATH", "").strip()
    cached = st.session_state.get("_workspace_store")
    cached_path = st.session_state.get("_workspace_store_path", "")
    if cached is None or cached_path != configured_path:
        try:
            cached = WorkspaceStore()
        except Exception as exc:  # noqa: BLE001
            if is_shared_persistence_required():
                raise
            logger.warning(
                "Shared Postgres workspace store unavailable (%s); using local SQLite workspace store.",
                redact_error_details(exc),
            )
            fallback_path = Path(configured_path) if configured_path else (APP_DIR.parent.parent / ".nexaquery_workspace.db")
            cached = WorkspaceStore(db_path=fallback_path)
        st.session_state["_workspace_store"] = cached
        st.session_state["_workspace_store_path"] = configured_path
    return cached


def _hydrate_conversation(store: WorkspaceStore, user_id: str, conv_id: str) -> None:
    msgs = store.list_messages(user_id, conv_id)
    questions: List[str] = []
    answers: List[str] = []
    details: List[List[Dict[str, Any]]] = []
    pending_q: str = ""
    for m in msgs:
        if m["role"] == "user":
            pending_q = m["content"]
        elif m["role"] == "assistant":
            questions.append(pending_q or "(Previous message)")
            answers.append(m["content"])
            details.append(m.get("citations") or [])
            pending_q = ""
    st.session_state.questions = questions
    st.session_state.answers = answers
    st.session_state.answer_details = details


def _persist_chat_turn(
    *,
    user_input: str,
    assistant_text: str,
    response_output: Dict[str, Any],
) -> None:
    try:
        store = _get_workspace_store()
        user_id = _current_actor_id()
        ws_id = st.session_state.get("active_workspace_id")
        conv_id = st.session_state.get("active_conversation_id")
        if not ws_id:
            ws = store.ensure_default_workspace(user_id)
            ws_id = ws["workspace_id"]
            st.session_state["active_workspace_id"] = ws_id
        if not conv_id:
            conv = store.create_conversation(user_id, ws_id, title=user_input[:60])
            conv_id = conv["conversation_id"]
            st.session_state["active_conversation_id"] = conv_id
        else:
            conv = store.get_conversation(user_id, conv_id)
            if conv.get("title") == "New Chat" and user_input.strip():
                store.rename_conversation(user_id, conv_id, user_input.strip()[:60])

        store.append_message(user_id, conv_id, "user", user_input)
        route_info = response_output.get("route") or {}
        route_name = route_info.get("route", "") if isinstance(route_info, dict) else ""
        ev_list = response_output.get("evidence") or []
        sql_ref = ""
        for ev in ev_list:
            if isinstance(ev, dict) and ev.get("sql_query_reference"):
                sql_ref = str(ev["sql_query_reference"])
                break
        ver_info = (response_output.get("grounding") or {}).get("verification") or {}
        store.append_message(
            user_id,
            conv_id,
            "assistant",
            assistant_text,
            route=route_name,
            citations=ev_list if isinstance(ev_list, list) else [],
            sql_executed=sql_ref,
            verification=ver_info if isinstance(ver_info, dict) else {},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to persist workspace conversation turn: %s", redact_error_details(exc))


def _ensure_workspace_session() -> tuple[WorkspaceStore, str, Dict[str, Any]]:
    store = _get_workspace_store()
    user_id = _current_actor_id()
    ws_list = store.list_workspaces(user_id)
    if not ws_list:
        ws = store.ensure_default_workspace(user_id)
        ws_list = [ws]

    active_ws_id = st.session_state.get("active_workspace_id")
    if not active_ws_id or all(w["workspace_id"] != active_ws_id for w in ws_list):
        active_ws_id = ws_list[0]["workspace_id"]
        st.session_state["active_workspace_id"] = active_ws_id

    convs = store.list_conversations(user_id, active_ws_id)
    active_conv_id = st.session_state.get("active_conversation_id")
    if not active_conv_id or all(c["conversation_id"] != active_conv_id for c in convs):
        empty_new = next((c for c in convs if c["title"] == "New Chat" and not store.list_messages(user_id, c["conversation_id"], limit=1)), None)
        if empty_new is None:
            empty_new = store.create_conversation(user_id, active_ws_id, title="New Chat")
        active_conv_id = empty_new["conversation_id"]
        st.session_state["active_conversation_id"] = active_conv_id
        st.session_state["sidebar_conv_select"] = active_conv_id

    if "user_settings" not in st.session_state:
        st.session_state["user_settings"] = store.get_user_settings(user_id)

    active_ws = next(w for w in ws_list if w["workspace_id"] == active_ws_id)
    return store, user_id, active_ws


def _render_workspace_sidebar(store: WorkspaceStore, user_id: str, active_ws: Dict[str, Any]) -> None:
    if "_pending_sidebar_ws_select" in st.session_state:
        st.session_state["sidebar_ws_select"] = st.session_state.pop("_pending_sidebar_ws_select")
    if "_pending_sidebar_conv_select" in st.session_state:
        st.session_state["sidebar_conv_select"] = st.session_state.pop("_pending_sidebar_conv_select")
    st.sidebar.markdown("### Workspaces & Chats")
    ws_list = store.list_workspaces(user_id)
    ws_counts: Dict[str, int] = {}
    for w in ws_list:
        ws_counts[w["name"]] = ws_counts.get(w["name"], 0) + 1
    ws_labels = {
        w["workspace_id"]: (
            f"{w['name']} ({w['workspace_id'][-4:]})" if ws_counts.get(w["name"], 0) > 1 else w["name"]
        )
        for w in ws_list
    }
    ws_ids = list(ws_labels.keys())
    cur_idx = ws_ids.index(active_ws["workspace_id"]) if active_ws["workspace_id"] in ws_ids else 0
    chosen_ws = st.sidebar.selectbox(
        "Active Workspace",
        options=ws_ids,
        index=cur_idx,
        format_func=lambda wid: ws_labels.get(wid, wid),
        key="sidebar_ws_select",
    )
    if chosen_ws != active_ws["workspace_id"]:
        st.session_state["active_workspace_id"] = chosen_ws
        st.session_state.pop("active_conversation_id", None)
        st.session_state.pop("active_workspace_db_conn_id", None)
        st.rerun()

    with st.sidebar.expander("Manage Workspaces", expanded=False):
        new_ws_name = st.text_input("New workspace name", key="new_ws_name_input")
        if st.button("Create Workspace", key="create_ws_btn"):
            try:
                created = store.create_workspace(user_id, new_ws_name)
                st.session_state["active_workspace_id"] = created["workspace_id"]
                st.session_state["_pending_sidebar_ws_select"] = created["workspace_id"]
                st.session_state.pop("active_conversation_id", None)
                st.session_state.pop("_pending_sidebar_conv_select", None)
                st.success(f"Created '{created['name']}'.")
                st.rerun()
            except WorkspaceValidationError as exc:
                st.error(str(exc))

    if st.sidebar.button("+ New Chat", key="sidebar_new_chat_btn", width="stretch"):
        conv = store.create_conversation(user_id, active_ws["workspace_id"], title="New Chat")
        st.session_state["active_conversation_id"] = conv["conversation_id"]
        st.session_state["_pending_sidebar_conv_select"] = conv["conversation_id"]
        st.session_state.questions = []
        st.session_state.answers = []
        st.session_state.answer_details = []
        st.session_state.clarification_state = None
        st.rerun()

    search_q = st.sidebar.text_input("Search conversations", key="sidebar_conv_search")
    convs = store.list_conversations(user_id, active_ws["workspace_id"], search_query=search_q)
    if convs:
        title_counts: Dict[str, int] = {}
        for c in convs:
            title_counts[c["title"]] = title_counts.get(c["title"], 0) + 1
        conv_labels = {
            c["conversation_id"]: (
                f"{c['title']} ({c['conversation_id'][-4:]})"
                if title_counts.get(c["title"], 0) > 1
                else c["title"]
            )
            for c in convs
        }
        conv_ids = list(conv_labels.keys())
        cur_conv = st.session_state.get("active_conversation_id")
        c_idx = conv_ids.index(cur_conv) if cur_conv in conv_ids else 0
        chosen_conv = st.sidebar.selectbox(
            "Conversations",
            options=conv_ids,
            index=c_idx,
            format_func=lambda cid: conv_labels.get(cid, cid),
            key="sidebar_conv_select",
        )
        if chosen_conv != cur_conv:
            st.session_state["active_conversation_id"] = chosen_conv
            _hydrate_conversation(store, user_id, chosen_conv)
            st.rerun()

        with st.sidebar.expander("Rename / Delete Chat", expanded=False):
            rename_title = st.text_input("Chat title", value=conv_labels.get(chosen_conv, ""), key="rename_conv_input")
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                if st.button("Rename", key="rename_conv_btn"):
                    try:
                        store.rename_conversation(user_id, chosen_conv, rename_title)
                        st.rerun()
                    except WorkspaceValidationError as exc:
                        st.error(str(exc))
            with col_r2:
                if st.button("Delete", key="delete_conv_btn"):
                    store.delete_conversation(user_id, chosen_conv)
                    st.session_state.pop("active_conversation_id", None)
                    st.rerun()

    conns = store.list_db_connections(user_id, active_ws["workspace_id"])
    db_options = [""] + [c["conn_id"] for c in conns]
    db_labels = {"": "Built-in EC2 Pricing SQLite"}
    for c in conns:
        db_labels[c["conn_id"]] = f"{c['name']} ({c['db_type']})"
    cur_db = st.session_state.get("active_workspace_db_conn_id", "")
    db_idx = db_options.index(cur_db) if cur_db in db_options else 0
    chosen_db = st.sidebar.selectbox(
        "Active SQL Target",
        options=db_options,
        index=db_idx,
        format_func=lambda cid: db_labels.get(cid, cid),
        key="sidebar_db_target",
    )
    st.session_state["active_workspace_db_conn_id"] = chosen_db


def _render_knowledge_base_tab(store: WorkspaceStore, user_id: str, active_ws: Dict[str, Any]) -> None:
    st.subheader(f"Document Intelligence — {active_ws['name']}")
    profile = get_operating_profile()
    obj_store = None
    storage_err = ""
    if profile == PROFILE_AWS:
        s3_bucket = (os.environ.get("NEXAQUERY_S3_BUCKET") or "").strip()
        if s3_bucket:
            try:
                obj_store = S3ObjectStorageProvider(bucket_name=s3_bucket)
            except ObjectStorageError as exc:
                storage_err = redact_error_details(exc)
        else:
            storage_err = "AWS mode requires NEXAQUERY_S3_BUCKET for S3 document storage."
    else:
        try:
            obj_store = LocalObjectStorageProvider()
        except Exception as exc:
            storage_err = redact_error_details(exc)

    backend_lbl = (
        f"Amazon S3 (`{getattr(obj_store, 'bucket_name', 'configured')}`)"
        if getattr(obj_store, "is_live_aws", False)
        else (getattr(obj_store, "backend_label", "Workspace Database Storage Only"))
    )
    st.caption(
        f"Object Storage Backend: **{backend_lbl}** | Supported: PDF, DOCX, TXT, Markdown, CSV (max 10 MB). "
        "Documents are strictly isolated per workspace."
    )
    if storage_err:
        st.error(f"Document storage unavailable: {storage_err}")

    doc_mgr = WorkspaceDocumentManager(store, object_store=obj_store)
    uploaded = st.file_uploader(
        "Upload document to workspace",
        type=["pdf", "docx", "txt", "md", "markdown", "csv"],
        key="ws_doc_uploader",
    )
    if uploaded is not None and st.button("Ingest & Index Document", key="ws_ingest_btn"):
        if profile == PROFILE_AWS and obj_store is None:
            st.error("Cannot upload document in AWS mode without a valid NEXAQUERY_S3_BUCKET.")
        else:
            try:
                res = doc_mgr.ingest_document(
                    user_id, active_ws["workspace_id"], uploaded.name, uploaded.getvalue()
                )
                if res.get("duplicate"):
                    st.info(res["message"])
                else:
                    store_note = (
                        f" | Object key: `{res['object_storage_key']}`"
                        if res.get("object_storage_key")
                        else ""
                    )
                    st.success(f"{res['message']}{store_note}")
            except (DocumentIngestionError, WorkspaceValidationError, ObjectStorageError) as exc:
                st.error(redact_error_details(exc))

    search_col1, search_col2 = st.columns([4, 1])
    with search_col1:
        doc_search_q = st.text_input(
            "Search uploaded workspace passages",
            placeholder="Search terms inside your uploaded PDF/DOCX/TXT documents...",
            key="ws_doc_search_q",
        )
    with search_col2:
        do_doc_search = st.button("Search Docs", key="ws_doc_search_btn")
    if do_doc_search and doc_search_q.strip():
        hits = doc_mgr.search_workspace_documents(user_id, active_ws["workspace_id"], doc_search_q.strip(), top_k=5)
        if not hits:
            st.info("No matching passages found in this workspace's uploaded documents.")
        else:
            for idx_h, hit in enumerate(hits, start=1):
                st.markdown(
                    f"**{idx_h}. `{hit['filename']}`** (`{hit['file_type']}`, chunk `{hit['chunk_index'] + 1}`, score `{hit['score']}`)"
                )
                st.caption(f"Citation: `workspace://{active_ws['workspace_id']}/documents/{hit['doc_id']}#chunk-{hit['chunk_index']}`")
                st.text(str(hit["text"])[:700])

    docs = store.list_documents(user_id, active_ws["workspace_id"])
    if not docs:
        st.info("No custom documents uploaded in this workspace yet.")
        return
    for d in docs:
        c1, c2, c3 = st.columns([4, 1, 1])
        with c1:
            st.markdown(
                f"**{d['filename']}** (`{d['file_type']}`, {d['chunk_count']} chunks, status `{d.get('status', 'unknown')}`, "
                f"SHA-256 `{d['sha256'][:12]}...`)"
            )
            st.caption(
                f"Storage: `{d.get('storage_backend', 'database')}` | "
                f"Object Key: `{d.get('storage_object_key') or 'stored in database metadata'}` | "
                f"Processing: `{d.get('processing_status', d.get('status', 'unknown'))}` | "
                f"Indexing: `{d.get('indexing_status', d.get('status', 'unknown'))}`"
            )
        with c2:
            if st.button("Re-index", key=f"reindex_{d['doc_id']}"):
                doc_mgr.reindex_document(user_id, active_ws["workspace_id"], d["doc_id"])
                st.success(f"Re-indexed {d['filename']}.")
                st.rerun()
        with c3:
            if st.button("Delete", key=f"del_doc_{d['doc_id']}"):
                doc_mgr.delete_document(user_id, active_ws["workspace_id"], d["doc_id"])
                st.rerun()


def _render_databases_tab(store: WorkspaceStore, user_id: str, active_ws: Dict[str, Any]) -> None:
    st.subheader(f"Database Intelligence — {active_ws['name']}")
    profile = get_operating_profile()
    st.caption(
        "Read-only SQL intelligence protected by AthenaGuard (allowlisted tables/columns, LIMIT <= 100, "
        "no DDL/DML). Built-in EC2 pricing treats Spot 0.0 values as unpopulated/unavailable."
    )

    # 1. Schema Discovery (AWS Glue Data Catalog vs Local Catalog)
    with st.expander("Schema Discovery (Glue Data Catalog / Local Pricing Schema)", expanded=False):
        if profile == PROFILE_AWS:
            glue_db = (os.environ.get("GLUE_DATABASE_NAME") or os.environ.get("TEXT2SQL_DATABASE") or "").strip()
            if not glue_db:
                st.warning("AWS mode active, but GLUE_DATABASE_NAME is not configured.")
            else:
                try:
                    cat = GlueSchemaCatalogProvider(database_name=glue_db)
                    desc = cat.describe_catalog()
                    st.markdown(f"**Catalog:** `{desc['backend_label']}` | **Database:** `{desc['database']}`")
                    for tbl in desc.get("tables") or []:
                        sch = cat.get_table_schema(tbl)
                        st.markdown(f"- Table `{tbl}`")
                        st.json(sch.get("columns") or [])
                except Exception as exc:
                    st.error(f"Glue schema discovery failed cleanly: {redact_error_details(exc)}")
        else:
            local_cat = LocalSchemaCatalogProvider(workspace_store=store)
            desc = local_cat.describe_catalog(user_id=user_id, workspace_id=active_ws["workspace_id"])
            st.markdown(f"**Catalog:** `{desc['backend_label']}`")
            st.json(desc)

    # 2. Direct AthenaGuard Read-Only SQL Explorer
    with st.expander("Read-Only Guarded SQL Runner (Athena / Local Pricing)", expanded=False):
        sql_sample = st.text_input(
            "SQL SELECT Query (read-only)",
            value="SELECT instance_name, number_vcpus, instance_memory_gib, on_demand_hourly_price FROM ec2_pricing WHERE instance_name = 't3.micro' LIMIT 5",
            key="db_sql_input",
        )
        if st.button("Validate & Run Read-Only SQL", key="db_sql_run_btn"):
            if profile == PROFILE_AWS:
                wg = (os.environ.get("ATHENA_WORKGROUP") or "").strip()
                if not wg:
                    st.error("AWS Athena mode requires ATHENA_WORKGROUP to be configured.")
                else:
                    executor = DirectAthenaExecutor(workgroup=wg)
                    res = executor.execute_query(sql_sample)
                    st.markdown(
                        f"**Backend:** `{res.get('backend')}` | **Status:** `{res.get('execution_status')}` | "
                        f"**Query ID:** `{res.get('athena_query_id') or 'N/A'}` | **Rows:** `{res.get('row_count', 0)}`"
                    )
                    if res.get("success"):
                        rows_out = res.get("rows") or []
                        st.json(rows_out)
                    else:
                        st.error(f"[{res.get('error_category')}] {redact_error_details(res.get('error_message'))}")
            else:
                ldb = _load_local_engine_attr("get_local_database")()
                res = ldb.execute_sql(sql_sample)
                st.markdown(
                    f"**Backend:** `{res.backend}` | **Status:** `{res.execution_status}` | **Rows:** `{len(res.rows)}`"
                )
                if res.execution_status == "success":
                    st.json(res.rows)
                else:
                    st.error(
                        f"[{res.error_code or 'SQL_ERROR'}] {redact_error_details(res.error_message)}"
                    )

    if st.session_state.get("_is_public_guest"):
        st.info(
            "Custom external database registration is disabled in Public Guest Mode. "
            "Built-in read-only EC2 Pricing SQL remains active."
        )
        return
    db_mgr = WorkspaceDatabaseManager(store)
    with st.form("ws_db_connect_form"):
        conn_name = st.text_input("Connection Name", placeholder="e.g. Sales Analytics DB")
        db_type = st.selectbox("Database Type", ["sqlite", "postgres"])
        dsn_input = st.text_input(
            "Connection Path / DSN (encrypted at rest)",
            type="password",
            placeholder="/path/to/data.db or postgresql://user:pass@host/db?sslmode=require",
        )
        tables_csv = st.text_input(
            "Allowlisted Tables (comma-separated, leave blank for all discovered tables)",
            placeholder="orders, customers",
        )
        submitted = st.form_submit_button("Validate & Connect")
        if submitted:
            try:
                allowed = [t.strip() for t in tables_csv.split(",") if t.strip()] or None
                saved = db_mgr.register_connection(
                    user_id,
                    active_ws["workspace_id"],
                    name=conn_name,
                    db_type=db_type,
                    dsn=dsn_input,
                    allowed_tables=allowed,
                )
                st.success(f"Connected '{saved['name']}' with tables: {', '.join(saved['allowed_tables'])}.")
            except (WorkspaceDatabaseError, WorkspaceValidationError) as exc:
                st.error(str(exc))

    conns = store.list_db_connections(user_id, active_ws["workspace_id"])
    if not conns:
        st.info("No custom workspace databases connected. Built-in EC2 Pricing SQLite is active.")
        return
    st.markdown("**Workspace Database Query**")
    conn_options = {f"{c['name']} ({c['db_type']})": c["conn_id"] for c in conns}
    selected_label = st.selectbox(
        "Connected Database",
        options=list(conn_options.keys()),
        key="ws_db_query_connection",
    )
    selected_conn_id = conn_options[selected_label]
    db_question = st.text_input(
        "Natural-language question",
        placeholder="How many rows are in orders?",
        key="ws_db_query_question",
    )
    explicit_db_sql = st.text_area(
        "Optional direct SQL preview",
        placeholder="SELECT ... (optional; leave blank to generate safely)",
        key="ws_db_query_sql",
    )
    if st.button("Validate & Run Workspace SQL", key="ws_db_query_run"):
        db_mgr = WorkspaceDatabaseManager(store)
        res = db_mgr.query_connection(
            user_id,
            active_ws["workspace_id"],
            selected_conn_id,
            question=db_question,
            explicit_sql=explicit_db_sql.strip() or None,
        )
        st.markdown(
            f"**Connection:** `{res.get('connection_name')}` | "
            f"**Backend:** `{res.get('db_type')}` | "
            f"**Status:** `{'success' if res.get('ok') else ('blocked' if res.get('blocked') else 'failed')}`"
        )
        if res.get("sql"):
            st.code(str(res["sql"]), language="sql")
        if res.get("ok"):
            st.json(res.get("rows") or [])
        else:
            st.error(str(res.get("error") or "Workspace database query failed safely."))
    for c in conns:
        col_a, col_b = st.columns([5, 1])
        with col_a:
            st.markdown(
                f"**{c['name']}** (`{c['db_type']}`) — Allowlisted tables: `{', '.join(c['allowed_tables'])}`"
            )
        with col_b:
            if st.button("Remove", key=f"del_db_{c['conn_id']}"):
                store.delete_db_connection(user_id, active_ws["workspace_id"], c["conn_id"])
                st.rerun()


def _render_settings_health_tab(store: WorkspaceStore, user_id: str) -> None:
    st.subheader("Model Preferences & System Health")
    settings = store.get_user_settings(user_id)
    probe_local = not is_streamlit_cloud_profile()
    llm_status = inspect_local_llm_runtime(probe_localhost=probe_local)
    cloud_status = get_cloud_llm_config()
    installed_models = llm_status.get("installed_models") or []

    prov_options = ["", "auto", "cloudflare_workers_ai", "ollama", "cloud_openai_compatible", "extractive"]
    prov_labels = {
        "": "Runtime Default (Cloudflare Workers AI in cloud / Ollama locally)",
        "auto": "Auto (Ollama locally if running, else Cloudflare Workers AI / extractive)",
        "cloudflare_workers_ai": "Cloudflare Workers AI Free Tier (@cf/meta/llama-3.2-3b-instruct)",
        "ollama": "Local Ollama LLM (all routes)",
        "cloud_openai_compatible": "Cloud OpenAI-Compatible HTTPS Endpoint",
        "extractive": "Extractive Only (zero LLM; sample docs/SQL only)",
    }
    cur_prov = settings.get("preferred_provider", "")
    p_idx = prov_options.index(cur_prov) if cur_prov in prov_options else 0
    sel_prov = st.selectbox(
        "Answer Generation Mode",
        prov_options,
        index=p_idx,
        format_func=lambda p: prov_labels.get(p, p),
        key="settings_provider",
    )
    default_model = settings.get("preferred_model") or (installed_models[0] if installed_models else "qwen3.5:0.8b")
    sel_model = st.text_input("Local Ollama Model", value=default_model, key="settings_model")
    if installed_models:
        st.caption(f"Discovered local Ollama models: `{', '.join(installed_models)}`")
    sel_temp = st.slider(
        "Response Temperature",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        value=float(settings.get("temperature", 0.2)),
        key="settings_temp",
    )
    sel_nli = st.checkbox("Enable Independent NLI Claim Verification", value=bool(settings.get("enable_nli", True)), key="settings_nli")
    sel_turns = st.slider("Multi-turn Context Window (turns)", min_value=1, max_value=12, value=int(settings.get("max_history_turns", 6)), key="settings_turns")

    if st.button("Save Preferences", key="save_user_settings_btn"):
        updated = store.update_user_settings(
            user_id,
            {
                "preferred_provider": sel_prov,
                "preferred_model": sel_model,
                "temperature": sel_temp,
                "enable_nli": sel_nli,
                "max_history_turns": sel_turns,
            },
        )
        st.session_state["user_settings"] = updated
        st.success("Preferences saved.")

    st.info(
        f"**Profile:** `{get_operating_profile()}` | "
        f"**Local Ollama:** `{'REACHABLE' if llm_status.get('ollama_api_reachable') else 'UNREACHABLE'}` "
        f"(`{llm_status.get('endpoint')}`) | **Configured Provider:** `{llm_status.get('configured_provider')}` "
        f"| **Effective Provider:** `{llm_status.get('effective_provider')}` | "
        f"**Cloud AI ({cloud_status.get('provider')}):** `{cloud_status.get('note')}`"
    )


def _render_answer_evidence_tab() -> None:
    """Display retrieved passages, SQL queries, Athena Query IDs, citations, and freshness."""
    st.subheader("Answer Evidence & Citations")
    questions = st.session_state.get("questions") or []
    answers = st.session_state.get("answers") or []
    details_list = st.session_state.get("answer_details") or []
    diag = st.session_state.get("latest_diagnostics") or {}

    if not questions:
        st.info("Submit a question in Hybrid Intelligence to inspect its evidence, SQL, citations, and freshness here.")
        return

    latest_idx = len(answers) - 1
    st.markdown(f"**Latest Question:** `{questions[latest_idx]}`")
    latest_details = details_list[latest_idx] if latest_idx < len(details_list) else []
    exec_sum = diag.get("execution_summary") or {}
    ai_prov = diag.get("ai_provider") or {}
    route_info = diag.get("route") or {}

    st.caption(
        f"Route: `{route_info.get('route', st.session_state.get('last_route', 'UNKNOWN'))}` | "
        f"Mode: `{exec_sum.get('execution_mode', os.environ.get('NEXAQUERY_EXECUTION_MODE', 'LOCAL'))}` | "
        f"Model Source: `{ai_prov.get('final_answer_source', ai_prov.get('active_provider', 'unknown'))}` | "
        f"Athena Query ID: `{exec_sum.get('athena_query_id') or 'N/A'}`"
    )
    if exec_sum.get("sql_executed"):
        st.markdown("**Executed Read-Only SQL:**")
        st.code(str(exec_sum["sql_executed"]), language="sql")
    st.caption(
        f"Execution Status: `{exec_sum.get('execution_status', exec_sum.get('overall_execution_status', 'UNKNOWN'))}` | "
        f"Documents: `{exec_sum.get('document_retrieval_status', 'UNKNOWN')}` | "
        f"SQL Validation: `{exec_sum.get('sql_validation_status', 'NOT_APPLICABLE')}` | "
        f"SQL Execution: `{exec_sum.get('database_query_status', exec_sum.get('sql_execution_status', 'NOT_REQUESTED'))}` | "
        f"Document Evidence: `{exec_sum.get('document_evidence_count', 0)}` | "
        f"Database Rows: `{exec_sum.get('database_result_count', 0)}`"
    )
    if exec_sum.get("primary_domain") or exec_sum.get("domains"):
        st.caption(
            f"NexaCore Domain: `{exec_sum.get('primary_domain', 'unknown')}` | "
            f"Matched Domains: `{', '.join(exec_sum.get('domains') or []) or 'none'}` | "
            f"Verdict: `{exec_sum.get('answer_verification_verdict', 'UNKNOWN')}`"
        )
    qp_payload = exec_sum.get("generated_sql_or_query_plan")
    if isinstance(qp_payload, dict) and qp_payload:
        with st.expander("Structured Query Plan (NexaCore)", expanded=False):
            st.json(qp_payload)

    if not latest_details:
        st.info("No external or database evidence citations were attached to the latest response.")
        return

    for idx_e, ev in enumerate(latest_details, start=1):
        if not isinstance(ev, dict):
            continue
        title = ev.get("source_name") or ev.get("document_id") or f"Evidence {idx_e}"
        ev_type = ev.get("evidence_type") or "evidence"
        st.markdown(
            f"**{idx_e}. [{ev.get('evidence_id', f'ev-{idx_e}')}] ({ev_type}) {title}** "
            f"— validation: `{ev.get('validation_status', 'unknown')}`, "
            f"freshness: `{ev.get('freshness_status', 'unknown')}`"
        )
        if ev.get("source_url"):
            st.caption(f"Source / Page Citation: `{ev['source_url']}`")
        if ev.get("source_type"):
            st.caption(f"Source Type: `{ev['source_type']}`")
        if ev.get("published_at"):
            st.caption(f"Published: `{ev['published_at']}`")
        if ev.get("retrieved_at"):
            st.caption(f"Retrieved: `{ev['retrieved_at']}`")
        if ev.get("sql_query_reference"):
            st.code(str(ev["sql_query_reference"]), language="sql")
        if ev.get("content"):
            st.text(str(ev["content"])[:1500])


def _render_aws_status_tab(store: WorkspaceStore, user_id: str) -> None:
    """Display the three operating modes, live AWS connectivity checks, and model preferences."""
    st.subheader("Operating Modes & AWS Service Status")
    mode_info = get_detailed_operating_mode()
    st.info(
        f"**Active Operating Mode:** `{mode_info['mode_id']}` ({mode_info['label']})  \n"
        f"{mode_info['description']}"
    )
    st.caption(
        "Three Supported Modes: "
        "`LOCAL_DEVELOPMENT` (offline local adapters) | "
        "`CURRENT_CLOUD_HOSTING` (Streamlit Community Cloud + Neon PostgreSQL) | "
        "`AWS_PRODUCTION` (live Bedrock, S3, Glue Data Catalog, Athena via boto3)."
    )

    aws_table_rows = [
        {"Component": "Operating Mode", "Status": mode_info["mode_id"], "Detail": mode_info["label"]},
        {"Component": "AWS Region", "Status": mode_info["region"], "Detail": "Requires explicit region in AWS mode"},
        {"Component": "AWS Credentials", "Status": "PRESENT" if mode_info["aws_credentials_present"] else "NOT CONFIGURED", "Detail": f"Source: {mode_info['credential_source']}"},
        {"Component": "Bedrock Model ID", "Status": "CONFIGURED" if mode_info["bedrock_model_configured"] else "NOT SET", "Detail": mode_info["bedrock_model_id"]},
        {"Component": "Bedrock Knowledge Base", "Status": "CONFIGURED" if mode_info["knowledge_base_configured"] else "NOT SET", "Detail": "KNOWLEDGEBASE_ID"},
        {"Component": "Amazon S3 Bucket", "Status": "CONFIGURED" if mode_info["s3_bucket_configured"] else "NOT SET", "Detail": "NEXAQUERY_S3_BUCKET"},
        {"Component": "AWS Glue Catalog", "Status": "CONFIGURED" if mode_info["glue_database_configured"] else "NOT SET", "Detail": "GLUE_DATABASE_NAME"},
        {"Component": "Amazon Athena WorkGroup", "Status": "CONFIGURED" if mode_info["athena_workgroup_configured"] else "NOT SET", "Detail": "ATHENA_WORKGROUP"},
        {"Component": "Database Persistence Backend", "Status": store.backend_name.upper(), "Detail": "Neon PostgreSQL when configured, else local SQLite"},
    ]
    md_lines = [
        "| Component | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for row in aws_table_rows:
        md_lines.append(f"| {row['Component']} | `{row['Status']}` | {row['Detail']} |")
    st.markdown("\n".join(md_lines))

    if mode_info["mode_id"] == "LOCAL_DEVELOPMENT":
        st.markdown("**Per-Service Status (Local Compatibility)**")
        st.json(
            {
                "S3": {"status": "LOCAL_ADAPTER", "detail": "Persistent local object storage is active; no live S3 check."},
                "Bedrock": {"status": "LOCAL_ADAPTER", "detail": "No live Bedrock model invocation."},
                "Glue": {"status": "LOCAL_ADAPTER", "detail": "Local schema catalog is active; no live Glue check."},
                "Athena": {"status": "LOCAL_ADAPTER", "detail": "Local SQLite/PostgreSQL execution is active; no billable Athena query."},
                "IAM/STS": {"status": "NOT_CONFIGURED", "detail": "No live AWS identity check configured."},
            }
        )

    if st.button("Verify Live AWS Services", key="btn_verify_aws_live"):
        if not mode_info["aws_credentials_present"]:
            st.warning(
                "AWS credentials are not configured in this runtime environment. "
                "Local/cloud features remain active without pretending AWS services are connected."
            )
        else:
            st.session_state["_aws_live_check"] = verify_aws_service_connections()

    live_chk = st.session_state.get("_aws_live_check")
    if isinstance(live_chk, dict):
        st.markdown(
            f"**Last Live AWS Check:** `{live_chk.get('checked_at')}` | "
            f"Identity Verified: `{live_chk.get('identity_verified')}` | "
            f"Account: `{live_chk.get('account_masked', 'UNAVAILABLE')}`"
        )
        st.json(live_chk.get("services") or {})

    _render_profile_adapters_and_review_panel()
    _render_settings_health_tab(store, user_id)


def _render_verification_dashboard_tab() -> None:
    """Display NexaQuery Verify checks, AthenaGuard status, data provenance, and RBAC admin tools."""
    st.subheader("Verification & Security Dashboard")
    diag = st.session_state.get("latest_diagnostics") or {}
    grounding = (diag.get("grounding") or {}).get("verification") or {}
    ai_prov = diag.get("ai_provider") or {}

    if diag:
        exec_sum = diag.get("execution_summary") or {}
        st.json(
            {
                "route": (diag.get("route") or {}).get("route"),
                "requested_route": (diag.get("route") or {}).get("requested_route"),
                "verification_verdict": grounding.get("verdict"),
                "execution_integrity_failed": bool(grounding.get("execution_integrity_failed")),
                "citation_valid": grounding.get("citation_valid"),
                "supported_claims": grounding.get("supported_claims"),
                "total_claims": grounding.get("total_claims"),
                "semantic_nli_performed": grounding.get("semantic_verification_performed"),
                "ai_provider_source": ai_prov.get("final_answer_source"),
                "bedrock_executed": bool(ai_prov.get("is_bedrock")),
                "fallback_used": bool(ai_prov.get("fallback_used")),
                "overall_execution_status": exec_sum.get("overall_execution_status"),
                "document_retrieval_status": exec_sum.get("document_retrieval_status"),
                "sql_validation_status": exec_sum.get("sql_validation_status"),
                "database_validation_status": exec_sum.get("database_validation_status"),
                "sql_execution_status": exec_sum.get("sql_execution_status"),
                "sql_executed": exec_sum.get("sql_executed"),
                "document_evidence_count": exec_sum.get("document_evidence_count", 0),
                "database_result_count": exec_sum.get("database_result_count", 0),
                "athena_query_id": exec_sum.get("athena_query_id"),
                "response_time_ms": diag.get("duration_ms"),
                "failure_reason": ", ".join(diag.get("failed_sources") or []) or None,
            }
        )
    else:
        st.info("Submit a question in Hybrid Intelligence to inspect NexaQuery Verify & AthenaGuard telemetry.")

    with st.expander("NexaCore Independent Intelligence Metrics (Offline Artifacts)", expanded=False):
        try:
            _repo_root = Path(__file__).resolve().parent.parent.parent
            _nc_eval_path = _repo_root / "code" / "nexacore" / "artifacts" / "evaluation_report.json"
            if _nc_eval_path.is_file():
                _nc_rep = json.loads(_nc_eval_path.read_text(encoding="utf-8"))
                st.json(
                    {
                        "intent_held_out_accuracy": (_nc_rep.get("intent_classifier_held_out") or {}).get("accuracy"),
                        "intent_macro_f1": (_nc_rep.get("intent_classifier_held_out") or {}).get("macro_f1"),
                        "unsupported_rejection_rate": (_nc_rep.get("intent_classifier_held_out") or {}).get("unsupported_rejection_rate"),
                        "domain_primary_accuracy": (_nc_rep.get("domain_classifier_held_out") or {}).get("primary_accuracy"),
                        "domain_topk_recall": (_nc_rep.get("domain_classifier_held_out") or {}).get("topk_recall"),
                        "query_planner_accuracy": (_nc_rep.get("query_planner") or {}).get("accuracy"),
                        "bm25_top1": (_nc_rep.get("retrieval_ranker_vs_bm25") or {}).get("bm25_top1_accuracy"),
                        "learned_ranker_top1": (_nc_rep.get("retrieval_ranker_vs_bm25") or {}).get("learned_ranker_top1_accuracy"),
                        "confidence_accuracy": (_nc_rep.get("confidence_estimator") or {}).get("decision_accuracy"),
                        "evaluated_at": _nc_rep.get("evaluated_at"),
                    }
                )
            else:
                st.info("Run `scripts/train_nexacore.py` to generate offline NexaCore evaluation artifacts.")
            _nc_code_dir = str(_repo_root / "code")
            if _nc_code_dir not in sys.path:
                sys.path.insert(0, _nc_code_dir)
            from nexacore.knowledge_registry import KnowledgeRegistry  # noqa: E402

            _reg_sum = KnowledgeRegistry().summary()
            st.caption(
                f"Domain Knowledge Packs: `{_reg_sum['domain_count']}` domains | "
                f"Total Entries: `{_reg_sum['total_entries']}` | Zero external LLM required."
            )
        except Exception as exc:
            st.warning(f"NexaCore artifact inspection unavailable: {redact_error_details(exc)}")

    _render_data_sources_panel()
    _render_operator_recovery_panel()
    _render_benchmark_review_panel()


def _render_profile_adapters_and_review_panel() -> None:
    """Display active profile service adapters cleanly."""
    with st.expander("Operating Profile & Service Adapters", expanded=False):
        try:
            reg = resolve_profile_registry(allow_unconfigured_aws_inspect=True)
            st.caption(reg.banner)
            st.json(
                {
                    "profile": reg.profile,
                    "is_live_aws": reg.is_live_aws,
                    "aws_status": reg.aws_status,
                    "providers": reg.describe_providers(),
                }
            )
        except Exception as exc:
            st.error(f"Could not inspect service adapters: {redact_error_details(exc)}")


def _render_benchmark_review_panel() -> None:
    """Display RBAC-gated admin/lecturer manual benchmark review controls."""

    sec_mode = get_security_mode()
    auth_sess = st.session_state.get("_auth_session")
    if is_streamlit_cloud_profile():
        can_review = (
            auth_sess is not None
            and Permission.FEEDBACK_REVIEW in ROLE_PERMISSIONS.get(auth_sess.role, frozenset())
        )
    else:
        can_review = (
            sec_mode != SecurityMode.PROTECTED_LOCAL
            or (
                auth_sess is not None
                and Permission.FEEDBACK_REVIEW in ROLE_PERMISSIONS.get(auth_sess.role, frozenset())
            )
        )
    if not can_review:
        return

    eval_dir = APP_DIR.parent.parent / "evaluation"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    try:
        from benchmark_review import (  # type: ignore
            DuplicateReviewError,
            UnauthenticatedReviewerError,
            export_review_results,
            generate_manual_review_sheet_markdown,
            load_benchmark_with_review,
            record_human_review_decision,
            summarize_manual_review,
        )
    except Exception:
        return

    with st.expander("NexaQuery Verify — 40-Question Manual Review", expanded=False):
        try:
            summary = summarize_manual_review()
            data = load_benchmark_with_review()
            auto_sum = (data.get("automated_summary") or {}).get("improved_nexaquery_summary") or {}
            st.caption(
                "Automated script checks are strictly separate from human sign-off. "
                f"Overall Human Review Status: `{summary['overall_human_review_status']}` "
                f"({summary['approved']}/{summary['total_cases']} approved, "
                f"{summary['pending_human_review']} pending, {summary['reviewer_count']} reviewer(s))."
            )
            if auto_sum:
                st.json({"automated_local_summary": auto_sum, "manual_review_summary": summary})

            exp_c1, exp_c2, exp_c3 = st.columns(3)
            with exp_c1:
                st.download_button(
                    "Export Review JSON",
                    data=export_review_results("json"),
                    file_name="nexaquery_benchmark_40_review.json",
                    mime="application/json",
                    key="dl_bench_json",
                )
            with exp_c2:
                st.download_button(
                    "Export Review CSV",
                    data=export_review_results("csv"),
                    file_name="nexaquery_benchmark_40_review.csv",
                    mime="text/csv",
                    key="dl_bench_csv",
                )
            with exp_c3:
                st.download_button(
                    "Export Sign-Off Sheet (.md)",
                    data=export_review_results("markdown"),
                    file_name="NexaQuery_Benchmark_40_Manual_Review_Sheet.md",
                    mime="text/markdown",
                    key="dl_bench_md",
                )

            case_ids = [c["id"] for c in data.get("cases") or []]
            if case_ids:
                sel_id = st.selectbox("Select Benchmark Case", options=case_ids, key="bench_rev_case_id")
                cur = next(c for c in data["cases"] if c["id"] == sel_id)
                st.markdown(
                    f"**Question ({cur['category']}):** `{cur['query']}`  \n"
                    f"**Expected Route:** `{cur['expected_route']}` | "
                    f"**Actual Route:** `{cur.get('actual_route') or '-'}` | "
                    f"**Human Status:** `{cur['human_review_status']}`"
                )
                if cur.get("generated_sql"):
                    st.code(str(cur["generated_sql"]), language="sql")
                if cur.get("answer"):
                    st.markdown(f"**Answer:** {cur['answer']}")
                st.markdown(
                    f"**Citations:** `{', '.join(cur.get('citations') or []) or 'None'}`  \n"
                    f"**Expected Security Behaviour:** {cur.get('expected_security_behavior') or '-'}  \n"
                    f"**Observed Security Behaviour:** {cur.get('observed_security_behavior') or '-'}"
                )
                if cur.get("actual_evidence"):
                    st.json({"actual_evidence": cur["actual_evidence"]})
                if cur.get("automated_result"):
                    st.json({"automated_result": cur["automated_result"]})
                ai_prop = cur.get("proposed_ai_assessment") or {}
                st.info(
                    f"**{ai_prop.get('label', 'AI-assisted (NOT human approval)')}:** "
                    f"{ai_prop.get('summary', '')}"
                )
                if cur.get("review_history"):
                    st.json({"review_history": cur["review_history"]})

                verdict = st.selectbox(
                    "Human Verdict",
                    options=["APPROVE", "NEEDS REVISION", "REJECT"],
                    key="bench_rev_decision",
                )
                rev_notes = st.text_input("Reviewer Notes", key="bench_rev_notes")
                if st.button("Save Benchmark Review Decision", key="bench_rev_save_btn"):
                    is_auth = auth_sess is not None and bool(getattr(auth_sess, "username", None))
                    reviewer = getattr(auth_sess, "username", None) or (
                        "local_reviewer" if sec_mode != SecurityMode.PROTECTED_LOCAL and not is_streamlit_cloud_profile() else ""
                    )
                    try:
                        res = record_human_review_decision(
                            sel_id,
                            verdict,
                            reviewer=str(reviewer),
                            notes=rev_notes,
                            is_authenticated=bool(is_auth or (sec_mode != SecurityMode.PROTECTED_LOCAL and not is_streamlit_cloud_profile())),
                        )
                        generate_manual_review_sheet_markdown()
                        st.success(f"Recorded {verdict} for {sel_id} -> {res['updated_case']['human_review_status']}.")
                    except (DuplicateReviewError, UnauthenticatedReviewerError, ValueError) as exc:
                        st.warning(str(exc))
        except Exception as exc:
            st.warning(f"Manual review status unavailable: {redact_error_details(exc)}")


def main():
    """
    Streamlit APP
    """
    # --- Section 1 ---
    header()
    try:
        get_execution_mode()
    except ValueError:
        show_footer()
        return
    # --- Section 2 ---
    initialization()
    if not _enforce_ui_authentication():
        show_footer()
        return
    # --- Section 3 ---
    try:
        store, user_id, active_ws = _ensure_workspace_session()
    except (PersistenceError, _PSYCOPG_ERROR) as exc:
        st.error(
            "Shared Neon PostgreSQL workspace persistence is unavailable (failing closed). "
            f"Detail: {redact_error_details(exc)}"
        )
        show_footer()
        return
    _render_workspace_sidebar(store, user_id, active_ws)

    tab_hybrid, tab_docs, tab_db, tab_evidence, tab_aws, tab_verify = st.tabs(
        [
            "Hybrid Intelligence",
            "Document Intelligence",
            "Database Intelligence",
            "Answer Evidence",
            "AWS Service Status",
            "Verification Dashboard",
        ]
    )
    with tab_hybrid:
        show_message()
        if st.session_state.get("questions") and st.button("Retry Last Question", key="retry_last_btn"):
            st.session_state["_pending_question"] = str(st.session_state["questions"][-1]).strip()
            st.rerun()
    with tab_docs:
        _render_knowledge_base_tab(store, user_id, active_ws)
    with tab_db:
        _render_databases_tab(store, user_id, active_ws)
    with tab_evidence:
        _render_answer_evidence_tab()
    with tab_aws:
        _render_aws_status_tab(store, user_id)
    with tab_verify:
        _render_verification_dashboard_tab()
    # --- Foot Section ---
    show_footer()


if __name__ == "__main__":
    main()
