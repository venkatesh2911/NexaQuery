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

from answer_generator import inspect_local_llm_runtime  # noqa: E402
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
from security import (  # noqa: E402
    get_validated_execution_mode,
    redact_error_details,
    validate_aws_runtime_config,
)
from cloud_profile import (  # noqa: E402
    apply_streamlit_secrets_to_env,
    is_streamlit_cloud_profile,
    resolve_native_streamlit_user_role,
    validate_streamlit_cloud_config,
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

        kwargs = {
            "query": user_input,
            "session_id": session_id,
            "clarification_state": clar_state,
        }
        if get_security_mode() == SecurityMode.PROTECTED_LOCAL:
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
    if existing_conn is not None and hasattr(
        getattr(existing_conn, "Connections", None), "lambda_function_name"
    ):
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


def header():
    """
    App Header setting
    """
    # --- Set up the page ---
    st.set_page_config(
        page_title="EC2 Developer Guide & Pricing Chatbot",
        page_icon=":computer:",
        layout="centered",
    )

    # Creating two columns, logo on the left and title on the right
    col1, col2 = st.columns(
        [1, 3]
    )  # The ratio between columns can be adjusted as needed

    with col1:
        st.markdown("### ☁️ AWS EC2")

    with col2:
        st.markdown("# EC2 Developer Guide & Pricing Chatbot Demo")

    st.write("#### Ask me about Amazon EC2 in Linux and Pricing Details")
    try:
        mode = get_execution_mode()
    except ValueError as exc:
        st.error(f"Configuration error: {exc}")
        return
    if mode == "LOCAL":
        runtime_ai = inspect_local_llm_runtime(probe_localhost=False)
        if runtime_ai.get("configured_provider") == "ollama":
            model_lbl = runtime_ai.get("model") or "configured model"
            st.info(
                f"Execution Mode: **LOCAL** — Answers are generated from retrieved AWS EC2 documentation "
                f"and read-only pricing database evidence (local Ollama `{model_lbl}` with extractive fallback; "
                f"unsafe database operations are blocked)."
            )
        else:
            runtime_note = (
                "local AI model unavailable — using evidence-grounded extractive answers"
                if not runtime_ai.get("ollama_cli_installed")
                else "AI generation falls back to evidence-grounded extractive answers"
            )
            st.info(
                f"Execution Mode: **LOCAL** — Answers are generated from retrieved AWS EC2 documentation "
                f"and read-only pricing database evidence ({runtime_note}; unsafe database operations are blocked)."
            )
    else:
        st.info("Execution Mode: **AWS** (Bedrock Agent + Knowledge Base + Athena)")
    st.caption(
        "Static snapshot dataset (Linux On-Demand/Reserved EC2 pricing & EC2 User Guide; "
        "dataset license/capture date: UNKNOWN). Zero Spot prices (0.0) are unpopulated/unverified, not free."
    )
    with st.expander("Example Questions & Supported Scope"):
        st.markdown(
            "- **Document (EC2 User Guide):** `How do EC2 security groups work?`\n"
            "- **Database (Pricing):** `What is the hourly price of t3.micro?`\n"
            "- **Price Filter:** `Which instances cost less than $0.05 per hour?`\n"
            "- **Aggregation:** `Count EC2 instances by network performance`\n"
            "- **Hybrid (Docs + Pricing):** `What is the hourly price of t3.micro and how do security groups work?`\n"
            "- **Clarification:** `What is the price of an EC2 instance?`\n"
            "- **Unsupported (Honest Rejection):** `What is the spot price of t3.micro?`"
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
            reg_banner = (
                f"Region: `{p_reg}` ({p_loc}) — single-region snapshot pricing, not global or live"
                if p_reg != "UNKNOWN"
                else "Region: `UNKNOWN` — static snapshot, not global AWS pricing"
            )
            sections.append(
                f"**Pricing / Database Facts (`LOCAL_SQLITE` | {reg_banner}):**\n"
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
                if ai_prov.get("verification_rejected"):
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
                    if get_security_mode() == SecurityMode.PROTECTED_LOCAL:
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
                    if get_security_mode() == SecurityMode.PROTECTED_LOCAL:
                        fb_kwargs["auth_token"] = st.session_state.get("auth_token")
                    save_feedback(**fb_kwargs)
                    st.info("Feedback recorded (flagged for human review).")
                except (ValueError, OSError, AuthError) as exc:
                    st.error(f"Could not save feedback: {redact_error_details(exc)}")

        can_view_diag = True
        if get_security_mode() == SecurityMode.PROTECTED_LOCAL:
            auth_sess = st.session_state.get("_auth_session")
            can_view_diag = bool(
                auth_sess is not None
                and Permission.DIAGNOSTICS_VIEW in ROLE_PERMISSIONS.get(auth_sess.role, frozenset())
            )
        if can_view_diag and st.session_state.get("latest_diagnostics"):
            with st.expander("Diagnostics & Execution Details"):
                st.json(st.session_state["latest_diagnostics"])

    _render_human_review_panel()


def _enforce_streamlit_cloud_oidc() -> bool:
    """
    Enforce native Streamlit Auth0 OIDC (`st.login()`, `st.user`, `st.logout()`)
    with explicit RBAC and Neon PostgreSQL shared session persistence.
    """
    ok_cfg, cfg_msg = validate_streamlit_cloud_config()
    if not ok_cfg:
        st.error(f"Streamlit Cloud setup required (failing closed): {cfg_msg}")
        return False

    try:
        svc = get_auth_service()
    except Exception as exc:
        st.error(
            f"Shared Neon PostgreSQL persistence unavailable (failing closed): {type(exc).__name__}"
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
        subject, role = resolve_native_streamlit_user_role(user_claims)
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
    if is_streamlit_cloud_profile():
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
        try:
            new_token = svc.authenticate(username, password)
            st.session_state["auth_token"] = new_token
            st.rerun()
        except AuthError as exc:
            st.error(str(exc))
    return False


def _render_human_review_panel() -> None:
    """Render RBAC-gated human feedback review & approved-example workflow."""
    sec_mode = get_security_mode()
    if sec_mode == SecurityMode.PROTECTED_LOCAL:
        auth_sess = st.session_state.get("_auth_session")
        if (
            auth_sess is None
            or Permission.FEEDBACK_REVIEW not in ROLE_PERMISSIONS.get(auth_sess.role, frozenset())
        ):
            return

    with st.expander("NexaQuery Verify – Human Review Summary"):
        try:
            auth_kwargs: Dict[str, Any] = {}
            if sec_mode == SecurityMode.PROTECTED_LOCAL:
                auth_kwargs["auth_token"] = st.session_state.get("auth_token")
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
    sec_mode = get_security_mode()
    if sec_mode == SecurityMode.PROTECTED_LOCAL:
        auth_sess = st.session_state.get("_auth_session")
        if auth_sess is None or Permission.USER_ADMIN not in ROLE_PERMISSIONS.get(auth_sess.role, frozenset()):
            return
    with st.expander("System Health & Recovery (Operator)"):
        if st.button("Run Recovery Verification", key="btn_run_recovery"):
            try:
                reconcile_local_recovery = _load_local_engine_attr("reconcile_local_recovery")

                rec_kwargs: Dict[str, Any] = {}
                if sec_mode == SecurityMode.PROTECTED_LOCAL:
                    rec_kwargs["auth_token"] = st.session_state.get("auth_token")
                rec_summary = reconcile_local_recovery(**rec_kwargs)
                st.json(rec_summary)
            except (AuthError, OSError, RuntimeError) as exc:
                st.error(f"Recovery verification failed: {redact_error_details(exc)}")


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
    _render_data_sources_panel()
    show_message()
    _render_operator_recovery_panel()
    # --- Foot Section ---
    show_footer()


if __name__ == "__main__":
    main()
