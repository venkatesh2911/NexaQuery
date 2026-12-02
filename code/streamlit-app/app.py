"""
Starting script of streamlit app.
"""

from datetime import datetime
import logging
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List
import streamlit as st

# from streamlit_chat import message
from utils import clear_input, show_empty_container, show_footer
from feedback import save_feedback, summarize_feedback

LOCAL_RUNTIME_DIR = Path(__file__).resolve().parent.parent / "local_runtime"
if str(LOCAL_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_RUNTIME_DIR))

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


logger = logging.getLogger()
logger.setLevel(logging.INFO)


def log(message):
    logger.info(message)


def get_execution_mode() -> str:
    """Return explicit execution mode: 'LOCAL' (default) or 'AWS'."""
    return get_validated_execution_mode()


def get_response(user_input, session_id):
    """
    Dispatch user query according to explicit execution mode ('LOCAL' or 'AWS').
    LOCAL mode never imports or instantiates boto3 / AWS clients.
    AWS mode never silently falls back to LOCAL mode.
    """
    mode = get_execution_mode()
    clar_state = st.session_state.get("clarification_state")

    if mode == "LOCAL":
        from local_engine import process_local_query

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

    from connections import Connections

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
        st.image(
            "https://www.logicata.com/wp-content/uploads/2020/08/Amazon-EC2@4x-e1593195270371.png.webp",
            width=150,
        )

    with col2:
        st.markdown("# EC2 Developer Guide & Pricing Chatbot Demo")

    st.write("#### Ask me about Amazon EC2 in Linux and Pricing Details")
    mode = get_execution_mode()
    if mode == "LOCAL":
        st.info(
            "Execution Mode: **LOCAL** (`LOCAL_SQLITE` + Lexical `ec2_dg.zip` Retrieval | Extractive Answers, No AWS/LLM)"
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
            "- **Database (SQLite / Pricing):** `What is the hourly price of t3.micro?`\n"
            "- **Price Filter:** `Which instances cost less than $0.05 per hour?`\n"
            "- **Aggregation:** `Count EC2 instances by network performance`\n"
            "- **Hybrid (Docs + DB):** `What is the hourly price of t3.micro and how do security groups work?`\n"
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


def show_message():
    """
    Show user question and answers
    """

    # --- Start the session when there is user input ---
    user_input = st.text_input("# **Question:** 👇", "", key="input")

    print(f"user_input: {user_input}")
    # Start a new conversation
    new_conversation = st.button(
        "New Conversation", key="clear", on_click=clear_input)
    if new_conversation:
        st.session_state.session_id = str(datetime.now()).replace(" ", "_")
        st.session_state.user_input = ""
        st.session_state.clarification_state = None
        st.session_state.last_route = "UNKNOWN"
        st.session_state.latest_diagnostics = None

    if user_input and user_input.strip():
        user_input = user_input.strip()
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
            source = str(response_output.get("source", "") or "")
            if source.startswith("SELECT"):
                source = f"_{source}_"
            source_title = (
                "\n\n **Source**:" + "\n\n" + source
                if source
                else "\n\n **Source**:\n\nNo validated source citations returned."
            )

            meta_lines = []
            route_info = response_output.get("route") or {}
            st.session_state.last_route = (
                route_info.get("route", "UNKNOWN")
                if isinstance(route_info, dict)
                else "UNKNOWN"
            )
            if isinstance(route_info, dict) and route_info.get("route"):
                meta_lines.append(f"Route: `{route_info['route']}`")

            exec_sum = response_output.get("execution_summary") or {}
            if isinstance(exec_sum, dict) and exec_sum.get("source_statuses"):
                statuses = ", ".join(
                    f"{k}={v}" for k, v in exec_sum["source_statuses"].items()
                )
                meta_lines.append(f"Sources: {statuses}")
            if isinstance(exec_sum, dict) and exec_sum.get("failed_sources"):
                failed_text = ", ".join(str(s) for s in exec_sum["failed_sources"])
                meta_lines.append(f"Failed Sources: `{failed_text}`")
            if isinstance(exec_sum, dict) and isinstance(
                exec_sum.get("source_execution_details"), dict
            ):
                empty_srcs = [
                    src
                    for src, det in exec_sum["source_execution_details"].items()
                    if isinstance(det, dict) and det.get("returned_empty_result")
                ]
                if empty_srcs:
                    meta_lines.append(f"Empty Result: `{', '.join(empty_srcs)}`")
            if isinstance(exec_sum, dict) and exec_sum.get("warnings"):
                warn_text = "; ".join(str(w) for w in exec_sum["warnings"])
                meta_lines.append(f"Warnings: {warn_text}")

            fusion_info = response_output.get("fusion") or {}
            if isinstance(fusion_info, dict) and fusion_info.get("overall_status"):
                meta_lines.append(f"Fusion: `{fusion_info['overall_status']}`")
            if isinstance(fusion_info, dict) and fusion_info.get("conflicts_detected"):
                expl = fusion_info.get("explanation") or "Conflicting values detected."
                meta_lines.append(f"Conflicts: `DETECTED` ({expl})")

            grounding_info = response_output.get("grounding") or {}
            ver_info = grounding_info.get("verification") if isinstance(grounding_info, dict) else None
            if isinstance(ver_info, dict) and ver_info.get("verdict"):
                meta_lines.append(f"Verification: `{ver_info['verdict']}`")
                cit_label = "valid" if ver_info.get("citation_valid") else "INVALID"
                meta_lines.append(f"Citations: `{cit_label}`")
                sup_c = int(ver_info.get("supported_claims", 0) or 0)
                tot_c = int(ver_info.get("total_claims", 0) or 0)
                unsup_c = int(ver_info.get("unsupported_claims", 0) or 0)
                con_c = int(ver_info.get("contradictory_claims", 0) or 0)
                claim_parts = [f"{sup_c}/{tot_c} supported"]
                if unsup_c > 0:
                    claim_parts.append(f"{unsup_c} unsupported")
                if con_c > 0:
                    claim_parts.append(f"{con_c} contradictory")
                meta_lines.append("Claims: `" + ", ".join(claim_parts) + "`")
                if ver_info.get("semantic_verification_performed") is False:
                    meta_lines.append("Semantic NLI: `NOT VERIFIED`")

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
                    meta_lines.append(f"Freshness: `{', '.join(fresh_vals)}`")

            ae_diag = _extract_approved_examples_diagnostics(response_output)
            ae_status = ae_diag["status"]
            if ae_status == "retrieved" and ae_diag["retrieved"]:
                ids = ", ".join(item["example_id"] for item in ae_diag["retrieved"][:3])
                meta_lines.append(f"ApprovedExamples: `retrieved ({len(ae_diag['retrieved'])})` [{ids}]")
            elif ae_diag["rejected_count"] > 0:
                meta_lines.append(
                    f"ApprovedExamples: `{ae_status}` (rejected={ae_diag['rejected_count']})"
                )
            else:
                meta_lines.append(f"ApprovedExamples: `{ae_status}`")

            meta_footer = (
                "\n\n**Verification Metadata**: " + " | ".join(meta_lines)
                if meta_lines
                else ""
            )
            answer = "**Answer**: \n\n" + str(
                response_output.get("answer", "No response received.")
            )
            st.session_state.latest_diagnostics = {
                "execution_mode": response_output.get("execution_mode", get_execution_mode()),
                "answer_mode": response_output.get("answer_mode"),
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

    if st.session_state["answers"]:
        for i in range(len(st.session_state["answers"]) - 1, -1, -1):
            with st.chat_message(
                name="human",
                avatar="https://api.dicebear.com/7.x/notionists-neutral/svg?seed=Felix",
            ):
                st.markdown(st.session_state["questions"][i])

            with st.chat_message(
                name="ai",
                avatar="https://assets-global.website-files.com/62b1b25a5edaf66f5056b068/62d1345ba688202d5bfa6776_aws-sagemaker-eyecatch-e1614129391121.png",
            ):
                st.markdown(st.session_state["answers"][i])

        # User feedback capture for the most recent response
        latest_idx = len(st.session_state["answers"]) - 1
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
                    }
                    if get_security_mode() == SecurityMode.PROTECTED_LOCAL:
                        fb_kwargs["auth_token"] = st.session_state.get("auth_token")
                    save_feedback(**fb_kwargs)
                    st.success("Feedback recorded (pending human review).")
                except (ValueError, OSError, AuthError) as exc:
                    st.error(f"Could not save feedback: {exc}")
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
                    }
                    if get_security_mode() == SecurityMode.PROTECTED_LOCAL:
                        fb_kwargs["auth_token"] = st.session_state.get("auth_token")
                    save_feedback(**fb_kwargs)
                    st.info("Feedback recorded (flagged for human review).")
                except (ValueError, OSError, AuthError) as exc:
                    st.error(f"Could not save feedback: {exc}")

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


def _enforce_ui_authentication() -> bool:
    """When NEXAQUERY_AUTH_REQUIRED=true or cloud fail-closed, enforce auth gate."""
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
                    f"Status: `{selected_rec.review_status}`"
                )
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
                            st.error(f"Could not update review status: {exc}")
                with col_prom:
                    if st.button("Promote Approved Example", key="btn_promote_example"):
                        try:
                            promoted = promote_approved_example(
                                selected_rec.feedback_id, **auth_kwargs
                            )
                            st.success(
                                f"Promoted approved example `{promoted['example_id']}` "
                                f"(source `{promoted['source_feedback_id']}`)."
                            )
                        except (ValueError, OSError, AuthError, RuntimeError) as exc:
                            st.error(f"Could not promote example: {exc}")

            approved_list = load_approved_examples(**auth_kwargs)
            st.caption(f"Approved examples store count: `{len(approved_list)}`")
        except (OSError, AuthError, RuntimeError) as exc:
            st.error(f"Could not load feedback review panel: {exc}")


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
                from local_engine import reconcile_local_recovery

                rec_kwargs: Dict[str, Any] = {}
                if sec_mode == SecurityMode.PROTECTED_LOCAL:
                    rec_kwargs["auth_token"] = st.session_state.get("auth_token")
                rec_summary = reconcile_local_recovery(**rec_kwargs)
                st.json(rec_summary)
            except (AuthError, OSError, RuntimeError) as exc:
                st.error(f"Recovery verification failed: {exc}")


def main():
    """
    Streamlit APP
    """
    # --- Section 1 ---
    header()
    # --- Section 2 ---
    initialization()
    if not _enforce_ui_authentication():
        show_footer()
        return
    # --- Section 3 ---
    show_message()
    _render_operator_recovery_panel()
    # --- Foot Section ---
    show_footer()


if __name__ == "__main__":
    main()
