"""
Independent Project-Owned Answer Composer for NexaCore.

Produces structured, citation-backed responses from retrieved documents,
database query results, and domain knowledge packs with zero external LLM calls.

Supported styles: brief, normal, detailed, exam-style, technical.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SUPPORTED_ANSWER_STYLES = ("brief", "normal", "detailed", "exam-style", "technical")


def _format_price(col: str, val: Any) -> str:
    if val is None:
        return "Unavailable in source"
    low = col.lower()
    if "price" in low or "hourly" in low:
        try:
            return f"${float(val):.4f}"
        except (TypeError, ValueError):
            return f"${val}"
    return str(val)


def _format_db_table(rows: List[Dict[str, Any]], max_rows: int = 10) -> str:
    if not rows:
        return "No matching database records were returned."
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for row in rows[:max_rows]:
        lines.append("| " + " | ".join(_format_price(c, row.get(c)) for c in cols) + " |")
    if len(rows) > max_rows:
        lines.append(f"\n_Showing {max_rows} of {len(rows)} returned records._")
    return "\n".join(lines)


def compose_answer(
    *,
    query: str,
    actual_route: str,
    answer_style: str = "normal",
    doc_evidence: List[Dict[str, Any]],
    db_rows: List[Dict[str, Any]],
    db_backend: str = "LOCAL_SQLITE",
    sql_query: str = "",
    execution_status: str = "NOT_REQUIRED",
    unavailable_info: Optional[List[str]] = None,
    clarification_question: Optional[str] = None,
    rejection_reason: Optional[str] = None,
) -> str:
    style = answer_style if answer_style in SUPPORTED_ANSWER_STYLES else "normal"
    missing = list(unavailable_info or [])

    if actual_route == "CLARIFICATION":
        return clarification_question or "Could you clarify your question so I can retrieve the right evidence?"

    if actual_route == "UNSUPPORTED":
        return (
            "I cannot complete that request with the project's approved read-only capabilities. "
            f"Reason: {rejection_reason or 'Unsupported operation or unavailable source.'}"
        )

    if not doc_evidence and not db_rows:
        return (
            "No reliable evidence was found in the available knowledge packs, documents, or database "
            "to answer this question. I will not invent unsupported facts."
        )

    parts: List[str] = []

    if style == "exam-style":
        parts.append(f"### Exam-Style Answer: {query}")
    elif style == "technical":
        parts.append(f"### Technical Summary ({execution_status})")
    elif style == "detailed":
        parts.append(f"### Detailed Evidence-Backed Response ({execution_status})")

    # Document / Knowledge section
    if doc_evidence:
        if style == "brief":
            top = doc_evidence[0]
            parts.append(f"**{top.get('title', 'Documentation')}:** {str(top.get('content', ''))[:320]} [{top.get('evidence_id', 'doc-1')}]")
        else:
            heading = "**Document & Knowledge Evidence**"
            if actual_route == "HYBRID":
                heading = "**1. Document Findings**"
            parts.append(heading)
            limit = 1 if style == "brief" else (3 if style == "detailed" else 2)
            for item in doc_evidence[:limit]:
                eid = item.get("evidence_id", "doc")
                title = item.get("title") or item.get("source_name") or "Source"
                excerpt = str(item.get("content") or "").strip()
                if style == "normal" and len(excerpt) > 450:
                    excerpt = excerpt[:450].rsplit(" ", 1)[0] + "..."
                parts.append(f"- **{title}** [{eid}]: {excerpt}")

    # Database section
    if db_rows:
        heading = f"**Database Results ({db_backend})**"
        if actual_route == "HYBRID":
            heading = f"**2. Structured Database Results ({db_backend})**"
        parts.append(heading)
        max_r = 3 if style == "brief" else (15 if style == "detailed" else 10)
        parts.append(_format_db_table(db_rows, max_rows=max_r))
        if style in {"technical", "detailed"} and sql_query:
            parts.append(f"Query executed (`{db_backend}`): `{sql_query}`")

    # Hybrid combination & explicit limitations
    if actual_route == "HYBRID":
        if execution_status == "BOTH_EXECUTED":
            parts.append(
                "**3. Combined Synthesis:** Both the document branch and the read-only database branch "
                "executed successfully. Conceptual details above are grounded in retrieved documents, "
                "and numeric instance/pricing values come directly from the queried database."
            )
        else:
            parts.append(
                f"**3. Hybrid Status ({execution_status}):** One or more required sources did not return "
                "usable evidence, so this response is **not** marked fully verified."
            )

    if missing:
        parts.append("**Unavailable Information:** " + " ".join(missing))

    return "\n\n".join(parts)
