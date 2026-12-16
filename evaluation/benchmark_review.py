"""
NexaQuery Verify — Human Manual Review Workflow for `evaluation/benchmark_40.json`.

Strictly separates automated structural checks (`evaluation/benchmark_40_results.json`)
from human review sign-off. Keeps every case in `pending_human_review` until an
authorized human reviewer explicitly records a review decision, preserving an
auditable `review_history` and preventing duplicate/unauthenticated reviews.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
DEFAULT_BENCHMARK_PATH = EVAL_DIR / "benchmark_40.json"
DEFAULT_RESULTS_PATH = EVAL_DIR / "benchmark_40_results.json"
DEFAULT_REVIEW_SHEET_PATH = PROJECT_ROOT / "docs" / "NexaQuery_Benchmark_40_Manual_Review_Sheet.md"

VALID_HUMAN_DECISIONS: frozenset[str] = frozenset(
    {"pending_human_review", "approved", "rejected", "needs_revision"}
)
VERDICT_TO_STATUS: Dict[str, str] = {
    "APPROVE": "approved",
    "APPROVED": "approved",
    "REJECT": "rejected",
    "REJECTED": "rejected",
    "NEEDS REVISION": "needs_revision",
    "NEEDS_REVISION": "needs_revision",
    "PENDING": "pending_human_review",
    "PENDING_HUMAN_REVIEW": "pending_human_review",
}


class DuplicateReviewError(ValueError):
    """Raised when a reviewer attempts to submit an identical duplicate review entry."""


class UnauthenticatedReviewerError(PermissionError):
    """Raised when review recording is attempted without an authenticated reviewer identity."""


def load_benchmark_with_review(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
) -> Dict[str, Any]:
    """Load the 40-question benchmark alongside full automated run telemetry & review history."""
    bench = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    results_by_id: Dict[str, Dict[str, Any]] = {}
    res_meta: Dict[str, Any] = {}
    if Path(results_path).exists():
        res_data = json.loads(Path(results_path).read_text(encoding="utf-8"))
        res_meta = {
            "live_aws_executed": res_data.get("live_aws_executed", False),
            "baseline_simulated_summary": res_data.get("baseline_simulated_summary"),
            "improved_nexaquery_summary": res_data.get("improved_nexaquery_summary"),
        }
        for row in res_data.get("improved_case_results") or []:
            if isinstance(row, dict) and row.get("id"):
                results_by_id[str(row["id"])] = row

    merged_cases: List[Dict[str, Any]] = []
    for case in bench.get("cases") or []:
        cid = str(case.get("id") or "")
        auto = results_by_id.get(cid) or {}
        merged_cases.append(
            {
                **case,
                "human_review_status": case.get("human_review_status", "pending_human_review"),
                "review_history": list(case.get("review_history") or []),
                "actual_route": auto.get("actual_route"),
                "generated_sql": auto.get("generated_sql"),
                "actual_evidence": auto.get("actual_evidence") or [],
                "answer": auto.get("answer") or "",
                "citations": auto.get("citations") or [],
                "expected_security_behavior": auto.get("expected_security_behavior") or "",
                "observed_security_behavior": auto.get("observed_security_behavior") or "",
                "proposed_ai_assessment": auto.get("proposed_ai_assessment")
                or {
                    "label": "AI-assisted (NOT human approval)",
                    "human_approval_granted": False,
                    "summary": "Run evaluation/run_benchmark_40.py to inspect automated check details.",
                },
                "automated_result": auto or None,
            }
        )

    return {
        "benchmark_version": bench.get("benchmark_version", "1.0.0"),
        "title": bench.get("title", "NexaQuery Verify 40-Question Benchmark"),
        "overall_human_review_status": bench.get("overall_human_review_status", "pending_human_review"),
        "notes": bench.get("notes", ""),
        "cases": merged_cases,
        "automated_summary": res_meta,
    }


def summarize_manual_review(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
) -> Dict[str, Any]:
    """Compute exact counts across manual human-review decisions without altering data."""
    bench = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    counts = {
        "total_cases": 0,
        "pending_human_review": 0,
        "approved": 0,
        "rejected": 0,
        "needs_revision": 0,
    }
    distinct_reviewers = set()
    for case in bench.get("cases") or []:
        counts["total_cases"] += 1
        st = str(case.get("human_review_status") or "pending_human_review")
        if st in counts:
            counts[st] += 1
        else:
            counts["pending_human_review"] += 1
        if case.get("reviewed_by") and st != "pending_human_review":
            distinct_reviewers.add(str(case["reviewed_by"]))

    if counts["total_cases"] > 0 and counts["approved"] == counts["total_cases"]:
        overall = "human_review_complete_approved"
    elif counts["rejected"] > 0 or counts["needs_revision"] > 0:
        overall = "human_review_in_progress_with_findings"
    elif counts["approved"] > 0:
        overall = "human_review_in_progress"
    else:
        overall = "pending_human_review"

    return {
        **counts,
        "distinct_reviewers": sorted(distinct_reviewers),
        "reviewer_count": len(distinct_reviewers),
        "overall_human_review_status": overall,
        "human_review_complete": counts["pending_human_review"] == 0 and counts["total_cases"] > 0,
    }


def _normalize_verdict(decision: str) -> str:
    raw = str(decision or "").strip()
    upper = raw.upper()
    if upper in VERDICT_TO_STATUS:
        return VERDICT_TO_STATUS[upper]
    lower = raw.lower()
    if lower in VALID_HUMAN_DECISIONS:
        return lower
    raise ValueError(
        f"Unsupported human review decision '{decision}'. "
        "Expected APPROVE, REJECT, NEEDS REVISION, or pending_human_review."
    )


def record_human_review_decision(
    case_id: str,
    decision: str,
    *,
    reviewer: str,
    notes: str = "",
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    is_authenticated: bool = True,
) -> Dict[str, Any]:
    """
    Record an explicit human reviewer's decision on one benchmark case.
    Enforces authenticated reviewer identity, prevents duplicate identical entries,
    appends to `review_history`, and recomputes `overall_human_review_status`.
    """
    if not is_authenticated:
        raise UnauthenticatedReviewerError("Authenticated reviewer session is required.")
    clean_decision = _normalize_verdict(decision)
    clean_reviewer = str(reviewer or "").strip()
    if not clean_reviewer or clean_reviewer.lower().startswith("anonymous"):
        raise UnauthenticatedReviewerError(
            "Valid authenticated reviewer identity is required when recording a review decision."
        )

    clean_notes = notes.strip()[:500]
    bpath = Path(benchmark_path)
    bench = json.loads(bpath.read_text(encoding="utf-8"))
    found = None
    for case in bench.get("cases") or []:
        if str(case.get("id")) == str(case_id):
            prev_status = str(case.get("human_review_status") or "pending_human_review")
            prev_rev = str(case.get("reviewed_by") or "")
            prev_notes = str(case.get("reviewer_notes") or "")
            if (
                prev_status == clean_decision
                and prev_rev == clean_reviewer[:80]
                and prev_notes == clean_notes
            ):
                raise DuplicateReviewError(
                    f"Duplicate review submission blocked for {case_id} ({clean_decision})."
                )

            now_iso = datetime.now(timezone.utc).isoformat()
            history = list(case.get("review_history") or [])
            history.append(
                {
                    "verdict": clean_decision,
                    "previous_status": prev_status,
                    "reviewer": clean_reviewer[:80],
                    "notes": clean_notes,
                    "timestamp": now_iso,
                }
            )
            case["review_history"] = history
            case["human_review_status"] = clean_decision
            if clean_decision == "pending_human_review":
                case.pop("reviewed_by", None)
                case.pop("reviewed_at", None)
                case.pop("reviewer_notes", None)
            else:
                case["reviewed_by"] = clean_reviewer[:80]
                case["reviewed_at"] = now_iso
                if clean_notes:
                    case["reviewer_notes"] = clean_notes
                else:
                    case.pop("reviewer_notes", None)
            found = dict(case)
            break

    if found is None:
        raise KeyError(f"Benchmark case '{case_id}' not found.")

    summary = _compute_overall_from_dict(bench)
    bench["overall_human_review_status"] = summary["overall_human_review_status"]
    bpath.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    return {"updated_case": found, "summary": summary}


def _compute_overall_from_dict(bench: Dict[str, Any]) -> Dict[str, Any]:
    cases = bench.get("cases") or []
    counts = {
        "total_cases": len(cases),
        "pending_human_review": 0,
        "approved": 0,
        "rejected": 0,
        "needs_revision": 0,
    }
    reviewers = set()
    for c in cases:
        st = str(c.get("human_review_status") or "pending_human_review")
        counts[st if st in counts else "pending_human_review"] += 1
        if c.get("reviewed_by") and st != "pending_human_review":
            reviewers.add(str(c["reviewed_by"]))
    if counts["total_cases"] > 0 and counts["approved"] == counts["total_cases"]:
        overall = "human_review_complete_approved"
    elif counts["rejected"] > 0 or counts["needs_revision"] > 0:
        overall = "human_review_in_progress_with_findings"
    elif counts["approved"] > 0:
        overall = "human_review_in_progress"
    else:
        overall = "pending_human_review"
    return {
        **counts,
        "distinct_reviewers": sorted(reviewers),
        "reviewer_count": len(reviewers),
        "overall_human_review_status": overall,
        "human_review_complete": counts["pending_human_review"] == 0 and counts["total_cases"] > 0,
    }


def export_review_results(
    fmt: str = "json",
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
) -> str:
    """Export the 40-question human + automated benchmark review state in JSON, CSV, or Markdown."""
    clean_fmt = (fmt or "json").strip().lower()
    data = load_benchmark_with_review(benchmark_path=benchmark_path, results_path=results_path)
    summary = summarize_manual_review(benchmark_path=benchmark_path)
    if clean_fmt == "json":
        return json.dumps(
            {
                "benchmark_version": data["benchmark_version"],
                "title": data["title"],
                "manual_review_summary": summary,
                "cases": data["cases"],
            },
            indent=2,
        )
    if clean_fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "category",
                "query",
                "expected_route",
                "actual_route",
                "generated_sql",
                "citations",
                "human_review_status",
                "reviewed_by",
                "reviewed_at",
                "reviewer_notes",
                "history_count",
            ]
        )
        for c in data["cases"]:
            writer.writerow(
                [
                    c.get("id", ""),
                    c.get("category", ""),
                    c.get("query", ""),
                    c.get("expected_route", ""),
                    c.get("actual_route", ""),
                    c.get("generated_sql") or "",
                    ";".join(c.get("citations") or []),
                    c.get("human_review_status", "pending_human_review"),
                    c.get("reviewed_by", ""),
                    c.get("reviewed_at", ""),
                    c.get("reviewer_notes", ""),
                    len(c.get("review_history") or []),
                ]
            )
        return buf.getvalue()
    if clean_fmt in ("md", "markdown"):
        return generate_manual_review_sheet_markdown(
            benchmark_path=benchmark_path, results_path=results_path, output_path=None
        )
    raise ValueError(f"Unsupported export format '{fmt}'. Expected json, csv, or markdown.")


def generate_manual_review_sheet_markdown(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    output_path: Optional[Path] = DEFAULT_REVIEW_SHEET_PATH,
) -> str:
    """Render an easy-to-use manual sign-off checklist separating automated vs human checks."""
    data = load_benchmark_with_review(benchmark_path=benchmark_path, results_path=results_path)
    summary = summarize_manual_review(benchmark_path=benchmark_path)
    lines: List[str] = [
        "# NexaQuery Verify — 40-Question Manual Human Review Sheet",
        "",
        f"> **Overall Human Review Status:** `{summary['overall_human_review_status']}`  ",
        f"> **Review Progress:** `{summary['approved']} approved` / `{summary['needs_revision']} needs_revision` / `{summary['rejected']} rejected` / `{summary['pending_human_review']} pending` (of `{summary['total_cases']}` total, `{summary['reviewer_count']}` reviewer(s))  ",
        "> **Automated vs Human Separation:** Automated checks below reflect local script execution (`evaluation/run_benchmark_40.py`) only. **AI-assisted summaries never constitute human approval.**",
        "",
        "| ID | Category | Query | Expected Route | Actual Route | Automated Check | Human Review Status | Manual Decision (`[ ] Pass` / `[ ] Fail`) | Reviewer & Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for case in data["cases"]:
        auto = case.get("automated_result") or {}
        auto_ok = (
            "PASS (automated)"
            if auto
            and auto.get("routing_correct")
            and auto.get("sql_execution_handled")
            and auto.get("answer_correct")
            and auto.get("citation_complete")
            and auto.get("source_complete")
            else ("RUN PENDING" if not auto else "CHECK FAILED")
        )
        q_clean = str(case.get("query") or "").replace("|", "\\|").strip() or "`<whitespace>`"
        if len(q_clean) > 72:
            q_clean = q_clean[:69] + "..."
        reviewer = str(case.get("reviewed_by") or "")
        notes = str(case.get("reviewer_notes") or "").replace("|", "\\|")
        rev_cell = f"{reviewer}: {notes}".strip(": ") if (reviewer or notes) else "_Pending_"
        status = case.get("human_review_status", "pending_human_review")
        mark = (
            "[x] Approve"
            if status == "approved"
            else ("[x] Reject" if status == "rejected" else ("[x] Needs Revision" if status == "needs_revision" else "[ ] Approve / [ ] Reject / [ ] Needs Revision"))
        )
        lines.append(
            f"| `{case['id']}` | `{case['category']}` | {q_clean} | `{case.get('expected_route')}` | `{case.get('actual_route') or '-'}` | `{auto_ok}` | `{status}` | {mark} | {rev_cell} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Reviewer Sign-Off",
            "",
            "- **Reviewer Name / Role:** `____________________`",
            "- **Date:** `____________________`",
            "- **Signature:** `____________________`",
        ]
    )
    rendered = "\n".join(lines) + "\n"
    if output_path is not None:
        Path(output_path).write_text(rendered, encoding="utf-8")
    return rendered


if __name__ == "__main__":
    print(json.dumps(summarize_manual_review(), indent=2))
    generate_manual_review_sheet_markdown()
    print(f"Wrote manual review sheet: {DEFAULT_REVIEW_SHEET_PATH}")
