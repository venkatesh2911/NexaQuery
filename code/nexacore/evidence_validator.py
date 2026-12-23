"""
Evidence Validator & Hybrid Branch Integrity Contract for NexaCore.

Enforces explicit statuses:
- BOTH_EXECUTED
- DOCUMENT_ONLY_EXECUTED
- DATABASE_ONLY_EXECUTED
- PARTIAL
- FAILED
- NOT_REQUIRED

A HYBRID question requiring both sources can NEVER be declared fully supported
if either branch was skipped or failed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

HYBRID_EXECUTION_STATUSES = (
    "BOTH_EXECUTED",
    "DOCUMENT_ONLY_EXECUTED",
    "DATABASE_ONLY_EXECUTED",
    "PARTIAL",
    "FAILED",
    "NOT_REQUIRED",
)


@dataclass
class EvidenceValidationReport:
    execution_status: str
    document_retrieval_status: str
    database_query_status: str
    sql_validation_status: str
    sql_executed: bool
    answer_verification_verdict: str
    both_branches_required: bool
    both_branches_succeeded: bool
    supported_claims: List[str] = field(default_factory=list)
    unavailable_info: List[str] = field(default_factory=list)
    citation_valid: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_hybrid_execution(
    *,
    actual_route: str,
    document_required: bool,
    database_required: bool,
    doc_executed: bool,
    doc_evidence: List[Dict[str, Any]],
    db_executed: bool,
    db_evidence: List[Dict[str, Any]],
    sql_validation_status: str,
    sql_error: str = "",
) -> EvidenceValidationReport:
    doc_ok = doc_executed and len(doc_evidence) > 0
    db_ok = db_executed and len(db_evidence) > 0

    if not document_required:
        doc_status = "NOT_REQUIRED"
    elif doc_ok:
        doc_status = "DOCUMENT_RETRIEVED"
    elif doc_executed:
        doc_status = "NO_MATCHING_DOCUMENTS"
    else:
        doc_status = "FAILED"

    if not database_required:
        db_status = "NOT_REQUIRED"
    elif db_ok:
        db_status = "DATABASE_EXECUTED"
    elif db_executed:
        db_status = "NO_MATCHING_ROWS"
    else:
        db_status = "FAILED"

    if document_required and database_required:
        if doc_ok and db_ok:
            overall = "BOTH_EXECUTED"
            verdict = "VERIFIED_HYBRID"
        elif doc_ok or db_ok:
            overall = "PARTIAL"
            verdict = "PARTIAL_EVIDENCE"
        else:
            overall = "FAILED"
            verdict = "INSUFFICIENT_EVIDENCE"
    elif document_required:
        overall = "DOCUMENT_ONLY_EXECUTED" if doc_ok else "FAILED"
        verdict = "VERIFIED_DOCUMENT" if doc_ok else "INSUFFICIENT_EVIDENCE"
    elif database_required:
        overall = "DATABASE_ONLY_EXECUTED" if db_ok else "FAILED"
        verdict = "VERIFIED_DATABASE" if db_ok else "INSUFFICIENT_EVIDENCE"
    else:
        overall = "NOT_REQUIRED"
        verdict = "NOT_APPLICABLE" if actual_route in {"CLARIFICATION", "UNSUPPORTED"} else "KNOWLEDGE_ONLY"

    supported: List[str] = []
    unavailable: List[str] = []
    if document_required:
        if doc_ok:
            supported.append(f"Document branch grounded with {len(doc_evidence)} retrieved passage(s).")
        else:
            unavailable.append("Document branch returned no usable evidence.")
    if database_required:
        if db_ok:
            supported.append(f"Database branch executed safely with {len(db_evidence)} record(s).")
        else:
            reason = f" ({sql_error})" if sql_error else ""
            unavailable.append(f"Database branch did not return matching records{reason}.")

    return EvidenceValidationReport(
        execution_status=overall,
        document_retrieval_status=doc_status,
        database_query_status=db_status,
        sql_validation_status=sql_validation_status,
        sql_executed=bool(db_executed),
        answer_verification_verdict=verdict,
        both_branches_required=bool(document_required and database_required),
        both_branches_succeeded=bool(doc_ok and db_ok),
        supported_claims=supported,
        unavailable_info=unavailable,
        citation_valid=bool(doc_ok or db_ok or (not document_required and not database_required)),
    )
