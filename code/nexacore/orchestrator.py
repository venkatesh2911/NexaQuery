"""
NexaCore Hybrid Execution Orchestrator.

Executes the full 11-step independent intelligence workflow without requiring
any external LLM, Ollama, Bedrock, or runtime internet access:
 1. Interpret question (IntentClassifier + DomainClassifier + entities)
 2. Determine document_required and database_required
 3. Build retrieval plan
 4. Execute document branch (if required)
 5. Execute structured query plan + AthenaGuard + database branch (if required)
 6. Validate both results and enforce strict hybrid branch statuses
 7. Estimate statistical confidence
 8. Compose citation-backed answer (supporting brief/normal/detailed/exam-style/technical)
 9. Return complete execution metadata contract
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional

from nexacore.answer_composer import compose_answer
from nexacore.confidence_estimator import ConfidenceEstimator, DEFAULT_CONFIDENCE_MODEL_PATH
from nexacore.database_query_planner import validate_and_compile_plan
from nexacore.document_retriever import MultiDomainRetriever
from nexacore.evidence_validator import validate_hybrid_execution
from nexacore.query_interpreter import QueryInterpreter


@dataclass
class NexaCoreResponse:
    query: str
    answer: str
    requested_route: str
    actual_route: str
    document_required: bool
    database_required: bool
    document_retrieval_status: str
    database_query_status: str
    generated_sql_or_query_plan: Dict[str, Any]
    sql_validation_status: str
    sql_executed: bool
    document_evidence: List[Dict[str, Any]]
    database_evidence: List[Dict[str, Any]]
    execution_status: str
    answer_verification_verdict: str
    final_answer_source: str
    primary_domain: str
    domains: List[str]
    confidence: Dict[str, Any]
    answer_style: str
    latency_ms: Dict[str, float] = field(default_factory=dict)
    unavailable_info: List[str] = field(default_factory=list)
    supported_claims: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NexaCoreOrchestrator:
    """Offline-capable multi-domain + hybrid reasoning orchestrator."""

    def __init__(
        self,
        *,
        interpreter: Optional[QueryInterpreter] = None,
        knowledge_retriever: Optional[MultiDomainRetriever] = None,
        confidence_model: Optional[ConfidenceEstimator] = None,
    ) -> None:
        self.interpreter = interpreter or QueryInterpreter()
        self.knowledge_retriever = knowledge_retriever or MultiDomainRetriever()
        if confidence_model is not None:
            self.confidence_model = confidence_model
        elif DEFAULT_CONFIDENCE_MODEL_PATH.is_file():
            self.confidence_model = ConfidenceEstimator.load(DEFAULT_CONFIDENCE_MODEL_PATH)
        else:
            self.confidence_model = ConfidenceEstimator()

    def run(
        self,
        query: str,
        *,
        answer_style: Optional[str] = None,
        doc_search_fn: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        sql_exec_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        has_workspace_docs: bool = False,
        has_workspace_db: bool = False,
    ) -> NexaCoreResponse:
        t0 = time.monotonic()
        t_route = time.monotonic()
        interp = self.interpreter.interpret(
            query,
            answer_style=answer_style,
            has_workspace_docs=has_workspace_docs,
            has_workspace_db=has_workspace_db,
        )
        routing_ms = round((time.monotonic() - t_route) * 1000.0, 3)

        doc_evidence: List[Dict[str, Any]] = []
        db_evidence: List[Dict[str, Any]] = []
        db_rows: List[Dict[str, Any]] = []
        db_backend = "LOCAL_SQLITE"
        doc_executed = False
        db_executed = False
        sql_validation_status = "NOT_APPLICABLE"
        sql_query = ""
        sql_error = ""
        query_plan_dict: Dict[str, Any] = {}
        doc_ms = 0.0
        db_ms = 0.0

        # Document / Knowledge-pack branch
        need_doc = interp.document_required or interp.actual_route == "GENERAL"
        if need_doc:
            t_doc = time.monotonic()
            doc_executed = True
            if doc_search_fn is not None and interp.document_required:
                try:
                    raw_docs = doc_search_fn(query) or []
                    for idx, item in enumerate(raw_docs, start=1):
                        doc_evidence.append(
                            {
                                "evidence_id": str(item.get("evidence_id") or f"doc-{idx}"),
                                "title": str(item.get("title") or item.get("source_name") or "Document"),
                                "content": str(item.get("content") or item.get("excerpt") or ""),
                                "source": str(item.get("source") or item.get("source_url") or ""),
                                "score": float(item.get("score") or 0.0),
                            }
                        )
                except Exception:
                    doc_executed = False
            if len(doc_evidence) < 2:
                kp_hits = self.knowledge_retriever.retrieve(
                    query, domains=interp.domains, top_k=3 if interp.actual_route == "GENERAL" else 2
                )
                for hit in kp_hits:
                    doc_evidence.append(
                        {
                            "evidence_id": f"kp-{hit.entry_id}",
                            "title": f"[{hit.domain}] {hit.title}",
                            "content": hit.content,
                            "source": hit.source,
                            "license": hit.license,
                            "dataset_version": hit.dataset_version,
                            "score": hit.score,
                            "bm25_score": hit.bm25_score,
                        }
                    )
            doc_ms = round((time.monotonic() - t_doc) * 1000.0, 3)

        # Structured Database branch (Plan -> Compile -> AthenaGuard -> Execute)
        if interp.database_required:
            t_db = time.monotonic()
            plan, compiled_sql, val_status, val_err = validate_and_compile_plan(query)
            sql_validation_status = val_status
            if plan is not None:
                query_plan_dict = plan.to_dict()
            if compiled_sql:
                sql_query = compiled_sql
                query_plan_dict["compiled_sql"] = compiled_sql

            if val_status == "VALID" and sql_query and sql_exec_fn is not None:
                try:
                    res = sql_exec_fn(sql_query)
                    db_backend = str(res.get("backend") or "LOCAL_SQLITE")
                    if res.get("execution_status") == "success":
                        db_executed = True
                        db_rows = list(res.get("rows") or [])
                        for idx, row in enumerate(db_rows[:20], start=1):
                            db_evidence.append(
                                {
                                    "evidence_id": f"sql-row-{idx}",
                                    "backend": db_backend,
                                    "sql_query": sql_query,
                                    "record": row,
                                }
                            )
                    else:
                        sql_error = str(res.get("error_message") or res.get("error_code") or "Query failed")
                except Exception as exc:  # noqa: BLE001
                    sql_error = type(exc).__name__
            elif val_err:
                sql_error = val_err
            db_ms = round((time.monotonic() - t_db) * 1000.0, 3)

        val_report = validate_hybrid_execution(
            actual_route=interp.actual_route,
            document_required=need_doc,
            database_required=interp.database_required,
            doc_executed=doc_executed,
            doc_evidence=doc_evidence,
            db_executed=db_executed,
            db_evidence=db_evidence,
            sql_validation_status=sql_validation_status,
            sql_error=sql_error,
        )

        top_score = max((float(d.get("score") or 0.0) for d in doc_evidence), default=0.0)
        missing_branch = 1.0 if (
            (interp.document_required and not doc_evidence)
            or (interp.database_required and not db_evidence)
        ) else 0.0
        conf_res = self.confidence_model.estimate(
            {
                "has_doc_evidence": 1.0 if doc_evidence else 0.0,
                "has_db_evidence": 1.0 if db_evidence else 0.0,
                "both_required_met": 1.0 if val_report.both_branches_succeeded else 0.0,
                "top_retrieval_score": min(1.0, top_score),
                "citation_valid": 1.0 if val_report.citation_valid else 0.0,
                "sql_executed": 1.0 if db_executed else 0.0,
                "missing_required_branch": missing_branch,
            }
        )

        answer = compose_answer(
            query=query,
            actual_route=interp.actual_route,
            answer_style=interp.answer_style,
            doc_evidence=doc_evidence,
            db_rows=db_rows,
            db_backend=db_backend,
            sql_query=sql_query,
            execution_status=val_report.execution_status,
            unavailable_info=val_report.unavailable_info,
            clarification_question=interp.clarification_question,
            rejection_reason=interp.reason if interp.actual_route == "UNSUPPORTED" else None,
        )

        total_ms = round((time.monotonic() - t0) * 1000.0, 3)
        return NexaCoreResponse(
            query=query,
            answer=answer,
            requested_route=interp.requested_route,
            actual_route=interp.actual_route,
            document_required=need_doc,
            database_required=interp.database_required,
            document_retrieval_status=val_report.document_retrieval_status,
            database_query_status=val_report.database_query_status,
            generated_sql_or_query_plan=query_plan_dict,
            sql_validation_status=val_report.sql_validation_status,
            sql_executed=val_report.sql_executed,
            document_evidence=doc_evidence,
            database_evidence=db_evidence,
            execution_status=val_report.execution_status,
            answer_verification_verdict=val_report.answer_verification_verdict,
            final_answer_source="nexacore_independent_engine",
            primary_domain=interp.primary_domain,
            domains=interp.domains,
            confidence=conf_res.to_dict(),
            answer_style=interp.answer_style,
            latency_ms={
                "routing_ms": routing_ms,
                "document_ms": doc_ms,
                "database_ms": db_ms,
                "total_ms": total_ms,
            },
            unavailable_info=val_report.unavailable_info,
            supported_claims=val_report.supported_claims,
        )
