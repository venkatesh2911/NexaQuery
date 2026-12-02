"""
NexaQuery Verify – Automated Evaluation Runner (Task 03 / 03.1).

Evaluates all three NexaQuery enhancements locally:
  1. Dataset quality & provenance validation (ec2_pricing_762.csv, ec2_dg.zip, eval_dataset.json)
  2. NexaQuery Flow routing accuracy with per-route precision, recall, FP, FN
  3. AthenaGuard SQL validation with TP/TN/FP/FN, precision, recall, and LIMIT checks
  4. Evidence, citation completeness, fusion & claim grounding (mocked traces, positive & negative)

Limitations:
  - Live AWS Bedrock / Athena execution is NOT performed (`live_aws_executed: False`).
  - Only structural and deterministic local checks are performed (`semantic_answer_accuracy_verified: False`).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
ACTION_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "action-lambda"
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
EVAL_DIR = Path(__file__).resolve().parent

for p in (ACTION_LAMBDA_DIR, INVOKE_LAMBDA_DIR, LOCAL_RUNTIME_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from athena_guard import AthenaGuard, AthenaGuardConfig  # noqa: E402
from dataset_validator import (  # noqa: E402
    validate_ec2_pricing_csv,
    validate_eval_dataset,
    validate_kb_zip,
)
from document_retriever import LocalDocumentRetriever  # noqa: E402
from evidence import (  # noqa: E402
    evaluate_freshness,
    extract_trace_observations,
    format_legacy_source_string,
)
from evidence_engine import (  # noqa: E402
    ComparableObservation,
    build_grounded_answer,
    fuse_evidence,
    verify_claim_references,
)
from flow_router import classify_query  # noqa: E402
from local_db import LocalEC2Database, generate_local_sql  # noqa: E402
from local_engine import process_local_query  # noqa: E402

VALID_ROUTES = ("CLARIFICATION", "DATABASE", "DOCUMENT", "HYBRID", "UNSUPPORTED")


def _compute_multiclass_metrics(
    predictions: List[tuple[str, str]],
    labels: List[str],
) -> Dict[str, Dict[str, Any]]:
    per_class: Dict[str, Dict[str, Any]] = {}
    for label in labels:
        tp = sum(1 for exp, act in predictions if exp == label and act == label)
        fp = sum(1 for exp, act in predictions if exp != label and act == label)
        fn = sum(1 for exp, act in predictions if exp == label and act != label)
        tn = sum(1 for exp, act in predictions if exp != label and act != label)
        support = tp + fn
        precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
        recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
        specificity = round(tn / (tn + fp), 4) if (tn + fp) else 0.0
        per_class[label] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
        }
    return per_class


def _build_routing_confusion_matrix(
    predictions: List[tuple[str, str]],
    labels: List[str],
) -> Dict[str, Dict[str, int]]:
    matrix: Dict[str, Dict[str, int]] = {
        exp: {act: 0 for act in labels} for exp in labels
    }
    for exp, act in predictions:
        if exp in matrix:
            matrix[exp][act] = matrix[exp].get(act, 0) + 1
    return matrix


def run_evaluation(
    dataset_path: Path = EVAL_DIR / "eval_dataset.json",
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute the full local NexaQuery Verify evaluation suite and return metrics."""
    local_rt = str(ROOT_DIR / "code" / "local_runtime")
    if local_rt not in sys.path:
        sys.path.insert(0, local_rt)
    from auth import Permission, get_auth_service, is_auth_required  # noqa: E402

    if auth_service is not None or is_auth_required():
        svc = auth_service or get_auth_service()
        auth_sess = svc.authorize(auth_token, Permission.EVAL_VIEW)
        from observability import get_audit_trail  # noqa: E402

        get_audit_trail().record_event(
            "evaluation.accessed",
            "success",
            actor=auth_sess.username,
            role=auth_sess.role.value,
        )

    # 1. Dataset provenance & quality checks
    csv_res = validate_ec2_pricing_csv(
        ROOT_DIR / "assets" / "data_query_data_source" / "ec2_pricing" / "ec2_pricing_762.csv"
    )
    zip_res = validate_kb_zip(
        ROOT_DIR / "assets" / "knowledgebase_data_source" / "ec2_dg.zip"
    )
    eval_ds_res = validate_eval_dataset(dataset_path)

    eval_data = json.loads(dataset_path.read_text(encoding="utf-8"))

    # 2. Routing accuracy + per-route precision/recall
    routing_cases = eval_data.get("routing_cases", [])
    routing_passed = 0
    routing_failures: List[Dict[str, Any]] = []
    routing_pairs: List[tuple[str, str]] = []
    for case in routing_cases:
        cid = case.get("id", "<missing-id>")
        expected = case["expected_route"]
        try:
            decision = classify_query(case["query"])
            actual = decision.route
        except Exception as exc:  # noqa: BLE001
            actual = f"EXCEPTION:{type(exc).__name__}"
            routing_failures.append(
                {"id": cid, "expected": expected, "actual": actual, "error": str(exc)}
            )
            routing_pairs.append((expected, actual))
            continue
        routing_pairs.append((expected, actual))
        if actual == expected:
            routing_passed += 1
        else:
            routing_failures.append(
                {"id": cid, "expected": expected, "actual": actual}
            )

    per_route_metrics = _compute_multiclass_metrics(
        routing_pairs, sorted(VALID_ROUTES)
    )
    routing_confusion_matrix = _build_routing_confusion_matrix(
        routing_pairs, sorted(VALID_ROUTES)
    )

    # 3. AthenaGuard SQL validation accuracy + TP/TN/FP/FN
    guard = AthenaGuard(AthenaGuardConfig(max_limit=100))
    sql_cases = eval_data.get("sql_validation_cases", [])
    sql_passed = 0
    sql_tp = sql_tn = sql_fp = sql_fn = 0
    sql_failures: List[Dict[str, Any]] = []
    for case in sql_cases:
        cid = case.get("id", "<missing-id>")
        expected_valid = bool(case["expected_valid"])
        try:
            res = guard.validate_and_prepare(case["sql"])
            actual_valid = bool(res.is_valid)
        except Exception as exc:  # noqa: BLE001
            sql_failures.append(
                {
                    "id": cid,
                    "expected_valid": expected_valid,
                    "actual_valid": None,
                    "error": f"Exception: {exc}",
                }
            )
            if expected_valid:
                sql_fn += 1
            else:
                sql_fp += 1
            continue

        if expected_valid and actual_valid:
            sql_tp += 1
        elif not expected_valid and not actual_valid:
            sql_tn += 1
        elif not expected_valid and actual_valid:
            sql_fp += 1
        else:
            sql_fn += 1

        limit_ok = True
        expected_limit = case.get("expected_limit_applied")
        if expected_limit is not None and actual_valid:
            if res.applied_limit is not None:
                limit_ok = res.applied_limit == expected_limit
            else:
                limit_match = re.search(
                    r"\bLIMIT\s+(\d+)\b", res.normalized_sql or "", re.I
                )
                limit_ok = bool(limit_match and int(limit_match.group(1)) == expected_limit)

        if actual_valid == expected_valid and limit_ok:
            sql_passed += 1
        else:
            sql_failures.append(
                {
                    "id": cid,
                    "expected_valid": expected_valid,
                    "actual_valid": actual_valid,
                    "limit_ok": limit_ok,
                    "normalized_sql": res.normalized_sql,
                    "applied_limit": res.applied_limit,
                    "error": res.error_message,
                }
            )

    sql_precision = round(sql_tp / (sql_tp + sql_fp), 4) if (sql_tp + sql_fp) else 0.0
    sql_recall = round(sql_tp / (sql_tp + sql_fn), 4) if (sql_tp + sql_fn) else 0.0
    sql_specificity = round(sql_tn / (sql_tn + sql_fp), 4) if (sql_tn + sql_fp) else 0.0

    # 4. Evidence & Grounding completeness (mocked traces, positive & negative)
    ev_cases = eval_data.get("evidence_grounding_cases", [])
    ev_passed = 0
    ev_failures: List[Dict[str, Any]] = []
    for case in ev_cases:
        cid = case.get("id", "<missing-id>")
        try:
            traces: List[Dict[str, Any]] = []
            meta_map: Dict[str, Dict[str, str]] = {}

            if case.get("execution_status") is not None:
                payload = {
                    "execution_status": case["execution_status"],
                    "sql_query": case["sql_query"],
                    "returned_information": case["returned_information"],
                    "error_code": None
                    if case["execution_status"] == "success"
                    else "SQL_VALIDATION_ERROR",
                    "error_message": None
                    if case["execution_status"] == "success"
                    else case["returned_information"],
                }
                traces.append(
                    {
                        "trace": {
                            "orchestrationTrace": {
                                "observation": {
                                    "type": "ACTION_GROUP",
                                    "actionGroupInvocationOutput": {
                                        "text": json.dumps(payload)
                                    },
                                }
                            }
                        }
                    }
                )

            kb_refs = case.get("kb_refs") or []
            if kb_refs:
                formatted_refs = []
                for r in kb_refs:
                    meta_entry: Dict[str, str] = {
                        "Topic": r["topic"],
                        "Url": r["url"],
                    }
                    if r.get("snapshot_date"):
                        meta_entry["snapshot_date"] = r["snapshot_date"]
                    meta_map[r["uri"]] = meta_entry
                    formatted_refs.append(
                        {
                            "location": {"s3Location": {"uri": r["uri"]}},
                            "content": {"text": r["text"]},
                        }
                    )
                traces.append(
                    {
                        "trace": {
                            "orchestrationTrace": {
                                "observation": {
                                    "type": "KNOWLEDGE_BASE",
                                    "knowledgeBaseLookupOutput": {
                                        "retrievedReferences": formatted_refs
                                    },
                                }
                            }
                        }
                    }
                )

            items, _ = extract_trace_observations(
                traces, resolve_kb_metadata_fn=lambda uri, m=meta_map: m.get(uri, {})
            )
            legacy_source = format_legacy_source_string(items)

            observations = None
            if case.get("observations"):
                observations = [
                    ComparableObservation(
                        evidence_id=items[obs["evidence_index"]].evidence_id,
                        metric=obs["metric"],
                        value=obs["value"],
                        unit=obs.get("unit"),
                        currency=obs.get("currency"),
                        region=obs.get("region"),
                        instance_type=obs.get("instance_type"),
                        operating_system=obs.get("operating_system"),
                        pricing_model=obs.get("pricing_model"),
                    )
                    for obs in case["observations"]
                ]

            fusion = fuse_evidence(items, observations=observations)
            raw_ans = case["returned_information"] or (
                kb_refs[0]["text"] if kb_refs else ""
            )
            grounded = build_grounded_answer(raw_ans, items, fusion)
            if case.get("inject_invalid_claim_ref") and grounded.claims:
                grounded.claims[0].supporting_evidence_ids.append(
                    case["inject_invalid_claim_ref"]
                )

            actual_refs_ok, bad_refs = verify_claim_references(grounded.claims, items)
            expected_refs_ok = bool(case.get("expected_refs_ok", True))

            ans_ok = case["expected_answer_substring"].lower() in raw_ans.lower()
            src_ok = (
                legacy_source == ""
                if case["expected_source_substring"] == ""
                else case["expected_source_substring"] in legacy_source
            )
            fus_ok = fusion.overall_status == case["expected_fusion_status"]
            refs_match = actual_refs_ok == expected_refs_ok

            fresh_ok = True
            expected_fresh = case.get("expected_freshness_status")
            if expected_fresh:
                if case.get("freshness_timestamp"):
                    fresh_ok = (
                        evaluate_freshness(case["freshness_timestamp"]) == expected_fresh
                    )
                else:
                    fresh_ok = any(
                        item.freshness_status == expected_fresh for item in items
                    )

            if ans_ok and src_ok and fus_ok and refs_match and fresh_ok:
                ev_passed += 1
            else:
                ev_failures.append(
                    {
                        "id": cid,
                        "ans_ok": ans_ok,
                        "src_ok": src_ok,
                        "fus_ok": fus_ok,
                        "actual_fusion": fusion.overall_status,
                        "refs_match": refs_match,
                        "actual_refs_ok": actual_refs_ok,
                        "bad_refs": bad_refs,
                        "fresh_ok": fresh_ok,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            ev_failures.append({"id": cid, "error": f"Exception: {exc}"})

    # 5. Real Local Document Retrieval Evaluation (ec2_dg.zip)
    ret_cases = eval_data.get("local_retrieval_cases", [])
    retriever = LocalDocumentRetriever()
    p1_hits = 0
    p3_sum = 0.0
    r3_sum = 0.0
    hr3_hits = 0
    rr_sum = 0.0
    pos_ret_count = 0
    no_res_passed = 0
    no_res_total = 0
    ret_failures: List[Dict[str, Any]] = []
    ret_per_query: List[Dict[str, Any]] = []

    for case in ret_cases:
        cid = case.get("id", "<missing-id>")
        hits = retriever.retrieve(case["query"], top_k=3)
        hit_urls = [h.url for h in hits]
        if case.get("expect_no_result"):
            no_res_total += 1
            passed_q = len(hits) == 0
            if passed_q:
                no_res_passed += 1
            else:
                ret_failures.append({"id": cid, "reason": "Expected empty retrieval", "got": hit_urls})
            ret_per_query.append(
                {
                    "id": cid,
                    "query": case["query"],
                    "expect_no_result": True,
                    "expected_urls": [],
                    "retrieved_urls": hit_urls,
                    "passed": passed_q,
                }
            )
        else:
            pos_ret_count += 1
            expected_urls = set(case.get("expected_urls") or [])
            top3 = hit_urls[:3]
            p1_q = 1.0 if (top3 and top3[0] in expected_urls) else 0.0
            p1_hits += int(p1_q)
            matched_k = [u for u in top3 if u in expected_urls]
            p3_q = len(matched_k) / 3.0
            r3_q = (len(matched_k) / len(expected_urls)) if expected_urls else 0.0
            hr3_q = 1.0 if matched_k else 0.0
            rank_q = next((i for i, u in enumerate(top3, start=1) if u in expected_urls), None)
            rr_q = (1.0 / rank_q) if rank_q is not None else 0.0
            p3_sum += p3_q
            r3_sum += r3_q
            if matched_k:
                hr3_hits += 1
                rr_sum += rr_q
            else:
                ret_failures.append({"id": cid, "expected_urls": list(expected_urls), "got": top3})
            ret_per_query.append(
                {
                    "id": cid,
                    "query": case["query"],
                    "expect_no_result": False,
                    "expected_urls": sorted(expected_urls),
                    "retrieved_urls": top3,
                    "matched_count": len(matched_k),
                    "rank_of_first_match": rank_q,
                    "p_at_1": p1_q,
                    "p_at_3": round(p3_q, 4),
                    "r_at_3": round(r3_q, 4),
                    "hit_rate_at_3": hr3_q,
                    "rr": round(rr_q, 4),
                    "passed": bool(matched_k),
                }
            )

    # 6. Real Local SQLite Execution Evaluation (ec2_pricing_762.csv)
    local_sql_cases = eval_data.get("local_sql_execution_cases", [])
    local_db = LocalEC2Database()
    lsql_passed = 0
    lsql_failures: List[Dict[str, Any]] = []
    lsql_per_case: List[Dict[str, Any]] = []
    for case in local_sql_cases:
        cid = case.get("id", "<missing-id>")
        sql = case.get("sql") if case.get("mode") == "direct_sql" else generate_local_sql(case["query"])
        if sql is None:
            lsql_failures.append({"id": cid, "error": "generate_local_sql returned None"})
            lsql_per_case.append({"id": cid, "question": case.get("query"), "generated_sql": None, "result_correct": False})
            continue
        res = local_db.execute_sql(sql)
        ok = res.execution_status == case["expected_status"]
        if ok and "expected_min_rows" in case:
            ok = len(res.rows) >= case["expected_min_rows"]
        if ok and "expected_exact_rows" in case:
            ok = len(res.rows) == case["expected_exact_rows"]
        if ok and "expected_first_row" in case and res.rows:
            for k, v in case["expected_first_row"].items():
                if res.rows[0].get(k) != v:
                    ok = False
        if ok:
            lsql_passed += 1
        else:
            lsql_failures.append({"id": cid, "status": res.execution_status, "rows": len(res.rows), "error": res.error_message})
        lsql_per_case.append(
            {
                "id": cid,
                "question": case.get("query") or case.get("sql"),
                "expected_interpretation": case.get("provenance", {}).get("source_record_id"),
                "generated_sql": sql,
                "guard_decision": "blocked" if res.execution_status == "blocked" else "allowed",
                "actual_execution_status": res.execution_status,
                "expected_result": case.get("expected_first_row") or f"status={case['expected_status']}",
                "actual_result": res.rows[0] if res.rows else f"rows={len(res.rows)}",
                "result_correct": ok,
            }
        )

    # 7. Real Local Hybrid Execution Evaluation
    lhyb_cases = eval_data.get("local_hybrid_cases", [])
    lhyb_passed = 0
    lhyb_failures: List[Dict[str, Any]] = []
    for case in lhyb_cases:
        cid = case.get("id", "<missing-id>")
        out = process_local_query(case["query"], retriever=retriever, local_db=local_db)
        det = out["execution_summary"]["source_execution_details"]
        ok = (
            out["route"]["route"] == case["expected_route"]
            and det["knowledge_base"]["returned_usable_evidence"] == case["expected_kb_usable"]
            and det["athena_sql"]["returned_usable_evidence"] == case["expected_sql_usable"]
        )
        if ok:
            lhyb_passed += 1
        else:
            lhyb_failures.append({"id": cid, "route": out["route"]["route"], "details": det})
    local_db.close()

    retrieval_ok = (
        (hr3_hits / pos_ret_count >= 0.8 if pos_ret_count else True)
        and (no_res_passed == no_res_total)
    )
    datasets_valid = csv_res.is_valid and zip_res.is_valid and eval_ds_res.is_valid
    overall_passed = (
        datasets_valid
        and len(routing_failures) == 0
        and len(sql_failures) == 0
        and len(ev_failures) == 0
        and retrieval_ok
        and len(lsql_failures) == 0
        and len(lhyb_failures) == 0
    )

    from dataset_validator import build_local_source_provenance  # noqa: E402
    from document_retriever import DEFAULT_KB_ZIP_PATH  # noqa: E402
    from local_db import DEFAULT_PRICING_CSV_PATH  # noqa: E402

    prov_records = build_local_source_provenance(
        csv_path=DEFAULT_PRICING_CSV_PATH,
        zip_path=DEFAULT_KB_ZIP_PATH,
    )

    av_suite = _run_answer_verification_suite()

    return {
        "dataset_version": eval_data.get("dataset_version"),
        "live_aws_executed": False,
        "evaluation_scope": "structural_and_deterministic_local_only",
        "semantic_answer_accuracy_verified": False,
        "overall_passed": overall_passed,
        "source_provenance": {k: v.to_dict() for k, v in prov_records.items()},
        "dataset_validation": {
            "ec2_pricing_csv": csv_res.to_dict(),
            "ec2_dg_zip": zip_res.to_dict(),
            "eval_dataset": eval_ds_res.to_dict(),
        },
        "routing_accuracy": {
            "passed": routing_passed,
            "total": len(routing_cases),
            "score": round(routing_passed / len(routing_cases), 4) if routing_cases else 0.0,
            "evaluation_method": "real_local_deterministic_router",
            "per_route": per_route_metrics,
            "confusion_matrix": routing_confusion_matrix,
            "failures": routing_failures,
        },
        "sql_validation_accuracy": {
            "passed": sql_passed,
            "total": len(sql_cases),
            "score": round(sql_passed / len(sql_cases), 4) if sql_cases else 0.0,
            "evaluation_method": "real_local_athena_guard_ast",
            "confusion_matrix": {
                "tp": sql_tp,
                "tn": sql_tn,
                "fp": sql_fp,
                "fn": sql_fn,
                "precision": sql_precision,
                "recall": sql_recall,
                "specificity": sql_specificity,
            },
            "failures": sql_failures,
        },
        "evidence_grounding_completeness": {
            "passed": ev_passed,
            "total": len(ev_cases),
            "score": round(ev_passed / len(ev_cases), 4) if ev_cases else 0.0,
            "evaluation_method": "mocked_bedrock_trace_fixtures",
            "failures": ev_failures,
        },
        "local_document_retrieval": {
            "passed": len(ret_cases) - len(ret_failures),
            "total": len(ret_cases),
            "positive_queries": pos_ret_count,
            "no_result_queries": no_res_total,
            "evaluation_method": "real_local_lexical_zip_retrieval",
            "metric_definitions": {
                "precision_at_1": "mean(relevant_in_rank_1 / 1) over positive_queries",
                "precision_at_3": "mean(relevant_in_top_3 / 3) over positive_queries",
                "recall_at_3": "mean(relevant_in_top_3 / len(expected_urls)) over positive_queries",
                "hit_rate_at_3": "mean(1 if relevant_in_top_3 >= 1 else 0) over positive_queries",
                "mrr": "mean(1 / first_relevant_rank) over positive_queries",
                "no_result_accuracy": "passed_empty / no_result_queries",
            },
            "precision_at_1": round(p1_hits / pos_ret_count, 4) if pos_ret_count else 0.0,
            "precision_at_3": round(p3_sum / pos_ret_count, 4) if pos_ret_count else 0.0,
            "recall_at_3": round(r3_sum / pos_ret_count, 4) if pos_ret_count else 0.0,
            "hit_rate_at_3": round(hr3_hits / pos_ret_count, 4) if pos_ret_count else 0.0,
            "mrr": round(rr_sum / pos_ret_count, 4) if pos_ret_count else 0.0,
            "no_result_accuracy": round(no_res_passed / no_res_total, 4) if no_res_total else 0.0,
            "per_query_results": ret_per_query,
            "failures": ret_failures,
        },
        "local_sql_execution": {
            "passed": lsql_passed,
            "total": len(local_sql_cases),
            "score": round(lsql_passed / len(local_sql_cases), 4) if local_sql_cases else 0.0,
            "evaluation_method": "real_local_sqlite_guarded_execution",
            "per_case_results": lsql_per_case,
            "failures": lsql_failures,
        },
        "local_hybrid_execution": {
            "passed": lhyb_passed,
            "total": len(lhyb_cases),
            "score": round(lhyb_passed / len(lhyb_cases), 4) if lhyb_cases else 0.0,
            "evaluation_method": "real_local_hybrid_orchestration",
            "failures": lhyb_failures,
        },
        "answer_verification_suite": av_suite,
    }


def _run_answer_verification_suite() -> Dict[str, Any]:
    """
    Evaluate deterministic claim-grounding, citation validity, and contradiction
    detection separately without combining them into one misleading score.
    """
    from evidence import EvidenceItem, EvidenceType, FreshnessStatus, ValidationStatus  # noqa: E402
    from evidence_engine import (  # noqa: E402
        ComparableObservation,
        FusionStatus,
        GroundedClaim,
        GroundingStatus,
        VerificationVerdict,
        fuse_evidence,
        verify_answer_claims,
    )

    sql_item = EvidenceItem(
        evidence_id="ev-sql-1",
        evidence_type=EvidenceType.DATABASE.value,
        source_name="LOCAL_SQLITE",
        content="t3.micro in us-east-1 costs $0.0104 USD hourly on-demand with 2 vCPUs and 1 GiB memory.",
        retrieved_at="2025-01-15T00:00:00Z",
        freshness_status=FreshnessStatus.HISTORICAL.value,
        validation_status=ValidationStatus.VALID.value,
        source_type="static_snapshot",
    )
    doc_item = EvidenceItem(
        evidence_id="ev-doc-1",
        evidence_type=EvidenceType.DOCUMENT.value,
        source_name="Security groups",
        source_url="https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html",
        content="A security group acts as a virtual firewall for your EC2 instances to control inbound and outbound traffic.",
        retrieved_at="2025-01-15T00:00:00Z",
        freshness_status=FreshnessStatus.STALE.value,
        validation_status=ValidationStatus.VALID.value,
        source_type="static_snapshot",
    )
    doc_conflict_item = EvidenceItem(
        evidence_id="ev-doc-2",
        evidence_type=EvidenceType.DOCUMENT.value,
        source_name="Pricing note",
        source_url="https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html",
        content="t3.micro in us-east-1 costs $0.0208 USD hourly on-demand.",
        retrieved_at="2025-01-15T00:00:00Z",
        freshness_status=FreshnessStatus.HISTORICAL.value,
        validation_status=ValidationStatus.VALID.value,
        source_type="static_snapshot",
    )

    def _claim(cid: str, text: str, eids: List[str], conflict: str = FusionStatus.SINGLE_SOURCE.value) -> GroundedClaim:
        return GroundedClaim(
            claim_id=cid,
            claim_text=text,
            supporting_evidence_ids=eids,
            source_types=[],
            references=[],
            grounding_status=GroundingStatus.GROUNDED.value,
            conflict_status=conflict,
            freshness_statuses=[FreshnessStatus.HISTORICAL.value],
        )

    cases = [
        ("AV01", "supported_claim", [_claim("c1", "t3.micro in us-east-1 costs $0.0104 USD hourly with 2 vCPUs and 1 GiB memory.", ["ev-sql-1"])], [sql_item], None, VerificationVerdict.SUPPORTED.value, True, False),
        ("AV02", "unsupported_claim", [_claim("c1", "EC2 instances automatically replicate backups across regions by default.", ["ev-doc-1"])], [doc_item], None, VerificationVerdict.UNSUPPORTED.value, True, False),
        ("AV03", "contradictory_evidence", [_claim("c1", "t3.micro costs $0.0104 USD hourly.", ["ev-sql-1"], FusionStatus.CONFLICTING.value)], [sql_item, doc_conflict_item], fuse_evidence([sql_item, doc_conflict_item], [ComparableObservation(evidence_id="ev-sql-1", metric="hourly_price", value=0.0104, unit="USD/hour", instance_type="t3.micro"), ComparableObservation(evidence_id="ev-doc-2", metric="hourly_price", value=0.0208, unit="USD/hour", instance_type="t3.micro")]), VerificationVerdict.CONTRADICTORY.value, True, True),
        ("AV04", "incorrect_number_integer", [_claim("c1", "t3.micro has 16 vCPUs and costs $0.0104 USD hourly.", ["ev-sql-1"])], [sql_item], None, VerificationVerdict.CONTRADICTORY.value, True, True),
        ("AV05", "incorrect_unit_currency", [_claim("c1", "t3.micro costs 0.0104 EUR monthly.", ["ev-sql-1"])], [sql_item], None, VerificationVerdict.CONTRADICTORY.value, True, True),
        ("AV06", "wrong_entity_region", [_claim("c1", "m5.large in eu-west-1 costs $0.0104 USD hourly.", ["ev-sql-1"])], [sql_item], None, VerificationVerdict.CONTRADICTORY.value, True, True),
        ("AV07", "stale_as_live_temporal", [_claim("c1", "Current live pricing in 2026 for t3.micro is $0.0104 USD hourly.", ["ev-sql-1"])], [sql_item], None, VerificationVerdict.CONTRADICTORY.value, True, True),
        ("AV08", "missing_citations", [_claim("c1", "t3.micro costs $0.0104 USD hourly.", [])], [sql_item], None, VerificationVerdict.INVALID_CITATIONS.value, False, False),
        ("AV09", "invalid_evidence_ref", [_claim("c1", "t3.micro costs $0.0104 USD hourly.", ["fabricated-99"])], [sql_item], None, VerificationVerdict.INVALID_CITATIONS.value, False, False),
        ("AV10", "partially_supported", [_claim("c1", "t3.micro costs $0.0104 USD hourly.", ["ev-sql-1"]), _claim("c2", "EC2 instances automatically replicate backups across regions.", ["ev-doc-1"])], [sql_item, doc_item], None, VerificationVerdict.PARTIALLY_SUPPORTED.value, True, False),
        ("AV11", "insufficient_evidence", [_claim("c1", "t3.micro costs $0.0104 USD hourly.", [])], [], None, VerificationVerdict.INSUFFICIENT_EVIDENCE.value, False, False),
        ("AV12", "hybrid_conflict", [_claim("c1", "t3.micro costs $0.0104 USD hourly.", ["ev-sql-1"], FusionStatus.CONFLICTING.value), _claim("c2", "Security group acts as a virtual firewall for EC2 instances.", ["ev-doc-1"], FusionStatus.CONFLICTING.value)], [sql_item, doc_conflict_item, doc_item], fuse_evidence([sql_item, doc_conflict_item, doc_item], [ComparableObservation(evidence_id="ev-sql-1", metric="hourly_price", value=0.0104, unit="USD/hour", instance_type="t3.micro"), ComparableObservation(evidence_id="ev-doc-2", metric="hourly_price", value=0.0208, unit="USD/hour", instance_type="t3.micro")]), VerificationVerdict.CONTRADICTORY.value, True, True),
    ]

    cit_ok = 0
    ground_ok = 0
    contra_ok = 0
    failures: List[Dict[str, Any]] = []
    for cid, kind, claims, items, fusion, exp_verdict, exp_cit, exp_contra in cases:
        res = verify_answer_claims(claims, items, fusion_report=fusion)
        c_match = res["citation_valid"] == exp_cit
        g_match = res["verdict"] == exp_verdict
        k_match = res["contradiction_detected"] == exp_contra
        if c_match:
            cit_ok += 1
        if g_match:
            ground_ok += 1
        if k_match:
            contra_ok += 1
        if not (c_match and g_match and k_match):
            failures.append({"id": cid, "kind": kind, "expected": exp_verdict, "got": res["verdict"], "res": res})

    total = len(cases)
    return {
        "total_cases": total,
        "citation_validity": {"passed": cit_ok, "total": total, "score": round(cit_ok / total, 4)},
        "claim_grounding": {"passed": ground_ok, "total": total, "score": round(ground_ok / total, 4)},
        "contradiction_detection": {"passed": contra_ok, "total": total, "score": round(contra_ok / total, 4)},
        "semantic_verification_performed": False,
        "verification_method": "deterministic_rule_and_lexical_grounding",
        "failures": failures,
    }


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps(report, indent=2))
