"""
Genuine local execution engine for NexaQuery (Task 09).

Orchestrates Flow routing, stateless clarification, genuine local document
retrieval (ec2_dg.zip), guarded local SQLite execution (ec2_pricing_762.csv),
evidence fusion, claim-level grounding, and honest extractive answers.

NEVER imports boto3 or instantiates any AWS client.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
INVOKE_LAMBDA_DIR = ROOT_DIR / "code" / "lambdas" / "invoke-lambda"
LOCAL_RUNTIME_DIR = Path(__file__).resolve().parent

for p in (str(INVOKE_LAMBDA_DIR), str(LOCAL_RUNTIME_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from approved_examples import (  # noqa: E402
    is_approved_sql_applicable,
    retrieve_approved_examples_with_diagnostics,
    validate_approved_sql,
)
from answer_generator import (  # noqa: E402
    LocalLLMProvider,
    generate_general_chat_answer,
    generate_grounded_local_answer,
    inspect_local_llm_runtime,
    list_installed_ollama_models,
)
try:
    from workspace_db import WorkspaceDatabaseManager  # noqa: E402
    from workspace_docs import WorkspaceDocumentManager  # noqa: E402
except ImportError:  # pragma: no cover
    WorkspaceDatabaseManager = None  # type: ignore
    WorkspaceDocumentManager = None  # type: ignore
from auth import (  # noqa: E402
    Permission,
    get_auth_service,
    is_auth_required,
)
from document_retriever import LocalDocumentHit, LocalDocumentRetriever  # noqa: E402
from evidence import (  # noqa: E402
    EvidenceItem,
    EvidenceType,
    FreshnessStatus,
    ValidationStatus,
    evaluate_freshness,
    format_legacy_source_string,
)
from evidence_engine import (  # noqa: E402
    build_grounded_answer,
    fuse_evidence,
    verify_answer_claims,
    verify_claim_grounding,
)
from flow_router import (  # noqa: E402
    RouteOutcome,
    build_clarification_state,
    classify_query,
    validate_clarification_state,
    validate_user_query,
)
from local_db import (  # noqa: E402
    LocalEC2Database,
    LocalSQLResult,
    PostgresEC2Database,
    compute_pricing_freshness,
    generate_local_sql,
    resolve_active_pricing_source,
)
from observability import (  # noqa: E402
    correlation_scope,
    get_audit_log_path,
    get_metrics_registry,
    get_structured_logger,
)
from security import redact_error_details  # noqa: E402

logger = get_structured_logger("local_engine")

_RETRIEVER: Optional[LocalDocumentRetriever] = None
_LOCAL_DB: Optional[LocalEC2Database] = None
_PG_EC2_DB_CACHE: Optional[Tuple[int, PostgresEC2Database]] = None
_SOURCE_PROVENANCE: Optional[Dict[str, Dict[str, Any]]] = None
_SINGLETON_LOCK = threading.Lock()


def derive_hybrid_execution_status(
    *,
    route: str,
    kb_requested: bool,
    kb_invoked: bool,
    kb_failed: bool,
    kb_usable: bool,
    sql_requested: bool,
    sql_invoked: bool,
    sql_res: Optional[Any],
    document_evidence_count: int = 0,
) -> Dict[str, Any]:
    """Derive explicit, fail-closed branch execution metadata for the UI and verifier."""
    kb_status = (
        "NOT_REQUESTED"
        if not kb_requested
        else ("FAILED" if kb_failed or not kb_invoked else ("DOCUMENT_RETRIEVED" if kb_usable else "FAILED"))
    )
    sql_status = "NOT_REQUESTED"
    sql_executed = False
    database_validation_status = "NOT_APPLICABLE"
    database_result_count = 0
    sql_validation_status = "NOT_APPLICABLE"
    if sql_requested:
        if sql_res is None:
            sql_status = "FAILED"
            sql_validation_status = "NOT_ATTEMPTED"
            database_validation_status = "NOT_ATTEMPTED"
        else:
            raw_status = str(getattr(sql_res, "execution_status", "") or "").lower()
            if raw_status == "success":
                sql_status = "DATABASE_EXECUTED"
                sql_executed = True
                sql_validation_status = "VALID"
                database_validation_status = "VALID"
                database_result_count = int(getattr(sql_res, "returned_row_count", 0) or len(getattr(sql_res, "rows", []) or []))
            elif raw_status == "blocked":
                sql_status = "FAILED"
                sql_validation_status = "BLOCKED"
                database_validation_status = "BLOCKED"
            else:
                sql_status = "FAILED"
                sql_validation_status = "VALID" if getattr(sql_res, "sql_query", "") else "NOT_ATTEMPTED"
                database_validation_status = sql_validation_status
                database_result_count = 0

    if route == "DOCUMENT":
        overall = kb_status
    elif route == "DATABASE":
        overall = sql_status
    elif route == "HYBRID":
        kb_ok = kb_status == "DOCUMENT_RETRIEVED"
        sql_ok = sql_status == "DATABASE_EXECUTED"
        if kb_ok and sql_ok:
            overall = "BOTH_EXECUTED"
        elif kb_ok or sql_ok:
            overall = "PARTIAL"
        else:
            overall = "FAILED"
    elif route in {"CLARIFICATION", "UNSUPPORTED"}:
        overall = "NOT_REQUIRED"
    else:
        overall = "NOT_REQUIRED"

    return {
        "overall_execution_status": overall,
        "document_retrieval_status": kb_status,
        "document_retrieved": kb_status == "DOCUMENT_RETRIEVED",
        "sql_validation_status": sql_validation_status,
        "sql_execution_status": sql_status,
        "sql_executed": sql_executed,
        "sql_query": str(getattr(sql_res, "sql_query", "") or "") if sql_res is not None else "",
        "database_validation_status": database_validation_status,
        "document_evidence_count": document_evidence_count,
        "database_result_count": database_result_count,
    }


def get_local_source_provenance() -> Dict[str, Dict[str, Any]]:
    """Return cached source-provenance records for bundled local datasets."""
    global _SOURCE_PROVENANCE
    if _SOURCE_PROVENANCE is None:
        with _SINGLETON_LOCK:
            if _SOURCE_PROVENANCE is None:
                eval_dir = str(ROOT_DIR / "evaluation")
                if eval_dir not in sys.path:
                    sys.path.insert(0, eval_dir)
                from dataset_validator import build_local_source_provenance  # noqa: E402
                from document_retriever import DEFAULT_KB_ZIP_PATH  # noqa: E402
                from local_db import DEFAULT_PRICING_CSV_PATH  # noqa: E402

                prov_map = build_local_source_provenance(
                    csv_path=DEFAULT_PRICING_CSV_PATH,
                    zip_path=DEFAULT_KB_ZIP_PATH,
                )
                _SOURCE_PROVENANCE = {k: v.to_dict() for k, v in prov_map.items()}
    return _SOURCE_PROVENANCE


def _build_pricing_provenance_from_manifest(
    active_manifest: Dict[str, Any],
    dataset_name: str,
    fallback_checksum: str = "UNAVAILABLE",
) -> Dict[str, Any]:
    """Build sanitized pricing-source provenance from an active verified refresh manifest."""
    src_urls = active_manifest.get("source_urls") if isinstance(active_manifest.get("source_urls"), dict) else {}
    q_man = active_manifest.get("quality") if isinstance(active_manifest.get("quality"), dict) else {}
    val_status = str(active_manifest.get("validation_status") or "UNKNOWN")
    last_refresh = str(
        active_manifest.get("fetch_timestamp")
        or active_manifest.get("last_successful_refresh_date")
        or "UNKNOWN"
    )
    warnings = list(q_man.get("warnings") or [])
    return {
        "source_name": str(active_manifest.get("dataset_name") or dataset_name),
        "original_url": str(src_urls.get("offer_json") or "UNKNOWN"),
        "publisher_owner": str(active_manifest.get("source_publisher") or "Amazon Web Services"),
        "license_terms": str(active_manifest.get("license_terms") or "UNKNOWN"),
        "license_evidence": str(
            active_manifest.get("disclaimer")
            or "AWS Price List Bulk API offer metadata (informational use only)."
        ),
        "retrieval_timestamp": last_refresh,
        "publication_or_effective_date": str(
            active_manifest.get("publication_or_effective_date") or "UNKNOWN"
        ),
        "dataset_version_or_checksum": str(
            active_manifest.get("checksum") or fallback_checksum
        ),
        "schema_status": "VALID" if val_status in ("VALID", "VALID_WITH_WARNINGS") else "INVALID",
        "validation_status": val_status,
        "freshness_status": (
            "mocked_test_snapshot" if active_manifest.get("is_mock_source") else "refreshed_snapshot"
        ),
        "pricing_freshness": compute_pricing_freshness(
            last_refresh, str(active_manifest.get("publication_or_effective_date") or "")
        ),
        "pricing_region": str(active_manifest.get("region") or "UNKNOWN"),
        "pricing_location": str(active_manifest.get("pricing_location") or "UNKNOWN"),
        "pricing_scope": str(active_manifest.get("pricing_scope") or "single_region"),
        "operating_system": "Linux",
        "currency": str(active_manifest.get("currency") or "USD"),
        "known_limitations": warnings
        + ["Point-in-time single-region snapshot (not real-time live or global AWS pricing)."],
    }


def resolve_query_source_provenance(
    local_db: Optional[LocalEC2Database] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return query-level source provenance aligned with the active LocalEC2Database manifest."""
    prov = {k: dict(v) for k, v in get_local_source_provenance().items()}
    db_obj = local_db if local_db is not None else _LOCAL_DB
    raw_man = getattr(db_obj, "active_manifest", None) if db_obj is not None else None
    man = raw_man if isinstance(raw_man, dict) else None
    raw_ds_name = getattr(db_obj, "dataset_name", None) if db_obj is not None else None
    ds_name = (
        raw_ds_name
        if isinstance(raw_ds_name, str) and raw_ds_name
        else "ec2_pricing_refreshed.csv"
    )
    if man is None and db_obj is None:
        act_path, man, _ = resolve_active_pricing_source()
        ds_name = act_path.name
    if isinstance(man, dict):
        prov["ec2_pricing_csv"] = _build_pricing_provenance_from_manifest(
            man,
            dataset_name=ds_name,
            fallback_checksum=prov["ec2_pricing_csv"].get("dataset_version_or_checksum", "UNAVAILABLE"),
        )
    return prov


def _sanitize_dataset_messages(messages: List[str], target_path: Path) -> List[str]:
    """Ensure local filesystem directory paths are never leaked in dataset diagnostics."""
    safe: List[str] = []
    full_str = str(target_path)
    parent_str = str(target_path.parent)
    for msg in messages:
        cleaned = str(msg).replace(full_str, target_path.name).replace(parent_str, "<dataset_dir>")
        safe.append(cleaned)
    return safe


def get_local_data_status(
    csv_path: Optional[Path] = None,
    zip_path: Optional[Path] = None,
    retriever: Optional[LocalDocumentRetriever] = None,
    local_db: Optional[LocalEC2Database] = None,
    active_csv_path: Optional[Path] = None,
    active_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Build structured dataset transparency, freshness, license, and quality telemetry
    for the active EC2 pricing dataset and documentation ZIP without inventing missing dates
    or leaking raw local filesystem paths.
    """
    eval_dir = str(ROOT_DIR / "evaluation")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    from dataset_validator import (  # noqa: E402
        build_local_source_provenance,
        validate_ec2_pricing_csv,
        validate_kb_zip,
    )
    from document_retriever import DEFAULT_KB_ZIP_PATH  # noqa: E402
    from local_db import resolve_active_pricing_source  # noqa: E402

    active_manifest: Optional[Dict[str, Any]] = None
    pricing_fallback_note: Optional[str] = None
    if csv_path is not None:
        eff_csv = csv_path
    elif active_csv_path is not None or active_manifest_path is not None:
        eff_csv, active_manifest, pricing_fallback_note = resolve_active_pricing_source(
            active_csv_path=active_csv_path,
            active_manifest_path=active_manifest_path,
        )
    elif local_db is not None and isinstance(getattr(local_db, "csv_path", None), Path):
        eff_csv = local_db.csv_path
        man_cand = getattr(local_db, "active_manifest", None)
        active_manifest = man_cand if isinstance(man_cand, dict) else None
        fb_cand = getattr(local_db, "fallback_note", None)
        pricing_fallback_note = fb_cand if isinstance(fb_cand, str) else None
    else:
        eff_csv, active_manifest, pricing_fallback_note = resolve_active_pricing_source()
    eff_zip = zip_path or DEFAULT_KB_ZIP_PATH

    prov_map = {k: v.to_dict() for k, v in build_local_source_provenance(eff_csv, eff_zip).items()}
    csv_val = None
    csv_err_override: Optional[List[str]] = None
    if active_manifest is None:
        try:
            csv_val = validate_ec2_pricing_csv(eff_csv)
        except OSError as exc:
            csv_err_override = [f"Unreadable pricing dataset ({type(exc).__name__})."]

    try:
        zip_val = validate_kb_zip(eff_zip)
    except Exception as exc:  # noqa: BLE001
        zip_val = None
        zip_err_override = [f"Unreadable or corrupt documentation archive ({type(exc).__name__})."]
    else:
        zip_err_override = None

    db_obj = local_db
    if db_obj is None and csv_path is None and active_csv_path is None:
        try:
            db_obj = get_local_database()
        except Exception:  # noqa: BLE001
            db_obj = None

    if active_manifest is None and csv_path is None and active_csv_path is None:
        pg_man = getattr(db_obj, "active_manifest", None) if db_obj is not None else None
        if isinstance(pg_man, dict) and pg_man.get("storage_backend") == "POSTGRESQL":
            active_manifest = pg_man
            pricing_fallback_note = None

    ret_obj = retriever
    if ret_obj is None and zip_path is None:
        try:
            ret_obj = get_local_retriever()
        except Exception:  # noqa: BLE001
            ret_obj = None

    csv_prov = prov_map["ec2_pricing_csv"]
    zip_prov = prov_map["ec2_dg_zip"]

    zip_errors = _sanitize_dataset_messages(
        zip_err_override if zip_err_override is not None else list(zip_val.errors),
        eff_zip,
    )
    zip_warnings = _sanitize_dataset_messages(
        list(zip_val.warnings) if zip_val is not None else [],
        eff_zip,
    )
    zip_valid = bool(zip_val is not None and zip_val.is_valid)

    raw_loaded_at = getattr(db_obj, "loaded_at", None) if db_obj is not None else None
    db_loaded_at = (
        raw_loaded_at
        if isinstance(raw_loaded_at, str) and raw_loaded_at
        else ("NOT_LOADED" if db_obj is None else "UNKNOWN")
    )

    if active_manifest is not None:
        q_man = active_manifest.get("quality") or {}
        man_prov = _build_pricing_provenance_from_manifest(
            active_manifest,
            dataset_name=eff_csv.name,
            fallback_checksum=csv_prov["dataset_version_or_checksum"],
        )
        csv_errors = _sanitize_dataset_messages(list(q_man.get("errors") or []), eff_csv)
        csv_warnings = _sanitize_dataset_messages(list(q_man.get("warnings") or []), eff_csv)
        last_refresh = str(active_manifest.get("last_successful_refresh_date") or man_prov["retrieval_timestamp"])
        refresh_label = man_prov["freshness_status"]
        db_backend_label = str(
            active_manifest.get("storage_backend")
            or (getattr(db_obj, "backend", None) if db_obj is not None else None)
            or "LOCAL_SQLITE"
        )
        csv_entry = {
            "source_name": man_prov["source_name"],
            "dataset_role": f"Pricing Database ({db_backend_label})",
            "source_type": refresh_label,
            "is_live_data": False,
            "publisher_owner": man_prov["publisher_owner"],
            "original_url": man_prov["original_url"],
            "pricing_region": man_prov["pricing_region"],
            "pricing_location": man_prov["pricing_location"],
            "pricing_scope": man_prov["pricing_scope"],
            "operating_system": man_prov.get("operating_system", "Linux"),
            "currency": man_prov.get("currency", "USD"),
            "pricing_freshness": man_prov.get("pricing_freshness", "unknown"),
            "license_terms": man_prov["license_terms"],
            "license_evidence": man_prov["license_evidence"],
            "last_successful_refresh_date": last_refresh,
            "publication_or_effective_date": man_prov["publication_or_effective_date"],
            "retrieval_timestamp": man_prov["retrieval_timestamp"],
            "local_import_timestamp": db_loaded_at,
            "dataset_version_or_checksum": man_prov["dataset_version_or_checksum"],
            "available": active_manifest.get("validation_status") in ("VALID", "VALID_WITH_WARNINGS"),
            "schema_status": man_prov["schema_status"],
            "validation_status": man_prov["validation_status"],
            "quality": {
                "record_count": int(active_manifest.get("record_count") or 0),
                "duplicate_instance_names": int(q_man.get("duplicate_count") or 0),
                "missing_reserved_rows": int(q_man.get("missing_reserved_count") or 0),
                "zero_spot_rows": 0,
                "unpopulated_spot_rows": int(q_man.get("unpopulated_spot_count") or 0),
                "excluded_columns": [] if active_manifest.get("spot_pricing_available") else ["linux_spot_minimum_cost_hourly"],
                "errors": csv_errors,
                "warnings": csv_warnings,
            },
            "known_limitations": csv_warnings + ["Point-in-time single-region snapshot (not real-time live queries)."],
        }
        top_refresh_date = last_refresh
        top_refresh_note = (
            f"EC2 pricing refreshed snapshot (region={man_prov['pricing_region']}, "
            f"published={man_prov['publication_or_effective_date']}, fetched={last_refresh}) "
            "from official AWS Price List Bulk API; EC2 documentation remains a static snapshot (not live AWS queries)."
        )
        top_freshness_status = refresh_label
    else:
        csv_errors = _sanitize_dataset_messages(
            csv_err_override if csv_err_override is not None else list(csv_val.errors),
            eff_csv,
        )
        csv_warnings = _sanitize_dataset_messages(
            list(csv_val.warnings) if csv_val is not None else [],
            eff_csv,
        )
        if pricing_fallback_note:
            csv_warnings.append(pricing_fallback_note)
        csv_valid = bool(csv_val is not None and csv_val.is_valid)
        csv_entry = {
            "source_name": csv_prov["source_name"],
            "dataset_role": "Pricing Database (LOCAL_SQLITE)",
            "source_type": "static_snapshot",
            "is_live_data": False,
            "publisher_owner": csv_prov["publisher_owner"],
            "original_url": csv_prov["original_url"],
            "pricing_region": "UNKNOWN",
            "pricing_location": "UNKNOWN",
            "pricing_scope": "unverified_single_snapshot",
            "license_terms": csv_prov["license_terms"],
            "license_evidence": csv_prov["license_evidence"],
            "last_successful_refresh_date": "UNKNOWN",
            "publication_or_effective_date": csv_prov["publication_or_effective_date"],
            "retrieval_timestamp": csv_prov["retrieval_timestamp"],
            "local_import_timestamp": db_loaded_at,
            "dataset_version_or_checksum": csv_prov["dataset_version_or_checksum"],
            "available": csv_valid,
            "schema_status": csv_prov["schema_status"],
            "validation_status": csv_prov["validation_status"],
            "quality": {
                "record_count": csv_val.record_count if csv_val is not None else 0,
                "duplicate_instance_names": (
                    int(csv_val.metadata.get("duplicate_instance_names", 0))
                    if csv_val is not None
                    else 0
                ),
                "zero_spot_rows": (
                    int(csv_val.metadata.get("zero_spot_rows", 0))
                    if csv_val is not None
                    else 0
                ),
                "excluded_columns": ["linux_spot_minimum_cost_hourly"],
                "errors": csv_errors,
                "warnings": csv_warnings,
            },
            "known_limitations": _sanitize_dataset_messages(csv_prov["known_limitations"], eff_csv),
        }
        top_refresh_date = "UNKNOWN"
        top_refresh_note = (
            "Static bundled snapshot; manual refresh pipeline (scripts/refresh_ec2_pricing.py) not yet executed."
        )
        top_freshness_status = "static_snapshot"

    zip_entry = {
        "source_name": zip_prov["source_name"],
        "dataset_role": "EC2 Documentation Archive (Lexical Keyword Index)",
        "source_type": "static_snapshot",
        "is_live_data": False,
        "publisher_owner": zip_prov["publisher_owner"],
        "original_url": zip_prov["original_url"],
        "license_terms": zip_prov["license_terms"],
        "license_evidence": zip_prov["license_evidence"],
        "last_successful_refresh_date": "UNKNOWN",
        "publication_or_effective_date": zip_prov["publication_or_effective_date"],
        "retrieval_timestamp": zip_prov["retrieval_timestamp"],
        "local_import_timestamp": (
            getattr(ret_obj, "loaded_at", "UNKNOWN") if ret_obj is not None else "NOT_LOADED"
        ),
        "dataset_version_or_checksum": zip_prov["dataset_version_or_checksum"],
        "available": zip_valid,
        "schema_status": zip_prov["schema_status"],
        "validation_status": zip_prov["validation_status"],
        "sample_reference_urls": (
            list(getattr(ret_obj, "sample_urls", [])) if ret_obj is not None else []
        ),
        "quality": {
            "record_count": zip_val.record_count if zip_val is not None else 0,
            "unique_url_count": (
                int(zip_val.metadata.get("unique_url_count", 0))
                if zip_val is not None
                else 0
            ),
            "skipped_checkpoints": (
                int(zip_val.metadata.get("skipped_checkpoints", 0))
                if zip_val is not None
                else 0
            ),
            "typo_concent_key_count": (
                int(zip_val.metadata.get("typo_concent_key_count", 0))
                if zip_val is not None
                else 0
            ),
            "malformed_docs_skipped": (
                int(getattr(ret_obj, "malformed_count", 0)) if ret_obj is not None else 0
            ),
            "errors": zip_errors,
            "warnings": zip_warnings,
        },
        "known_limitations": _sanitize_dataset_messages(zip_prov["known_limitations"], eff_zip),
    }

    all_warnings = (
        [f"{csv_entry['source_name']}: {w}" for w in csv_warnings + csv_errors]
        + [f"{zip_entry['source_name']}: {w}" for w in zip_warnings + zip_errors]
    )

    return {
        "execution_mode": "LOCAL",
        "is_live_data": False,
        "freshness_status": top_freshness_status,
        "last_successful_refresh_date": top_refresh_date,
        "refresh_status_note": top_refresh_note,
        "license_summary": (
            "AWS Price List Bulk API + static snapshot (UNKNOWN dataset licenses; repo code MIT-0)"
            if active_manifest is not None
            else "UNKNOWN for bundled datasets (repository code is licensed MIT-0 only)."
        ),
        "datasets": {
            "ec2_pricing_csv": csv_entry,
            "ec2_dg_zip": zip_entry,
        },
        "warnings": all_warnings,
    }


def get_local_retriever() -> LocalDocumentRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        with _SINGLETON_LOCK:
            if _RETRIEVER is None:
                _RETRIEVER = LocalDocumentRetriever()
    return _RETRIEVER


def get_local_database() -> Any:
    global _LOCAL_DB, _PG_EC2_DB_CACHE
    try:
        from auth import get_active_shared_store

        shared = get_active_shared_store()
    except Exception:
        shared = None
    if shared is not None and callable(getattr(shared, "get_active_ec2_pricing_metadata", None)):
        try:
            cached_entry = _PG_EC2_DB_CACHE
            if (
                cached_entry is not None
                and cached_entry[0] == id(shared)
                and not getattr(shared, "_closed", False)
            ):
                return cached_entry[1]
            pg_db = PostgresEC2Database(shared)
            if pg_db.row_count > 0:
                _PG_EC2_DB_CACHE = (id(shared), pg_db)
                return pg_db
        except Exception as exc:
            _PG_EC2_DB_CACHE = None
            logger.warning(
                "PostgreSQL EC2 pricing unavailable (%s); falling back to local SQLite CSV",
                redact_error_details(exc),
            )
    if _LOCAL_DB is None:
        with _SINGLETON_LOCK:
            if _LOCAL_DB is None:
                _LOCAL_DB = LocalEC2Database()
    return _LOCAL_DB


def _build_extractive_answer(
    doc_hits: List[LocalDocumentHit],
    sql_res: Optional[LocalSQLResult],
    exec_summary: Dict[str, Any],
) -> str:
    """Build an honest extractive/evidence-based answer without an LLM."""
    sections: List[str] = [
        "**[Local Extractive Mode — Static Snapshots, No LLM]**"
    ]

    if sql_res is not None:
        if sql_res.execution_status == "success":
            backend_name = getattr(sql_res, "backend", "LOCAL_SQLITE") or "LOCAL_SQLITE"
            reg_code = getattr(sql_res, "pricing_region", "UNKNOWN") or "UNKNOWN"
            loc_name = getattr(sql_res, "pricing_location", "UNKNOWN") or "UNKNOWN"
            ds_name = getattr(sql_res, "dataset_name", "ec2_pricing_762.csv") or "ec2_pricing_762.csv"
            pub_date = getattr(sql_res, "publication_or_effective_date", "UNKNOWN") or "UNKNOWN"
            fetch_ts = getattr(sql_res, "fetch_timestamp", "UNKNOWN") or "UNKNOWN"
            fresh_lbl = getattr(sql_res, "freshness_status", "unknown") or "unknown"
            reg_label = (
                f"Region: `{reg_code}` ({loc_name}) — single-region AWS Bulk snapshot (NOT global/live AWS pricing | "
                f"OS: Linux | Currency: USD | Effective: `{pub_date}` | Fetched: `{fetch_ts}` | Freshness: `{fresh_lbl}`; "
                "Spot pricing excluded without AWS credentials)"
                if reg_code != "UNKNOWN"
                else "static bundled snapshot, NOT live/current AWS pricing | Region: `UNKNOWN` (not global)"
            )
            if sql_res.rows:
                header_label = (
                    f"**Database Facts (`{backend_name}` over `{ds_name}` | {reg_label}, "
                    f"TRUNCATED to {sql_res.returned_row_count} rows — additional matching rows exist):**\n"
                    if sql_res.truncated
                    else f"**Database Facts (`{backend_name}` over `{ds_name}` | {reg_label}):**\n"
                )
                sections.append(
                    header_label
                    + "\n".join(f"- {line}" for line in sql_res.returned_information.splitlines())
                )
            else:
                sections.append(
                    f"**Database Result (`{backend_name}` | {reg_label}):** Query executed successfully and returned 0 matching rows."
                )
        else:
            sections.append(
                f"**Database Status (`{sql_res.execution_status}`):** {sql_res.error_message or sql_res.returned_information}"
            )

    if doc_hits:
        top_score = max(float(getattr(h, "score", 0.0) or 0.0) for h in doc_hits)
        doc_lines: List[str] = []
        seen_topics: set[str] = set()
        for idx, hit in enumerate(doc_hits):
            if idx > 0 and top_score > 0 and float(getattr(hit, "score", 0.0) or 0.0) < top_score * 0.75:
                continue
            clean_topic = " ".join(str(hit.topic or "").split())
            t_key = clean_topic.lower()
            if t_key in seen_topics:
                continue
            seen_topics.add(t_key)
            doc_lines.append(f"- **{clean_topic}:** {hit.excerpt}")
            if len(doc_lines) >= 2:
                break
        sections.append(
            "**Document Excerpts (`ec2_dg.zip`):**\n"
            + "\n".join(doc_lines)
        )
    elif exec_summary["source_execution_details"]["knowledge_base"]["requested"]:
        if exec_summary["source_execution_details"]["knowledge_base"]["returned_empty_result"]:
            sections.append(
                "**Document Retrieval:** Lexical search executed on `ec2_dg.zip` and returned 0 matching documents."
            )

    failed = exec_summary.get("failed_sources") or []
    if failed:
        sections.append(
            f"**Incomplete Evidence Warning:** The following requested source(s) could not provide validated evidence: {', '.join(failed)}."
        )

    if len(sections) == 1:
        sections.append(
            "Insufficient verified local evidence was retrieved to answer this question."
        )

    return "\n\n".join(sections)


def _probe_writable_storage(target: Path) -> bool:
    """
    Perform a safe, bounded, non-destructive writability probe without relying
    solely on os.access() and without modifying or truncating existing data.
    """
    try:
        if not target.parent.is_dir():
            return False
        if target.exists():
            if not target.is_file():
                return False
            with target.open("ab"):
                pass
        probe = target.parent / f".nexaquery_probe_{os.getpid()}_{threading.get_ident()}"
        fd = os.open(str(probe), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.close(fd)
        finally:
            try:
                probe.unlink()
            except OSError:
                pass
        return True
    except (OSError, ValueError):
        return False


def get_local_health_status(
    retriever: Optional[LocalDocumentRetriever] = None,
    local_db: Optional[LocalEC2Database] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Check actual local runtime readiness beyond process HTTP 200.
    Distinguishes process running, request acceptance, and individual source availability.
    """
    if auth_service is not None or is_auth_required():
        svc = auth_service or get_auth_service()
        svc.authorize(auth_token, Permission.DIAGNOSTICS_VIEW)
    kb_available = False
    kb_docs = 0
    try:
        ret = retriever or get_local_retriever()
        kb_docs = len(getattr(ret, "documents", []) or [])
        kb_available = kb_docs > 0
    except Exception:  # noqa: BLE001
        kb_available = False

    db_available = False
    db_rows = 0
    try:
        db = local_db or get_local_database()
        db_rows = int(getattr(db, "row_count", 0) or 0)
        db_available = db_rows > 0 and getattr(db, "_conn", None) is not None
    except Exception:  # noqa: BLE001
        db_available = False

    if kb_available and db_available:
        overall = "ready"
        health_state = "HEALTHY"
    elif kb_available or db_available:
        overall = "degraded"
        health_state = "DEGRADED"
    else:
        overall = "unavailable"
        health_state = "UNAVAILABLE"

    # Non-expensive persistence & auth checks (no raw paths or secrets exposed)
    from auth import AuthError, get_security_mode  # noqa: E402

    try:
        sec_mode = get_security_mode().value
        auth_ok = sec_mode != "cloud_fail_closed"
    except AuthError:
        sec_mode = "invalid"
        auth_ok = False
        if health_state == "HEALTHY":
            health_state = "DEGRADED"

    audit_path = get_audit_log_path()
    audit_storage_writable = _probe_writable_storage(audit_path)
    from observability import get_audit_trail  # noqa: E402

    trail = get_audit_trail()
    pending_audits = trail.pending_audit_count(audit_path)
    unresolved_recovery = trail.unresolved_recovery_count(audit_path)
    audit_ok = audit_storage_writable and pending_audits == 0 and unresolved_recovery == 0

    fb_env = os.environ.get("NEXAQUERY_FEEDBACK_PATH")
    fb_path = Path(fb_env.strip()) if fb_env and fb_env.strip() else (ROOT_DIR / "code" / "streamlit-app" / "feedback_log.jsonl")
    fb_ok = _probe_writable_storage(fb_path)
    if (not auth_ok or not audit_ok or not fb_ok) and health_state == "HEALTHY":
        health_state = "DEGRADED"
        overall = "degraded"

    return {
        "status": overall,
        "health_state": health_state,
        "process_running": True,
        "can_accept_requests": kb_available or db_available,
        "sources": {
            "knowledge_base": {"available": kb_available, "document_count": kb_docs},
            "local_database": {"available": db_available, "row_count": db_rows},
        },
        "checks": {
            "knowledge_base": {"healthy": kb_available, "document_count": kb_docs},
            "local_database": {"healthy": db_available, "row_count": db_rows},
            "feedback_storage": {"healthy": fb_ok},
            "audit_storage": {
                "healthy": audit_ok,
                "writable": audit_storage_writable,
                "pending_audit_count": pending_audits,
                "unresolved_recovery_count": unresolved_recovery,
            },
            "authentication": {"healthy": auth_ok, "security_mode": sec_mode},
            "ai_provider": inspect_local_llm_runtime(probe_localhost=False),
            "data_status": get_local_data_status(retriever=retriever, local_db=local_db),
        },
        "recovery": {
            "pending_audit_count": pending_audits,
            "unresolved_recovery_count": unresolved_recovery,
        },
    }


def reconcile_local_recovery(
    audit_path: Optional[Path] = None,
    feedback_log_path: Optional[Path] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Application-level recovery workflow:
    1. Flush pending audit events without duplication.
    2. Invoke genuine domain-specific feedback and auth recovery verifiers.
    3. Resolve only verified incidents; leave unverified incidents unresolved
    Authorized operator recovery workflow:
    1. Enforce Permission.USER_ADMIN when authentication is active.
    2. Flush pending audit events without duplication.
    3. Invoke genuine domain-specific feedback and auth recovery verifiers.
    4. Resolve only verified incidents; leave unverified incidents unresolved
       so health remains DEGRADED with safe diagnostics.
    """
    import importlib.util

    from auth import get_auth_service, is_auth_required  # noqa: E402
    from auth import Permission, get_auth_service, is_auth_required  # noqa: E402
    from observability import get_audit_log_path, get_audit_trail  # noqa: E402

    svc = auth_service
    if svc is not None or is_auth_required():
        svc = svc or get_auth_service()
        svc.authorize(auth_token, Permission.USER_ADMIN)

    target_audit = audit_path or get_audit_log_path()
    fb_env = os.environ.get("NEXAQUERY_FEEDBACK_PATH")
    target_fb = feedback_log_path or (
        Path(fb_env.strip())
        if fb_env and fb_env.strip()
        else (ROOT_DIR / "code" / "streamlit-app" / "feedback_log.jsonl")
    )

    fb_mod = sys.modules.get("nexaquery_feedback_recovery")
    if fb_mod is None:
        fb_file = ROOT_DIR / "code" / "streamlit-app" / "feedback.py"
        spec = importlib.util.spec_from_file_location("nexaquery_feedback_recovery", fb_file)
        if spec is None or spec.loader is None:
            raise RuntimeError("Unable to load feedback recovery verifier.")
        fb_mod = importlib.util.module_from_spec(spec)
        sys.modules["nexaquery_feedback_recovery"] = fb_mod
        spec.loader.exec_module(fb_mod)

    trail = get_audit_trail()
    flushed = trail.flush_pending_events(target_audit)

    svc = auth_service
    if svc is None and is_auth_required():
        try:
            svc = get_auth_service()
        except Exception:  # noqa: BLE001
            svc = None

    fb_verifier = lambda inc: fb_mod.verify_feedback_recovery_incident(inc, log_path=target_fb)
    auth_verifier = (lambda inc: svc.verify_auth_recovery_incident(inc)) if svc is not None else None

    res = trail.resolve_recovery_incidents(
        audit_path=target_audit,
        feedback_verifier=fb_verifier,
        auth_verifier=auth_verifier,
    )
    health_state = "DEGRADED" if (res["remaining_unresolved"] > 0 or trail.pending_audit_count(target_audit) > 0) else "HEALTHY"
    return {
        "flushed_pending": flushed,
        "resolved_ids": res["resolved_ids"],
        "unresolved_ids": res["unresolved_ids"],
        "remaining_unresolved": res["remaining_unresolved"],
        "health_state": health_state,
    }


_FOLLOWUP_INSTANCE_RE = re.compile(r"\b([a-z]\d+[a-z]*\.(?:nano|micro|small|medium|large|xlarge|\d+xlarge|metal))\b", re.IGNORECASE)
_FOLLOWUP_PRONOUN_RE = re.compile(r"\b(it|its|that|this|same|former|previous)\b", re.IGNORECASE)


def _enrich_query_with_history(
    query: str,
    conversation_history: Optional[List[Dict[str, str]]],
) -> str:
    """Resolve short follow-up queries using recent conversation turns without inventing entities."""
    cleaned = (query or "").strip()
    if not cleaned or not conversation_history:
        return cleaned
    if _FOLLOWUP_INSTANCE_RE.search(cleaned):
        return cleaned
    if len(cleaned.split()) > 12 or not _FOLLOWUP_PRONOUN_RE.search(cleaned):
        return cleaned
    for turn in reversed(conversation_history[-6:]):
        content = str(turn.get("content") or "")
        m = _FOLLOWUP_INSTANCE_RE.search(content)
        if m:
            return f"{cleaned} ({m.group(1)})"
    return cleaned


def process_local_query(
    query: str,
    session_id: str = "local-session",
    clarification_state: Optional[Dict[str, Any]] = None,
    retriever: Optional[LocalDocumentRetriever] = None,
    local_db: Optional[LocalEC2Database] = None,
    correlation_id: Optional[str] = None,
    auth_token: Optional[str] = None,
    auth_service: Optional[Any] = None,
    llm_provider: Optional[LocalLLMProvider] = None,
    nli_verifier: Optional[Any] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    workspace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    workspace_store: Optional[Any] = None,
    workspace_db_conn_id: Optional[str] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    temperature_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute a user question end-to-end using genuine local adapters."""
    if auth_service is not None or is_auth_required():
        svc = auth_service or get_auth_service()
        auth_sess = svc.authorize(auth_token, Permission.QUERY_SUBMIT)
        svc.authorize(auth_token, Permission.DATA_ACCESS)
        session_id = f"{auth_sess.username}:{auth_sess.session_id[:12]}"
        if not user_id:
            user_id = auth_sess.username

    t0 = time.monotonic()
    with correlation_scope(correlation_id) as req_id:
        metrics = get_metrics_registry()
        metrics.increment("requests_total")
        return _process_local_query_scoped(
            query=query,
            session_id=session_id,
            clarification_state=clarification_state,
            retriever=retriever,
            local_db=local_db,
            req_id=req_id,
            t0=t0,
            llm_provider=llm_provider,
            nli_verifier=nli_verifier,
            conversation_history=conversation_history,
            workspace_id=workspace_id,
            user_id=user_id,
            workspace_store=workspace_store,
            workspace_db_conn_id=workspace_db_conn_id,
            provider_override=provider_override,
            model_override=model_override,
            temperature_override=temperature_override,
        )


def _process_local_query_scoped(
    query: str,
    session_id: str,
    clarification_state: Optional[Dict[str, Any]],
    retriever: Optional[LocalDocumentRetriever],
    local_db: Optional[LocalEC2Database],
    req_id: str,
    t0: float,
    llm_provider: Optional[LocalLLMProvider] = None,
    nli_verifier: Optional[Any] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    workspace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    workspace_store: Optional[Any] = None,
    workspace_db_conn_id: Optional[str] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    temperature_override: Optional[float] = None,
) -> Dict[str, Any]:
    metrics = get_metrics_registry()
    def _early_diagnostics(stage_timings: Optional[Dict[str, float]] = None) -> tuple[float, Dict[str, Any]]:
        dur_ms = round((time.monotonic() - t0) * 1000.0, 3)
        metrics.record_timing("request_duration_ms", dur_ms)
        return dur_ms, {
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "stage_timings_ms": stage_timings or {},
            "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
            "failed_sources": [],
            "timeout_count": 0,
            "retry_count": 0,
            "resource_limit_failures": 0,
        }

    cleaned_query, query_err = validate_user_query(query, session_id=session_id)
    if query_err is not None or cleaned_query is None:
        is_empty = query_err == "Please enter a non-empty question."
        dur_ms, early_diag = _early_diagnostics()
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": query_err or "Invalid request.",
            "source": "",
            "evidence": [],
            "route": {"route": RouteOutcome.CLARIFICATION.value} if is_empty else None,
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "source_execution_details": {
                    "knowledge_base": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                    "athena_sql": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                },
                "failed_sources": [],
            },
            "clarification_state": clarification_state if is_empty else None,
        }
    query = cleaned_query

    validated_state, state_err = validate_clarification_state(clarification_state)
    if state_err is not None:
        dur_ms, early_diag = _early_diagnostics()
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": f"Invalid clarification state rejected: {state_err}",
            "source": "",
            "evidence": [],
            "route": None,
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "failed_sources": [],
            },
            "clarification_state": None,
        }

    effective_input = _enrich_query_with_history(query, conversation_history)
    t_route0 = time.monotonic()
    decision = classify_query(effective_input, session_context=validated_state)
    routing_ms = round((time.monotonic() - t_route0) * 1000.0, 3)
    metrics.record_timing("routing_duration_ms", routing_ms)

    # Check if workspace-scoped documents or DB connection can answer a non-destructive query
    # that falls outside the built-in EC2 domain.
    ws_doc_hits: List[Dict[str, Any]] = []
    ws_enabled = bool(workspace_store and workspace_id and user_id)
    is_security_reject = "read-only" in (decision.reason or "").lower() or "destructive" in (decision.reason or "").lower()
    if ws_enabled and WorkspaceDocumentManager is not None and not is_security_reject:
        try:
            ws_doc_hits = WorkspaceDocumentManager(workspace_store).search_workspace_documents(
                user_id, workspace_id, effective_input, top_k=3
            )
        except Exception:
            ws_doc_hits = []

    if decision.route in {RouteOutcome.UNSUPPORTED.value, RouteOutcome.GENERAL_CHAT.value} and not is_security_reject:
        has_db_intent = False
        if workspace_db_conn_id:
            q_l = effective_input.lower()
            db_cues = ("select ", "count", "how many", "average", "avg", "sum", "min", "max", "rows", "table", "list ", "show ", "cheapest", "highest", "lowest", "database")
            has_db_intent = any(cue in q_l for cue in db_cues)
            if not has_db_intent and ws_enabled and workspace_store is not None:
                try:
                    c_meta = next(
                        (c for c in workspace_store.list_db_connections(user_id, workspace_id) if c["conn_id"] == workspace_db_conn_id),
                        None,
                    )
                    if c_meta:
                        has_db_intent = any(t.lower() in q_l for t in (c_meta.get("allowed_tables") or []))
                except Exception:
                    has_db_intent = False
        if ws_doc_hits and has_db_intent:
            decision.route = RouteOutcome.HYBRID.value
            decision.requested_sources = ["knowledge_base", "athena_sql"]
            decision.reason = "Matched uploaded workspace documents and selected workspace database."
        elif has_db_intent:
            decision.route = RouteOutcome.DATABASE.value
            decision.requested_sources = ["athena_sql"]
            decision.reason = "Workspace database query matched selected connection."
        elif ws_doc_hits:
            decision.route = RouteOutcome.DOCUMENT.value
            decision.requested_sources = ["knowledge_base"]
            decision.reason = "Matched uploaded workspace documents."

    if decision.route == RouteOutcome.CLARIFICATION.value:
        new_clar = build_clarification_state(decision, query, existing_state=validated_state)
        dur_ms, early_diag = _early_diagnostics({"routing_duration_ms": routing_ms})
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": decision.clarification_question or "Could you please clarify your question?",
            "source": "",
            "evidence": [],
            "route": decision.to_dict(),
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "source_execution_details": {
                    "knowledge_base": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                    "athena_sql": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                },
                "failed_sources": [],
            },
            "clarification_state": new_clar,
        }

    if decision.route == RouteOutcome.UNSUPPORTED.value:
        dur_ms, early_diag = _early_diagnostics({"routing_duration_ms": routing_ms})
        return {
            "execution_mode": "LOCAL",
            "answer_mode": "extractive_local_evidence",
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": early_diag,
            "answer": (
                "I cannot answer that request with the currently configured local data sources. "
                f"Reason: {decision.reason}"
            ),
            "source": "",
            "evidence": [],
            "route": decision.to_dict(),
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "source_execution_details": {
                    "knowledge_base": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                    "athena_sql": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                },
                "failed_sources": [],
            },
            "clarification_state": None,
        }

    if decision.route == RouteOutcome.GENERAL_CHAT.value:
        chat_res = generate_general_chat_answer(
            query=query.strip(),
            conversation_history=conversation_history,
            provider=llm_provider,
            provider_override=provider_override,
            model_override=model_override,
            temperature=float(temperature_override if temperature_override is not None else 0.3),
        )
        dur_ms, chat_diag = _early_diagnostics({"routing_duration_ms": routing_ms})
        ai_prov = chat_res["ai_provider"]
        inf_ok = bool(ai_prov.get("inference_executed"))
        return {
            "execution_mode": "LOCAL",
            "answer_mode": chat_res["answer_mode"],
            "correlation_id": req_id,
            "duration_ms": dur_ms,
            "diagnostics": chat_diag,
            "answer": chat_res["answer"],
            "source": f"{ai_prov.get('active_provider')}:{ai_prov.get('model')}" if inf_ok and ai_prov.get("model") else "",
            "evidence": [],
            "route": decision.to_dict(),
            "ai_provider": ai_prov,
            "grounding": {
                "overall_status": "GENERAL_CHAT_LLM" if inf_ok else "MODEL_UNAVAILABLE",
                "verification": {
                    "verdict": "CONVERSATIONAL_LLM" if inf_ok else "MODEL_UNAVAILABLE",
                    "citation_valid": True,
                    "total_claims": 0,
                    "supported_claims": 0,
                    "unsupported_claims": 0,
                    "contradictory_claims": 0,
                    "semantic_verification_performed": False,
                    "note": "Direct conversational response from configured LLM; no local KB or SQL sources invoked.",
                },
            },
            "execution_summary": {
                "requested_sources": [],
                "invoked_sources": [],
                "returned_sources": [],
                "source_statuses": {"knowledge_base": "not_requested", "athena_sql": "not_requested"},
                "source_execution_details": {
                    "knowledge_base": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                    "athena_sql": {
                        "requested": False, "invocation_attempted": False,
                        "executed_successfully": False, "returned_usable_evidence": False,
                        "failed": False, "returned_empty_result": False,
                    },
                },
                "failed_sources": [],
            },
            "approved_examples": [],
            "approved_examples_diagnostics": {
                "status": "not_requested",
                "storage_available": True,
                "eligible_count": 0,
                "rejected_count": 0,
                "matched_count": 0,
                "reason": "Not requested for general conversational queries.",
                "retrieved": [],
            },
            "clarification_state": None,
        }

    effective_query = decision.routing_metadata.get("merged_query") or effective_input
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
    approved_examples_diagnostics = {
        **ae_diag,
        "retrieved": approved_provenance,
    }
    kb_requested = "knowledge_base" in decision.requested_sources
    sql_requested = "athena_sql" in decision.requested_sources

    now_ts = datetime.now(timezone.utc).isoformat()
    evidence_items: List[EvidenceItem] = []
    timeout_count = 0
    resource_limit_failures = 0

    # 1. Local Document Retrieval
    doc_hits: List[LocalDocumentHit] = []
    kb_invoked = False
    kb_failed = False
    kb_empty = False
    if kb_requested:
        kb_invoked = True
        t_kb0 = time.monotonic()
        try:
            if ws_doc_hits:
                for idx, w_hit in enumerate(ws_doc_hits, start=1):
                    hit_obj = LocalDocumentHit(
                        document_id=w_hit["id"],
                        topic=w_hit["title"],
                        url=w_hit["url"],
                        text=w_hit["text"],
                        excerpt=w_hit["snippet"],
                        score=float(w_hit["score"]),
                        source_type="workspace_upload",
                        freshness_status=FreshnessStatus.CURRENT.value,
                        license="Workspace Upload",
                        capture_date=now_ts,
                        retrieval_method="workspace_bm25",
                    )
                    doc_hits.append(hit_obj)
                    evidence_items.append(
                        EvidenceItem(
                            evidence_id=w_hit["id"],
                            evidence_type=EvidenceType.DOCUMENT.value,
                            source_name=w_hit["title"],
                            source_url=w_hit["url"],
                            document_id=w_hit["doc_id"],
                            content=w_hit["snippet"],
                            retrieved_at=now_ts,
                            freshness_status=FreshnessStatus.CURRENT.value,
                            validation_status=ValidationStatus.VALID.value,
                            validation_notes="Workspace uploaded document chunk.",
                            source_type="workspace_upload",
                        )
                    )
            if len(doc_hits) < 3:
                ec2_hits = (retriever or get_local_retriever()).retrieve(effective_query, top_k=3)
                for idx, hit in enumerate(ec2_hits, start=1):
                    doc_hits.append(hit)
                    evidence_items.append(
                        EvidenceItem(
                            evidence_id=f"local-doc-{idx}",
                            evidence_type=EvidenceType.DOCUMENT.value,
                            source_name=hit.topic,
                            source_url=hit.url,
                            document_id=hit.document_id,
                            content=hit.excerpt,
                            retrieved_at=now_ts,
                            freshness_status=FreshnessStatus.UNKNOWN.value,
                            validation_status=ValidationStatus.VALID.value,
                            validation_notes="Lexical retrieval from static ec2_dg.zip (license/capture: UNKNOWN).",
                            source_type="static_snapshot",
                        )
                    )
            if not doc_hits:
                kb_empty = True
        except TimeoutError:
            kb_failed = True
            timeout_count += 1
            resource_limit_failures += 1
            metrics.increment("timeout_count")
            metrics.increment("resource_limit_violations")
            logger.warning(
                "Local document retrieval timed out",
                extra={"correlation_id": req_id, "error_code": "KB_TIMEOUT"},
            )
            evidence_items.append(
                EvidenceItem(
                    evidence_id="local-doc-err",
                    evidence_type=EvidenceType.DOCUMENT.value,
                    source_name="LocalDocumentRetriever",
                    content="Local document retrieval exceeded time budget.",
                    retrieved_at=now_ts,
                    freshness_status=FreshnessStatus.UNKNOWN.value,
                    validation_status=ValidationStatus.INVALID.value,
                    validation_notes="Local document retrieval exceeded time budget.",
                    source_type="static_snapshot",
                )
            )
        except Exception as exc:  # noqa: BLE001
            kb_failed = True
            logger.warning(
                "Local document retrieval failed: %s",
                redact_error_details(exc),
                extra={"correlation_id": req_id, "error_code": "KB_ERROR"},
            )
            evidence_items.append(
                EvidenceItem(
                    evidence_id="local-doc-err",
                    evidence_type=EvidenceType.DOCUMENT.value,
                    source_name="LocalDocumentRetriever",
                    content="Local document retrieval failed due to an internal error.",
                    retrieved_at=now_ts,
                    freshness_status=FreshnessStatus.UNKNOWN.value,
                    validation_status=ValidationStatus.INVALID.value,
                    validation_notes="Local document retrieval failed due to an internal error.",
                    source_type="static_snapshot",
                )
            )

    # 2. Local Guarded SQLite Execution
    sql_res: Optional[LocalSQLResult] = None
    sql_invoked = False
    sql_failed = False
    sql_empty = False
    sql_usable = False
    sql_ms: Optional[float] = None
    if sql_requested and ws_enabled and workspace_db_conn_id and WorkspaceDatabaseManager is not None:
        sql_invoked = True
        t_sql0 = time.monotonic()
        try:
            ws_db_res = WorkspaceDatabaseManager(workspace_store).query_connection(
                user_id, workspace_id, workspace_db_conn_id, question=effective_query
            )
            if ws_db_res.get("ok"):
                rows = ws_db_res.get("rows") or []
                summary_text = "; ".join(
                    ", ".join(f"{k}={v}" for k, v in r.items()) for r in rows[:5]
                ) or "Executed SQL query returned zero matching rows."
                sql_res = LocalSQLResult(
                    execution_status="success",
                    sql_query=ws_db_res.get("sql", ""),
                    rows=rows,
                    returned_information=summary_text,
                    returned_row_count=len(rows),
                    pricing_region="WORKSPACE_DB",
                    pricing_location=ws_db_res.get("connection_name", "Workspace DB"),
                    dataset_name=ws_db_res.get("connection_name", "Workspace DB"),
                )
                sql_empty = len(rows) == 0
                sql_usable = len(rows) > 0
                if sql_usable:
                    evidence_items.append(
                        EvidenceItem(
                            evidence_id="local-sql-1",
                            evidence_type=EvidenceType.DATABASE.value,
                            source_name=ws_db_res.get("connection_name", "Workspace DB"),
                            sql_query_reference=ws_db_res.get("sql", ""),
                            content=summary_text,
                            retrieved_at=now_ts,
                            freshness_status=FreshnessStatus.CURRENT.value,
                            validation_status=ValidationStatus.VALID.value,
                            validation_notes=ws_db_res.get("provenance", "Workspace read-only DB"),
                            source_type="workspace_db",
                        )
                    )
            else:
                sql_failed = True
                sql_res = LocalSQLResult(
                    execution_status="failed",
                    error_code="WORKSPACE_DB_REJECTED" if ws_db_res.get("blocked") else "WORKSPACE_DB_ERROR",
                    error_message=ws_db_res.get("error", "Workspace database query failed."),
                    returned_information=ws_db_res.get("error", "Workspace database query failed."),
                )
        finally:
            sql_ms = round((time.monotonic() - t_sql0) * 1000.0, 3)
            metrics.record_timing("sql_duration_ms", sql_ms)
    elif sql_requested:
        candidate_sql = generate_local_sql(effective_query)
        if candidate_sql is None:
            for m in approved_matches:
                if m.get("sql_query"):
                    applicable, _app_reason = is_approved_sql_applicable(effective_query, m)
                    if not applicable:
                        continue
                    ok_sql, norm_sql, _err = validate_approved_sql(m["sql_query"])
                    if ok_sql and norm_sql:
                        candidate_sql = norm_sql
                        break
        if candidate_sql is None:
            sql_failed = True
            sql_res = LocalSQLResult(
                execution_status="failed",
                error_code="UNSUPPORTED_LOCAL_SQL_PATTERN",
                error_message="Could not map question to a verified local SQLite query.",
                returned_information="No verified local SQL pattern matched.",
            )
        else:
            sql_invoked = True
            t_sql0 = time.monotonic()
            active_db = local_db or get_local_database()
            try:
                sql_res = active_db.execute_sql(candidate_sql)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Local database unavailable: %s",
                    redact_error_details(exc),
                    extra={"correlation_id": req_id, "error_code": "LOCAL_DB_UNAVAILABLE"},
                )
                sql_res = LocalSQLResult(
                    execution_status="failed",
                    error_code="LOCAL_DB_UNAVAILABLE",
                    error_message="Local database is currently unavailable.",
                    returned_information="LOCAL_SQLITE is currently unavailable.",
                )
            finally:
                sql_ms = round((time.monotonic() - t_sql0) * 1000.0, 3)
                metrics.record_timing("sql_duration_ms", sql_ms)
            if sql_res.error_code == "ATHENA_TIMEOUT":
                timeout_count += 1
                resource_limit_failures += 1
            if sql_res.execution_status == "success":
                sql_empty = len(sql_res.rows) == 0
                sql_usable = len(sql_res.rows) > 0
                if sql_usable:
                    reg_code = getattr(sql_res, "pricing_region", "UNKNOWN") or "UNKNOWN"
                    ds_name = getattr(sql_res, "dataset_name", "ec2_pricing_762.csv") or "ec2_pricing_762.csv"
                    sql_content = sql_res.returned_information
                    if reg_code != "UNKNOWN":
                        sql_content = f"{sql_content} (region={reg_code})"
                    active_man = getattr(active_db, "active_manifest", None)
                    ev_pub_at = (
                        active_man.get("publication_or_effective_date")
                        if isinstance(active_man, dict)
                        else None
                    )
                    ev_src_urls = (
                        active_man.get("source_urls")
                        if isinstance(active_man, dict) and isinstance(active_man.get("source_urls"), dict)
                        else {}
                    )
                    ev_freshness = (
                        evaluate_freshness(
                            ev_pub_at,
                            retrieved_at=active_man.get("fetch_timestamp") or now_ts,
                            source_type="static_snapshot",
                        )
                        if isinstance(active_man, dict)
                        else FreshnessStatus.UNKNOWN.value
                    )
                    sql_backend_label = getattr(sql_res, "backend", "LOCAL_SQLITE") or "LOCAL_SQLITE"
                    evidence_items.append(
                        EvidenceItem(
                            evidence_id="local-sql-1",
                            evidence_type=EvidenceType.DATABASE.value,
                            source_name=sql_backend_label,
                            publisher=(
                                str(active_man.get("source_publisher"))
                                if isinstance(active_man, dict) and active_man.get("source_publisher")
                                else None
                            ),
                            source_url=ev_src_urls.get("offer_json"),
                            source_version=(
                                str(active_man.get("offer_version"))
                                if isinstance(active_man, dict) and active_man.get("offer_version")
                                else None
                            ),
                            published_at=ev_pub_at,
                            dataset_id=ds_name,
                            sql_query_reference=sql_res.sql_query,
                            content=sql_content,
                            retrieved_at=(
                                str(active_man.get("fetch_timestamp") or now_ts)
                                if isinstance(active_man, dict)
                                else now_ts
                            ),
                            freshness_status=ev_freshness,
                            validation_status=ValidationStatus.VALID.value,
                            validation_notes=(
                                f"Executed on {sql_backend_label} over {ds_name} (Region: {reg_code}; "
                                f"Spot column excluded; result truncated to {sql_res.returned_row_count} rows, additional rows exist)."
                                if sql_res.truncated
                                else f"Executed on {sql_backend_label} over {ds_name} (Region: {reg_code}; Spot column excluded)."
                            ),
                            source_type="postgres_pricing_snapshot" if sql_backend_label == "POSTGRESQL" else "static_snapshot",
                        )
                    )
            else:
                sql_failed = True
                sql_backend_label = getattr(sql_res, "backend", "LOCAL_SQLITE") or "LOCAL_SQLITE"
                evidence_items.append(
                    EvidenceItem(
                        evidence_id="local-sql-err",
                        evidence_type=EvidenceType.DATABASE.value,
                        source_name=sql_backend_label,
                        dataset_id="ec2_pricing_762.csv",
                        sql_query_reference=sql_res.sql_query,
                        content=sql_res.returned_information,
                        retrieved_at=now_ts,
                        freshness_status=FreshnessStatus.UNKNOWN.value,
                        validation_status=ValidationStatus.INVALID.value,
                        validation_notes=sql_res.error_message,
                        source_type="static_snapshot",
                    )
                )

    if kb_requested:
        # t_kb0 already captured above
        pass
    kb_ms: Optional[float] = None
    kb_usable = len(doc_hits) > 0
    if kb_invoked:
        kb_ms = round((time.monotonic() - t_kb0) * 1000.0, 3)
        metrics.record_timing("retrieval_duration_ms", kb_ms)
    source_statuses = {
        "knowledge_base": (
            "not_requested"
            if not kb_requested
            else ("failed" if kb_failed else "complete")
        ),
        "athena_sql": (
            "not_requested"
            if not sql_requested
            else ("failed" if sql_failed else "complete")
        ),
    }
    failed_sources = [
        src for src in decision.requested_sources if source_statuses.get(src) == "failed"
    ]
    exec_summary = {
        "requested_sources": list(decision.requested_sources),
        "invoked_sources": [
            s
            for s, flag in (("knowledge_base", kb_invoked), ("athena_sql", sql_invoked))
            if flag
        ],
        "returned_sources": [
            s
            for s, flag in (
                ("knowledge_base", kb_requested and not kb_failed),
                ("athena_sql", sql_requested and not sql_failed),
            )
            if flag
        ],
        "source_statuses": source_statuses,
        "source_execution_details": {
            "knowledge_base": {
                "requested": kb_requested,
                "invocation_attempted": kb_invoked,
                "executed_successfully": kb_requested and not kb_failed,
                "returned_usable_evidence": kb_usable,
                "failed": kb_failed,
                "returned_empty_result": kb_empty,
            },
            "athena_sql": {
                "requested": sql_requested,
                "invocation_attempted": sql_invoked,
                "executed_successfully": sql_requested and not sql_failed,
                "returned_usable_evidence": sql_usable,
                "failed": sql_failed,
                "returned_empty_result": sql_empty,
                "truncated": bool(sql_res.truncated) if sql_res is not None else False,
                "returned_row_count": sql_res.returned_row_count if sql_res is not None else 0,
            },
        },
        "failed_sources": failed_sources,
    }
    execution_contract = derive_hybrid_execution_status(
        route=decision.route,
        kb_requested=kb_requested,
        kb_invoked=kb_invoked,
        kb_failed=kb_failed,
        kb_usable=kb_usable,
        sql_requested=sql_requested,
        sql_invoked=sql_invoked,
        sql_res=sql_res,
        document_evidence_count=len(doc_hits),
    )
    exec_summary.update(execution_contract)

    legacy_source = format_legacy_source_string(evidence_items)
    t_fus0 = time.monotonic()
    fusion_report = fuse_evidence(evidence_items)
    fusion_ms = round((time.monotonic() - t_fus0) * 1000.0, 3)
    metrics.record_timing("fusion_duration_ms", fusion_ms)

    gen_bundle = generate_grounded_local_answer(
        query=effective_query,
        route=decision.route,
        doc_hits=doc_hits,
        sql_res=sql_res,
        evidence_items=evidence_items,
        fusion_report=fusion_report,
        exec_summary=exec_summary,
        extractive_builder_fn=_build_extractive_answer,
        approved_examples=approved_matches,
        provider=llm_provider,
        nli_verifier=nli_verifier,
        provider_override=provider_override,
        model_override=model_override,
        conversation_history=conversation_history,
    )
    raw_answer = gen_bundle["answer"]
    answer_mode = gen_bundle["answer_mode"]
    grounded = gen_bundle["grounded"]
    refs_ok = gen_bundle["references_verified"]
    bad_refs = gen_bundle["invalid_refs"]
    verification_report = gen_bundle["verification"]
    ai_provider_info = gen_bundle["ai_provider"]

    if (
        decision.route == RouteOutcome.HYBRID.value
        and exec_summary.get("overall_execution_status") != "BOTH_EXECUTED"
    ):
        if isinstance(verification_report, dict):
            verification_report = dict(verification_report)
            verification_report["verdict"] = "INSUFFICIENT_EVIDENCE"
            verification_report["execution_integrity_failed"] = True
            verification_report["execution_integrity_reason"] = (
                "HYBRID verification requires both document retrieval and database execution."
            )
        ai_provider_info = dict(ai_provider_info)
        ai_provider_info["verification_passed"] = False
        ai_provider_info["verification_rejected"] = True
        existing_rejections = ai_provider_info.get("rejection_reasons")
        rejection_reasons = (
            list(existing_rejections)
            if isinstance(existing_rejections, list)
            else []
        )
        rejection_reasons.append(
            "HYBRID verification rejected because both required branches were not executed successfully."
        )
        ai_provider_info["rejection_reasons"] = rejection_reasons

    duration_ms = round((time.monotonic() - t0) * 1000.0, 3)
    metrics.record_timing("request_duration_ms", duration_ms)
    if decision.route == RouteOutcome.HYBRID.value:
        metrics.record_timing("hybrid_duration_ms", duration_ms)
    if failed_sources:
        metrics.increment("failed_source_count", len(failed_sources))
        if len(failed_sources) < len(decision.requested_sources):
            metrics.increment("partial_response_count")

    stage_timings: Dict[str, float] = {
        "routing_duration_ms": routing_ms,
        "fusion_duration_ms": fusion_ms,
    }
    if kb_ms is not None:
        stage_timings["retrieval_duration_ms"] = kb_ms
    if sql_ms is not None:
        stage_timings["sql_duration_ms"] = sql_ms

    diagnostics = {
        "correlation_id": req_id,
        "duration_ms": duration_ms,
        "stage_timings_ms": stage_timings,
        "source_statuses": source_statuses,
        "failed_sources": failed_sources,
        "timeout_count": timeout_count,
        "retry_count": 0,
        "resource_limit_failures": resource_limit_failures,
        "approved_examples_used": approved_provenance,
        "approved_examples_diagnostics": approved_examples_diagnostics,
        "ai_provider": ai_provider_info,
    }
    logger.info(
        "local_query_completed",
        extra={
            "event": "local_query_completed",
            "correlation_id": req_id,
            "route": decision.route,
            **diagnostics,
        },
    )

    active_pricing_region = (
        getattr(sql_res, "pricing_region", "UNKNOWN")
        if sql_res is not None
        else getattr(local_db, "pricing_region", "UNKNOWN")
        if local_db is not None
        else "UNKNOWN"
    )
    active_pricing_location = (
        getattr(sql_res, "pricing_location", "UNKNOWN")
        if sql_res is not None
        else getattr(local_db, "pricing_location", "UNKNOWN")
        if local_db is not None
        else "UNKNOWN"
    )

    resolved_sql_backend = (
        (getattr(sql_res, "backend", None) or "LOCAL_SQLITE")
        if sql_requested
        else None
    )
    # Build complete Mission 19 execution metadata contract alongside legacy keys.
    _nc_plan_dict: Dict[str, Any] = {}
    try:
        code_dir = str(ROOT_DIR / "code")
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        from nexacore.database_query_planner import plan_database_query  # noqa: E402
        from nexacore.query_interpreter import QueryInterpreter  # noqa: E402

        _nc_interp = QueryInterpreter().interpret(query)
        _nc_domains = _nc_interp.domains
        _nc_primary_domain = _nc_interp.primary_domain
        if sql_requested:
            _nc_plan = plan_database_query(effective_query)
            if _nc_plan is not None:
                _nc_plan_dict = _nc_plan.to_dict()
            if sql_res is not None and getattr(sql_res, "sql_query", ""):
                _nc_plan_dict["compiled_sql"] = sql_res.sql_query
    except Exception:  # noqa: BLE001
        _nc_domains = []
        _nc_primary_domain = "unknown"

    _legacy_overall = str(exec_summary.get("overall_execution_status") or "NOT_REQUIRED")
    if _legacy_overall == "DOCUMENT_RETRIEVED":
        _m19_exec_status = "DOCUMENT_ONLY_EXECUTED"
    elif _legacy_overall == "DATABASE_EXECUTED":
        _m19_exec_status = "DATABASE_ONLY_EXECUTED"
    else:
        _m19_exec_status = _legacy_overall

    _doc_ev = [item.to_dict() for item in evidence_items if item.evidence_type == EvidenceType.DOCUMENT.value]
    _db_ev = [item.to_dict() for item in evidence_items if item.evidence_type == EvidenceType.DATABASE.value]
    _m19_verdict = (
        str(verification_report.get("verdict"))
        if isinstance(verification_report, dict) and verification_report.get("verdict")
        else ("INSUFFICIENT_EVIDENCE" if _m19_exec_status in {"PARTIAL", "FAILED"} else "VERIFIED")
    )
    exec_summary.update(
        {
            "requested_route": decision.route,
            "actual_route": decision.route,
            "document_required": kb_requested,
            "database_required": sql_requested,
            "database_query_status": exec_summary.get("sql_execution_status", "NOT_REQUESTED"),
            "generated_sql_or_query_plan": _nc_plan_dict,
            "execution_status": _m19_exec_status,
            "answer_verification_verdict": _m19_verdict,
            "final_answer_source": str(ai_provider_info.get("final_answer_source") or answer_mode),
            "primary_domain": _nc_primary_domain,
            "domains": _nc_domains,
            "document_evidence_count": len(_doc_ev),
            "database_evidence_count": len(_db_ev),
        }
    )

    resolved_prov_db = local_db if local_db is not None else (active_db if sql_invoked else None)
    return {
        "execution_mode": "LOCAL",
        "answer_mode": answer_mode,
        "ai_provider": ai_provider_info,
        "sql_backend": resolved_sql_backend,
        "pricing_region": active_pricing_region,
        "pricing_location": active_pricing_location,
        "correlation_id": req_id,
        "duration_ms": duration_ms,
        "diagnostics": diagnostics,
        "source_provenance": resolve_query_source_provenance(resolved_prov_db),
        "answer": raw_answer,
        "source": legacy_source,
        "evidence": [item.to_dict() for item in evidence_items],
        "document_evidence": _doc_ev,
        "database_evidence": _db_ev,
        "route": decision.to_dict(),
        "execution_summary": exec_summary,
        "fusion": fusion_report.to_dict(),
        "approved_examples": approved_provenance,
        "approved_examples_diagnostics": approved_examples_diagnostics,
        "grounding": {
            **grounded.to_dict(),
            "references_verified": refs_ok,
            "invalid_refs": bad_refs,
            "verification": verification_report,
        },
        "clarification_state": None,
    }

