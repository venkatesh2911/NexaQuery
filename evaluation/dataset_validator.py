"""
Dataset quality and provenance validator for NexaQuery Verify (Task 03).

Validates the bundled static datasets:
  - assets/data_query_data_source/ec2_pricing/ec2_pricing_762.csv
  - assets/knowledgebase_data_source/ec2_dg.zip
  - evaluation/eval_dataset.json
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import zipfile

EXPECTED_CSV_COLUMNS: Tuple[str, ...] = (
    "Instance_Name_Alias",
    "Instance_Name",
    "Instance_Memory_GiB",
    "Number_vCPUs",
    "Instance_Storage_Type_and_Capacity",
    "Network_Performance",
    "On_Demand_hourly_price",
    "Linux_Reserved_Cost_1_Year_Hourly",
    "Linux_Spot_Minimum_Cost_Hourly",
)

NUMERIC_CSV_COLUMNS: Tuple[str, ...] = (
    "Instance_Memory_GiB",
    "Number_vCPUs",
    "On_Demand_hourly_price",
    "Linux_Reserved_Cost_1_Year_Hourly",
    "Linux_Spot_Minimum_Cost_Hourly",
)


@dataclass
class DatasetValidationResult:
    dataset_name: str
    source_type: str
    is_valid: bool
    record_count: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_ec2_pricing_csv(csv_path: Path) -> DatasetValidationResult:
    """Validate schema, types, completeness, duplicates, and anomalies in ec2_pricing_762.csv."""
    if not csv_path.exists():
        return DatasetValidationResult(
            dataset_name=csv_path.name,
            source_type="static_snapshot",
            is_valid=False,
            record_count=0,
            errors=[f"File not found: {csv_path}"],
        )

    errors: List[str] = []
    warnings: List[str] = []
    rows: List[Dict[str, str]] = []

    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = tuple(reader.fieldnames or ())
        if cols != EXPECTED_CSV_COLUMNS:
            errors.append(
                f"Schema mismatch: expected {EXPECTED_CSV_COLUMNS}, got {cols}"
            )
            return DatasetValidationResult(
                dataset_name=csv_path.name,
                source_type="static_snapshot",
                is_valid=False,
                record_count=0,
                errors=errors,
            )
        rows = list(reader)

    if not rows:
        errors.append("CSV contains zero data rows.")

    instance_names: List[str] = []
    zero_spot_count = 0
    for idx, row in enumerate(rows, start=2):
        inst = (row.get("Instance_Name") or "").strip()
        if not inst:
            errors.append(f"Row {idx}: missing Instance_Name.")
        else:
            instance_names.append(inst)

        for col in EXPECTED_CSV_COLUMNS:
            if not (row.get(col) or "").strip():
                errors.append(f"Row {idx}: empty value in '{col}'.")

        for num_col in NUMERIC_CSV_COLUMNS:
            raw_val = (row.get(num_col) or "").strip()
            try:
                val = float(raw_val)
                if val < 0:
                    errors.append(f"Row {idx}: negative value {val} in '{num_col}'.")
                if num_col == "Linux_Spot_Minimum_Cost_Hourly" and val == 0.0:
                    zero_spot_count += 1
            except ValueError:
                errors.append(f"Row {idx}: non-numeric '{raw_val}' in '{num_col}'.")

    dups = [k for k, v in Counter(instance_names).items() if v > 1]
    if dups:
        errors.append(f"Duplicate Instance_Name values found: {dups[:5]}")

    if rows and zero_spot_count == len(rows):
        warnings.append(
            f"All {len(rows)} rows have Linux_Spot_Minimum_Cost_Hourly == 0.0; "
            "Spot pricing is unpopulated in this static snapshot."
        )

    return DatasetValidationResult(
        dataset_name=csv_path.name,
        source_type="static_snapshot",
        is_valid=len(errors) == 0,
        record_count=len(rows),
        errors=errors,
        warnings=warnings,
        metadata={
            "columns": list(EXPECTED_CSV_COLUMNS),
            "zero_spot_rows": zero_spot_count,
            "duplicate_instance_names": len(dups),
            "provenance": {
                "is_live_data": False,
                "license": "UNKNOWN (bundled static snapshot; repository code is MIT-0)",
                "capture_timestamp": "UNKNOWN",
                "spot_price_semantics": (
                    "All 0.0 values in Linux_Spot_Minimum_Cost_Hourly are unpopulated/"
                    "unverified in this static snapshot, NOT free ($0.00) Spot instances."
                ),
            },
        },
    )


def validate_kb_zip(zip_path: Path) -> DatasetValidationResult:
    """Validate file count, JSON structure, and URLs in ec2_dg.zip."""
    if not zip_path.exists():
        return DatasetValidationResult(
            dataset_name=zip_path.name,
            source_type="static_snapshot",
            is_valid=False,
            record_count=0,
            errors=[f"File not found: {zip_path}"],
        )

    errors: List[str] = []
    warnings: List[str] = []
    file_count = 0
    typo_content_key_count = 0
    skipped_checkpoints = 0
    skipped_checkpoint_files: List[str] = []
    unique_urls = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if ".ipynb_checkpoints/" in info.filename:
                skipped_checkpoints += 1
                skipped_checkpoint_files.append(info.filename)
                continue
            file_count += 1
            raw = zf.read(info.filename).decode("utf-8", errors="replace")
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{info.filename}: invalid JSON ({exc})")
                continue

            if not isinstance(obj, dict):
                errors.append(f"{info.filename}: JSON root is not an object.")
                continue

            url = obj.get("Url")
            topic = obj.get("Topic")
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                errors.append(f"{info.filename}: invalid or missing 'Url'.")
            else:
                unique_urls.add(url)
            if not isinstance(topic, str) or not topic.strip():
                errors.append(f"{info.filename}: missing 'Topic'.")
            text_val = obj.get("Content", obj.get("Concent"))
            if not isinstance(text_val, str) or not text_val.strip():
                errors.append(f"{info.filename}: missing or empty 'Content'/'Concent' text.")
            if "Concent" in obj and "Content" not in obj:
                typo_content_key_count += 1

    if skipped_checkpoints:
        warnings.append(
            f"Skipped {skipped_checkpoints} '.ipynb_checkpoints' artifact(s) in archive."
        )
    if typo_content_key_count:
        warnings.append(
            f"{typo_content_key_count}/{file_count} files use key 'Concent' instead of 'Content'."
        )

    return DatasetValidationResult(
        dataset_name=zip_path.name,
        source_type="static_snapshot",
        is_valid=len(errors) == 0,
        record_count=file_count,
        errors=errors,
        warnings=warnings,
        metadata={
            "typo_concent_key_count": typo_content_key_count,
            "skipped_checkpoints": skipped_checkpoints,
            "skipped_checkpoint_files": skipped_checkpoint_files,
            "unique_url_count": len(unique_urls),
            "provenance": {
                "is_live_data": False,
                "license": (
                    "UNKNOWN (bundled static snapshot of AWS EC2 User Guide; "
                    "AWS documentation copyright Amazon Web Services)"
                ),
                "capture_timestamp": "UNKNOWN",
            },
        },
    )


def validate_eval_dataset(eval_path: Path) -> DatasetValidationResult:
    """Validate structure, provenance, and non-live flags of evaluation/eval_dataset.json."""
    if not eval_path.exists():
        return DatasetValidationResult(
            dataset_name=eval_path.name,
            source_type="evaluation_dataset",
            is_valid=False,
            record_count=0,
            errors=[f"File not found: {eval_path}"],
        )

    errors: List[str] = []
    warnings: List[str] = []
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return DatasetValidationResult(
            dataset_name=eval_path.name,
            source_type="evaluation_dataset",
            is_valid=False,
            record_count=0,
            errors=[f"Invalid JSON: {exc}"],
        )

    if not isinstance(data, dict):
        errors.append("Root of eval_dataset.json must be a JSON object.")
        return DatasetValidationResult(
            dataset_name=eval_path.name,
            source_type="evaluation_dataset",
            is_valid=False,
            record_count=0,
            errors=errors,
        )

    if not data.get("dataset_version"):
        errors.append("Missing 'dataset_version'.")
    prov = data.get("provenance")
    if not isinstance(prov, dict):
        errors.append("Missing 'provenance' object.")
    elif prov.get("live_aws_verified") is not False:
        errors.append("'provenance.live_aws_verified' must be explicitly false.")

    seen_ids = set()
    total_cases = 0
    for section in ("routing_cases", "sql_validation_cases", "evidence_grounding_cases"):
        cases = data.get(section)
        if not isinstance(cases, list) or not cases:
            errors.append(f"Section '{section}' must be a non-empty list.")
            continue
        for idx, case in enumerate(cases):
            total_cases += 1
            if not isinstance(case, dict):
                errors.append(f"{section}[{idx}]: case must be an object.")
                continue
            cid = case.get("id")
            if not cid or not isinstance(cid, str):
                errors.append(f"{section}[{idx}]: missing string 'id'.")
            elif cid in seen_ids:
                errors.append(f"{section}[{idx}]: duplicate case id '{cid}'.")
            else:
                seen_ids.add(cid)
            if not case.get("case_origin"):
                errors.append(f"{cid or section}[{idx}]: missing 'case_origin'.")
            if not isinstance(case.get("provenance"), dict):
                errors.append(f"{cid or section}[{idx}]: missing 'provenance' metadata.")

    return DatasetValidationResult(
        dataset_name=eval_path.name,
        source_type="evaluation_dataset",
        is_valid=len(errors) == 0,
        record_count=total_cases,
        errors=errors,
        warnings=warnings,
        metadata={"dataset_version": data.get("dataset_version")},
    )


@dataclass(frozen=True)
class SourceProvenance:
    """Explicit source-provenance contract; unknown facts remain 'UNKNOWN'."""

    source_name: str
    original_url: str
    publisher_owner: str
    license_terms: str
    license_evidence: str
    retrieval_timestamp: str
    publication_or_effective_date: str
    dataset_version_or_checksum: str
    schema_status: str
    validation_status: str
    freshness_status: str
    known_limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_file_sha256(file_path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file, or 'UNAVAILABLE' if missing/unreadable."""
    try:
        if not file_path.exists():
            return "UNAVAILABLE"
        h = hashlib.sha256()
        with file_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "UNAVAILABLE"


def build_local_source_provenance(
    csv_path: Path,
    zip_path: Path,
) -> Dict[str, SourceProvenance]:
    """Construct verified provenance records for the bundled local datasets."""
    try:
        csv_res = validate_ec2_pricing_csv(csv_path)
    except OSError as exc:
        csv_res = DatasetValidationResult(
            dataset_name=csv_path.name,
            source_type="static_snapshot",
            is_valid=False,
            record_count=0,
            errors=[f"Unreadable dataset: {type(exc).__name__}"],
        )

    try:
        zip_res = validate_kb_zip(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        zip_res = DatasetValidationResult(
            dataset_name=zip_path.name,
            source_type="static_snapshot",
            is_valid=False,
            record_count=0,
            errors=[f"Unreadable or corrupt archive: {type(exc).__name__}"],
        )

    csv_sha = compute_file_sha256(csv_path)
    zip_sha = compute_file_sha256(zip_path)

    csv_prov = SourceProvenance(
        source_name=csv_path.name,
        original_url="UNKNOWN",
        publisher_owner="UNKNOWN (bundled EC2 pricing table snapshot)",
        license_terms="UNKNOWN",
        license_evidence="No dataset license file bundled; repository MIT-0 license applies to code only.",
        retrieval_timestamp="UNKNOWN",
        publication_or_effective_date="UNKNOWN",
        dataset_version_or_checksum="UNAVAILABLE" if csv_sha == "UNAVAILABLE" else f"sha256:{csv_sha}",
        schema_status="VALID" if csv_res.is_valid else "INVALID",
        validation_status="VALID_WITH_WARNINGS" if csv_res.is_valid and csv_res.warnings else ("VALID" if csv_res.is_valid else "INVALID"),
        freshness_status="static_snapshot",
        known_limitations=(
            list(csv_res.warnings)
            + list(csv_res.errors)
            + ["Static bundled snapshot; NOT live or current AWS pricing."]
        ),
    )

    zip_prov = SourceProvenance(
        source_name=zip_path.name,
        original_url="UNKNOWN (contains 651 per-document docs.aws.amazon.com URLs; archive origin unverified)",
        publisher_owner="Amazon Web Services (excerpted documentation; archive capture unverified)",
        license_terms="UNKNOWN",
        license_evidence="No dataset license file bundled; repository MIT-0 license applies to code only.",
        retrieval_timestamp="UNKNOWN",
        publication_or_effective_date="UNKNOWN",
        dataset_version_or_checksum="UNAVAILABLE" if zip_sha == "UNAVAILABLE" else f"sha256:{zip_sha}",
        schema_status="VALID" if zip_res.is_valid else "INVALID",
        validation_status="VALID_WITH_WARNINGS" if zip_res.is_valid and zip_res.warnings else ("VALID" if zip_res.is_valid else "INVALID"),
        freshness_status="static_snapshot",
        known_limitations=(
            list(zip_res.warnings)
            + list(zip_res.errors)
            + [
                "Per-document URLs identify referenced topics but do not prove current live documentation content.",
                "Static bundled snapshot; retrieval is deterministic lexical BM25-style ranking, not semantic embeddings.",
            ]
        ),
    )

    return {
        "ec2_pricing_csv": csv_prov,
        "ec2_dg_zip": zip_prov,
    }
