"""
Validate all project-owned datasets under datasets/ for required metadata
schema and zero train/held-out data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from nexacore.model_trainer import check_data_leakage, load_jsonl  # noqa: E402

REQUIRED_FIELDS = {
    "dataset_id",
    "dataset_version",
    "domain",
    "task",
    "example_id",
    "input",
    "label",
    "source",
    "license",
    "collection_date",
    "validation_status",
}


def main() -> int:
    ds_dir = REPO_ROOT / "datasets"
    jsonl_files = sorted(ds_dir.rglob("*.jsonl"))
    if not jsonl_files:
        print("ERROR: No JSONL datasets found.")
        return 1

    total_rows = 0
    errors = []
    for path in jsonl_files:
        rows = load_jsonl(path)
        total_rows += len(rows)
        for idx, row in enumerate(rows, start=1):
            missing = REQUIRED_FIELDS - set(row.keys())
            if missing:
                errors.append(f"{path.relative_to(REPO_ROOT)}:{idx} missing {sorted(missing)}")

    # Check train/held-out leakage
    i_leaks = check_data_leakage(
        load_jsonl(ds_dir / "training" / "intent_classification" / "intent_train.jsonl"),
        load_jsonl(ds_dir / "evaluation" / "held_out_questions" / "intent_eval.jsonl"),
    )
    d_leaks = check_data_leakage(
        load_jsonl(ds_dir / "training" / "domain_classification" / "domain_train.jsonl"),
        load_jsonl(ds_dir / "evaluation" / "domain_benchmarks" / "domain_eval.jsonl"),
    )
    if i_leaks:
        errors.append(f"Intent train/eval leakage: {i_leaks}")
    if d_leaks:
        errors.append(f"Domain train/eval leakage: {d_leaks}")

    if errors:
        print("DATASET VALIDATION FAILED:")
        for err in errors:
            print(f" - {err}")
        return 1

    print(
        json.dumps(
            {
                "status": "VALID",
                "jsonl_files": len(jsonl_files),
                "total_records": total_rows,
                "intent_leakage_count": len(i_leaks),
                "domain_leakage_count": len(d_leaks),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
