"""
Independent Semantic NLI Verification Benchmark & Calibration Runner (Mission 18B).

Separated from evaluation/run_eval.py (routing, SQL validation, and retrieval).
Supports:
- Default inspection / offline status mode (no model weights downloaded).
- `--live` mode against manually cached cross-encoder/nli-deberta-v3-small ONNX weights,
  producing confusion matrix, per-class precision/recall, false acceptance/rejection
  rates, threshold calibration comparison, CPU latency, and RSS/traced memory.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
import tracemalloc
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_RUNTIME_DIR = ROOT_DIR / "code" / "local_runtime"
if str(LOCAL_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_RUNTIME_DIR))

from nli_verifier import LocalNLIVerifier, inspect_nli_runtime  # noqa: E402

DATASET_PATH = ROOT_DIR / "evaluation" / "nli_eval_dataset.json"
LABELS = ("entailment", "contradiction", "neutral")


def _pr_metrics(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4)}


def _get_process_rss_mb() -> Optional[float]:
    """Return current process working-set (RSS) memory in MB when measurable on Windows."""
    if os.name != "nt":
        return None
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.kernel32.K32GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:  # noqa: BLE001
        return None
    return None


def _evaluate_thresholds(
    raw_rows: List[Dict[str, Any]], ent_thr: float
) -> Dict[str, Any]:
    false_acc = 0
    false_rej = 0
    price_fail = 0
    total = max(1, len(raw_rows))
    for r in raw_rows:
        pred_acc = r["predicted"] == "entailment" and float(r["confidence"]) >= ent_thr
        exp_acc = bool(r["expected_accepted"])
        if pred_acc and not exp_acc:
            false_acc += 1
            if r.get("price_sensitive"):
                price_fail += 1
        elif not pred_acc and exp_acc:
            false_rej += 1
    return {
        "entailment_threshold": ent_thr,
        "false_acceptance_rate": round(false_acc / total, 4),
        "false_rejection_rate": round(false_rej / total, 4),
        "pricing_integrity_failures": price_fail,
    }


def run_nli_benchmark(live: bool = False) -> Dict[str, Any]:
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = data.get("cases") or []
    rt = inspect_nli_runtime()

    if not live:
        return {
            "dataset_name": data.get("dataset_name"),
            "dataset_version": data.get("version"),
            "total_cases": len(cases),
            "live_nli_executed": False,
            "runtime_inspection": rt,
            "note": "Offline structural validation only; pass --live after manual local NLI model setup.",
        }

    verifier = LocalNLIVerifier()
    ok, msg = verifier.is_available()
    if not ok:
        return {
            "dataset_name": data.get("dataset_name"),
            "total_cases": len(cases),
            "live_nli_executed": False,
            "error": msg,
        }

    rss_before_mb = _get_process_rss_mb()
    tracemalloc.start()
    results: List[Dict[str, Any]] = []
    latencies: List[float] = []
    counts = {lbl: {"tp": 0, "fp": 0, "fn": 0} for lbl in LABELS}
    confusion = {exp: {pred: 0 for pred in LABELS} for exp in LABELS}

    for c in cases:
        res = verifier.predict(c["premise"], c["hypothesis"])
        pred = res.label
        exp = c["expected_label"]
        if res.latency_ms is not None:
            latencies.append(res.latency_ms)
        if exp in confusion and pred in confusion[exp]:
            confusion[exp][pred] += 1
        for lbl in LABELS:
            if pred == lbl and exp == lbl:
                counts[lbl]["tp"] += 1
            elif pred == lbl and exp != lbl:
                counts[lbl]["fp"] += 1
            elif pred != lbl and exp == lbl:
                counts[lbl]["fn"] += 1
        results.append(
            {
                "id": c["id"],
                "category": c.get("category"),
                "expected": exp,
                "predicted": pred,
                "expected_accepted": bool(c["expected_accepted"]),
                "price_sensitive": bool(c.get("price_sensitive")),
                "confidence": res.confidence,
                "scores": res.scores,
                "latency_ms": res.latency_ms,
            }
        )

    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_mb = _get_process_rss_mb()

    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    active_cal = _evaluate_thresholds(results, rt["entailment_threshold"])
    stricter_cal = _evaluate_thresholds(results, 0.75)

    return {
        "dataset_name": data.get("dataset_name"),
        "dataset_version": data.get("version"),
        "total_cases": len(cases),
        "live_nli_executed": True,
        "entailment": _pr_metrics(**counts["entailment"]),
        "contradiction": _pr_metrics(**counts["contradiction"]),
        "neutral": _pr_metrics(**counts["neutral"]),
        "confusion_matrix": confusion,
        "false_acceptance_rate": active_cal["false_acceptance_rate"],
        "false_rejection_rate": active_cal["false_rejection_rate"],
        "pricing_integrity_failures": active_cal["pricing_integrity_failures"],
        "calibration_comparison": [active_cal, stricter_cal],
        "cold_first_latency_ms": latencies[0] if latencies else None,
        "warm_avg_latency_ms": round(sum(warm_latencies) / max(1, len(warm_latencies)), 2),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "process_rss_before_mb": rss_before_mb,
        "process_rss_after_mb": rss_after_mb,
        "per_case_results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NexaQuery independent NLI benchmark.")
    parser.add_argument("--live", action="store_true", help="Run against manually cached local NLI model.")
    args = parser.parse_args()
    out = run_nli_benchmark(live=args.live)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
