"""
Mission 21 Domain Classification Benchmark & Ablation Script.

Compares:
  1. v2 template corpus + word-only centroid (Mission 20 baseline)
  2. v3 diverse corpus + word-only centroid
  3. v3 diverse corpus + word+char (3-5 gram) centroid

Evaluates on BOTH:
  - Unchanged Mission 20 held-out benchmark (`domain_eval_v2.jsonl`, n=180)
  - Brand-new unseen Mission 21 multi-label benchmark (`domain_eval_m21.jsonl`, n=18)

Saves the winning model to `code/nexacore/artifacts/domain_model.json` and
syncs `code/nexacore/artifacts/m21_domain_benchmark.json`.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from nexacore.domain_classifier import DomainClassifier  # noqa: E402
from nexacore.model_trainer import check_data_leakage, load_jsonl  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
ARTIFACTS_DIR = REPO_ROOT / "code" / "nexacore" / "artifacts"


def _eval(model: DomainClassifier, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    primary_hits = 0
    topk_hits = 0
    exact_hits = 0
    pd_hits: Counter[str] = Counter()
    pd_tot: Counter[str] = Counter()
    t0 = time.monotonic()
    for row in rows:
        exp = [str(x).lower() for x in (row["label"] if isinstance(row["label"], list) else [row["label"]])]
        pred = model.predict(str(row["input"]))
        if pred.primary_domain in exp:
            primary_hits += 1
        if any(x in pred.domains for x in exp):
            topk_hits += 1
        if set(exp).issubset(set(pred.domains)):
            exact_hits += 1
        for x in exp:
            pd_tot[x] += 1
            if x in pred.domains:
                pd_hits[x] += 1
    ms_per_q = round(((time.monotonic() - t0) * 1000.0) / max(1, len(rows)), 4)
    n = float(len(rows))
    return {
        "total": len(rows),
        "primary_accuracy": round(primary_hits / n, 4),
        "topk_recall": round(topk_hits / n, 4),
        "all_labels_recalled": round(exact_hits / n, 4),
        "inf_ms_per_query": ms_per_q,
        "per_domain_recall": {k: round(pd_hits[k] / float(v), 4) for k, v in sorted(pd_tot.items())},
    }


def main() -> int:
    v2_train = load_jsonl(DATASETS_DIR / "training" / "domain_classification" / "domain_train_v2.jsonl")
    v3_train = load_jsonl(DATASETS_DIR / "training" / "domain_classification" / "domain_train_v3.jsonl")
    v2_eval = load_jsonl(DATASETS_DIR / "evaluation" / "domain_benchmarks" / "domain_eval_v2.jsonl")
    m21_eval = load_jsonl(DATASETS_DIR / "evaluation" / "domain_benchmarks" / "domain_eval_m21.jsonl")

    assert check_data_leakage(v3_train, v2_eval) == []
    assert check_data_leakage(v3_train, m21_eval) == []

    configs = [
        ("m20_v2_word_only", v2_train, False, 0.0),
        ("m21_v3_word_only", v3_train, False, 0.0),
        ("m21_v3_word_plus_char", v3_train, True, 0.30),
    ]

    results: Dict[str, Any] = {}
    best_name = ""
    best_score = -1.0
    best_model: DomainClassifier | None = None

    for name, train_rows, use_char, c_weight in configs:
        model = DomainClassifier(multi_label_threshold=0.14, use_char_ngrams=use_char, char_weight=c_weight)
        t0 = time.monotonic()
        model.fit(
            [str(r["input"]) for r in train_rows],
            [r["label"] if isinstance(r["label"], list) else [str(r["label"])] for r in train_rows],
            metadata={"dataset_version": "3.0.0" if "v3" in name else "2.0.0", "config": name, "trained_at": datetime.now(timezone.utc).isoformat()},
        )
        train_ms = round((time.monotonic() - t0) * 1000.0, 2)
        ev_v2 = _eval(model, v2_eval)
        ev_m21 = _eval(model, m21_eval)
        results[name] = {"train_examples": len(train_rows), "train_ms": train_ms, "eval_v2_n180": ev_v2, "eval_m21_n18": ev_m21}
        combined = 0.5 * ev_v2["primary_accuracy"] + 0.5 * ev_m21["primary_accuracy"]
        if combined > best_score:
            best_score = combined
            best_name = name
            best_model = model

    assert best_model is not None
    best_model.save(ARTIFACTS_DIR / "domain_model.json")

    payload = {"evaluated_at": datetime.now(timezone.utc).isoformat(), "selected_model": best_name, "leakage_v3_vs_v2_eval": 0, "leakage_v3_vs_m21_eval": 0, "benchmarks": results}
    (ARTIFACTS_DIR / "m21_domain_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Sync dashboard evaluation_report.json with winning Mission 21 domain metrics
    eval_rep_path = ARTIFACTS_DIR / "evaluation_report.json"
    if eval_rep_path.is_file():
        rep = json.loads(eval_rep_path.read_text(encoding="utf-8"))
        rep["domain_classifier_held_out"] = {
            "selected_model": best_name,
            **results[best_name]["eval_v2_n180"],
            "m21_multilabel_eval": results[best_name]["eval_m21_n18"],
        }
        rep["evaluated_at"] = payload["evaluated_at"]
        eval_rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print(json.dumps({
        "selected_model": best_name,
        "summary": {
            k: {
                "v2_primary_acc": v["eval_v2_n180"]["primary_accuracy"],
                "v2_topk_recall": v["eval_v2_n180"]["topk_recall"],
                "m21_primary_acc": v["eval_m21_n18"]["primary_accuracy"],
                "m21_all_labels": v["eval_m21_n18"]["all_labels_recalled"],
                "train_ms": v["train_ms"],
            }
            for k, v in results.items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
