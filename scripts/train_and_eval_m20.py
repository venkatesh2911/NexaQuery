"""
Mission 20 Model Training, Algorithm Comparison, Held-Out Evaluation,
and Performance Benchmarking Script.

Compares multiple lightweight pure-Python algorithms with zero data leakage:
  - Intent (Model A): Multinomial NB vs Cosine Centroid Prototype
  - Domain (Model B): Multi-label TF-IDF Centroid across 12 domains
  - Retrieval Ranker (Model D): BM25 vs Default Heuristic Ranker vs Trained Logistic Ranker
  - Confidence (Model E): Trained Logistic Calibration (Accuracy, P/R, FAR, FRR, Brier)
  - Query Planner (Model C): 26 curated cases validated through AthenaGuard

Saves updated model artifacts + comprehensive `m20_evaluation_report.json`
under `code/nexacore/artifacts/`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from nexacore.confidence_estimator import ConfidenceEstimator  # noqa: E402
from nexacore.database_query_planner import validate_and_compile_plan  # noqa: E402
from nexacore.domain_classifier import DomainClassifier  # noqa: E402
from nexacore.intent_classifier import INTENTS, IntentClassifier  # noqa: E402
from nexacore.model_trainer import check_data_leakage, load_jsonl  # noqa: E402
from nexacore.retrieval_ranker import RetrievalRanker, extract_ranking_features  # noqa: E402
from nexacore.text_normalizer import SimpleTfidfVectorizer, cosine_sparse  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
ARTIFACTS_DIR = REPO_ROOT / "code" / "nexacore" / "artifacts"


def _metrics(y_true: List[str], y_pred: List[str], classes: List[str]) -> Dict[str, Any]:
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    conf: Dict[str, Dict[str, int]] = {c: {c2: 0 for c2 in classes} for c in classes}
    for t, p in zip(y_true, y_pred):
        conf.setdefault(t, {})[p] = conf.get(t, {}).get(p, 0) + 1
    per_cls: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    for c in classes:
        tp = conf.get(c, {}).get(c, 0)
        fp = sum(conf.get(t, {}).get(c, 0) for t in classes if t != c)
        fn = sum(conf.get(c, {}).get(p, 0) for p in classes if p != c)
        prec = tp / float(tp + fp) if (tp + fp) else 0.0
        rec = tp / float(tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        sup = sum(1 for t in y_true if t == c)
        if sup > 0:
            f1s.append(f1)
        per_cls[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": sup}
    unsup_idx = [i for i, t in enumerate(y_true) if t == "UNSUPPORTED"]
    unsup_rej = sum(1 for i in unsup_idx if y_pred[i] == "UNSUPPORTED")
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / float(total) if total else 0.0, 4),
        "macro_f1": round(sum(f1s) / float(len(f1s)) if f1s else 0.0, 4),
        "unsupported_rejection_rate": round(unsup_rej / float(len(unsup_idx)) if unsup_idx else 0.0, 4),
        "per_class": per_cls,
        "confusion_matrix": conf,
    }


def _train_eval_centroid_intent(train_rows: List[Dict[str, Any]], eval_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    vec = SimpleTfidfVectorizer(max_features=5000, min_df=1, include_bigrams=True)
    texts = [str(r["input"]) for r in train_rows]
    labels = [str(r["label"]) for r in train_rows]
    vec.fit(texts)
    accum: Dict[str, Dict[str, float]] = {}
    for t, lbl in zip(texts, labels):
        v = vec.transform_one(t)
        b = accum.setdefault(lbl, {})
        for term, w in v.items():
            b[term] = b.get(term, 0.0) + w
    centroids: Dict[str, Dict[str, float]] = {}
    for lbl, sums in accum.items():
        norm = math.sqrt(sum(val * val for val in sums.values()))
        if norm > 0:
            centroids[lbl] = {term: val / norm for term, val in sums.items()}
    preds = []
    for r in eval_rows:
        v = vec.transform_one(str(r["input"]))
        best = max(centroids.items(), key=lambda it: cosine_sparse(v, it[1]))[0] if v else "UNSUPPORTED"
        preds.append(best)
    return _metrics([str(r["label"]) for r in eval_rows], preds, list(INTENTS))


def _eval_ranker_groups(rows: List[Dict[str, Any]], scorer_fn) -> Dict[str, float]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r["input"])].append(r)
    p1 = 0
    mrr_sum = 0.0
    t0 = time.monotonic()
    for q, cands in groups.items():
        ranked = sorted(cands, key=lambda r: -scorer_fn(q, r))
        for rank_idx, r in enumerate(ranked, start=1):
            if int(r["label"]) == 1:
                if rank_idx == 1:
                    p1 += 1
                mrr_sum += 1.0 / float(rank_idx)
                break
    ms = round((time.monotonic() - t0) * 1000.0, 3)
    n = float(max(1, len(groups)))
    return {
        "query_groups": len(groups),
        "precision_at_1": round(p1 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "eval_latency_ms": ms,
    }


def main() -> int:
    tracemalloc.start()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t_load0 = time.monotonic()

    i_train = load_jsonl(DATASETS_DIR / "training" / "intent_classification" / "intent_train_v2.jsonl")
    i_eval = load_jsonl(DATASETS_DIR / "evaluation" / "held_out_questions" / "intent_eval_v2.jsonl")
    d_train = load_jsonl(DATASETS_DIR / "training" / "domain_classification" / "domain_train_v2.jsonl")
    d_eval = load_jsonl(DATASETS_DIR / "evaluation" / "domain_benchmarks" / "domain_eval_v2.jsonl")
    r_train = load_jsonl(DATASETS_DIR / "training" / "retrieval_ranking" / "ranking_train_v2.jsonl")
    r_val = load_jsonl(DATASETS_DIR / "evaluation" / "held_out_questions" / "ranking_val_v2.jsonl")
    r_test = load_jsonl(DATASETS_DIR / "evaluation" / "held_out_questions" / "ranking_test_v2.jsonl")
    c_train = load_jsonl(DATASETS_DIR / "training" / "answer_validation" / "confidence_train_v2.jsonl")
    c_eval = load_jsonl(DATASETS_DIR / "evaluation" / "held_out_questions" / "confidence_eval_v2.jsonl")
    qp_rows = load_jsonl(DATASETS_DIR / "training" / "query_planning" / "query_plan_examples_v2.jsonl")
    dataset_load_ms = round((time.monotonic() - t_load0) * 1000.0, 2)

    # Leakage verification
    i_leak = check_data_leakage(i_train, i_eval)
    d_leak = check_data_leakage(d_train, d_eval)
    if i_leak or d_leak:
        raise ValueError(f"Leakage detected! intent={len(i_leak)}, domain={len(d_leak)}")

    # 1. Intent Classifier (Model A) — NB vs Centroid
    t_i0 = time.monotonic()
    intent_nb = IntentClassifier(alpha=0.5)
    intent_nb.fit(
        [str(r["input"]) for r in i_train],
        [str(r["label"]) for r in i_train],
        metadata={"dataset_version": "2.0.0", "trained_at": datetime.now(timezone.utc).isoformat()},
    )
    intent_train_ms = round((time.monotonic() - t_i0) * 1000.0, 2)
    t_ip = time.monotonic()
    i_preds_nb = [intent_nb.predict(str(r["input"])).intent for r in i_eval]
    intent_inf_ms_per_q = round(((time.monotonic() - t_ip) * 1000.0) / max(1, len(i_eval)), 4)
    intent_nb_metrics = _metrics([str(r["label"]) for r in i_eval], i_preds_nb, list(INTENTS))
    intent_centroid_metrics = _train_eval_centroid_intent(i_train, i_eval)
    intent_nb.save(ARTIFACTS_DIR / "intent_model.json")

    # 2. Domain Classifier (Model B)
    t_d0 = time.monotonic()
    domain_model = DomainClassifier(multi_label_threshold=0.14)
    domain_model.fit(
        [str(r["input"]) for r in d_train],
        [r["label"] if isinstance(r["label"], list) else [str(r["label"])] for r in d_train],
        metadata={"dataset_version": "2.0.0", "trained_at": datetime.now(timezone.utc).isoformat()},
    )
    domain_train_ms = round((time.monotonic() - t_d0) * 1000.0, 2)
    t_dp = time.monotonic()
    p_hits = 0
    tk_hits = 0
    pd_hits: Counter[str] = Counter()
    pd_tot: Counter[str] = Counter()
    for row in d_eval:
        exp = [str(x).lower() for x in (row["label"] if isinstance(row["label"], list) else [row["label"]])]
        pred = domain_model.predict(str(row["input"]))
        if pred.primary_domain in exp:
            p_hits += 1
        if any(x in pred.domains for x in exp):
            tk_hits += 1
        for x in exp:
            pd_tot[x] += 1
            if x in pred.domains:
                pd_hits[x] += 1
    domain_inf_ms_per_q = round(((time.monotonic() - t_dp) * 1000.0) / max(1, len(d_eval)), 4)
    domain_metrics = {
        "total": len(d_eval),
        "primary_accuracy": round(p_hits / float(len(d_eval)), 4),
        "topk_recall": round(tk_hits / float(len(d_eval)), 4),
        "per_domain_recall": {k: round(pd_hits[k] / float(v), 4) for k, v in sorted(pd_tot.items())},
    }
    domain_model.save(ARTIFACTS_DIR / "domain_model.json")

    # 3. Retrieval Ranker (Model D) — BM25 vs Default vs Trained Logistic
    r_feats = [
        extract_ranking_features(str(r["input"]), str(r.get("title", "")), str(r.get("passage", "")), bm25_score=float(r.get("bm25_score", 0.0)), domain_match=bool(r.get("domain_match", False)))
        for r in r_train
    ]
    default_ranker = RetrievalRanker()
    trained_ranker = RetrievalRanker()
    t_r0 = time.monotonic()
    trained_ranker.fit(r_feats, [int(r["label"]) for r in r_train], epochs=300, lr=0.25, metadata={"dataset_version": "2.0.0"})
    ranker_train_ms = round((time.monotonic() - t_r0) * 1000.0, 2)
    trained_ranker.save(ARTIFACTS_DIR / "ranker_model.json")

    bm25_test = _eval_ranker_groups(r_test, lambda q, r: float(r.get("bm25_score", 0.0)))
    default_test = _eval_ranker_groups(
        r_test,
        lambda q, r: default_ranker.score_features(extract_ranking_features(q, str(r.get("title", "")), str(r.get("passage", "")), bm25_score=float(r.get("bm25_score", 0.0)), domain_match=bool(r.get("domain_match", False)))),
    )
    trained_test = _eval_ranker_groups(
        r_test,
        lambda q, r: trained_ranker.score_features(extract_ranking_features(q, str(r.get("title", "")), str(r.get("passage", "")), bm25_score=float(r.get("bm25_score", 0.0)), domain_match=bool(r.get("domain_match", False)))),
    )
    trained_val = _eval_ranker_groups(
        r_val,
        lambda q, r: trained_ranker.score_features(extract_ranking_features(q, str(r.get("title", "")), str(r.get("passage", "")), bm25_score=float(r.get("bm25_score", 0.0)), domain_match=bool(r.get("domain_match", False)))),
    )

    # 4. Confidence Estimator (Model E)
    conf_model = ConfidenceEstimator(abstain_threshold=0.45)
    t_c0 = time.monotonic()
    conf_model.fit([dict(r["features"]) for r in c_train], [int(r["label"]) for r in c_train], epochs=350, lr=0.2, metadata={"dataset_version": "2.0.0"})
    conf_train_ms = round((time.monotonic() - t_c0) * 1000.0, 2)
    conf_model.save(ARTIFACTS_DIR / "confidence_model.json")
    tp = fp = tn = fn = 0
    brier_sum = 0.0
    for r in c_eval:
        y = int(r["label"])
        res = conf_model.estimate(dict(r["features"]))
        pred = 0 if res.should_abstain else 1
        brier_sum += (res.score - float(y)) ** 2
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
    conf_metrics = {
        "total": len(c_eval),
        "accuracy": round((tp + tn) / float(len(c_eval)), 4),
        "precision": round(tp / float(tp + fp) if (tp + fp) else 0.0, 4),
        "recall": round(tp / float(tp + fn) if (tp + fn) else 0.0, 4),
        "false_acceptance_rate": round(fp / float(fp + tn) if (fp + tn) else 0.0, 4),
        "false_rejection_rate": round(fn / float(fn + tp) if (fn + tp) else 0.0, 4),
        "brier_score": round(brier_sum / float(len(c_eval)), 4),
    }

    # 5. Query Planner (Model C)
    qp_ok = 0
    qp_details = []
    for r in qp_rows:
        q = str(r["input"])
        exp = str(r.get("expected_status") or "VALID")
        plan, sql, st, err = validate_and_compile_plan(q)
        matched = (exp == "VALID" and st == "VALID" and plan is not None) or (exp != "VALID" and st != "VALID")
        if matched:
            qp_ok += 1
        qp_details.append({"query": q, "expected": exp, "actual": st, "passed": matched})

    _cur, peak = tracemalloc.get_traced_memory()
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "2.0.0",
        "leakage_checks": {"intent_overlap": len(i_leak), "domain_overlap": len(d_leak)},
        "dataset_counts": {
            "intent_train": len(i_train), "intent_eval": len(i_eval),
            "domain_train": len(d_train), "domain_eval": len(d_eval),
            "ranking_train": len(r_train), "ranking_val": len(r_val), "ranking_test": len(r_test),
            "confidence_train": len(c_train), "confidence_eval": len(c_eval),
            "query_planning": len(qp_rows),
        },
        "intent_classifier_held_out": intent_nb_metrics,
        "intent_centroid_baseline_held_out": intent_centroid_metrics,
        "domain_classifier_held_out": domain_metrics,
        "retrieval_ranker_comparison_test": {
            "bm25": bm25_test,
            "default_heuristic_ranker": default_test,
            "trained_logistic_ranker": trained_test,
            "trained_logistic_ranker_val": trained_val,
        },
        "confidence_estimator_held_out": conf_metrics,
        "query_planner": {
            "total": len(qp_rows),
            "correct": qp_ok,
            "accuracy": round(qp_ok / float(len(qp_rows)), 4),
            "cases": qp_details,
        },
        "performance": {
            "dataset_load_ms": dataset_load_ms,
            "intent_train_ms": intent_train_ms,
            "domain_train_ms": domain_train_ms,
            "ranker_train_ms": ranker_train_ms,
            "confidence_train_ms": conf_train_ms,
            "intent_inf_ms_per_query": intent_inf_ms_per_q,
            "domain_inf_ms_per_query": domain_inf_ms_per_q,
            "peak_memory_mb": round(peak / 1048576.0, 2),
        },
    }
    (ARTIFACTS_DIR / "m20_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Keep dashboard evaluation_report.json synced with latest v2 held-out results
    (ARTIFACTS_DIR / "evaluation_report.json").write_text(
        json.dumps(
            {
                "evaluated_at": report["evaluated_at"],
                "dataset_version": "2.0.0",
                "intent_classifier_held_out": intent_nb_metrics,
                "domain_classifier_held_out": domain_metrics,
                "query_planner": {"total": len(qp_rows), "correct": qp_ok, "accuracy": report["query_planner"]["accuracy"]},
                "retrieval_ranker_vs_bm25": {
                    "query_groups": trained_test["query_groups"],
                    "bm25_top1_accuracy": bm25_test["precision_at_1"],
                    "learned_ranker_top1_accuracy": trained_test["precision_at_1"],
                    "bm25_mrr": bm25_test["mrr"],
                    "learned_ranker_mrr": trained_test["mrr"],
                },
                "confidence_estimator": {"total": len(c_eval), "decision_accuracy": conf_metrics["accuracy"], "brier_score": conf_metrics["brier_score"], "abstain_threshold": conf_model.abstain_threshold},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "intent_nb_acc": intent_nb_metrics["accuracy"],
                "intent_nb_f1": intent_nb_metrics["macro_f1"],
                "intent_nb_unsup_rej": intent_nb_metrics["unsupported_rejection_rate"],
                "intent_centroid_acc": intent_centroid_metrics["accuracy"],
                "domain_primary_acc": domain_metrics["primary_accuracy"],
                "domain_topk_recall": domain_metrics["topk_recall"],
                "ranker_bm25_p1": bm25_test["precision_at_1"],
                "ranker_bm25_mrr": bm25_test["mrr"],
                "ranker_learned_p1": trained_test["precision_at_1"],
                "ranker_learned_mrr": trained_test["mrr"],
                "conf_acc": conf_metrics["accuracy"],
                "conf_brier": conf_metrics["brier_score"],
                "conf_far": conf_metrics["false_acceptance_rate"],
                "conf_frr": conf_metrics["false_rejection_rate"],
                "qp_acc": report["query_planner"]["accuracy"],
                "performance": report["performance"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
