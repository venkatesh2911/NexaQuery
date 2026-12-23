"""
Train and evaluate all NexaCore project-owned specialist models offline.
Saves JSON artifacts and held-out evaluation report to code/nexacore/artifacts/.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from nexacore.model_evaluator import evaluate_all_models  # noqa: E402
from nexacore.model_trainer import train_all_models  # noqa: E402


def main() -> int:
    t0 = time.monotonic()
    train_summary = train_all_models()
    train_ms = round((time.monotonic() - t0) * 1000.0, 2)

    t1 = time.monotonic()
    eval_report = evaluate_all_models()
    eval_ms = round((time.monotonic() - t1) * 1000.0, 2)

    print(
        json.dumps(
            {
                "train_ms": train_ms,
                "eval_ms": eval_ms,
                "training": train_summary,
                "held_out_evaluation": {
                    "intent_accuracy": eval_report["intent_classifier_held_out"]["accuracy"],
                    "intent_macro_f1": eval_report["intent_classifier_held_out"]["macro_f1"],
                    "unsupported_rejection_rate": eval_report["intent_classifier_held_out"]["unsupported_rejection_rate"],
                    "domain_primary_accuracy": eval_report["domain_classifier_held_out"]["primary_accuracy"],
                    "domain_topk_recall": eval_report["domain_classifier_held_out"]["topk_recall"],
                    "query_planner_accuracy": eval_report["query_planner"]["accuracy"],
                    "bm25_top1": eval_report["retrieval_ranker_vs_bm25"]["bm25_top1_accuracy"],
                    "learned_ranker_top1": eval_report["retrieval_ranker_vs_bm25"]["learned_ranker_top1_accuracy"],
                    "confidence_decision_accuracy": eval_report["confidence_estimator"]["decision_accuracy"],
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
