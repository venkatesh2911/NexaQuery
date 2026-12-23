"""
Offline Reproducible Trainer for NexaCore Specialist Models (A, B, D, E).

Reads project-owned JSONL datasets from datasets/training/, verifies zero
overlap (leakage) against datasets/evaluation/, trains all models in pure
Python stdlib, and persists versioned JSON artifacts in code/nexacore/artifacts/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from nexacore.confidence_estimator import ConfidenceEstimator
from nexacore.domain_classifier import DomainClassifier
from nexacore.intent_classifier import IntentClassifier
from nexacore.retrieval_ranker import RetrievalRanker, extract_ranking_features
from nexacore.text_normalizer import normalize_text

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = REPO_ROOT / "datasets"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def check_data_leakage(train_rows: List[Dict[str, Any]], eval_rows: List[Dict[str, Any]]) -> List[str]:
    train_norm = {normalize_text(str(r.get("input", ""))) for r in train_rows if r.get("input")}
    leaks = []
    for r in eval_rows:
        inp = str(r.get("input", ""))
        if inp and normalize_text(inp) in train_norm:
            leaks.append(inp)
    return leaks


def train_all_models(
    *,
    datasets_dir: Path = DATASETS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat()

    # 1. Model A — Intent Classifier
    intent_train = load_jsonl(datasets_dir / "training" / "intent_classification" / "intent_train.jsonl")
    intent_eval = load_jsonl(datasets_dir / "evaluation" / "held_out_questions" / "intent_eval.jsonl")
    intent_leaks = check_data_leakage(intent_train, intent_eval)
    if intent_leaks:
        raise ValueError(f"Data leakage detected in intent split: {intent_leaks[:3]}")

    intent_model = IntentClassifier(alpha=0.6)
    intent_model.fit(
        [str(r["input"]) for r in intent_train],
        [str(r["label"]) for r in intent_train],
        metadata={"dataset_version": "1.0.0", "trained_at": trained_at, "leakage_count": 0},
    )
    intent_path = intent_model.save(artifacts_dir / "intent_model.json")

    # 2. Model B — Multi-label Domain Classifier
    domain_train = load_jsonl(datasets_dir / "training" / "domain_classification" / "domain_train.jsonl")
    domain_eval = load_jsonl(datasets_dir / "evaluation" / "domain_benchmarks" / "domain_eval.jsonl")
    domain_leaks = check_data_leakage(domain_train, domain_eval)
    if domain_leaks:
        raise ValueError(f"Data leakage detected in domain split: {domain_leaks[:3]}")

    domain_model = DomainClassifier(multi_label_threshold=0.16)
    domain_model.fit(
        [str(r["input"]) for r in domain_train],
        [r["label"] if isinstance(r["label"], list) else [str(r["label"])] for r in domain_train],
        metadata={"dataset_version": "1.0.0", "trained_at": trained_at, "leakage_count": 0},
    )
    domain_path = domain_model.save(artifacts_dir / "domain_model.json")

    # 3. Model D — Retrieval Ranker
    rank_train = load_jsonl(datasets_dir / "training" / "retrieval_ranking" / "ranking_train.jsonl")
    rank_feats = [
        extract_ranking_features(
            str(r["input"]),
            str(r.get("title", "")),
            str(r.get("passage", "")),
            bm25_score=float(r.get("bm25_score", 0.0)),
            domain_match=bool(r.get("domain_match", False)),
        )
        for r in rank_train
    ]
    rank_labels = [int(r["label"]) for r in rank_train]
    ranker_model = RetrievalRanker()
    ranker_model.fit(
        rank_feats,
        rank_labels,
        metadata={"dataset_version": "1.0.0", "trained_at": trained_at},
    )
    ranker_path = ranker_model.save(artifacts_dir / "ranker_model.json")

    # 4. Model E — Evidence Confidence Estimator
    conf_train = load_jsonl(datasets_dir / "training" / "answer_validation" / "confidence_train.jsonl")
    conf_feats = [dict(r["features"]) for r in conf_train]
    conf_labels = [int(r["label"]) for r in conf_train]
    conf_model = ConfidenceEstimator(abstain_threshold=0.38)
    conf_model.fit(
        conf_feats,
        conf_labels,
        metadata={"dataset_version": "1.0.0", "trained_at": trained_at},
    )
    conf_path = conf_model.save(artifacts_dir / "confidence_model.json")

    summary = {
        "trained_at": trained_at,
        "reproduction_command": ".\\.venv\\Scripts\\python.exe scripts/train_nexacore.py",
        "artifacts": {
            "intent_model": str(intent_path.name),
            "domain_model": str(domain_path.name),
            "ranker_model": str(ranker_path.name),
            "confidence_model": str(conf_path.name),
        },
        "training_counts": {
            "intent_classification": len(intent_train),
            "domain_classification": len(domain_train),
            "retrieval_ranking": len(rank_train),
            "confidence_estimation": len(conf_train),
        },
        "leakage_checks": {
            "intent_overlap": len(intent_leaks),
            "domain_overlap": len(domain_leaks),
        },
    }
    (artifacts_dir / "training_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
