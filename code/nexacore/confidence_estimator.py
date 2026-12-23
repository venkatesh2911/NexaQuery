"""
Model E: Evidence Confidence Estimator (pure-Python logistic calibration model).

Evaluates whether retrieved evidence sufficiently supports answering a question.
IMPORTANT: Confidence is a statistical support estimate, NOT a guarantee of factual truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

DEFAULT_CONFIDENCE_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "confidence_model.json"

CONFIDENCE_FEATURES: Tuple[str, ...] = (
    "has_doc_evidence",
    "has_db_evidence",
    "both_required_met",
    "top_retrieval_score",
    "citation_valid",
    "sql_executed",
    "missing_required_branch",
)


def _sigmoid(z: float) -> float:
    if z >= 30.0:
        return 1.0
    if z <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class EvidenceConfidenceResult:
    score: float
    level: str  # "HIGH" | "MEDIUM" | "LOW" | "INSUFFICIENT"
    should_abstain: bool
    note: str
    features: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "level": self.level,
            "should_abstain": self.should_abstain,
            "note": self.note,
            "features": {k: round(v, 4) for k, v in self.features.items()},
        }


class ConfidenceEstimator:
    """Lightweight logistic evidence-support confidence estimator."""

    def __init__(self, abstain_threshold: float = 0.38) -> None:
        self.abstain_threshold = float(abstain_threshold)
        self.weights: Dict[str, float] = {
            "has_doc_evidence": 1.3,
            "has_db_evidence": 1.5,
            "both_required_met": 1.4,
            "top_retrieval_score": 1.2,
            "citation_valid": 1.1,
            "sql_executed": 0.9,
            "missing_required_branch": -3.0,
        }
        self.bias: float = -1.6
        self.metadata: Dict[str, Any] = {}
        self.is_trained: bool = False

    def fit(
        self,
        feature_rows: Sequence[Dict[str, float]],
        labels: Sequence[int],
        *,
        epochs: int = 300,
        lr: float = 0.18,
        l2: float = 0.01,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "ConfidenceEstimator":
        if len(feature_rows) != len(labels) or not feature_rows:
            raise ValueError("feature_rows and labels must be non-empty sequences of equal length.")
        n = float(len(labels))
        w = {k: 0.2 for k in CONFIDENCE_FEATURES}
        w["missing_required_branch"] = -0.8
        b = -0.5

        for _ in range(epochs):
            gw = {k: 0.0 for k in CONFIDENCE_FEATURES}
            gb = 0.0
            for feats, y in zip(feature_rows, labels):
                z = b + sum(w[k] * float(feats.get(k, 0.0)) for k in CONFIDENCE_FEATURES)
                err = _sigmoid(z) - float(y)
                for k in CONFIDENCE_FEATURES:
                    gw[k] += err * float(feats.get(k, 0.0))
                gb += err
            for k in CONFIDENCE_FEATURES:
                w[k] -= lr * ((gw[k] / n) + l2 * w[k])
            b -= lr * (gb / n)

        self.weights = {k: round(v, 6) for k, v in w.items()}
        self.bias = round(b, 6)
        self.metadata = dict(metadata or {})
        self.metadata.update(
            {
                "model_type": "logistic_evidence_confidence",
                "training_examples": len(labels),
                "epochs": epochs,
            }
        )
        self.is_trained = True
        return self

    def estimate(self, features: Dict[str, float]) -> EvidenceConfidenceResult:
        z = self.bias + sum(self.weights.get(k, 0.0) * float(features.get(k, 0.0)) for k in CONFIDENCE_FEATURES)
        sc = _sigmoid(z)
        if float(features.get("missing_required_branch", 0.0)) >= 1.0:
            sc = min(sc, 0.35)
        if sc >= 0.78:
            level = "HIGH"
        elif sc >= 0.52:
            level = "MEDIUM"
        elif sc >= self.abstain_threshold:
            level = "LOW"
        else:
            level = "INSUFFICIENT"
        abstain = sc < self.abstain_threshold
        return EvidenceConfidenceResult(
            score=sc,
            level=level,
            should_abstain=abstain,
            note="Statistical evidence-support estimate (not a guarantee of factual truth).",
            features={k: float(features.get(k, 0.0)) for k in CONFIDENCE_FEATURES},
        )

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path or DEFAULT_CONFIDENCE_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0.0",
            "abstain_threshold": self.abstain_threshold,
            "features": list(CONFIDENCE_FEATURES),
            "weights": self.weights,
            "bias": self.bias,
            "metadata": self.metadata,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ConfidenceEstimator":
        target = Path(path or DEFAULT_CONFIDENCE_MODEL_PATH)
        payload = json.loads(target.read_text(encoding="utf-8"))
        inst = cls(abstain_threshold=float(payload.get("abstain_threshold", 0.38)))
        inst.weights = {str(k): float(v) for k, v in (payload.get("weights") or {}).items()}
        inst.bias = float(payload.get("bias", -1.6))
        inst.metadata = dict(payload.get("metadata") or {})
        inst.is_trained = True
        return inst
