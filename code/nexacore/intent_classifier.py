"""
Model A: Project-owned Intent Classifier (TF-IDF + Multinomial Naive Bayes).

Predicts: DOCUMENT, DATABASE, HYBRID, GENERAL, CLARIFICATION, UNSUPPORTED.
Pure Python stdlib, JSON-serializable, zero internet/LLM requirements.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nexacore.text_normalizer import SimpleTfidfVectorizer, tokenize

INTENTS: Tuple[str, ...] = (
    "DOCUMENT",
    "DATABASE",
    "HYBRID",
    "GENERAL",
    "CLARIFICATION",
    "UNSUPPORTED",
)

DEFAULT_INTENT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "intent_model.json"


@dataclass
class IntentPrediction:
    intent: str
    confidence: float
    probabilities: Dict[str, float] = field(default_factory=dict)
    source: str = "nexacore_intent_nb"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "source": self.source,
        }


class IntentClassifier:
    """Lightweight TF-IDF + Multinomial Naive Bayes intent classifier."""

    def __init__(self, alpha: float = 0.6) -> None:
        self.alpha = float(alpha)
        self.vectorizer = SimpleTfidfVectorizer(max_features=4000, min_df=1, include_bigrams=True)
        self.class_priors: Dict[str, float] = {}
        self.feature_log_probs: Dict[str, Dict[str, float]] = {}
        self.default_log_probs: Dict[str, float] = {}
        self.classes: List[str] = list(INTENTS)
        self.metadata: Dict[str, Any] = {}
        self.is_trained: bool = False

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "IntentClassifier":
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty sequences of equal length.")
        self.vectorizer.fit(texts)
        vocab = self.vectorizer.vocabulary
        vocab_size = max(1, len(vocab))

        label_counts: Counter[str] = Counter(labels)
        total = float(len(labels))
        self.classes = sorted(set(labels) | set(INTENTS))
        self.class_priors = {
            cls: math.log((label_counts.get(cls, 0) + 1.0) / (total + len(self.classes)))
            for cls in self.classes
        }

        weighted_counts: Dict[str, Dict[str, float]] = {cls: {} for cls in self.classes}
        class_totals: Dict[str, float] = {cls: 0.0 for cls in self.classes}

        for text, lbl in zip(texts, labels):
            vec = self.vectorizer.transform_one(text)
            bucket = weighted_counts[lbl]
            for term, weight in vec.items():
                # Boost TF-IDF weight slightly for sharper short-query separation
                w = float(weight) * 3.0
                bucket[term] = bucket.get(term, 0.0) + w
                class_totals[lbl] += w

        self.feature_log_probs = {}
        self.default_log_probs = {}
        for cls in self.classes:
            denom = class_totals[cls] + self.alpha * vocab_size
            self.default_log_probs[cls] = math.log(self.alpha / denom)
            self.feature_log_probs[cls] = {
                term: math.log((w + self.alpha) / denom)
                for term, w in weighted_counts[cls].items()
            }

        self.metadata = dict(metadata or {})
        self.metadata.update(
            {
                "model_type": "tfidf_multinomial_nb",
                "alpha": self.alpha,
                "vocab_size": len(vocab),
                "training_examples": len(texts),
                "class_distribution": dict(label_counts),
            }
        )
        self.is_trained = True
        return self

    def predict(self, text: str) -> IntentPrediction:
        if not self.is_trained:
            return IntentPrediction(
                intent="CLARIFICATION",
                confidence=0.0,
                probabilities={cls: 1.0 / len(INTENTS) for cls in INTENTS},
                source="nexacore_intent_untrained",
            )
        vec = self.vectorizer.transform_one(text)
        if not vec:
            return IntentPrediction(
                intent="UNSUPPORTED",
                confidence=0.35,
                probabilities={cls: (0.35 if cls == "UNSUPPORTED" else 0.13) for cls in self.classes},
                source="nexacore_intent_nb_empty_vec",
            )

        log_scores: Dict[str, float] = {}
        for cls in self.classes:
            score = self.class_priors.get(cls, -5.0)
            feat_map = self.feature_log_probs.get(cls, {})
            d_lp = self.default_log_probs.get(cls, -8.0)
            for term, weight in vec.items():
                score += (feat_map.get(term, d_lp)) * float(weight) * 3.0
            log_scores[cls] = score

        max_ls = max(log_scores.values())
        exps = {cls: math.exp(sc - max_ls) for cls, sc in log_scores.items()}
        z = sum(exps.values()) or 1.0
        probs = {cls: v / z for cls, v in exps.items()}
        best_cls = max(probs.items(), key=lambda item: item[1])[0]
        return IntentPrediction(
            intent=best_cls,
            confidence=probs[best_cls],
            probabilities=probs,
            source="nexacore_intent_nb",
        )

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path or DEFAULT_INTENT_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0.0",
            "alpha": self.alpha,
            "classes": self.classes,
            "class_priors": self.class_priors,
            "default_log_probs": self.default_log_probs,
            "feature_log_probs": self.feature_log_probs,
            "vectorizer": self.vectorizer.to_dict(),
            "metadata": self.metadata,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "IntentClassifier":
        target = Path(path or DEFAULT_INTENT_MODEL_PATH)
        payload = json.loads(target.read_text(encoding="utf-8"))
        inst = cls(alpha=float(payload.get("alpha", 0.6)))
        inst.classes = list(payload.get("classes") or INTENTS)
        inst.class_priors = {str(k): float(v) for k, v in (payload.get("class_priors") or {}).items()}
        inst.default_log_probs = {str(k): float(v) for k, v in (payload.get("default_log_probs") or {}).items()}
        inst.feature_log_probs = {
            str(cls_k): {str(tk): float(tv) for tk, tv in (fmap or {}).items()}
            for cls_k, fmap in (payload.get("feature_log_probs") or {}).items()
        }
        inst.vectorizer = SimpleTfidfVectorizer.from_dict(payload.get("vectorizer") or {})
        inst.metadata = dict(payload.get("metadata") or {})
        inst.is_trained = bool(inst.vectorizer.vocabulary and inst.classes)
        return inst
