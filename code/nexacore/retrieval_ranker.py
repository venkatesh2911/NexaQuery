"""
Model D: Lightweight Learned Linear Retrieval Ranker.

Scores candidate passages using interpretable features:
- bm25_norm (normalized BM25 lexical score)
- token_coverage (fraction of query tokens appearing in title + body)
- title_overlap (fraction of query tokens appearing in title)
- phrase_match (1.0 if exact normalized query substring appears, else 0.0)
- domain_match (1.0 if passage domain matches predicted domain, else 0.0)

Trained via pairwise logistic regression on labeled (query, passage, relevant)
examples in pure Python stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nexacore.text_normalizer import normalize_text, tokenize

DEFAULT_RANKER_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "ranker_model.json"

FEATURE_NAMES: Tuple[str, ...] = (
    "bm25_norm",
    "token_coverage",
    "title_overlap",
    "phrase_match",
    "domain_match",
)


def _sigmoid(z: float) -> float:
    if z >= 30.0:
        return 1.0
    if z <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def extract_ranking_features(
    query: str,
    title: str,
    text: str,
    *,
    bm25_score: float = 0.0,
    domain_match: bool = False,
) -> Dict[str, float]:
    """Compute bounded [0, 1] ranking features for a (query, candidate) pair."""
    q_norm = normalize_text(query)
    t_norm = normalize_text(title)
    b_norm = normalize_text(text)
    q_toks = set(tokenize(query, remove_stopwords=True, include_bigrams=False))
    t_toks = set(tokenize(title, remove_stopwords=True, include_bigrams=False))
    b_toks = set(tokenize(text, remove_stopwords=True, include_bigrams=False))
    combined = t_toks | b_toks

    if not q_toks:
        coverage = 0.0
        title_ov = 0.0
    else:
        coverage = len(q_toks & combined) / float(len(q_toks))
        title_ov = len(q_toks & t_toks) / float(len(q_toks))

    phrase = 1.0 if (q_norm and len(q_norm) >= 4 and (q_norm in t_norm or q_norm in b_norm)) else 0.0
    # Smoothly bound BM25 score to [0, 1)
    bm25_norm = max(0.0, float(bm25_score)) / (max(0.0, float(bm25_score)) + 2.0)

    return {
        "bm25_norm": round(bm25_norm, 6),
        "token_coverage": round(coverage, 6),
        "title_overlap": round(title_ov, 6),
        "phrase_match": phrase,
        "domain_match": 1.0 if domain_match else 0.0,
    }


@dataclass
class RankedCandidate:
    item: Any
    raw_bm25: float
    learned_score: float
    features: Dict[str, float]


class RetrievalRanker:
    """Pure-Python logistic linear ranker for passage reranking."""

    def __init__(self) -> None:
        # Sensible defaults before fitting
        self.weights: Dict[str, float] = {
            "bm25_norm": 2.2,
            "token_coverage": 2.6,
            "title_overlap": 1.4,
            "phrase_match": 1.2,
            "domain_match": 0.9,
        }
        self.bias: float = -2.2
        self.metadata: Dict[str, Any] = {}
        self.is_trained: bool = False

    def score_features(self, features: Dict[str, float]) -> float:
        z = self.bias + sum(self.weights.get(k, 0.0) * float(features.get(k, 0.0)) for k in FEATURE_NAMES)
        return _sigmoid(z)

    def fit(
        self,
        feature_rows: Sequence[Dict[str, float]],
        labels: Sequence[int],
        *,
        epochs: int = 250,
        lr: float = 0.2,
        l2: float = 0.01,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "RetrievalRanker":
        if len(feature_rows) != len(labels) or not feature_rows:
            raise ValueError("feature_rows and labels must be non-empty sequences of equal length.")
        n = float(len(labels))
        w = {k: 0.5 for k in FEATURE_NAMES}
        b = -0.5

        for _ in range(epochs):
            grad_w = {k: 0.0 for k in FEATURE_NAMES}
            grad_b = 0.0
            for feats, y in zip(feature_rows, labels):
                z = b + sum(w[k] * float(feats.get(k, 0.0)) for k in FEATURE_NAMES)
                pred = _sigmoid(z)
                err = pred - float(y)
                for k in FEATURE_NAMES:
                    grad_w[k] += err * float(feats.get(k, 0.0))
                grad_b += err
            for k in FEATURE_NAMES:
                w[k] -= lr * ((grad_w[k] / n) + l2 * w[k])
            b -= lr * (grad_b / n)

        self.weights = {k: round(v, 6) for k, v in w.items()}
        self.bias = round(b, 6)
        self.metadata = dict(metadata or {})
        self.metadata.update(
            {
                "model_type": "logistic_linear_ranker",
                "training_pairs": len(labels),
                "positive_pairs": sum(int(y) for y in labels),
                "negative_pairs": len(labels) - sum(int(y) for y in labels),
                "epochs": epochs,
            }
        )
        self.is_trained = True
        return self

    def rerank(
        self,
        query: str,
        candidates: Sequence[Tuple[Any, str, str, float, bool]],
    ) -> List[RankedCandidate]:
        """
        candidates: sequence of (item, title, text, bm25_score, domain_match).
        Returns RankedCandidate list sorted by descending learned_score.
        """
        scored: List[RankedCandidate] = []
        for item, title, text, bm25_sc, dom_match in candidates:
            feats = extract_ranking_features(
                query, title, text, bm25_score=bm25_sc, domain_match=dom_match
            )
            sc = self.score_features(feats)
            scored.append(
                RankedCandidate(
                    item=item,
                    raw_bm25=float(bm25_sc),
                    learned_score=round(sc, 4),
                    features=feats,
                )
            )
        scored.sort(key=lambda c: (-c.learned_score, -c.raw_bm25))
        return scored

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path or DEFAULT_RANKER_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0.0",
            "features": list(FEATURE_NAMES),
            "weights": self.weights,
            "bias": self.bias,
            "metadata": self.metadata,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "RetrievalRanker":
        target = Path(path or DEFAULT_RANKER_MODEL_PATH)
        payload = json.loads(target.read_text(encoding="utf-8"))
        inst = cls()
        inst.weights = {str(k): float(v) for k, v in (payload.get("weights") or {}).items()}
        inst.bias = float(payload.get("bias", -2.2))
        inst.metadata = dict(payload.get("metadata") or {})
        inst.is_trained = True
        return inst
