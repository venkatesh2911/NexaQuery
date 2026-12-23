"""
Model B: Multi-Label Domain Classifier (Word TF-IDF + Character N-Gram Centroid).

Identifies one or more knowledge domains for a user question across 12 domains:
aws, python, programming, databases, machine_learning, computer_science,
mathematics, networking, cybersecurity, science, business, engineering.

Pure Python stdlib, JSON-serializable, zero internet/LLM requirements.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nexacore.text_normalizer import SimpleTfidfVectorizer, cosine_sparse, normalize_text

DOMAINS: Tuple[str, ...] = (
    "aws",
    "python",
    "programming",
    "databases",
    "machine_learning",
    "computer_science",
    "mathematics",
    "networking",
    "cybersecurity",
    "science",
    "business",
    "engineering",
)

DEFAULT_DOMAIN_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "domain_model.json"


def _char_ngram_vector(text: str, *, n_min: int = 3, n_max: int = 5) -> Dict[str, float]:
    """L2-normalized sublinear char n-gram vector for morphological generalization."""
    norm = f" {normalize_text(text)} "
    if len(norm.strip()) < n_min:
        return {}
    counts: Counter[str] = Counter()
    for n in range(n_min, n_max + 1):
        if len(norm) < n:
            continue
        for i in range(len(norm) - n + 1):
            gram = norm[i : i + n]
            if "  " in gram or gram.strip() == "":
                continue
            counts[gram] += 1
    if not counts:
        return {}
    raw = {g: 1.0 + math.log(c) for g, c in counts.items()}
    mag = math.sqrt(sum(v * v for v in raw.values()))
    if mag <= 0.0:
        return {}
    return {g: v / mag for g, v in raw.items()}


@dataclass
class DomainPrediction:
    primary_domain: str
    domains: List[str]
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    source: str = "nexacore_domain_word_char_centroid"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_domain": self.primary_domain,
            "domains": list(self.domains),
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in sorted(self.scores.items(), key=lambda x: -x[1])[:5]},
            "source": self.source,
        }


class DomainClassifier:
    """Pure-Python multi-label Word TF-IDF + Character N-Gram centroid classifier."""

    def __init__(
        self,
        multi_label_threshold: float = 0.14,
        *,
        use_char_ngrams: bool = True,
        char_weight: float = 0.35,
    ) -> None:
        self.multi_label_threshold = float(multi_label_threshold)
        self.use_char_ngrams = bool(use_char_ngrams)
        self.char_weight = float(char_weight)
        self.vectorizer = SimpleTfidfVectorizer(max_features=8000, min_df=1, include_bigrams=True)
        self.centroids: Dict[str, Dict[str, float]] = {}
        self.char_centroids: Dict[str, Dict[str, float]] = {}
        self.domains: List[str] = list(DOMAINS)
        self.metadata: Dict[str, Any] = {}
        self.is_trained: bool = False

    def fit(
        self,
        texts: Sequence[str],
        label_lists: Sequence[Sequence[str]],
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "DomainClassifier":
        if len(texts) != len(label_lists) or not texts:
            raise ValueError("texts and label_lists must be non-empty sequences of equal length.")
        self.vectorizer.fit(texts)
        accum: Dict[str, Dict[str, float]] = {}
        char_accum: Dict[str, Dict[str, float]] = {}
        counts: Counter[str] = Counter()

        for text, lbls in zip(texts, label_lists):
            vec = self.vectorizer.transform_one(text)
            cvec = _char_ngram_vector(text) if self.use_char_ngrams else {}
            for lbl in lbls:
                clean_lbl = str(lbl).strip().lower()
                if not clean_lbl:
                    continue
                counts[clean_lbl] += 1
                bucket = accum.setdefault(clean_lbl, {})
                for term, w in vec.items():
                    bucket[term] = bucket.get(term, 0.0) + w
                if cvec:
                    cb = char_accum.setdefault(clean_lbl, {})
                    for gram, w in cvec.items():
                        cb[gram] = cb.get(gram, 0.0) + w

        self.domains = sorted(set(counts.keys()) | set(DOMAINS))
        self.centroids = {}
        for dom, term_sums in accum.items():
            norm = math.sqrt(sum(v * v for v in term_sums.values()))
            if norm > 0.0:
                self.centroids[dom] = {t: v / norm for t, v in term_sums.items()}

        self.char_centroids = {}
        if self.use_char_ngrams:
            for dom, gram_sums in char_accum.items():
                # Keep top 800 most distinctive char grams per domain for compact JSON artifacts
                top_grams = sorted(gram_sums.items(), key=lambda x: -x[1])[:800]
                norm = math.sqrt(sum(v * v for _g, v in top_grams))
                if norm > 0.0:
                    self.char_centroids[dom] = {g: v / norm for g, v in top_grams}

        self.metadata = dict(metadata or {})
        self.metadata.update(
            {
                "model_type": "tfidf_word_char_multilabel_centroid" if self.use_char_ngrams else "tfidf_multilabel_centroid",
                "use_char_ngrams": self.use_char_ngrams,
                "char_weight": self.char_weight,
                "vocab_size": len(self.vectorizer.vocabulary),
                "training_examples": len(texts),
                "domain_counts": dict(counts),
            }
        )
        self.is_trained = True
        return self

    def predict(self, text: str, *, top_k: int = 3) -> DomainPrediction:
        if not self.is_trained or not self.centroids:
            return DomainPrediction(
                primary_domain="unknown",
                domains=[],
                confidence=0.0,
                scores={},
                source="nexacore_domain_untrained",
            )
        vec = self.vectorizer.transform_one(text)
        cvec = _char_ngram_vector(text) if (self.use_char_ngrams and self.char_centroids) else {}
        if not vec and not cvec:
            return DomainPrediction(
                primary_domain="unknown",
                domains=[],
                confidence=0.0,
                scores={},
                source="nexacore_domain_empty_vec",
            )

        cw = self.char_weight if cvec else 0.0
        ww = 1.0 - cw
        raw_scores: Dict[str, float] = {}
        for dom in self.centroids:
            ws = cosine_sparse(vec, self.centroids[dom]) if vec else 0.0
            cs = cosine_sparse(cvec, self.char_centroids.get(dom, {})) if cvec else 0.0
            raw_scores[dom] = ww * ws + cw * cs

        ranked = sorted(raw_scores.items(), key=lambda item: -item[1])
        primary_dom, primary_score = ranked[0] if ranked else ("unknown", 0.0)
        if primary_score < 0.06:
            return DomainPrediction(
                primary_domain="unknown",
                domains=[],
                confidence=primary_score,
                scores=raw_scores,
                source="nexacore_domain_word_char_centroid" if self.use_char_ngrams else "nexacore_domain_tfidf_centroid",
            )

        matched = [
            dom for dom, sc in ranked[:top_k]
            if sc >= max(self.multi_label_threshold, primary_score * 0.62)
        ]
        if primary_dom not in matched:
            matched.insert(0, primary_dom)
        return DomainPrediction(
            primary_domain=primary_dom,
            domains=matched[:top_k],
            confidence=min(1.0, primary_score * 1.4),
            scores=raw_scores,
            source="nexacore_domain_word_char_centroid" if self.use_char_ngrams else "nexacore_domain_tfidf_centroid",
        )

    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path or DEFAULT_DOMAIN_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0.0",
            "multi_label_threshold": self.multi_label_threshold,
            "use_char_ngrams": self.use_char_ngrams,
            "char_weight": self.char_weight,
            "domains": self.domains,
            "centroids": self.centroids,
            "char_centroids": self.char_centroids,
            "vectorizer": self.vectorizer.to_dict(),
            "metadata": self.metadata,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "DomainClassifier":
        target = Path(path or DEFAULT_DOMAIN_MODEL_PATH)
        payload = json.loads(target.read_text(encoding="utf-8"))
        inst = cls(
            multi_label_threshold=float(payload.get("multi_label_threshold", 0.14)),
            use_char_ngrams=bool(payload.get("use_char_ngrams", False)),
            char_weight=float(payload.get("char_weight", 0.35)),
        )
        inst.domains = list(payload.get("domains") or DOMAINS)
        inst.centroids = {
            str(d): {str(t): float(w) for t, w in (cmap or {}).items()}
            for d, cmap in (payload.get("centroids") or {}).items()
        }
        inst.char_centroids = {
            str(d): {str(g): float(w) for g, w in (cmap or {}).items()}
            for d, cmap in (payload.get("char_centroids") or {}).items()
        }
        inst.vectorizer = SimpleTfidfVectorizer.from_dict(payload.get("vectorizer") or {})
        inst.metadata = dict(payload.get("metadata") or {})
        inst.is_trained = bool(inst.vectorizer.vocabulary and inst.centroids)
        return inst
