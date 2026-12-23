"""
Text normalization, tokenization, entity extraction, and pure-Python TF-IDF vectorizer.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
        "was", "were", "will", "with", "this", "these", "those", "do", "does",
        "did", "can", "could", "would", "should", "me", "my", "our", "your",
        "please", "tell", "about", "what", "which", "who", "whom", "where",
    }
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9._\-/\s$]+")
_WHITESPACE_RE = re.compile(r"\s+")
_INSTANCE_TYPE_RE = re.compile(
    r"\b([a-z][0-9][a-z0-9\-]*\.(?:nano|micro|small|medium|large|[0-9]*xlarge|metal(?:-[0-9]+xl)?))\b",
    re.IGNORECASE,
)
_REGION_RE = re.compile(
    r"\b((?:us|eu|ap|sa|ca|me|af|il)-(?:north|south|east|west|central|northeast|northwest|southeast|southwest)-[1-9])\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![a-z0-9.])\$?(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")


def normalize_text(text: Any) -> str:
    """Lowercase, normalize punctuation, and collapse whitespace safely."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().replace("`", " ").replace("'", " ")
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    include_bigrams: bool = False,
) -> List[str]:
    """Tokenize normalized text into unigrams and optional bigrams."""
    norm = normalize_text(text)
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens: List[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _STOPWORDS:
            continue
        if len(tok) <= 1 and not tok.isdigit():
            continue
        tokens.append(tok)
    if include_bigrams and len(tokens) >= 2:
        bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        tokens.extend(bigrams)
    # Add generalizable entity-class tokens so unseen EC2 instances/regions/prices
    # generalize cleanly in pure-Python TF-IDF classifiers.
    if _INSTANCE_TYPE_RE.search(text or ""):
        tokens.append("__ec2_instance__")
        tokens.append("__ec2_instance__")
    if _REGION_RE.search(text or ""):
        tokens.append("__aws_region__")
    if "$" in (text or ""):
        tokens.append("__dollar_amount__")
    return tokens


def extract_entities(text: str) -> Dict[str, Any]:
    """Extract deterministic AWS/EC2 and structured query entities."""
    raw = text if isinstance(text, str) else ""
    lowered = raw.lower()
    instance_types = list(dict.fromkeys(m.lower() for m in _INSTANCE_TYPE_RE.findall(raw)))
    regions = list(dict.fromkeys(m.lower() for m in _REGION_RE.findall(raw)))
    os_hits = [
        name for name in ("linux", "windows", "rhel", "suse", "ubuntu")
        if re.search(rf"\b{name}\b", lowered)
    ]
    pricing_terms = [
        t for t in ("on-demand", "on demand", "reserved", "spot", "hourly", "monthly", "1-year", "one-year")
        if t in lowered
    ]
    doc_ref_hits = [
        t for t in ("uploaded document", "my document", "my pdf", "uploaded csv", "my csv", "in documents", "aws documentation", "documentation")
        if t in lowered
    ]
    numbers = [float(n) for n in _NUMBER_RE.findall(raw)[:10]]
    return {
        "instance_types": instance_types,
        "regions": regions,
        "operating_systems": os_hits,
        "pricing_terms": pricing_terms,
        "doc_references": doc_ref_hits,
        "numbers": numbers,
    }


class SimpleTfidfVectorizer:
    """
    Lightweight, JSON-serializable TF-IDF vectorizer in pure Python stdlib.
    Supports unigrams + bigrams, sublinear TF, and L2 normalization.
    """

    def __init__(
        self,
        *,
        max_features: int = 4000,
        min_df: int = 1,
        include_bigrams: bool = True,
        remove_stopwords: bool = True,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.include_bigrams = include_bigrams
        self.remove_stopwords = remove_stopwords
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

    def fit(self, documents: Sequence[str]) -> "SimpleTfidfVectorizer":
        n_docs = len(documents)
        if n_docs == 0:
            self.vocabulary = {}
            self.idf = {}
            return self
        df_counts: Counter[str] = Counter()
        for doc in documents:
            seen = set(
                tokenize(
                    doc,
                    remove_stopwords=self.remove_stopwords,
                    include_bigrams=self.include_bigrams,
                )
            )
            for tok in seen:
                df_counts[tok] += 1
        eligible = [(tok, df) for tok, df in df_counts.items() if df >= self.min_df]
        eligible.sort(key=lambda item: (-item[1], item[0]))
        selected = eligible[: self.max_features]
        self.vocabulary = {tok: idx for idx, (tok, _df) in enumerate(selected)}
        self.idf = {
            tok: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for tok, df in selected
        }
        return self

    def transform_one(self, text: str) -> Dict[str, float]:
        """Return sparse L2-normalized TF-IDF vector {term: weight}."""
        if not self.vocabulary:
            return {}
        toks = tokenize(
            text,
            remove_stopwords=self.remove_stopwords,
            include_bigrams=self.include_bigrams,
        )
        counts = Counter(t for t in toks if t in self.vocabulary)
        if not counts:
            return {}
        raw_vec: Dict[str, float] = {}
        for tok, cnt in counts.items():
            tf = 1.0 + math.log(cnt)
            raw_vec[tok] = tf * self.idf[tok]
        norm = math.sqrt(sum(v * v for v in raw_vec.values()))
        if norm <= 0.0:
            return {}
        return {tok: v / norm for tok, v in raw_vec.items()}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "include_bigrams": self.include_bigrams,
            "remove_stopwords": self.remove_stopwords,
            "vocabulary": self.vocabulary,
            "idf": self.idf,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SimpleTfidfVectorizer":
        vec = cls(
            max_features=int(payload.get("max_features", 4000)),
            min_df=int(payload.get("min_df", 1)),
            include_bigrams=bool(payload.get("include_bigrams", True)),
            remove_stopwords=bool(payload.get("remove_stopwords", True)),
        )
        vec.vocabulary = {str(k): int(v) for k, v in (payload.get("vocabulary") or {}).items()}
        vec.idf = {str(k): float(v) for k, v in (payload.get("idf") or {}).items()}
        return vec


def cosine_sparse(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Cosine similarity for already L2-normalized sparse vectors."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())
