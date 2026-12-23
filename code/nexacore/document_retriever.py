"""
Multi-Domain Knowledge Retriever combining BM25 lexical scoring with the
learned NexaCore RetrievalRanker (Model D).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from nexacore.knowledge_registry import KnowledgeEntry, KnowledgeRegistry
from nexacore.retrieval_ranker import DEFAULT_RANKER_MODEL_PATH, RetrievalRanker
from nexacore.text_normalizer import tokenize


@dataclass
class KnowledgeHit:
    entry_id: str
    domain: str
    title: str
    content: str
    source: str
    license: str
    dataset_version: str
    bm25_score: float
    learned_score: float
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "domain": self.domain,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "license": self.license,
            "dataset_version": self.dataset_version,
            "bm25_score": round(self.bm25_score, 4),
            "learned_score": round(self.learned_score, 4),
            "score": round(self.score, 4),
        }


class MultiDomainRetriever:
    """Offline BM25 + learned linear ranker over repository-owned domain packs."""

    def __init__(
        self,
        registry: Optional[KnowledgeRegistry] = None,
        ranker: Optional[RetrievalRanker] = None,
        *,
        k1: float = 1.4,
        b: float = 0.75,
    ) -> None:
        self.registry = registry or KnowledgeRegistry()
        if ranker is not None:
            self.ranker = ranker
        elif DEFAULT_RANKER_MODEL_PATH.is_file():
            self.ranker = RetrievalRanker.load(DEFAULT_RANKER_MODEL_PATH)
        else:
            self.ranker = RetrievalRanker()
        self.k1 = k1
        self.b = b
        self._entries: List[KnowledgeEntry] = self.registry.all_entries()
        self._doc_tokens: List[List[str]] = []
        self._doc_tfs: List[Counter[str]] = []
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 1.0
        self._build_index()

    def _build_index(self) -> None:
        n = len(self._entries)
        if n == 0:
            return
        df: Counter[str] = Counter()
        total_len = 0
        self._doc_tokens = []
        self._doc_tfs = []
        for entry in self._entries:
            text = f"{entry.title} {entry.question} {entry.content} {' '.join(entry.tags)}"
            toks = tokenize(text, remove_stopwords=True, include_bigrams=False)
            self._doc_tokens.append(toks)
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            total_len += len(toks)
            for term in tf:
                df[term] += 1
        self._avgdl = max(1.0, total_len / float(n))
        self._idf = {
            term: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def bm25_scores(self, query: str) -> List[float]:
        q_toks = tokenize(query, remove_stopwords=True, include_bigrams=False)
        if not q_toks or not self._entries:
            return [0.0] * len(self._entries)
        scores: List[float] = []
        for toks, tf in zip(self._doc_tokens, self._doc_tfs):
            dl = len(toks)
            sc = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f <= 0:
                    continue
                idf = self._idf.get(qt, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                sc += idf * ((f * (self.k1 + 1.0)) / max(1e-6, denom))
            scores.append(sc)
        return scores

    def retrieve(
        self,
        query: str,
        *,
        domains: Optional[Sequence[str]] = None,
        top_k: int = 3,
        use_learned_ranker: bool = True,
        min_bm25: float = 0.35,
    ) -> List[KnowledgeHit]:
        if not self._entries or not isinstance(query, str) or not query.strip():
            return []
        wanted = {d.strip().lower() for d in domains} if domains else set()
        raw_scores = self.bm25_scores(query)
        candidates = []
        for entry, bm25_sc in zip(self._entries, raw_scores):
            if bm25_sc < min_bm25:
                continue
            dom_match = bool(wanted and entry.domain in wanted)
            candidates.append((entry, entry.title, entry.content, bm25_sc, dom_match))
        if not candidates:
            return []

        if use_learned_ranker:
            ranked = self.ranker.rerank(query, candidates)
            hits = [
                KnowledgeHit(
                    entry_id=rc.item.entry_id,
                    domain=rc.item.domain,
                    title=rc.item.title,
                    content=rc.item.content,
                    source=rc.item.source,
                    license=rc.item.license,
                    dataset_version=rc.item.dataset_version,
                    bm25_score=rc.raw_bm25,
                    learned_score=rc.learned_score,
                    score=rc.learned_score,
                )
                for rc in ranked[:top_k]
            ]
            return hits

        candidates.sort(key=lambda c: -c[3])
        return [
            KnowledgeHit(
                entry_id=item.entry_id,
                domain=item.domain,
                title=item.title,
                content=item.content,
                source=item.source,
                license=item.license,
                dataset_version=item.dataset_version,
                bm25_score=bm25_sc,
                learned_score=0.0,
                score=bm25_sc,
            )
            for item, _t, _b, bm25_sc, _dm in candidates[:top_k]
        ]
