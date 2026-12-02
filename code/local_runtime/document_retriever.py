"""
Genuine local document retrieval adapter over assets/knowledgebase_data_source/ec2_dg.zip.

Uses deterministic lexical keyword ranking (NOT semantic vector embeddings).
Preserves original document IDs, URLs, Topics, and text while excluding
.ipynb_checkpoints artifacts and rejecting archive path traversal.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_KB_ZIP_PATH = (
    ROOT_DIR / "assets" / "knowledgebase_data_source" / "ec2_dg.zip"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "how", "i", "in", "is", "it", "its", "of", "on", "or", "say",
        "that", "the", "this", "to", "what", "when", "where", "which", "who",
        "why", "will", "with", "you", "your", "about", "can", "explain", "tell",
        "me", "official", "documentation", "doc", "docs",
    }
)


_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "firewall": ("security", "group", "rules"),
    "ssh": ("key", "pair", "connect"),
    "vm": ("instance", "ec2"),
    "disk": ("ebs", "storage", "volume"),
    "volume": ("ebs", "storage"),
}

MAX_QUERY_CHARS = 1000


def _normalize_token(token: str) -> str:
    """Light morphological normalization for English plurals (e.g., pairs -> pair)."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is", "os", "as")):
        return token[:-1]
    return token


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [_normalize_token(t) for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _expand_query_terms(terms: List[str]) -> List[Tuple[str, float]]:
    """Return weighted query terms: explicit user terms (1.0) > synonyms (0.35)."""
    weights: Dict[str, float] = {}
    for t in terms:
        weights[t] = 1.0
    for t in terms:
        for syn in _SYNONYMS.get(t, ()):
            norm_syn = _normalize_token(syn)
            if norm_syn not in weights:
                weights[norm_syn] = 0.35
    return list(weights.items())


def _is_safe_archive_member(name: str) -> bool:
    if not name or name.startswith(("/", "\\")):
        return False
    parts = Path(name.replace("\\", "/")).parts
    return ".." not in parts


@dataclass(frozen=True)
class LocalDocumentHit:
    document_id: str
    topic: str
    url: str
    text: str
    excerpt: str
    score: float
    source_type: str = "static_snapshot"
    freshness_status: str = "unknown"
    license: str = "UNKNOWN"
    capture_date: str = "UNKNOWN"
    retrieval_method: str = "lexical_keyword_ranking"


class LocalDocumentRetriever:
    """Lexical keyword retriever backed by the bundled ec2_dg.zip archive."""

    def __init__(self, zip_path: Path = DEFAULT_KB_ZIP_PATH) -> None:
        self.zip_path = zip_path
        self.documents: List[Dict[str, str]] = []
        self.skipped_checkpoints: int = 0
        self.malformed_count: int = 0
        self._idf: Dict[str, float] = {}
        self._avg_body_len: float = 1.0
        self._load_archive()

    def _load_archive(self) -> None:
        if not self.zip_path.exists():
            raise FileNotFoundError(f"Knowledge base archive not found: {self.zip_path}")

        docs: List[Dict[str, str]] = []
        df: Dict[str, int] = {}
        try:
            with zipfile.ZipFile(self.zip_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if not _is_safe_archive_member(info.filename):
                        raise ValueError(
                            f"Unsafe archive entry path rejected: {info.filename}"
                        )
                    if ".ipynb_checkpoints/" in info.filename:
                        self.skipped_checkpoints += 1
                        continue
                    raw = zf.read(info.filename).decode("utf-8", errors="replace")
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        self.malformed_count += 1
                        continue
                    if not isinstance(obj, dict):
                        self.malformed_count += 1
                        continue
                    topic = " ".join(str(obj.get("Topic") or "").split())
                    url = str(obj.get("Url") or "").strip()
                    text = str(obj.get("Content") or obj.get("Concent") or "").strip()
                    if not topic or not url.startswith(("http://", "https://")) or not text:
                        self.malformed_count += 1
                        continue
                    topic_tokens = _tokenize(topic)
                    body_tokens = _tokenize(text)
                    topic_set = frozenset(topic_tokens)
                    body_counts: Dict[str, int] = {}
                    for tok in body_tokens:
                        body_counts[tok] = body_counts.get(tok, 0) + 1

                    docs.append(
                        {
                            "document_id": info.filename,
                            "topic": topic,
                            "url": url,
                            "text": text,
                            "topic_set": topic_set,
                            "body_counts": body_counts,
                            "body_len": len(body_tokens),
                        }
                    )
                    for term in topic_set | body_counts.keys():
                        df[term] = df.get(term, 0) + 1
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Corrupted knowledge base archive: {exc}") from exc

        if not docs:
            raise ValueError("Knowledge base archive contains 0 valid documents.")

        self.documents = docs
        n_docs = max(1, len(docs))
        total_body_len = sum(d["body_len"] for d in docs)
        self._avg_body_len = max(1.0, total_body_len / n_docs)
        self._idf = {
            term: math.log((n_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        timeout_seconds: float = 5.0,
    ) -> List[LocalDocumentHit]:
        """Return top-k URL-deduplicated lexical matches from ec2_dg.zip."""
        if not isinstance(query, str) or not query.strip():
            return []
        deadline = time.monotonic() + max(0.01, timeout_seconds)
        bounded_query = query.strip()[:MAX_QUERY_CHARS]
        raw_terms = [
            t
            for t in re.findall(r"[a-z0-9]+", bounded_query.lower())
            if len(t) > 1 and t not in _STOPWORDS
        ]
        base_terms = [_normalize_token(t) for t in raw_terms]
        if not base_terms:
            return []
        weighted_terms = _expand_query_terms(base_terms)
        clean_phrase = " ".join(raw_terms)

        scored: List[tuple[float, Dict[str, Any]]] = []
        for idx, doc in enumerate(self.documents):
            if idx % 50 == 0 and time.monotonic() > deadline:
                raise TimeoutError("Local document retrieval exceeded time budget.")
            topic_set = doc["topic_set"]
            body_counts = doc["body_counts"]
            body_len = doc["body_len"]

            score = 0.0
            dl_norm = 0.25 + 0.75 * (body_len / self._avg_body_len)
            for term, weight in weighted_terms:
                idf = self._idf.get(term, 1.0)
                if term in topic_set:
                    score += weight * 3.0 * idf
                tf = body_counts.get(term, 0)
                if tf > 0:
                    bm25_tf = (tf * 2.2) / (tf + 1.2 * dl_norm)
                    score += weight * bm25_tf * idf

            topic_lower = doc["topic"].lower()
            if clean_phrase and topic_lower == clean_phrase:
                score += 12.0
            elif clean_phrase and clean_phrase in topic_lower:
                score += 5.0

            if score > 0.0:
                scored.append((score, doc))

        scored.sort(key=lambda item: (-item[0], item[1]["document_id"]))
        hits: List[LocalDocumentHit] = []
        seen_urls: set[str] = set()
        for score, doc in scored:
            if doc["url"] in seen_urls:
                continue
            seen_urls.add(doc["url"])
            clean_body = " ".join(doc["text"].split())
            excerpt = clean_body[:450] + ("..." if len(clean_body) > 450 else "")
            hits.append(
                LocalDocumentHit(
                    document_id=doc["document_id"],
                    topic=doc["topic"],
                    url=doc["url"],
                    text=doc["text"],
                    excerpt=excerpt,
                    score=round(score, 4),
                )
            )
            if len(hits) >= max(1, top_k):
                break
        return hits

