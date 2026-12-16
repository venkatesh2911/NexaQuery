"""
Genuine local document retrieval adapter over assets/knowledgebase_data_source/ec2_dg.zip.

Uses deterministic lexical keyword ranking (NOT semantic vector embeddings).
Preserves original document IDs, URLs, Topics, and text while excluding
.ipynb_checkpoints artifacts and rejecting archive path traversal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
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
MAX_ARCHIVE_ENTRIES = 5000
MAX_ENTRY_BYTES = 2_000_000
MAX_TOTAL_UNCOMPRESSED_BYTES = 100_000_000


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


def _clean_document_text(text: str, topic: str = "") -> str:
    """Normalize whitespace and strip repeated AWS doc header/breadcrumb boilerplate."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return ""

    # Strip duplicated "<Title> - Amazon Elastic Compute Cloud" header prefixes
    cleaned = re.sub(
        r"^(?P<hdr>.{4,140}?\s-\sAmazon Elastic Compute Cloud)\s+(?P=hdr)\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^.{4,140}?\s-\sAmazon Elastic Compute Cloud\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip AWS navigation breadcrumbs (e.g., "Documentation Amazon EC2 User Guide Overview")
    cleaned = re.sub(
        r"^(?:Amazon Elastic Compute Cloud\s+)?Documentation\s+Amazon EC2\s+(?:User Guide|API Reference)\s+(?:Overview\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip repeated leading topic title if it immediately precedes body sentences
    norm_topic = " ".join(str(topic or "").split())
    if norm_topic:
        escaped = re.escape(norm_topic)
        cleaned = re.sub(
            rf"^{escaped}(?:\s+for\s+your\s+EC2\s+instances?)?\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
    return cleaned.strip() or " ".join(str(text or "").split())


def _extract_relevant_excerpt(
    cleaned_text: str,
    query_terms: List[str],
    max_chars: int = 480,
) -> str:
    """Select non-redundant, query-relevant sentences in document order without inventing text."""
    if not cleaned_text:
        return ""
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", cleaned_text)
        if s.strip()
    ]
    if not sentences:
        return cleaned_text[:max_chars] + ("..." if len(cleaned_text) > max_chars else "")

    # Deduplicate identical sentences while preserving order
    unique_sentences: List[str] = []
    seen_norm: set[str] = set()
    for s in sentences:
        key = s.lower()
        if key not in seen_norm:
            seen_norm.add(key)
            unique_sentences.append(s)

    q_set = set(query_terms)
    scored_idx: List[Tuple[float, int]] = []
    for idx, sent in enumerate(unique_sentences):
        s_tokens = set(_tokenize(sent))
        overlap = len(q_set & s_tokens)
        # Preserve cohesive lead overview sentences on near-ties
        pos_bonus = max(0.0, 2.2 - idx * 0.65)
        scored_idx.append((float(overlap) + pos_bonus, idx))

    # Pick highest-scoring sentences up to max_chars, then order by appearance
    selected: List[int] = []
    total_len = 0
    for _score, idx in sorted(scored_idx, key=lambda x: (-x[0], x[1])):
        sent_len = len(unique_sentences[idx]) + (1 if selected else 0)
        if selected and total_len + sent_len > max_chars:
            continue
        if not selected and len(unique_sentences[idx]) > max_chars:
            return unique_sentences[idx][: max_chars - 3].rstrip() + "..."
        selected.append(idx)
        total_len += sent_len
        if total_len >= max_chars - 40:
            break

    if not selected:
        return cleaned_text[:max_chars] + ("..." if len(cleaned_text) > max_chars else "")

    ordered = [unique_sentences[i] for i in sorted(selected)]
    return " ".join(ordered)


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
        self.typo_concent_key_count: int = 0
        self.unique_url_count: int = 0
        self.loaded_at: str = "UNKNOWN"
        self.sample_urls: List[str] = []
        self._idf: Dict[str, float] = {}
        self._avg_body_len: float = 1.0
        self._load_archive()

    def _load_archive(self) -> None:
        if not self.zip_path.exists():
            raise FileNotFoundError(f"Knowledge base archive not found: {self.zip_path}")

        docs: List[Dict[str, str]] = []
        df: Dict[str, int] = {}
        total_uncompressed = 0
        try:
            with zipfile.ZipFile(self.zip_path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > MAX_ARCHIVE_ENTRIES:
                    raise ValueError(
                        f"Archive entry count ({len(infos)}) exceeds safety limit ({MAX_ARCHIVE_ENTRIES})."
                    )
                for info in infos:
                    if info.is_dir():
                        continue
                    if not _is_safe_archive_member(info.filename):
                        raise ValueError(
                            f"Unsafe archive entry path rejected: {info.filename}"
                        )
                    if ".ipynb_checkpoints/" in info.filename:
                        self.skipped_checkpoints += 1
                        continue
                    if info.file_size > MAX_ENTRY_BYTES:
                        raise ValueError(
                            f"Archive entry '{info.filename}' exceeds max size limit ({MAX_ENTRY_BYTES} bytes)."
                        )
                    total_uncompressed += int(info.file_size or 0)
                    if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
                        raise ValueError(
                            f"Archive total uncompressed size exceeds safety limit ({MAX_TOTAL_UNCOMPRESSED_BYTES} bytes)."
                        )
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
                    if "Concent" in obj and "Content" not in obj:
                        self.typo_concent_key_count += 1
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
        seen_urls = list(dict.fromkeys(d["url"] for d in docs if d.get("url")))
        self.unique_url_count = len(seen_urls)
        self.sample_urls = seen_urls[:3]
        self.loaded_at = datetime.now(timezone.utc).isoformat()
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
        min_score: float = 0.0,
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

            # Favor concise canonical topic matches over long unrelated task titles
            if topic_set:
                topic_coverage = len(set(base_terms) & topic_set) / len(topic_set)
                score += topic_coverage * 4.0

            if score > 0.0:
                scored.append((score, doc))

        scored.sort(key=lambda item: (-item[0], item[1]["document_id"]))
        hits: List[LocalDocumentHit] = []
        seen_urls: set[str] = set()
        for score, doc in scored:
            if score < min_score:
                continue
            if doc["url"] in seen_urls:
                continue
            seen_urls.add(doc["url"])
            clean_body = _clean_document_text(doc["text"], doc["topic"])
            excerpt = _extract_relevant_excerpt(clean_body, base_terms, max_chars=560)
            hits.append(
                LocalDocumentHit(
                    document_id=doc["document_id"],
                    topic=doc["topic"],
                    url=doc["url"],
                    text=clean_body,
                    excerpt=excerpt,
                    score=round(score, 4),
                )
            )
            if len(hits) >= max(1, top_k):
                break
        return hits

