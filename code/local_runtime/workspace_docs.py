"""Workspace document ingestion, chunking, indexing, and lexical/BM25 retrieval.

Supports PDF, DOCX, TXT, Markdown, and CSV uploads with strict file validation,
SHA-256 duplicate detection, overlapping chunking, workspace-scoped indexing,
re-indexing, deletion, and grounded citation output.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docx import Document as DocxDocument
from pypdf import PdfReader

try:
    from workspace_store import WorkspaceStore, WorkspaceValidationError
except ImportError:  # pragma: no cover
    from code.local_runtime.workspace_store import (  # type: ignore
        WorkspaceStore,
        WorkspaceValidationError,
    )


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per document
ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".md", ".markdown", ".csv"})
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150

_TOKEN_RE = re.compile(r"[a-z0-9_.-]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "can",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "into",
        "about",
        "and",
        "or",
        "but",
        "if",
        "then",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "what",
        "which",
        "who",
        "how",
        "when",
        "where",
        "why",
    }
)


class DocumentIngestionError(WorkspaceValidationError):
    """Raised when an uploaded document fails validation or text extraction."""


def sanitize_filename(filename: str) -> str:
    base = Path((filename or "").strip()).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip()
    if not cleaned:
        raise DocumentIngestionError("Filename is empty or invalid.")
    return cleaned[:160]


def validate_file_upload(filename: str, raw_bytes: bytes) -> Tuple[str, str]:
    """Validate filename, extension, size, and magic-byte signature."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentIngestionError(
            f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT, MD, CSV."
        )
    if not raw_bytes:
        raise DocumentIngestionError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise DocumentIngestionError(
            f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
        )

    if ext == ".pdf":
        if not raw_bytes.lstrip().startswith(b"%PDF-"):
            raise DocumentIngestionError("Invalid PDF header; file is not a valid PDF.")
    elif ext == ".docx":
        if not raw_bytes.startswith(b"PK\x03\x04"):
            raise DocumentIngestionError("Invalid DOCX archive signature.")
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise DocumentIngestionError("DOCX archive is missing word/document.xml.")
        except zipfile.BadZipFile as exc:
            raise DocumentIngestionError("Corrupted DOCX archive.") from exc
    else:
        if b"\x00" in raw_bytes[:4096]:
            raise DocumentIngestionError("Binary content detected in text-based upload.")

    file_type = "markdown" if ext in {".md", ".markdown"} else ext.lstrip(".")
    return safe_name, file_type


def extract_text_from_bytes(file_type: str, raw_bytes: bytes) -> str:
    """Extract clean readable text from validated PDF, DOCX, TXT, MD, or CSV bytes."""
    if file_type == "pdf":
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages: List[str] = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append(f"[Page {idx}]\n{txt}")
            combined = "\n\n".join(pages).strip()
        except Exception as exc:
            raise DocumentIngestionError(f"Unable to parse PDF content: {exc}") from exc
        if not combined:
            raise DocumentIngestionError("No extractable text found in PDF.")
        return combined

    if file_type == "docx":
        try:
            doc = DocxDocument(io.BytesIO(raw_bytes))
            parts: List[str] = []
            for para in doc.paragraphs:
                txt = (para.text or "").strip()
                if txt:
                    parts.append(txt)
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            combined = "\n".join(parts).strip()
        except Exception as exc:
            raise DocumentIngestionError(f"Unable to parse DOCX content: {exc}") from exc
        if not combined:
            raise DocumentIngestionError("No extractable text found in DOCX.")
        return combined

    if file_type == "csv":
        try:
            text_stream = io.StringIO(raw_bytes.decode("utf-8", errors="replace"))
            reader = csv.reader(text_stream)
            rows = list(reader)
        except Exception as exc:
            raise DocumentIngestionError(f"Unable to parse CSV content: {exc}") from exc
        if not rows:
            raise DocumentIngestionError("CSV file contains no rows.")
        header = rows[0]
        lines = ["Columns: " + ", ".join(header)]
        for row_idx, row in enumerate(rows[1:], start=1):
            pairs = [
                f"{header[i] if i < len(header) else f'col_{i}'}={val}"
                for i, val in enumerate(row)
                if str(val).strip()
            ]
            if pairs:
                lines.append(f"Row {row_idx}: " + "; ".join(pairs))
        combined = "\n".join(lines).strip()
        if not combined:
            raise DocumentIngestionError("No readable values found in CSV.")
        return combined

    # txt or markdown
    combined = raw_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
    if not combined:
        raise DocumentIngestionError("Text file is empty after normalization.")
    return combined


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    filename: str = "",
    file_type: str = "",
) -> List[Dict[str, Any]]:
    """Split text into overlapping chunks preserving paragraph boundaries where possible."""
    normalized = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not normalized:
        return []
    safe_size = max(200, int(chunk_size))
    safe_overlap = max(0, min(int(overlap), safe_size // 2))

    chunks: List[Dict[str, Any]] = []
    start = 0
    length = len(normalized)
    idx = 0
    while start < length:
        end = min(length, start + safe_size)
        if end < length:
            # Prefer breaking on paragraph or sentence boundary
            split_at = normalized.rfind("\n\n", start + safe_size // 2, end)
            if split_at == -1:
                split_at = normalized.rfind(". ", start + safe_size // 2, end)
                if split_at != -1:
                    split_at += 1
            if split_at == -1:
                split_at = normalized.rfind(" ", start + safe_size // 2, end)
            if split_at > start:
                end = split_at
        snippet = normalized[start:end].strip()
        if snippet:
            chunks.append(
                {
                    "chunk_index": idx,
                    "text": snippet,
                    "metadata": {
                        "filename": filename,
                        "file_type": file_type,
                        "char_start": start,
                        "char_end": end,
                    },
                }
            )
            idx += 1
        if end >= length:
            break
        next_start = max(start + 1, end - safe_overlap)
        start = next_start
    return chunks


def _tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall((text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class WorkspaceDocumentManager:
    """Manages workspace-scoped document upload, deduplication, re-indexing, and search."""

    def __init__(self, store: WorkspaceStore, object_store: Any = None) -> None:
        self.store = store
        self.object_store = object_store

    def ingest_document(
        self,
        user_id: str,
        workspace_id: str,
        filename: str,
        raw_bytes: bytes,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> Dict[str, Any]:
        safe_name, file_type = validate_file_upload(filename, raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        existing = self.store.find_document_by_sha256(user_id, workspace_id, digest)
        if existing is not None:
            return {
                **existing,
                "duplicate": True,
                "message": f"Duplicate file '{safe_name}' matches already-indexed '{existing['filename']}'.",
            }

        text = extract_text_from_bytes(file_type, raw_bytes)
        chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
            filename=safe_name,
            file_type=file_type,
        )
        if not chunks:
            raise DocumentIngestionError("Document produced zero indexable chunks.")

        saved = self.store.save_document_and_chunks(
            user_id,
            workspace_id,
            filename=safe_name,
            file_type=file_type,
            sha256=digest,
            size_bytes=len(raw_bytes),
            raw_text=text,
            chunks=chunks,
        )
        if self.object_store is not None:
            ctype_map = {
                "pdf": "application/pdf",
                "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "txt": "text/plain; charset=utf-8",
                "markdown": "text/markdown; charset=utf-8",
                "csv": "text/csv; charset=utf-8",
            }
            obj_key = f"workspaces/{workspace_id}/{saved['doc_id']}_{safe_name}"
            try:
                obj_meta = self.object_store.put_object(
                    obj_key,
                    raw_bytes,
                    document_id=saved["doc_id"],
                    content_type=ctype_map.get(file_type, "application/octet-stream"),
                    metadata={
                        "workspace_id": workspace_id,
                        "user_hash": hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:16],
                        "filename": safe_name,
                        "file_type": file_type,
                    },
                )
            except Exception as exc:
                # Never leave metadata orphaned if object storage upload (e.g., S3) fails
                self.store.delete_document(user_id, workspace_id, saved["doc_id"])
                raise DocumentIngestionError(
                    f"Document object storage upload failed: {type(exc).__name__}."
                ) from exc
            storage_key = str(obj_meta.get("key") or obj_key)
            storage_provider = str(
                obj_meta.get("storage_provider")
                or getattr(self.object_store, "provider_id", "object_storage")
            )
            saved["object_storage_key"] = storage_key
            saved["object_storage_provider"] = storage_provider
            saved["storage_backend"] = storage_provider
            saved["storage_object_key"] = storage_key
            if callable(getattr(self.store, "update_document_storage_metadata", None)):
                self.store.update_document_storage_metadata(
                    user_id,
                    workspace_id,
                    saved["doc_id"],
                    storage_backend=storage_provider,
                    storage_object_key=storage_key,
                )
        return {
            **saved,
            "duplicate": False,
            "message": f"Indexed '{safe_name}' ({len(chunks)} chunks).",
        }

    def reindex_document(
        self,
        user_id: str,
        workspace_id: str,
        doc_id: str,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> Dict[str, Any]:
        doc = self.store.get_document_with_text(user_id, workspace_id, doc_id)
        chunks = chunk_text(
            doc["raw_text"],
            chunk_size=chunk_size,
            overlap=overlap,
            filename=doc["filename"],
            file_type=doc["file_type"],
        )
        saved = self.store.save_document_and_chunks(
            user_id,
            workspace_id,
            filename=doc["filename"],
            file_type=doc["file_type"],
            sha256=doc["sha256"],
            size_bytes=doc["size_bytes"],
            raw_text=doc["raw_text"],
            chunks=chunks,
            doc_id=doc_id,
        )
        return {**saved, "reindexed": True}

    def delete_document(self, user_id: str, workspace_id: str, doc_id: str) -> bool:
        filename = ""
        for doc in self.store.list_documents(user_id, workspace_id):
            if doc.get("doc_id") == doc_id:
                filename = str(doc.get("filename") or "")
                break
        deleted = self.store.delete_document(user_id, workspace_id, doc_id)
        if deleted and self.object_store is not None and filename:
            try:
                self.object_store.delete_object(f"workspaces/{workspace_id}/{doc_id}_{filename}")
            except Exception:
                pass
        return deleted

    def search_workspace_documents(
        self,
        user_id: str,
        workspace_id: str,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.8,
    ) -> List[Dict[str, Any]]:
        """BM25-inspired lexical search scoped strictly to the user's workspace chunks."""
        chunks = self.store.list_workspace_chunks(user_id, workspace_id)
        if not chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        doc_tokens_list = [_tokenize(f"{c.get('filename', '')} {c['text']}") for c in chunks]
        n_docs = len(doc_tokens_list)
        avg_dl = sum(len(t) for t in doc_tokens_list) / max(1, n_docs)

        df: Counter[str] = Counter()
        for toks in doc_tokens_list:
            for term in set(toks):
                df[term] += 1

        k1 = 1.5
        b = 0.75
        scored: List[Tuple[float, Dict[str, Any]]] = []
        q_lower = (query or "").strip().lower()

        effective_min_score = min(min_score, 0.25) if n_docs <= 3 else min_score

        for chunk, toks in zip(chunks, doc_tokens_list):
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))

            if q_lower and q_lower in chunk["text"].lower():
                score += 1.5

            if score >= effective_min_score:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for idx, (score, chunk) in enumerate(scored[: max(1, top_k)], start=1):
            cit_id = f"ws-doc-{chunk['doc_id']}-c{chunk['chunk_index']}"
            results.append(
                {
                    "id": cit_id,
                    "rank": idx,
                    "score": round(score, 4),
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                    "chunk_index": chunk["chunk_index"],
                    "filename": chunk["filename"],
                    "file_type": chunk["file_type"],
                    "title": f"{chunk['filename']} (chunk {chunk['chunk_index'] + 1})",
                    "url": f"workspace://{workspace_id}/documents/{chunk['doc_id']}#chunk-{chunk['chunk_index']}",
                    "text": chunk["text"],
                    "snippet": chunk["text"][:450],
                }
            )
        return results

