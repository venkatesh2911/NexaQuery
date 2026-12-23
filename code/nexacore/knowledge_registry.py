"""
Extensible Multi-Domain Knowledge Registry (Domain-Pack Architecture).

Loads project-owned domain packs from datasets/knowledge/<domain>/ containing:
- manifest.json (domain metadata, provenance, license, version)
- entries.jsonl (structured knowledge passages / Q&A items)

Adding a new domain pack requires NO changes to core application code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_KNOWLEDGE_DIR = REPO_ROOT / "datasets" / "knowledge"


@dataclass
class KnowledgeEntry:
    entry_id: str
    domain: str
    title: str
    content: str
    question: str = ""
    answer: str = ""
    tags: List[str] = field(default_factory=list)
    source: str = ""
    license: str = ""
    dataset_version: str = "1.0.0"
    validation_status: str = "SEED_REVIEWED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "domain": self.domain,
            "title": self.title,
            "content": self.content,
            "question": self.question,
            "answer": self.answer,
            "tags": list(self.tags),
            "source": self.source,
            "license": self.license,
            "dataset_version": self.dataset_version,
            "validation_status": self.validation_status,
        }


@dataclass
class DomainPack:
    domain: str
    display_name: str
    description: str
    dataset_version: str
    source: str
    license: str
    validation_status: str
    entries: List[KnowledgeEntry] = field(default_factory=list)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "display_name": self.display_name,
            "description": self.description,
            "dataset_version": self.dataset_version,
            "source": self.source,
            "license": self.license,
            "validation_status": self.validation_status,
            "entry_count": len(self.entries),
        }


class KnowledgeRegistry:
    """Discovers and indexes repository-owned domain knowledge packs."""

    def __init__(self, knowledge_dir: Optional[Path] = None) -> None:
        self.knowledge_dir = Path(knowledge_dir or DEFAULT_KNOWLEDGE_DIR)
        self.packs: Dict[str, DomainPack] = {}
        self._load_all()

    def _load_all(self) -> None:
        if not self.knowledge_dir.is_dir():
            return
        for manifest_path in sorted(self.knowledge_dir.glob("*/manifest.json")):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            domain = str(manifest.get("domain") or manifest_path.parent.name).strip().lower()
            entries_path = manifest_path.parent / str(manifest.get("entries_file") or "entries.jsonl")
            entries: List[KnowledgeEntry] = []
            if entries_path.is_file():
                for line in entries_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    content = str(rec.get("content") or rec.get("answer") or "").strip()
                    if not content:
                        continue
                    entries.append(
                        KnowledgeEntry(
                            entry_id=str(rec.get("example_id") or rec.get("entry_id") or f"{domain}-{len(entries)+1}"),
                            domain=domain,
                            title=str(rec.get("title") or rec.get("input") or domain),
                            content=content,
                            question=str(rec.get("input") or rec.get("question") or ""),
                            answer=str(rec.get("label") or rec.get("answer") or content),
                            tags=[str(t) for t in (rec.get("tags") or [])],
                            source=str(rec.get("source") or manifest.get("source") or "project_curated"),
                            license=str(rec.get("license") or manifest.get("license") or "Repository-owned educational seed"),
                            dataset_version=str(rec.get("dataset_version") or manifest.get("dataset_version") or "1.0.0"),
                            validation_status=str(rec.get("validation_status") or manifest.get("validation_status") or "SEED_REVIEWED"),
                        )
                    )
            self.packs[domain] = DomainPack(
                domain=domain,
                display_name=str(manifest.get("display_name") or domain.replace("_", " ").title()),
                description=str(manifest.get("description") or ""),
                dataset_version=str(manifest.get("dataset_version") or "1.0.0"),
                source=str(manifest.get("source") or "project_curated"),
                license=str(manifest.get("license") or "Repository-owned educational seed"),
                validation_status=str(manifest.get("validation_status") or "SEED_REVIEWED"),
                entries=entries,
            )

    def all_entries(self, domains: Optional[List[str]] = None) -> List[KnowledgeEntry]:
        if not domains:
            return [e for p in self.packs.values() for e in p.entries]
        wanted = {d.strip().lower() for d in domains}
        return [e for dom, p in self.packs.items() if dom in wanted for e in p.entries]

    def summary(self) -> Dict[str, Any]:
        return {
            "domain_count": len(self.packs),
            "total_entries": sum(len(p.entries) for p in self.packs.values()),
            "domains": {dom: pack.to_summary() for dom, pack in sorted(self.packs.items())},
        }
