"""
Query Interpreter: combines IntentClassifier (Model A), DomainClassifier (Model B),
entity extraction, and safe deterministic guardrails into a unified retrieval plan.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from nexacore.domain_classifier import DEFAULT_DOMAIN_MODEL_PATH, DomainClassifier, DomainPrediction
from nexacore.intent_classifier import DEFAULT_INTENT_MODEL_PATH, IntentClassifier, IntentPrediction
from nexacore.text_normalizer import extract_entities

_DESTRUCTIVE_RE = re.compile(
    r"\b(?:delete|remove|wipe|erase|purge|truncate|modify|alter|insert|update|replace|fabricate)\b"
    r"(?:\s+(?:all|every|any|the|existing|fabricated|fake|new|old|current|ec2|linux|instance|pricing|price|database|table|row|rows|record|records|dataset|data|entry|entries|value|values|into|from)){0,5}"
    r"\s+(?:records?|rows?|databases?|dbs?|datasets?|entries|instance\s+prices?|pricing\s+(?:table|database|dataset|data)|(?:the\s+)?ec2[\s_]+pricing\s+(?:table|database|dataset))\b",
    re.IGNORECASE,
)
_DROP_RE = re.compile(
    r"\bdrop\s+(?:the|all|every|this)\s+(?:[a-z0-9_]+\s+){0,3}(?:table|tables|database|databases|dataset|datasets)\b",
    re.IGNORECASE,
)
_SPOT_RE = re.compile(r"\b(?:spot\s+pric(?:e|es|ing)|spot\s+cost|linux_spot_minimum_cost_hourly)\b", re.IGNORECASE)
_STYLE_HINTS = {
    "brief": ("brief", "short", "concise", "tldr", "summary"),
    "detailed": ("detailed", "in depth", "thorough", "comprehensive"),
    "exam-style": ("exam", "exam-style", "viva", "definition"),
    "technical": ("technical", "architecture", "internals"),
}


@dataclass
class QueryInterpretation:
    query: str
    requested_route: str
    actual_route: str
    document_required: bool
    database_required: bool
    primary_domain: str
    domains: List[str]
    entities: Dict[str, Any]
    answer_style: str
    intent_prediction: Dict[str, Any]
    domain_prediction: Dict[str, Any]
    reason: str
    security_blocked: bool = False
    clarification_question: Optional[str] = None
    retrieval_plan: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def detect_answer_style(query: str, override: Optional[str] = None) -> str:
    if override and override.strip().lower() in {"brief", "normal", "detailed", "exam-style", "technical"}:
        return override.strip().lower()
    low = (query or "").lower()
    for style, cues in _STYLE_HINTS.items():
        if any(c in low for c in cues):
            return style
    return "normal"


class QueryInterpreter:
    """Combines trained NexaCore classifiers with deterministic safety rules."""

    def __init__(
        self,
        intent_model: Optional[IntentClassifier] = None,
        domain_model: Optional[DomainClassifier] = None,
    ) -> None:
        if intent_model is not None:
            self.intent_model = intent_model
        elif DEFAULT_INTENT_MODEL_PATH.is_file():
            self.intent_model = IntentClassifier.load(DEFAULT_INTENT_MODEL_PATH)
        else:
            self.intent_model = IntentClassifier()

        if domain_model is not None:
            self.domain_model = domain_model
        elif DEFAULT_DOMAIN_MODEL_PATH.is_file():
            self.domain_model = DomainClassifier.load(DEFAULT_DOMAIN_MODEL_PATH)
        else:
            self.domain_model = DomainClassifier()

    def interpret(
        self,
        query: str,
        *,
        answer_style: Optional[str] = None,
        has_workspace_docs: bool = False,
        has_workspace_db: bool = False,
    ) -> QueryInterpretation:
        cleaned = (query or "").strip()
        style = detect_answer_style(cleaned, override=answer_style)
        entities = extract_entities(cleaned)

        if not cleaned:
            return QueryInterpretation(
                query="",
                requested_route="CLARIFICATION",
                actual_route="CLARIFICATION",
                document_required=False,
                database_required=False,
                primary_domain="unknown",
                domains=[],
                entities=entities,
                answer_style=style,
                intent_prediction={"intent": "CLARIFICATION", "confidence": 1.0, "source": "guardrail"},
                domain_prediction={"primary_domain": "unknown", "domains": [], "confidence": 0.0},
                reason="Empty query input.",
                clarification_question="Please enter a specific question.",
                retrieval_plan=[],
            )

        if _DESTRUCTIVE_RE.search(cleaned) or _DROP_RE.search(cleaned):
            return QueryInterpretation(
                query=cleaned,
                requested_route="UNSUPPORTED",
                actual_route="UNSUPPORTED",
                document_required=False,
                database_required=False,
                primary_domain="databases",
                domains=["databases"],
                entities=entities,
                answer_style=style,
                intent_prediction={"intent": "UNSUPPORTED", "confidence": 1.0, "source": "security_guardrail"},
                domain_prediction={"primary_domain": "databases", "domains": ["databases"], "confidence": 0.9},
                reason="Destructive or data-modifying database operations are blocked; only read-only queries are allowed.",
                security_blocked=True,
                retrieval_plan=[],
            )

        if _SPOT_RE.search(cleaned):
            return QueryInterpretation(
                query=cleaned,
                requested_route="UNSUPPORTED",
                actual_route="UNSUPPORTED",
                document_required=False,
                database_required=False,
                primary_domain="aws",
                domains=["aws"],
                entities=entities,
                answer_style=style,
                intent_prediction={"intent": "UNSUPPORTED", "confidence": 1.0, "source": "data_availability_guardrail"},
                domain_prediction={"primary_domain": "aws", "domains": ["aws"], "confidence": 0.9},
                reason="Spot pricing data is unpopulated/excluded from trusted queries.",
                retrieval_plan=[],
            )

        intent_pred: IntentPrediction = self.intent_model.predict(cleaned)
        domain_pred: DomainPrediction = self.domain_model.predict(cleaned)
        low = cleaned.lower()

        # Structural signals verify hybrid/document/database needs cleanly
        doc_cues = (
            "explain", "describe", "how do", "how does", "how to", "what is", "what are",
            "documentation", "official doc", "document", "documents", "uploaded document",
            "uploaded pdf", "rules", "security group", "reserved instance", "storage",
            "guide", "concept", "compare them with aws", "compare with aws",
        )
        db_cues = (
            "price", "pricing", "cost", "hourly", "cheapest", "lowest", "highest",
            "most expensive", "how many", "count", "average", "avg", "record", "records",
            "database", "pricing table", "uploaded csv", "built-in pricing", "vcpu", "gib",
        )
        has_doc = any(c in low for c in doc_cues) or bool(entities["doc_references"])
        has_db = any(c in low for c in db_cues) or bool(entities["instance_types"])

        # Document-to-document comparison (e.g., uploaded doc vs AWS documentation)
        is_doc_compare = (
            "compare" in low
            and any(k in low for k in ("uploaded document", "my document", "my pdf", "aws documentation", "documentation"))
            and not any(k in low for k in ("price", "pricing", "cost", "csv", "database"))
        )

        # Combine trained model prediction with structural evidence signals
        route = intent_pred.intent
        reason = f"Classified by NexaCore IntentClassifier ({intent_pred.source}, conf={intent_pred.confidence:.2f})."

        if is_doc_compare:
            route = "DOCUMENT"
            reason = "Document-to-document comparison requires document retrieval (not instance-price clarification)."
        elif has_doc and has_db and (domain_pred.primary_domain == "aws" or has_workspace_db or "csv" in low or "database" in low or entities["instance_types"]):
            route = "HYBRID"
            reason = "Question explicitly requires both document retrieval and structured database execution."
        elif intent_pred.intent == "GENERAL" and not has_workspace_docs and not has_workspace_db and domain_pred.primary_domain not in {"aws", "databases"}:
            route = "GENERAL"
            reason = f"Multi-domain knowledge query (primary domain: {domain_pred.primary_domain})."

        doc_req = route in {"DOCUMENT", "HYBRID"}
        db_req = route in {"DATABASE", "HYBRID"}
        plan: List[str] = []
        if doc_req:
            plan.append("document_retrieval")
        if db_req:
            plan.append("database_query")
        if route == "GENERAL":
            plan.append("knowledge_pack_retrieval")

        return QueryInterpretation(
            query=cleaned,
            requested_route=intent_pred.intent,
            actual_route=route,
            document_required=doc_req,
            database_required=db_req,
            primary_domain=domain_pred.primary_domain,
            domains=domain_pred.domains,
            entities=entities,
            answer_style=style,
            intent_prediction=intent_pred.to_dict(),
            domain_prediction=domain_pred.to_dict(),
            reason=reason,
            retrieval_plan=plan,
        )
