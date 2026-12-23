"""
NexaCore: Independent, project-owned, offline-capable intelligence engine for NexaQuery.

Works purely with Python stdlib (zero mandatory external LLM, zero runtime
network calls, zero Ollama/Bedrock/Hugging Face downloads required).
"""

from __future__ import annotations

__version__ = "1.0.0"

from pathlib import Path

NEXACORE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = NEXACORE_DIR / "artifacts"
REPO_ROOT = NEXACORE_DIR.parent.parent
DATASETS_DIR = REPO_ROOT / "datasets"

from nexacore.answer_composer import SUPPORTED_ANSWER_STYLES, compose_answer
from nexacore.confidence_estimator import ConfidenceEstimator, EvidenceConfidenceResult
from nexacore.database_query_planner import (
    QueryPlan,
    compile_query_plan_to_sql,
    plan_database_query,
    validate_and_compile_plan,
)
from nexacore.document_retriever import KnowledgeHit, MultiDomainRetriever
from nexacore.domain_classifier import DomainClassifier, DomainPrediction
from nexacore.evidence_validator import (
    HYBRID_EXECUTION_STATUSES,
    EvidenceValidationReport,
    validate_hybrid_execution,
)
from nexacore.intent_classifier import INTENTS, IntentClassifier, IntentPrediction
from nexacore.knowledge_registry import DomainPack, KnowledgeEntry, KnowledgeRegistry
from nexacore.orchestrator import NexaCoreOrchestrator, NexaCoreResponse
from nexacore.query_interpreter import QueryInterpretation, QueryInterpreter
from nexacore.retrieval_ranker import RetrievalRanker
from nexacore.text_normalizer import (
    SimpleTfidfVectorizer,
    extract_entities,
    normalize_text,
    tokenize,
)

__all__ = [
    "__version__",
    "ARTIFACTS_DIR",
    "DATASETS_DIR",
    "INTENTS",
    "HYBRID_EXECUTION_STATUSES",
    "SUPPORTED_ANSWER_STYLES",
    "ConfidenceEstimator",
    "DomainClassifier",
    "DomainPack",
    "DomainPrediction",
    "EvidenceConfidenceResult",
    "EvidenceValidationReport",
    "IntentClassifier",
    "IntentPrediction",
    "KnowledgeEntry",
    "KnowledgeHit",
    "KnowledgeRegistry",
    "MultiDomainRetriever",
    "NexaCoreOrchestrator",
    "NexaCoreResponse",
    "QueryInterpretation",
    "QueryInterpreter",
    "QueryPlan",
    "RetrievalRanker",
    "SimpleTfidfVectorizer",
    "compile_query_plan_to_sql",
    "compose_answer",
    "extract_entities",
    "normalize_text",
    "plan_database_query",
    "tokenize",
    "validate_and_compile_plan",
    "validate_hybrid_execution",
]
