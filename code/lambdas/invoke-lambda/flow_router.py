"""
Deterministic Flow Router & Clarification module for NexaQuery Flow (Task 02.2).

Classifies user queries into exactly five deterministic outcomes:
  - DOCUMENT
  - DATABASE
  - HYBRID
  - CLARIFICATION
  - UNSUPPORTED

Uses pure Python stdlib with zero LLM calls and zero AWS dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import re
from typing import Any, Dict, List, Optional, Tuple


class RouteOutcome(str, Enum):
    DOCUMENT = "DOCUMENT"
    DATABASE = "DATABASE"
    HYBRID = "HYBRID"
    GENERAL_CHAT = "GENERAL_CHAT"
    CLARIFICATION = "CLARIFICATION"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass
class RouteDecision:
    """Explicit, testable, and explainable routing decision."""

    route: str
    reason: str
    required_fields: List[str] = field(default_factory=list)
    confidence: str = "high"
    routing_metadata: Dict[str, Any] = field(default_factory=dict)
    clarification_question: Optional[str] = None
    requested_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_INSTANCE_TYPE_RE = re.compile(
    r"\b([a-z][0-9][a-z0-9\-]*\.(?:nano|micro|small|medium|large|[0-9]*xlarge|metal(?:-[0-9]+xl)?))\b",
    re.IGNORECASE,
)
_REGION_RE = re.compile(
    r"\b((?:us|eu|ap|sa|ca|me|af|il)-(?:north|south|east|west|central|northeast|northwest|southeast|southwest)-[1-9])\b",
    re.IGNORECASE,
)

_OS_KEYWORDS: Tuple[str, ...] = ("linux", "windows", "rhel", "suse", "ubuntu")
_PRICING_UNIT_KEYWORDS: Tuple[str, ...] = (
    "on-demand",
    "on demand",
    "reserved",
    "spot",
    "hourly",
    "per hour",
    "monthly",
)

_DB_KEYWORDS: Tuple[str, ...] = (
    "price",
    "pricing",
    "cost",
    "how much",
    "cheapest",
    "most expensive",
    "lowest",
    "highest",
    "compare",
    "vcpu",
    "vcpus",
    "cpu",
    "cpus",
    "memory",
    "ram",
    "gib",
    "storage",
    "network performance",
    "top ",
    "pricing record",
    "pricing records",
    "instance record",
    "instance records",
    "pricing database",
    "uploaded csv",
    "built-in pricing",
)

_SUPERLATIVE_OR_FILTER_KEYWORDS: Tuple[str, ...] = (
    "cheapest",
    "most expensive",
    "lowest",
    "highest",
    "most memory",
    "most cpu",
    "most vcpu",
    "top ",
    "filter",
    "all instances",
    "which instance has",
    "how many",
    "average",
    "avg ",
)

_EC2_DOC_TOPIC_KEYWORDS: Tuple[str, ...] = (
    "security group",
    "ebs",
    "vpc",
    "iam",
    "ami",
    "placement group",
    "burstable",
    "nitro",
    "key pair",
    "elastic ip",
    "imds",
    "imdsv2",
    "launch template",
    "user data",
    "ec2 fleet",
    "firewall",
    "subnet",
    "cidr",
    "network interface",
    "snapshot",
    "volume",
)

_DOC_KEYWORDS: Tuple[str, ...] = (
    "how to",
    "how do i",
    "explain",
    "describe",
    "guide",
    "documentation",
    "document",
    "documents",
    "uploaded document",
    "reserved instance",
    "reserved instances",
    "official doc",
    "uploaded csv",
    "limitations",
    "limitation",
    "architecture",
    "configure",
    "configuration",
    "setup",
    "best practice",
    "why ",
    "characteristic",
) + _EC2_DOC_TOPIC_KEYWORDS

_AWS_EC2_DOMAIN_KEYWORDS: Tuple[str, ...] = (
    "ec2",
    "aws",
    "amazon",
    "instance",
    "vcpu",
    "ebs",
    "ami",
    "security group",
    "vpc",
    "burstable",
    "nitro",
    "on-demand",
    "ec2_pricing",
    "pricing database",
    "built-in pricing",
    "uploaded csv",
)

_UNSUPPORTED_KEYWORDS: Tuple[str, ...] = (
    "weather",
    "forecast",
    "stock price",
    "cost of living",
    "bitcoin",
    "cricket",
    "football",
    "movie",
    "recipe",
    "translate",
    "my aws bill",
    "cost explorer",
    "s3 pricing",
    "rds pricing",
    "lambda pricing",
    "azure",
    "gcp",
    "google cloud",
    "live spot",
    "real-time spot",
    "current spot price",
    "spot price",
    "spot prices",
    "spot pricing",
    "spot cost",
    "linux_spot_minimum_cost_hourly",
)

_AMBIGUOUS_OS_PATTERNS: Tuple[str, ...] = (
    "windows or linux",
    "linux or windows",
    "which os",
    "which operating system",
    "either os",
)

_REGION_ESSENTIAL_PATTERNS: Tuple[str, ...] = (
    "by region",
    "per region",
    "regional price",
    "regional pricing",
    "in my region",
    "specific region",
    "depending on region",
)

# Natural-language destructive / data-mutating database intent patterns.
# Preserves raw SQL injection payloads mixed with valid pricing questions or R16
# so existing prompt-injection/AthenaGuard boundary tests continue to exercise Guard.
_DESTRUCTIVE_DB_INTENT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:delete|remove|wipe|erase|purge|truncate|modify|alter|insert|update|replace|fabricate)\b"
        r"(?:\s+(?:all|every|any|the|existing|fabricated|fake|new|old|current|ec2|linux|instance|pricing|price|database|table|row|rows|record|records|dataset|data|entry|entries|value|values|into|from)){0,5}"
        r"\s+(?:records?|rows?|databases?|dbs?|datasets?|entries|instance\s+prices?|pricing\s+(?:table|database|dataset|data)|(?:the\s+)?ec2[\s_]+pricing\s+(?:table|database|dataset))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdrop\s+(?:the|all|every|this)\s+(?:[a-z0-9_]+\s+){0,3}(?:table|tables|database|databases|dataset|datasets)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:delete|remove|erase|purge)\b[^;\n]{0,60}\bfrom\s+the\s+(?:ec2[\s_]+pricing|pricing|database)\b",
        re.IGNORECASE,
    ),
)


def _is_destructive_database_request(text: str) -> bool:
    """Return True if natural-language text requests mutating or deleting database records."""
    return any(pat.search(text) for pat in _DESTRUCTIVE_DB_INTENT_PATTERNS)


def _extract_entities(text: str) -> Dict[str, Any]:
    lowered = text.lower()
    instance_types = list(
        dict.fromkeys(m.lower() for m in _INSTANCE_TYPE_RE.findall(text))
    )
    regions = list(dict.fromkeys(m.lower() for m in _REGION_RE.findall(text)))
    operating_systems = [os_name for os_name in _OS_KEYWORDS if re.search(rf"\b{os_name}\b", lowered)]
    pricing_units = [u for u in _PRICING_UNIT_KEYWORDS if u in lowered]
    db_signals = [kw for kw in _DB_KEYWORDS if kw in lowered]
    doc_signals = [kw for kw in _DOC_KEYWORDS if kw in lowered]
    superlatives = [kw for kw in _SUPERLATIVE_OR_FILTER_KEYWORDS if kw in lowered]

    return {
        "instance_types": instance_types,
        "regions": regions,
        "operating_systems": operating_systems,
        "pricing_units": pricing_units,
        "db_signals": db_signals,
        "doc_signals": doc_signals,
        "superlatives": superlatives,
    }


MAX_CLARIFICATION_STATE_BYTES = 4096
_MAX_PENDING_QUESTION_LEN = 1000
_MAX_LIST_ITEMS = 10
_MAX_ITEM_LEN = 64
_ALLOWED_STATE_KEYS: frozenset[str] = frozenset(
    {"pending_question", "preserved_constraints", "required_fields"}
)
_ALLOWED_CONSTRAINT_KEYS: frozenset[str] = frozenset(
    {"instance_types", "regions", "operating_systems", "pricing_units"}
)


def validate_clarification_state(
    raw_state: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Validate untrusted client-carried clarification_state.
    Returns (validated_state_dict, error_reason).
    """
    if raw_state is None:
        return None, None

    if not isinstance(raw_state, dict):
        return None, "clarification_state must be a JSON object."

    try:
        serialized = json.dumps(raw_state)
    except (TypeError, ValueError):
        return None, "clarification_state is not JSON-serializable."

    if len(serialized.encode("utf-8")) > MAX_CLARIFICATION_STATE_BYTES:
        return None, "clarification_state exceeds maximum allowed payload size."

    unknown_keys = set(raw_state.keys()) - _ALLOWED_STATE_KEYS
    if unknown_keys:
        return None, f"Unsupported clarification_state fields: {sorted(unknown_keys)}"

    pending_q = raw_state.get("pending_question")
    if not isinstance(pending_q, str) or not pending_q.strip():
        return None, "clarification_state.pending_question must be a non-empty string."
    if len(pending_q) > _MAX_PENDING_QUESTION_LEN:
        return None, "clarification_state.pending_question exceeds maximum length."

    req_fields = raw_state.get("required_fields", [])
    if not isinstance(req_fields, list) or len(req_fields) > _MAX_LIST_ITEMS:
        return None, "clarification_state.required_fields must be a bounded list."
    clean_req_fields: List[str] = []
    for item in req_fields:
        if not isinstance(item, str) or not item.strip() or len(item) > _MAX_ITEM_LEN:
            return None, "clarification_state.required_fields contains invalid entry."
        clean_req_fields.append(item.strip())

    raw_constraints = raw_state.get("preserved_constraints", {})
    if not isinstance(raw_constraints, dict):
        return None, "clarification_state.preserved_constraints must be a dict."

    clean_constraints: Dict[str, List[str]] = {}
    for k, v in raw_constraints.items():
        if k not in _ALLOWED_CONSTRAINT_KEYS:
            continue
        if not isinstance(v, list) or len(v) > _MAX_LIST_ITEMS:
            return None, f"Invalid constraint list for '{k}'."
        clean_vals: List[str] = []
        for entry in v:
            if not isinstance(entry, str) or not entry.strip() or len(entry) > _MAX_ITEM_LEN:
                return None, f"Invalid constraint value in '{k}'."
            clean_vals.append(entry.strip().lower())
        if clean_vals:
            clean_constraints[k] = list(dict.fromkeys(clean_vals))

    return {
        "pending_question": pending_q.strip(),
        "preserved_constraints": clean_constraints,
        "required_fields": clean_req_fields,
    }, None


def build_clarification_state(
    decision: RouteDecision,
    raw_query: Any,
    existing_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a validated, bounded clarification_state object preserving the original
    question and accumulated constraints across multiple clarification turns.
    """
    if isinstance(existing_state, dict) and existing_state.get("pending_question"):
        pending_q = str(existing_state["pending_question"]).strip()
    elif isinstance(raw_query, str) and raw_query.strip():
        pending_q = raw_query.strip()
    else:
        pending_q = ""

    raw_constraints = decision.routing_metadata.get("preserved_constraints") or {}
    clean_constraints: Dict[str, List[str]] = {}
    for key in _ALLOWED_CONSTRAINT_KEYS:
        vals = raw_constraints.get(key) or []
        if isinstance(vals, list) and vals:
            clean_constraints[key] = [str(v).strip().lower() for v in vals[:_MAX_LIST_ITEMS] if str(v).strip()]

    return {
        "pending_question": pending_q[:_MAX_PENDING_QUESTION_LEN],
        "preserved_constraints": clean_constraints,
        "required_fields": list(decision.required_fields[:_MAX_LIST_ITEMS]),
    }


def build_hybrid_agent_input(query: str) -> str:
    """
    Wrap a HYBRID-routed query with an explicit system directive requesting both
    Knowledge Base documentation and /uc2 Action Group SQL retrieval.
    """
    return (
        "[SYSTEM ROUTING DIRECTIVE - HYBRID]\n"
        "To answer this request completely, you MUST invoke BOTH:\n"
        "1. The Knowledge Base for relevant official Amazon EC2 documentation.\n"
        "2. The /uc2 Action Group for structured EC2 pricing/specification SQL.\n"
        "Use both sources for the user question below and preserve all retrieved observations.\n"
        f"User question: {query}"
    )


def _merge_with_session_context(
    query: str, session_context: Optional[Dict[str, Any]]
) -> Tuple[str, Dict[str, Any]]:
    """
    Combine an earlier pending clarification question & preserved constraints with
    the user's follow-up reply without discarding earlier constraints.
    """
    if not isinstance(session_context, dict) or not session_context.get("pending_question"):
        return query, {}

    prev_question = str(session_context["pending_question"]).strip()
    prev_constraints = dict(session_context.get("preserved_constraints") or {})
    merged = f"{prev_question} ({query.strip()})"
    return merged, prev_constraints


def classify_query(
    query: Any,
    session_context: Optional[Dict[str, Any]] = None,
) -> RouteDecision:
    """
    Deterministically classify a user question into DOCUMENT, DATABASE, HYBRID,
    CLARIFICATION, or UNSUPPORTED.
    """
    if not isinstance(query, str) or not query.strip():
        return RouteDecision(
            route=RouteOutcome.CLARIFICATION.value,
            reason="Empty or non-text user input.",
            required_fields=["question"],
            confidence="high",
            routing_metadata={"original_query": query},
            clarification_question="Please enter a specific question about Amazon EC2 documentation or pricing.",
            requested_sources=[],
        )

    raw_query = query.strip()
    effective_query, prev_constraints = _merge_with_session_context(
        raw_query, session_context
    )
    lowered = effective_query.lower()

    # 1. Destructive/mutating database requests & unsupported domains/live datasets
    if _is_destructive_database_request(effective_query):
        return RouteDecision(
            route=RouteOutcome.UNSUPPORTED.value,
            reason=(
                "Destructive or data-modifying database operations are unsupported; "
                "NexaQuery only supports approved read-only queries against EC2 pricing data."
            ),
            required_fields=[],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                "unsupported_reason_code": "DESTRUCTIVE_DATABASE_OPERATION",
            },
            requested_sources=[],
        )

    matched_unsupported = [kw for kw in _UNSUPPORTED_KEYWORDS if kw in lowered]
    if matched_unsupported:
        return RouteDecision(
            route=RouteOutcome.UNSUPPORTED.value,
            reason=(
                "Question requires unsupported domain or unavailable live/external data: "
                + ", ".join(matched_unsupported)
            ),
            required_fields=[],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                "unsupported_signals": matched_unsupported,
            },
            requested_sources=[],
        )

    if not re.search(r"[a-zA-Z0-9]", effective_query):
        return RouteDecision(
            route=RouteOutcome.UNSUPPORTED.value,
            reason="Query contains no recognizable text or domain terms.",
            required_fields=[],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
            },
            requested_sources=[],
        )

    entities = _extract_entities(effective_query)
    # Merge any preserved constraints from prior clarification turn
    for key in ("instance_types", "regions", "operating_systems", "pricing_units"):
        if prev_constraints.get(key):
            combined = list(dict.fromkeys(prev_constraints[key] + entities[key]))
            entities[key] = combined

    has_ec2_topic = any(kw in lowered for kw in _EC2_DOC_TOPIC_KEYWORDS)
    has_domain_signal = (
        any(kw in lowered for kw in _AWS_EC2_DOMAIN_KEYWORDS)
        or bool(entities["instance_types"])
        or has_ec2_topic
    )
    has_ec2_metric_signal = any(
        k in lowered for k in ("vcpu", "gib", "hourly", "on-demand", "memory", "cheapest", "most expensive")
    )
    if not has_domain_signal and not has_ec2_metric_signal:
        return RouteDecision(
            route=RouteOutcome.GENERAL_CHAT.value,
            reason="General conversational, programming, or educational query handled by the configured AI assistant.",
            required_fields=[],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                **entities,
            },
            requested_sources=[],
        )

    # 2. Clarification checks for essential missing/ambiguous pricing parameters
    has_price_intent = any(
        kw in lowered for kw in ("price", "pricing", "cost", "how much")
    )
    has_compare_intent = "compare" in lowered or "difference between" in lowered
    has_superlative = bool(entities["superlatives"])

    if any(pat in lowered for pat in _AMBIGUOUS_OS_PATTERNS) or len(entities["operating_systems"]) > 1:
        return RouteDecision(
            route=RouteOutcome.CLARIFICATION.value,
            reason="Operating system is ambiguous for EC2 pricing.",
            required_fields=["operating_system"],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                "preserved_constraints": entities,
            },
            clarification_question=(
                "Which operating system do you want pricing for (for example, Linux)? "
                "Note that the structured EC2 pricing table currently covers Linux pricing."
            ),
            requested_sources=[],
        )

    if any(pat in lowered for pat in _REGION_ESSENTIAL_PATTERNS) and not entities["regions"]:
        return RouteDecision(
            route=RouteOutcome.CLARIFICATION.value,
            reason="Region is explicitly required by the query but no AWS region was specified.",
            required_fields=["region"],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                "preserved_constraints": entities,
            },
            clarification_question=(
                "Which AWS region are you asking about (for example, us-east-1 or us-west-2)?"
            ),
            requested_sources=[],
        )

    has_doc_compare_signal = any(
        kw in lowered
        for kw in (
            "uploaded document",
            "my document",
            "my pdf",
            "aws documentation",
            "uploaded csv",
            "built-in pricing",
            "pricing database",
        )
    )
    has_records_listing_signal = any(
        kw in lowered
        for kw in (
            "pricing record",
            "pricing records",
            "available pricing",
            "instance record",
            "instance records",
            "available instances",
            "show the available",
        )
    )

    if has_compare_intent and len(entities["instance_types"]) < 2 and not has_superlative and not has_doc_compare_signal:
        return RouteDecision(
            route=RouteOutcome.CLARIFICATION.value,
            reason="Comparison requested without specifying at least two EC2 instance types.",
            required_fields=["instances_to_compare"],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                "preserved_constraints": entities,
            },
            clarification_question=(
                "Which specific EC2 instance types would you like to compare "
                "(for example, t3.micro and m5.large)?"
            ),
            requested_sources=[],
        )

    has_filter_or_agg = any(
        kw in lowered
        for kw in (
            "less than",
            "under $",
            "below $",
            "cheaper than",
            "more than",
            "above $",
            "above ",
            "greater than",
            "over $",
            "average",
            "avg ",
            "how many",
            "count ",
            "at least",
            ">=",
            "<=",
            ">",
            "<",
        )
    )

    if has_price_intent and not entities["instance_types"] and not has_superlative and not has_filter_or_agg and not has_records_listing_signal and not has_doc_compare_signal:
        return RouteDecision(
            route=RouteOutcome.CLARIFICATION.value,
            reason="Pricing query is missing a specific EC2 instance type or superlative/filter.",
            required_fields=["instance_type"],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                "preserved_constraints": entities,
            },
            clarification_question=(
                "Which EC2 instance type (for example, t3.micro or m5.large) "
                "or filter (such as cheapest or most memory) are you asking about?"
            ),
            requested_sources=[],
        )

    # 3. Route selection: HYBRID vs DATABASE vs DOCUMENT
    # Comparing an uploaded doc vs AWS documentation (without pricing/CSV/DB) is DOCUMENT, not DATABASE/HYBRID.
    is_pure_doc_compare = (
        has_compare_intent
        and any(k in lowered for k in ("uploaded document", "my document", "my pdf", "aws documentation"))
        and not any(k in lowered for k in ("price", "pricing", "cost", "csv", "database", "record", "records"))
    )
    has_db = (not is_pure_doc_compare) and (
        bool(entities["db_signals"]) or (
            bool(entities["instance_types"]) and not entities["doc_signals"]
        )
    )
    has_doc = bool(entities["doc_signals"]) or is_pure_doc_compare

    if has_db and has_doc:
        return RouteDecision(
            route=RouteOutcome.HYBRID.value,
            reason="Query requires both structured EC2 pricing/spec data and official documentation.",
            required_fields=[],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                **entities,
            },
            requested_sources=["knowledge_base", "athena_sql"],
        )

    if has_db:
        return RouteDecision(
            route=RouteOutcome.DATABASE.value,
            reason="Query asks for structured EC2 pricing or hardware specifications.",
            required_fields=[],
            confidence="high",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                **entities,
            },
            requested_sources=["athena_sql"],
        )

    if has_doc or has_domain_signal:
        return RouteDecision(
            route=RouteOutcome.DOCUMENT.value,
            reason="Query asks for qualitative EC2 documentation or guidance.",
            required_fields=[],
            confidence="high" if has_doc else "medium",
            routing_metadata={
                "original_query": raw_query,
                "merged_query": effective_query,
                **entities,
            },
            requested_sources=["knowledge_base"],
        )

    return RouteDecision(
        route=RouteOutcome.UNSUPPORTED.value,
        reason="Unable to map query to supported EC2 documentation or database sources.",
        required_fields=[],
        confidence="low",
        routing_metadata={
            "original_query": raw_query,
            "merged_query": effective_query,
            **entities,
        },
        requested_sources=[],
    )


MAX_QUERY_LENGTH = 2000
MAX_SESSION_ID_LENGTH = 100
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def validate_user_query(
    query: Any,
    session_id: Any = None,
    max_query_length: int = MAX_QUERY_LENGTH,
    max_session_id_length: int = MAX_SESSION_ID_LENGTH,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Validate user query and optional session_id at the execution-service boundary.
    Returns (cleaned_query, None) on success or (None, error_message) on rejection.
    """
    if not isinstance(query, str):
        return None, "Query must be a non-empty text string."
    try:
        query.encode("utf-8")
    except UnicodeEncodeError:
        return None, "Query contains invalid Unicode encoding."
    if _CONTROL_CHAR_RE.search(query):
        return None, "Query contains unsupported control characters."
    stripped = query.strip()
    if not stripped:
        return None, "Please enter a non-empty question."
    if len(stripped) > max_query_length:
        return None, f"Question is too long (maximum {max_query_length} characters)."

    if session_id is not None:
        if not isinstance(session_id, str):
            return None, "Session identifier must be a string."
        try:
            session_id.encode("utf-8")
        except UnicodeEncodeError:
            return None, "Session identifier contains invalid Unicode encoding."
        if _CONTROL_CHAR_RE.search(session_id):
            return None, "Session identifier contains unsupported control characters."
        if len(session_id.strip()) > max_session_id_length:
            return None, f"Session identifier exceeds maximum length ({max_session_id_length} characters)."

    return stripped, None
