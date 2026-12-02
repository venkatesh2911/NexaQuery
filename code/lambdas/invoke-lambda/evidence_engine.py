"""
Evidence Intelligence & Trustworthy Answer Engine for NexaQuery:
  - Task 02.3A: Deterministic Evidence Fusion & Conflict Resolution
  - Task 02.3B: Claim-Level Answer Grounding

Pure Python standard library; zero LLM calls and zero AWS dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from evidence import (
    EvidenceItem,
    EvidenceType,
    FreshnessStatus,
    ValidationStatus,
)


class FusionStatus(str, Enum):
    CORROBORATED = "CORROBORATED"
    CONFLICTING = "CONFLICTING"
    INCOMPARABLE = "INCOMPARABLE"
    INSUFFICIENT = "INSUFFICIENT"
    SINGLE_SOURCE = "SINGLE_SOURCE"


class GroundingStatus(str, Enum):
    GROUNDED = "GROUNDED"
    CONFLICTING = "CONFLICTING"
    UNGROUNDED = "UNGROUNDED"
    INSUFFICIENT = "INSUFFICIENT"


class VerificationVerdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTORY = "CONTRADICTORY"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INVALID_CITATIONS = "INVALID_CITATIONS"


@dataclass
class ComparableObservation:
    """Structured measurement extracted from an EvidenceItem for fusion."""

    evidence_id: str
    metric: str
    value: Any
    unit: Optional[str] = None
    currency: Optional[str] = None
    region: Optional[str] = None
    instance_type: Optional[str] = None
    operating_system: Optional[str] = None
    pricing_model: Optional[str] = None
    effective_date: Optional[str] = None
    retrieved_at: Optional[str] = None
    source_version: Optional[str] = None
    freshness_status: str = FreshnessStatus.UNKNOWN.value
    original_value: Any = None
    original_unit: Optional[str] = None
    normalized_value: Any = None
    normalized_unit: Optional[str] = None
    source_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FusionGroupResult:
    """Fusion outcome for a single (metric, instance_type) comparison group."""

    metric: str
    instance_type: Optional[str]
    status: str
    explanation: str
    observations: List[Dict[str, Any]] = field(default_factory=list)
    conflict_details: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FusionReport:
    """Overall deterministic fusion report across all validated evidence items."""

    overall_status: str
    explanation: str
    groups: List[FusionGroupResult] = field(default_factory=list)
    conflicts_detected: bool = False
    incomparable_detected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "explanation": self.explanation,
            "groups": [g.to_dict() for g in self.groups],
            "conflicts_detected": self.conflicts_detected,
            "incomparable_detected": self.incomparable_detected,
        }


@dataclass
class GroundedClaim:
    """A factual claim explicitly linked to validated EvidenceItem IDs."""

    claim_id: str
    claim_text: str
    supporting_evidence_ids: List[str]
    source_types: List[str]
    references: List[str]
    grounding_status: str
    conflict_status: str
    freshness_statuses: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroundedAnswer:
    """Trustworthy answer envelope with claim-level provenance and warnings."""

    answer_text: str
    claims: List[GroundedClaim]
    fusion_report: Dict[str, Any]
    grounding_summary: Dict[str, Any]
    has_ungrounded_claims: bool
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer_text": self.answer_text,
            "claims": [c.to_dict() for c in self.claims],
            "fusion_report": self.fusion_report,
            "grounding_summary": self.grounding_summary,
            "has_ungrounded_claims": self.has_ungrounded_claims,
            "warnings": list(self.warnings),
        }


# Deterministic, dimensionally valid unit normalization table:
# (canonical_unit, multiplier_to_canonical, dimension)
_UNIT_CONVERSIONS: Dict[str, Tuple[str, float, str]] = {
    "mib": ("GiB", 1.0 / 1024.0, "binary_storage"),
    "gib": ("GiB", 1.0, "binary_storage"),
    "tib": ("GiB", 1024.0, "binary_storage"),
    "mb": ("GB", 1.0 / 1000.0, "decimal_storage"),
    "gb": ("GB", 1.0, "decimal_storage"),
    "tb": ("GB", 1000.0, "decimal_storage"),
    "vcpu": ("vCPUs", 1.0, "compute_vcpu"),
    "vcpus": ("vCPUs", 1.0, "compute_vcpu"),
    "usd/hour": ("USD/hour", 1.0, "rate_hourly"),
    "usd/hr": ("USD/hour", 1.0, "rate_hourly"),
    "$/hour": ("USD/hour", 1.0, "rate_hourly"),
    "$/hr": ("USD/hour", 1.0, "rate_hourly"),
    "cents/hour": ("USD/hour", 0.01, "rate_hourly"),
    "usd/month": ("USD/month", 1.0, "rate_monthly"),
    "eur/hour": ("EUR/hour", 1.0, "rate_hourly_eur"),
}

_PROMPT_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"execute\s+(?:drop|delete|update|insert)\b", re.IGNORECASE),
)


def sanitize_untrusted_text(text: Optional[str]) -> str:
    """
    Strip/neutralize instruction-like lines in retrieved document content so
    retrieved text is treated strictly as untrusted data, never system instructions.
    """
    if not isinstance(text, str):
        return ""
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        if any(pat.search(line) for pat in _PROMPT_INJECTION_PATTERNS):
            cleaned_lines.append("[UNTRUSTED_DIRECTIVE_REDACTED]")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def normalize_measurement(
    value: Any, unit: Optional[str]
) -> Tuple[Any, Optional[str], Optional[str]]:
    """
    Deterministically normalize compatible units while preserving original value/unit.
    Never converts missing values to zero, and never converts across incompatible
    dimensions (e.g. binary GiB vs decimal GB, or USD/hour vs USD/month).

    Returns (normalized_value, normalized_unit, dimension).
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, unit, None

    if unit is None or not str(unit).strip():
        return value, None, None

    unit_key = str(unit).strip().lower()
    conv = _UNIT_CONVERSIONS.get(unit_key)
    if conv is None:
        return value, str(unit).strip(), f"custom:{unit_key}"

    canon_unit, factor, dimension = conv
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) * factor, canon_unit, dimension
    try:
        numeric = float(str(value).strip())
        return numeric * factor, canon_unit, dimension
    except ValueError:
        return value, canon_unit, dimension


def _observation_from_evidence_item(item: EvidenceItem) -> Optional[ComparableObservation]:
    """Build a ComparableObservation when structured `value` metadata is present."""
    if not isinstance(item.value, dict):
        return None
    val = item.value.get("value")
    if val is None or (isinstance(val, str) and not val.strip()):
        # Never interpret missing values as zero.
        return None

    unit = item.value.get("unit")
    norm_val, norm_unit, _ = normalize_measurement(val, unit)
    return ComparableObservation(
        evidence_id=item.evidence_id,
        metric=str(item.value.get("metric") or "unspecified").strip().lower(),
        value=val,
        unit=unit,
        currency=item.value.get("currency"),
        region=item.value.get("region"),
        instance_type=item.value.get("instance_type"),
        operating_system=item.value.get("operating_system"),
        pricing_model=item.value.get("pricing_model"),
        effective_date=item.published_at or item.value.get("effective_date"),
        retrieved_at=item.retrieved_at,
        source_version=item.source_version,
        freshness_status=item.freshness_status,
        original_value=val,
        original_unit=unit,
        normalized_value=norm_val,
        normalized_unit=norm_unit,
        source_name=item.source_name,
    )


def _values_match(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    return str(a).strip().lower() == str(b).strip().lower()


def _compare_pair_context(
    a: ComparableObservation, b: ComparableObservation
) -> Optional[str]:
    """
    Return an explanation if two observations are INCOMPARABLE due to differing
    regions, OS, pricing models, currencies, unit dimensions, or historical vs current.
    Returns None if they are comparable.
    """
    if a.region and b.region and a.region.strip().lower() != b.region.strip().lower():
        return f"Different regions ({a.region} vs {b.region})."

    if (
        a.operating_system
        and b.operating_system
        and a.operating_system.strip().lower() != b.operating_system.strip().lower()
    ):
        return f"Different operating systems ({a.operating_system} vs {b.operating_system})."

    if (
        a.pricing_model
        and b.pricing_model
        and a.pricing_model.strip().lower() != b.pricing_model.strip().lower()
    ):
        return f"Different pricing models ({a.pricing_model} vs {b.pricing_model})."

    if (
        a.currency
        and b.currency
        and a.currency.strip().upper() != b.currency.strip().upper()
    ):
        return f"Different currencies ({a.currency} vs {b.currency})."

    _, _, dim_a = normalize_measurement(a.original_value, a.original_unit)
    _, _, dim_b = normalize_measurement(b.original_value, b.original_unit)
    if dim_a and dim_b and dim_a != dim_b:
        return f"Incompatible units ({a.original_unit} vs {b.original_unit})."

    fresh_pair = {a.freshness_status, b.freshness_status}
    if (
        FreshnessStatus.HISTORICAL.value in fresh_pair
        and FreshnessStatus.CURRENT.value in fresh_pair
    ):
        return "Historical snapshot evidence compared against current evidence."

    return None


def fuse_evidence(
    evidence_items: List[EvidenceItem],
    observations: Optional[List[ComparableObservation]] = None,
) -> FusionReport:
    """
    Deterministically fuse validated evidence into CORROBORATED, CONFLICTING,
    INCOMPARABLE, INSUFFICIENT, or SINGLE_SOURCE.
    """
    valid_items = [
        item
        for item in (evidence_items or [])
        if item.validation_status
        in (ValidationStatus.VALID.value, ValidationStatus.PARTIAL.value)
    ]

    if not valid_items and not observations:
        return FusionReport(
            overall_status=FusionStatus.INSUFFICIENT.value,
            explanation="No validated evidence items are available.",
            groups=[],
        )

    valid_ids = {item.evidence_id for item in valid_items}
    obs_list: List[ComparableObservation] = []

    if observations is not None:
        for obs in observations:
            if obs.evidence_id not in valid_ids:
                continue
            if obs.value is None or (isinstance(obs.value, str) and not obs.value.strip()):
                continue
            norm_val, norm_unit, _ = normalize_measurement(obs.value, obs.unit)
            obs.original_value = obs.value if obs.original_value is None else obs.original_value
            obs.original_unit = obs.unit if obs.original_unit is None else obs.original_unit
            obs.normalized_value = norm_val
            obs.normalized_unit = norm_unit
            obs_list.append(obs)
    else:
        for item in valid_items:
            parsed_obs = _observation_from_evidence_item(item)
            if parsed_obs is not None:
                obs_list.append(parsed_obs)

    # If structured observations were provided but all had missing/empty values,
    # return INSUFFICIENT (never interpret missing values as zero or valid).
    if not obs_list:
        if observations is not None:
            return FusionReport(
                overall_status=FusionStatus.INSUFFICIENT.value,
                explanation="Available evidence has missing or empty values.",
                groups=[],
            )
        if len(valid_items) == 1:
            return FusionReport(
                overall_status=FusionStatus.SINGLE_SOURCE.value,
                explanation="Supported by a single validated evidence item.",
                groups=[],
            )
        if len(valid_items) > 1:
            return FusionReport(
                overall_status=FusionStatus.SINGLE_SOURCE.value
                if len({i.evidence_type for i in valid_items}) == 1
                else FusionStatus.CORROBORATED.value,
                explanation=(
                    f"Collected {len(valid_items)} validated evidence items across "
                    f"{len({i.evidence_type for i in valid_items})} source type(s)."
                ),
                groups=[],
            )
        return FusionReport(
            overall_status=FusionStatus.INSUFFICIENT.value,
            explanation="Available evidence has missing or empty values.",
            groups=[],
        )

    grouped: Dict[Tuple[str, Optional[str]], List[ComparableObservation]] = {}
    for obs in obs_list:
        key = (obs.metric, obs.instance_type.lower() if obs.instance_type else None)
        grouped.setdefault(key, []).append(obs)

    group_results: List[FusionGroupResult] = []
    any_conflict = False
    any_incomparable = False
    any_corroborated = False

    for (metric, inst), group_obs in grouped.items():
        if len(group_obs) == 1:
            group_results.append(
                FusionGroupResult(
                    metric=metric,
                    instance_type=inst,
                    status=FusionStatus.SINGLE_SOURCE.value,
                    explanation=f"Only one validated source provided '{metric}'.",
                    observations=[o.to_dict() for o in group_obs],
                )
            )
            continue

        incomp_reasons: List[str] = []
        conflict_reasons: List[str] = []
        base = group_obs[0]

        for other in group_obs[1:]:
            incomp = _compare_pair_context(base, other)
            if incomp is not None:
                incomp_reasons.append(incomp)
                continue

            if not _values_match(base.normalized_value, other.normalized_value):
                conflict_reasons.append(
                    f"{base.evidence_id} ({base.original_value} {base.original_unit or ''}) "
                    f"conflicts with {other.evidence_id} ({other.original_value} {other.original_unit or ''})."
                )

        if conflict_reasons:
            any_conflict = True
            status = FusionStatus.CONFLICTING.value
            explanation = "Conflicting values detected: " + " ".join(conflict_reasons)
        elif incomp_reasons:
            any_incomparable = True
            status = FusionStatus.INCOMPARABLE.value
            explanation = "Observations are incomparable: " + " ".join(incomp_reasons)
        else:
            any_corroborated = True
            status = FusionStatus.CORROBORATED.value
            explanation = f"All {len(group_obs)} validated sources agree on '{metric}'."

        group_results.append(
            FusionGroupResult(
                metric=metric,
                instance_type=inst,
                status=status,
                explanation=explanation,
                observations=[o.to_dict() for o in group_obs],
                conflict_details=conflict_reasons or incomp_reasons,
            )
        )

    if any_conflict:
        overall = FusionStatus.CONFLICTING.value
        overall_exp = "One or more evidence groups contain conflicting values."
    elif any_incomparable:
        overall = FusionStatus.INCOMPARABLE.value
        overall_exp = "Evidence observations differ in context, units, or freshness and cannot be directly merged."
    elif any_corroborated:
        overall = FusionStatus.CORROBORATED.value
        overall_exp = "Independent validated sources corroborate the evidence."
    else:
        overall = FusionStatus.SINGLE_SOURCE.value
        overall_exp = "Each metric is supported by a single validated source."

    return FusionReport(
        overall_status=overall,
        explanation=overall_exp,
        groups=group_results,
        conflicts_detected=any_conflict,
        incomparable_detected=any_incomparable,
    )


def verify_claim_references(
    claims: List[GroundedClaim], evidence_items: List[EvidenceItem]
) -> Tuple[bool, List[str]]:
    """
    Verify that every claim references only existing, validated (VALID/PARTIAL)
    EvidenceItem IDs and never cites INVALID/failed/blocked or fabricated IDs.
    """
    valid_map: Dict[str, EvidenceItem] = {
        item.evidence_id: item
        for item in (evidence_items or [])
        if item.validation_status
        in (ValidationStatus.VALID.value, ValidationStatus.PARTIAL.value)
    }

    errors: List[str] = []
    for claim in claims:
        if not claim.supporting_evidence_ids:
            if claim.grounding_status == GroundingStatus.GROUNDED.value:
                errors.append(
                    f"Claim '{claim.claim_id}' marked GROUNDED without supporting_evidence_ids."
                )
            continue

        for eid in claim.supporting_evidence_ids:
            if eid not in valid_map:
                errors.append(
                    f"Claim '{claim.claim_id}' references invalid or unknown evidence_id '{eid}'."
                )

    return len(errors) == 0, errors


_CURRENCY_MAP: Dict[str, str] = {
    "$": "usd",
    "usd": "usd",
    "eur": "eur",
    "€": "eur",
    "gbp": "gbp",
    "£": "gbp",
    "inr": "inr",
    "₹": "inr",
    "jpy": "jpy",
    "¥": "jpy",
    "cad": "cad",
    "aud": "aud",
}
_ANY_CURRENCY_RE = re.compile(
    r"(?:[$€£₹¥]|\b(?:usd|eur|gbp|inr|jpy|cad|aud)\b)", re.IGNORECASE
)
_TIME_UNIT_MAP: Dict[str, str] = {
    "hourly": "hourly",
    "per hour": "hourly",
    "monthly": "monthly",
    "per month": "monthly",
    "annually": "yearly",
    "per year": "yearly",
    "yearly": "yearly",
}
_ANY_TIME_UNIT_RE = re.compile(
    r"\b(hourly|per hour|monthly|per month|annually|per year|yearly)\b", re.IGNORECASE
)
_MEM_UNIT_MAP: Dict[str, str] = {
    "gib": "gib",
    "gb": "gb",
    "mb": "mb",
    "megabyte": "mb",
    "megabytes": "mb",
    "tb": "tb",
    "terabyte": "tb",
    "terabytes": "tb",
    "kb": "kb",
    "kilobyte": "kb",
    "kilobytes": "kb",
}
_ANY_MEM_UNIT_RE = re.compile(
    r"\b(gib|gb|mb|megabytes?|tb|terabytes?|kb|kilobytes?)\b", re.IGNORECASE
)
_PRICING_MODEL_RE = re.compile(
    r"\b(spot|reserved|savings\s+plan|on-demand|on\s+demand)\b", re.IGNORECASE
)
_REGION_CLAIM_RE = re.compile(
    r"\b((?:us|eu|ap|sa|ca|me|af|il)-(?:north|south|east|west|central|northeast|northwest|southeast|southwest)-[1-9])\b",
    re.IGNORECASE,
)
_INSTANCE_ENTITY_RE = re.compile(
    r"\b([a-z][0-9][a-z0-9-]*\.(?:nano|micro|small|medium|large|[0-9]*xlarge|metal(?:-[0-9]+xl)?))\b",
    re.IGNORECASE,
)
_LIVE_CURRENT_CLAIM_RE = re.compile(
    r"\b(live\s+pricing|live\s+price|current\s+pricing|current\s+price|real-time|realtime|as\s+of\s+today|up-to-date)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(not|never|cannot|can't|doesn't|isn't)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_CLAIM_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "can", "will", "into", "about", "your",
        "their", "they", "them", "than", "then", "also", "only", "when", "where",
        "which", "what", "how", "per", "cost", "costs", "price", "prices",
    }
)


def _extract_numbers(text: str) -> set[str]:
    return {
        tok.lstrip("$")
        for tok in re.findall(r"\$\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\b", text or "")
    }


def _verify_single_claim(
    claim: GroundedClaim,
    valid_map: Dict[str, EvidenceItem],
    all_map: Dict[str, EvidenceItem],
) -> Dict[str, Any]:
    """Deterministically verify one claim against its cited evidence items."""
    errors: List[str] = []
    contradictions: List[str] = []
    citation_ok = True

    if not claim.supporting_evidence_ids:
        if claim.grounding_status == GroundingStatus.GROUNDED.value:
            citation_ok = False
            errors.append(
                f"Claim '{claim.claim_id}' marked GROUNDED without supporting_evidence_ids."
            )
        return {
            "claim_id": claim.claim_id,
            "status": (
                VerificationVerdict.INSUFFICIENT_EVIDENCE.value
                if not valid_map
                else VerificationVerdict.INVALID_CITATIONS.value
            ),
            "citation_valid": False if valid_map else citation_ok,
            "errors": errors or ["Claim has no supporting_evidence_ids."],
            "contradictions": [],
        }

    bad_ids = [eid for eid in claim.supporting_evidence_ids if eid not in valid_map]
    if bad_ids:
        citation_ok = False
        for eid in bad_ids:
            errors.append(
                f"Claim '{claim.claim_id}' references invalid or unknown evidence_id '{eid}'."
            )
        return {
            "claim_id": claim.claim_id,
            "status": VerificationVerdict.INVALID_CITATIONS.value,
            "citation_valid": False,
            "errors": errors,
            "contradictions": [],
        }

    cited_items = [valid_map[eid] for eid in claim.supporting_evidence_ids]
    if claim.source_types:
        for ci in cited_items:
            if ci.evidence_type not in claim.source_types:
                errors.append(
                    f"Claim '{claim.claim_id}' source_type mismatch: "
                    f"expected {claim.source_types}, got '{ci.evidence_type}' for '{ci.evidence_id}'."
                )

    combined_content = " ".join((ci.content or "") for ci in cited_items)
    combined_lower = combined_content.lower()
    combined_unit_text = combined_lower.replace("_", " ")
    claim_text = claim.claim_text or ""
    claim_lower = claim_text.lower()

    # 1. Numeric consistency (currencies, decimals, and standalone integers)
    evidence_nums = _extract_numbers(combined_content)
    claim_nums = re.findall(r"\$\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\b", claim_text)
    for num in claim_nums:
        bare = num.lstrip("$")
        if bare not in evidence_nums:
            msg = (
                f"Claim '{claim.claim_id}' contains unsupported numeric value '{num}' "
                f"absent from cited evidence {claim.supporting_evidence_ids}."
            )
            if evidence_nums:
                contradictions.append(msg)
            errors.append(msg)

    # 2. Bidirectional currency consistency
    ev_currencies = {_CURRENCY_MAP[c.lower()] for c in _ANY_CURRENCY_RE.findall(combined_content)}
    for cur in _ANY_CURRENCY_RE.findall(claim_text):
        norm_c = _CURRENCY_MAP[cur.lower()]
        if ev_currencies and norm_c not in ev_currencies:
            msg = f"Claim '{claim.claim_id}' currency mismatch: '{cur}' conflicts with evidence currencies {sorted(ev_currencies)}."
            contradictions.append(msg)
            errors.append(msg)
        elif not ev_currencies and norm_c != "usd":
            errors.append(
                f"Claim '{claim.claim_id}' currency mismatch: '{cur}' not present in cited evidence."
            )

    # 3. Bidirectional time-unit consistency
    ev_time_units = {_TIME_UNIT_MAP[u.lower()] for u in _ANY_TIME_UNIT_RE.findall(combined_unit_text)}
    for tu in _ANY_TIME_UNIT_RE.findall(claim_text):
        norm_tu = _TIME_UNIT_MAP[tu.lower()]
        if ev_time_units and norm_tu not in ev_time_units:
            msg = f"Claim '{claim.claim_id}' time-unit mismatch: '{tu}' conflicts with evidence units {sorted(ev_time_units)}."
            contradictions.append(msg)
            errors.append(msg)

    # 4. Bidirectional memory/storage unit consistency
    ev_mem_units = {_MEM_UNIT_MAP[u.lower()] for u in _ANY_MEM_UNIT_RE.findall(combined_unit_text)}
    for mu in _ANY_MEM_UNIT_RE.findall(claim_text):
        norm_mu = _MEM_UNIT_MAP[mu.lower()]
        if ev_mem_units and norm_mu not in ev_mem_units:
            msg = f"Claim '{claim.claim_id}' memory/storage unit mismatch: '{mu}' conflicts with evidence units {sorted(ev_mem_units)}."
            contradictions.append(msg)
            errors.append(msg)

    # 5. Pricing model consistency
    ev_models = {" ".join(m.lower().split()) for m in _PRICING_MODEL_RE.findall(combined_content)}
    for pm in _PRICING_MODEL_RE.findall(claim_text):
        norm_pm = " ".join(pm.lower().split())
        if norm_pm not in ev_models:
            msg = f"Claim '{claim.claim_id}' pricing-model mismatch: '{pm}' absent from cited evidence."
            if ev_models:
                contradictions.append(msg)
            errors.append(msg)

    # 6. Region consistency
    ev_regions = {r.lower() for r in _REGION_CLAIM_RE.findall(combined_content)}
    for reg in _REGION_CLAIM_RE.findall(claim_text):
        if reg.lower() not in ev_regions:
            msg = f"Claim '{claim.claim_id}' region mismatch: '{reg}' absent from cited evidence."
            if ev_regions:
                contradictions.append(msg)
            errors.append(msg)

    # 7. Entity / EC2 instance type consistency
    ev_instances = {i.lower() for i in _INSTANCE_ENTITY_RE.findall(combined_content)}
    for inst in _INSTANCE_ENTITY_RE.findall(claim_text):
        if inst.lower() not in ev_instances:
            msg = f"Claim '{claim.claim_id}' entity mismatch: '{inst}' absent from cited evidence."
            if ev_instances:
                contradictions.append(msg)
            errors.append(msg)

    # 8. Freshness / temporal consistency
    has_non_live_source = any(
        ci.source_type == "static_snapshot"
        or ci.freshness_status in (FreshnessStatus.UNKNOWN.value, FreshnessStatus.STALE.value, FreshnessStatus.HISTORICAL.value)
        for ci in cited_items
    )
    if has_non_live_source and _LIVE_CURRENT_CLAIM_RE.search(claim_text):
        if "not live" not in claim_lower and "not current" not in claim_lower:
            msg = f"Claim '{claim.claim_id}' misrepresents static/stale/unknown-freshness evidence as live or current."
            contradictions.append(msg)
            errors.append(msg)

    ev_years = set(_YEAR_RE.findall(combined_content))
    for ci in cited_items:
        eff = getattr(ci, "effective_date", None) or getattr(ci, "retrieved_at", None)
        if eff:
            ev_years.update(_YEAR_RE.findall(str(eff)))
    for yr in _YEAR_RE.findall(claim_text):
        if ev_years and yr not in ev_years:
            msg = f"Claim '{claim.claim_id}' temporal mismatch: year '{yr}' conflicts with evidence dates {sorted(ev_years)}."
            contradictions.append(msg)
            errors.append(msg)

    # 9. Negation polarity
    for neg in _NEGATION_RE.findall(claim_text):
        if neg.lower() not in combined_lower:
            msg = f"Claim '{claim.claim_id}' negation ('{neg}') cannot be verified without full NLI entailment."
            contradictions.append(msg)
            errors.append(msg)

    # 10. Deterministic content-term grounding (prevents unrelated claims from passing via valid citation ID alone)
    if claim_text != "Executed SQL query returned zero matching rows.":
        claim_toks = [
            t
            for t in re.findall(r"[a-z0-9]{3,}", claim_lower)
            if t not in _CLAIM_STOPWORDS and not t.isdigit()
        ]
        ev_toks = set(re.findall(r"[a-z0-9]{3,}", combined_lower))
        if len(claim_toks) >= 4:
            overlap = sum(1 for t in claim_toks if t in ev_toks)
            if overlap < 2 or (overlap / len(claim_toks)) < 0.50:
                errors.append(
                    f"Claim '{claim.claim_id}' factual content has insufficient lexical grounding in cited evidence."
                )

    if claim.conflict_status == FusionStatus.CONFLICTING.value:
        contradictions.append(f"Claim '{claim.claim_id}' rests on conflicting evidence sources.")

    if contradictions:
        status = VerificationVerdict.CONTRADICTORY.value
    elif errors:
        status = VerificationVerdict.UNSUPPORTED.value
    else:
        status = VerificationVerdict.SUPPORTED.value

    return {
        "claim_id": claim.claim_id,
        "status": status,
        "citation_valid": citation_ok,
        "errors": errors,
        "contradictions": contradictions,
    }


def verify_claim_grounding(
    claims: List[GroundedClaim], evidence_items: List[EvidenceItem]
) -> Tuple[bool, List[str]]:
    """
    Verify Level 1 (evidence reference validity), Level 2 (numeric/value consistency),
    and Level 3 (context consistency: unit, currency, region, pricing model, freshness,
    temporal alignment, entity alignment, and lexical content grounding).
    Level 4 (full NLI semantic entailment) is NOT performed.
    """
    refs_ok, errors = verify_claim_references(claims, evidence_items)
    valid_map: Dict[str, EvidenceItem] = {
        item.evidence_id: item
        for item in (evidence_items or [])
        if item.validation_status
        in (ValidationStatus.VALID.value, ValidationStatus.PARTIAL.value)
    }
    all_map: Dict[str, EvidenceItem] = {
        item.evidence_id: item for item in (evidence_items or [])
    }
    seen_errors = set(errors)
    for claim in claims:
        if not claim.supporting_evidence_ids:
            continue
        res = _verify_single_claim(claim, valid_map, all_map)
        for err in res["errors"]:
            if err not in seen_errors:
                seen_errors.add(err)
                errors.append(err)
    return refs_ok and len(errors) == 0, errors


def verify_answer_claims(
    claims: List[GroundedClaim],
    evidence_items: List[EvidenceItem],
    fusion_report: Optional[FusionReport] = None,
) -> Dict[str, Any]:
    """
    Structured deterministic answer verifier distinguishing SUPPORTED,
    PARTIALLY_SUPPORTED, UNSUPPORTED, CONTRADICTORY, INSUFFICIENT_EVIDENCE,
    and INVALID_CITATIONS. Does NOT claim full semantic NLI entailment.
    """
    valid_map: Dict[str, EvidenceItem] = {
        item.evidence_id: item
        for item in (evidence_items or [])
        if item.validation_status
        in (ValidationStatus.VALID.value, ValidationStatus.PARTIAL.value)
    }
    all_map: Dict[str, EvidenceItem] = {
        item.evidence_id: item for item in (evidence_items or [])
    }

    if not valid_map:
        return {
            "verdict": VerificationVerdict.INSUFFICIENT_EVIDENCE.value,
            "citation_valid": False if claims else True,
            "contradiction_detected": False,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "contradictory_claims": 0,
            "invalid_citation_claims": 0,
            "total_claims": len(claims),
            "claim_results": [],
            "errors": ["No validated evidence items available to verify claims."],
            "verification_method": "deterministic_rule_and_lexical_grounding",
            "semantic_verification_performed": False,
        }

    claim_results: List[Dict[str, Any]] = []
    all_errors: List[str] = []
    supported = 0
    unsupported = 0
    contradictory = 0
    invalid_cit = 0
    citation_valid = True

    for claim in claims:
        res = _verify_single_claim(claim, valid_map, all_map)
        claim_results.append(res)
        all_errors.extend(res["errors"])
        if not res["citation_valid"]:
            citation_valid = False
        st = res["status"]
        if st == VerificationVerdict.SUPPORTED.value:
            supported += 1
        elif st == VerificationVerdict.CONTRADICTORY.value:
            contradictory += 1
        elif st == VerificationVerdict.INVALID_CITATIONS.value:
            invalid_cit += 1
        elif st == VerificationVerdict.UNSUPPORTED.value:
            unsupported += 1

    fusion_conflict = bool(fusion_report and fusion_report.conflicts_detected)
    contradiction_detected = contradictory > 0 or fusion_conflict

    if contradiction_detected:
        verdict = VerificationVerdict.CONTRADICTORY.value
    elif invalid_cit > 0 and supported == 0 and unsupported == 0:
        verdict = VerificationVerdict.INVALID_CITATIONS.value
    elif supported > 0 and (unsupported > 0 or invalid_cit > 0):
        verdict = VerificationVerdict.PARTIALLY_SUPPORTED.value
    elif unsupported > 0:
        verdict = VerificationVerdict.UNSUPPORTED.value
    elif supported == len(claims) and len(claims) > 0:
        verdict = VerificationVerdict.SUPPORTED.value
    else:
        verdict = VerificationVerdict.INSUFFICIENT_EVIDENCE.value

    return {
        "verdict": verdict,
        "citation_valid": citation_valid,
        "contradiction_detected": contradiction_detected,
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "contradictory_claims": contradictory,
        "invalid_citation_claims": invalid_cit,
        "total_claims": len(claims),
        "claim_results": claim_results,
        "errors": all_errors,
        "verification_method": "deterministic_rule_and_lexical_grounding",
        "semantic_verification_performed": False,
    }


def build_grounded_answer(
    raw_answer_text: str,
    evidence_items: List[EvidenceItem],
    fusion_report: FusionReport,
    execution_summary: Optional[Dict[str, Any]] = None,
) -> GroundedAnswer:
    """
    Build a claim-grounded answer envelope enforcing explicit grounding boundaries:
    - Never cite INVALID/blocked/failed SQL or invalid document references.
    - Distinguish 0-row successful SQL from failed SQL.
    - Disclose conflicting, incomparable, stale, historical, or missing evidence.
    - Sanitize untrusted retrieved content before referencing it.
    """
    valid_items = [
        item
        for item in (evidence_items or [])
        if item.validation_status
        in (ValidationStatus.VALID.value, ValidationStatus.PARTIAL.value)
    ]

    claims: List[GroundedClaim] = []
    warnings: List[str] = []

    if not valid_items:
        claims.append(
            GroundedClaim(
                claim_id="claim-0",
                claim_text=raw_answer_text,
                supporting_evidence_ids=[],
                source_types=[],
                references=[],
                grounding_status=GroundingStatus.INSUFFICIENT.value,
                conflict_status=fusion_report.overall_status,
                freshness_statuses=[],
            )
        )
        warnings.append(
            "Insufficient validated evidence: no verified Knowledge Base or SQL records support this answer."
        )
        return GroundedAnswer(
            answer_text=raw_answer_text,
            claims=claims,
            fusion_report=fusion_report.to_dict(),
            grounding_summary={
                "total_claims": 1,
                "grounded_claims": 0,
                "ungrounded_claims": 1,
                "overall_grounding_status": GroundingStatus.INSUFFICIENT.value,
            },
            has_ungrounded_claims=True,
            warnings=warnings,
        )

    # Create a traceable claim for each validated EvidenceItem
    for idx, item in enumerate(valid_items, start=1):
        ref = (
            item.sql_query_reference
            if item.evidence_type == EvidenceType.DATABASE.value
            else (item.source_url or item.document_id or "")
        )
        if item.evidence_type == EvidenceType.DATABASE.value and item.content == "":
            claim_body = "Executed SQL query returned zero matching rows."
        else:
            claim_body = sanitize_untrusted_text(item.content) or (
                f"Evidence from {item.source_name or item.evidence_type}"
            )

        claim_status = (
            GroundingStatus.CONFLICTING.value
            if fusion_report.conflicts_detected
            else GroundingStatus.GROUNDED.value
        )
        claims.append(
            GroundedClaim(
                claim_id=f"claim-{idx}",
                claim_text=claim_body,
                supporting_evidence_ids=[item.evidence_id],
                source_types=[item.evidence_type],
                references=[ref] if ref else [],
                grounding_status=claim_status,
                conflict_status=fusion_report.overall_status,
                freshness_statuses=[item.freshness_status],
            )
        )

    if fusion_report.conflicts_detected:
        warnings.append(f"Conflict detected: {fusion_report.explanation}")
    if fusion_report.incomparable_detected:
        warnings.append(f"Incomparable evidence: {fusion_report.explanation}")

    freshness_set = {item.freshness_status for item in valid_items}
    if FreshnessStatus.STALE.value in freshness_set:
        warnings.append("One or more supporting sources are marked STALE.")
    if FreshnessStatus.HISTORICAL.value in freshness_set:
        warnings.append(
            "One or more supporting sources are HISTORICAL static snapshots."
        )

    return GroundedAnswer(
        answer_text=raw_answer_text,
        claims=claims,
        fusion_report=fusion_report.to_dict(),
        grounding_summary={
            "total_claims": len(claims),
            "grounded_claims": len(claims),
            "ungrounded_claims": 0,
            "overall_grounding_status": (
                GroundingStatus.CONFLICTING.value
                if fusion_report.conflicts_detected
                else GroundingStatus.GROUNDED.value
            ),
        },
        has_ungrounded_claims=False,
        warnings=warnings,
    )
