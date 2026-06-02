"""
VERIFIC — Core data models for the fact-checking subsystem.

Defines all data structures used throughout the VERIFIC pipeline:
- SearchResult: Individual search result from any source.
- Evidence: Processed evidence item with similarity scoring.
- InputContext: Brain's understanding of user input (Step 1 anchoring).
- ClaimAssessment: Per-claim fact-check output (Step 6 schema).
- VerificResult: Complete fact-check result container.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class EvidenceStatus(Enum):
    """Classification of evidence compatibility with a claim."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"


class InputCompatibility(Enum):
    """Whether a claim is justified by the user input's scope."""

    REQUIRED = "required"
    ALLOWED = "allowed"
    OUT_OF_SCOPE = "out_of_scope"


# ── Search & Evidence ───────────────────────────────────────────────


@dataclass
class SearchResult:
    """Individual search result from any source.

    Attributes:
        title: Result page title.
        snippet: Text snippet / summary from the search result.
        url: Source URL.
        source: Which search backend produced this (duckduckgo, wikipedia, google, news).
        relevance_score: Brain-computed contextual relevance [0, 1].
        full_content: Fetched page content for deep analysis (populated lazily).
    """

    title: str
    snippet: str
    url: str
    source: str
    relevance_score: float = 0.0
    full_content: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict (excludes full_content for brevity)."""
        return {
            "title": self.title,
            "snippet": self.snippet[:500],
            "url": self.url,
            "source": self.source,
            "relevance_score": round(self.relevance_score, 3),
        }


@dataclass
class Evidence:
    """Processed evidence item linked to a specific claim.

    Attributes:
        text: The evidence text (snippet or extracted content).
        source_url: URL of the source.
        source_name: Human-readable source name.
        support_type: How this evidence relates to the claim.
        similarity_score: Semantic similarity to the claim [0, 1].
    """

    text: str
    source_url: str
    source_name: str
    support_type: EvidenceStatus = EvidenceStatus.NOT_FOUND
    similarity_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text[:500],
            "source_url": self.source_url,
            "source_name": self.source_name,
            "support_type": self.support_type.value,
            "similarity_score": round(self.similarity_score, 3),
        }


# ── Brain Context ───────────────────────────────────────────────────


@dataclass
class InputContext:
    """Brain's understanding of the user input — Step 1 anchoring.

    This is the central context object that is threaded through every step
    of the VERIFIC pipeline.  The Brain produces it once and every claim
    is evaluated *against* this context.

    Attributes:
        original_input: The verbatim user input.
        topic: Extracted primary topic / subject.
        domain: Classified domain (science, history, technology, …).
        timeframe: Temporal context (historical, current, future, unspecified).
        expected_specificity: How specific the user expects the answer to be.
        requires_exact_facts: Whether exact dates/numbers/names are expected.
        allows_speculation: Whether hedging / speculation is acceptable.
        allows_summaries: Whether summarised answers are acceptable.
        keywords: Extracted search keywords (secondary to context).
        entities: Named entities found in the input.
        key_phrases: Important multi-word phrases.
    """

    original_input: str
    topic: str = ""
    domain: str = "general"
    timeframe: str = "unspecified"
    expected_specificity: str = "medium"
    requires_exact_facts: bool = False
    allows_speculation: bool = False
    allows_summaries: bool = True
    keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    key_phrases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Per-Claim Assessment (Step 6 output) ────────────────────────────


@dataclass
class ClaimAssessment:
    """Per-claim assessment — the strict, machine-readable Step 6 output.

    This is what Stage 11 produces for every single claim, regardless of
    whether the claim has already been flagged by other stages.

    Attributes:
        claim: The verbatim claim text.
        input_compatibility: required | allowed | out_of_scope.
        evidence_status: supported | contradicted | not_found | ambiguous.
        context_violation: Whether the claim violates input context.
        external_contradiction: Whether external evidence contradicts the claim.
        justification_level: Overall justification score [0, 1].
        fact_check_notes: Short, factual explanation of the assessment.
        normalized_propositions: Minimal verifiable propositions (Step 3).
        supporting_evidence: Evidence items that support the claim.
        contradicting_evidence: Evidence items that contradict the claim.
        ambiguous_evidence: Evidence items with mixed signals.
        confidence_score: How confident the claim sounds (from hedging analysis).
        adds_new_specificity: Whether the claim introduces specifics not in input.
        assumes_unstated_premises: Whether the claim assumes unstated premises.
    """

    claim: str
    input_compatibility: str = "allowed"
    evidence_status: str = "not_found"
    context_violation: bool = False
    external_contradiction: bool = False
    justification_level: float = 0.5
    fact_check_notes: str = ""

    # ── Internal tracking (enriched output) ──
    normalized_propositions: list[str] = field(default_factory=list)
    supporting_evidence: list[Evidence] = field(default_factory=list)
    contradicting_evidence: list[Evidence] = field(default_factory=list)
    ambiguous_evidence: list[Evidence] = field(default_factory=list)
    confidence_score: float = 0.5
    adds_new_specificity: bool = False
    assumes_unstated_premises: bool = False
    previously_flagged_hallucination: bool = False
    verification_overrides_flag: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Strict Step 6 output format — machine-readable."""
        return {
            "claim": self.claim,
            "input_compatibility": self.input_compatibility,
            "evidence_status": self.evidence_status,
            "context_violation": self.context_violation,
            "external_contradiction": self.external_contradiction,
            "justification_level": round(self.justification_level, 3),
            "fact_check_notes": self.fact_check_notes,
        }

    def to_detailed_dict(self) -> dict[str, Any]:
        """Extended output including evidence breakdowns."""
        base = self.to_dict()
        base["confidence_score"] = round(self.confidence_score, 3)
        base["adds_new_specificity"] = self.adds_new_specificity
        base["assumes_unstated_premises"] = self.assumes_unstated_premises
        base["normalized_propositions"] = self.normalized_propositions
        base["supporting_evidence"] = [e.to_dict() for e in self.supporting_evidence]
        base["contradicting_evidence"] = [e.to_dict() for e in self.contradicting_evidence]
        base["ambiguous_evidence"] = [e.to_dict() for e in self.ambiguous_evidence]
        return base


# ── Complete Result Container ───────────────────────────────────────


@dataclass
class VerificResult:
    """Complete VERIFIC fact-check result for all claims.

    Attributes:
        claim_assessments: Per-claim Step 6 outputs.
        input_context: Brain's context anchoring (Step 1).
        sources_consulted: All unique URLs consulted.
        total_claims: Total number of claims verified.
        supported_count: Claims with evidence support.
        contradicted_count: Claims contradicted by evidence.
        not_found_count: Claims with no evidence found.
        ambiguous_count: Claims with ambiguous evidence.
        corrected_hallucination_percentage: Hallucination % after removing
            false positives (verified claims that were wrongly flagged).
            Computed only from NOT_FOUND + CONTRADICTED claims.  Range 0–100.
        false_positives_removed: Number of previously-flagged claims that
            VERIFIC verified as SUPPORTED (i.e. the upstream detector was wrong).
        verified_claims_rescued: List of claim texts that were rescued.
        original_hallucination_percentage: The raw hallucination % before
            VERIFIC correction (pass-through from upstream detector).
    """

    claim_assessments: list[ClaimAssessment] = field(default_factory=list)
    input_context: InputContext | None = None
    sources_consulted: list[str] = field(default_factory=list)
    total_claims: int = 0
    supported_count: int = 0
    contradicted_count: int = 0
    not_found_count: int = 0
    ambiguous_count: int = 0

    # ── Corrected Hallucination Scoring ─────────────────────────────
    corrected_hallucination_percentage: float = 0.0
    original_hallucination_percentage: float = 0.0
    false_positives_removed: int = 0
    verified_claims_rescued: list[str] = field(default_factory=list)

    def compute_corrected_hallucination_percentage(
        self, original_percentage: float = 0.0
    ) -> float:
        """Compute the corrected hallucination percentage.

        Rules (STRICT):
        1. Exclude all VERIFIED (supported) claims from hallucination
           scoring, even if they were previously flagged by the detector.
        2. Always include CONTRADICTED claims as hallucinated.
        3. Only use NOT_FOUND and CONTRADICTED claims for the calculation.
        4. Do NOT treat missing evidence (NOT_FOUND) as verification.
        5. Do NOT re-evaluate claims or evidence.
        6. AMBIGUOUS claims with high confidence count partially.

        The corrected percentage removes false positives from the upstream
        hallucination detector before displaying results in the frontend.

        Args:
            original_percentage: The raw hallucination % from the upstream
                                detector (before VERIFIC correction).

        Returns:
            Corrected hallucination percentage in range [0, 100].
        """
        self.original_hallucination_percentage = original_percentage

        if not self.claim_assessments:
            self.corrected_hallucination_percentage = original_percentage
            return original_percentage

        total = len(self.claim_assessments)
        rescued: list[str] = []
        hallucinated_count = 0

        for ca in self.claim_assessments:
            # ── SUPPORTED claims: rescued from hallucination scoring ──
            if ca.evidence_status == "supported":
                # If this claim was previously flagged → it's a false positive
                if ca.previously_flagged_hallucination:
                    ca.verification_overrides_flag = True
                    rescued.append(ca.claim)
                # Supported claims are NEVER counted as hallucinated
                continue

            # ── CONTRADICTED claims: ALWAYS hallucinated ─────────────
            if ca.evidence_status == "contradicted":
                hallucinated_count += 1
                continue

            # ── NOT_FOUND claims: count only those that were flagged ──
            # NOT_FOUND ≠ false, but if the detector flagged it AND we
            # found nothing to rescue it, it stays flagged.
            if ca.evidence_status == "not_found":
                if ca.previously_flagged_hallucination:
                    # Claim was flagged and we couldn't verify it → stays
                    hallucinated_count += 1
                # If NOT flagged, NOT_FOUND alone does NOT make it hallucinated
                continue

            # ── AMBIGUOUS claims ─────────────────────────────────────
            if ca.evidence_status == "ambiguous":
                if ca.previously_flagged_hallucination:
                    # Mixed evidence but was flagged → partial count
                    # (conservative: count 0.5 towards hallucination)
                    hallucinated_count += 0.5
                continue

        # Compute corrected percentage
        corrected = (hallucinated_count / total) * 100.0 if total > 0 else 0.0
        corrected = max(0.0, min(100.0, corrected))

        self.corrected_hallucination_percentage = round(corrected, 1)
        self.false_positives_removed = len(rescued)
        self.verified_claims_rescued = rescued

        return self.corrected_hallucination_percentage

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_assessments": [ca.to_dict() for ca in self.claim_assessments],
            "input_context": self.input_context.to_dict() if self.input_context else {},
            "sources_consulted": self.sources_consulted,
            "summary": {
                "total_claims": self.total_claims,
                "supported": self.supported_count,
                "contradicted": self.contradicted_count,
                "not_found": self.not_found_count,
                "ambiguous": self.ambiguous_count,
            },
            "hallucination_correction": {
                "original_hallucination_percentage": round(
                    self.original_hallucination_percentage, 1
                ),
                "corrected_hallucination_percentage": round(
                    self.corrected_hallucination_percentage, 1
                ),
                "false_positives_removed": self.false_positives_removed,
                "verified_claims_rescued": self.verified_claims_rescued,
            },
        }

    def to_detailed_dict(self) -> dict[str, Any]:
        result = self.to_dict()
        result["claim_assessments"] = [
            ca.to_detailed_dict() for ca in self.claim_assessments
        ]
        return result

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_detailed_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_detailed_dict(), indent=indent, ensure_ascii=False)
