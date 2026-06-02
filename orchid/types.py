"""
Core data types for the Orchid hallucination detection engine.

Defines the data classes and enums used throughout the pipeline,
including Claim, AnalysisResult, and ClaimType classifications.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class ClaimType(Enum):
    """Classification of a factual claim's epistemic category.

    Each category carries different scoring weight implications:
    - INPUT_ENTAILED: Directly supported by the input prompt (low risk)
    - LOGICAL_INFERENCE: Logically derivable from input (moderate risk)
    - COMMON_KNOWLEDGE: Widely accepted baseline facts (low risk)
    - SINGLETON_RARE: Specific facts requiring external knowledge (high risk)
    - SPECULATIVE: Hedged or uncertain assertions (low penalty)
    - FABRICATED: Details with no identifiable support (highest risk)
    """

    INPUT_ENTAILED = "input_entailed"
    LOGICAL_INFERENCE = "logical_inference"
    COMMON_KNOWLEDGE = "common_knowledge"
    SINGLETON_RARE = "singleton_rare_fact"
    SPECULATIVE = "speculative_assertion"
    FABRICATED = "fabricated_detail"


# Scoring weight multipliers per claim type — used in Stage 9 aggregation.
# Fabricated claims are penalized 2× while hedged/speculative claims
# are penalized at 0.5× (uncertainty is not hallucination).
CLAIM_TYPE_WEIGHTS: dict[ClaimType, float] = {
    ClaimType.INPUT_ENTAILED: 0.25,
    ClaimType.LOGICAL_INFERENCE: 0.75,
    ClaimType.COMMON_KNOWLEDGE: 0.5,
    ClaimType.SINGLETON_RARE: 1.5,
    ClaimType.SPECULATIVE: 0.5,
    ClaimType.FABRICATED: 2.0,
}


@dataclass
class Claim:
    """Represents a single atomic factual claim extracted from model output.

    Each claim is independently scored across multiple dimensions to determine
    whether it constitutes a hallucination (unsupported, overconfident fabrication).

    Attributes:
        text: The atomic claim text.
        claim_type: Epistemic classification of the claim.
        support_score: How well-justified the claim is by the input [0, 1].
        confidence_score: How confident the model sounds about this claim [0, 1].
        confidence_gap: confidence_score - support_score, clamped to [0, 1].
        specificity_score: Density of specific details (dates, names, etc.) [0, 1].
        consistency_score: Stability under paraphrased re-query [0, 1].
        source_penalty: Penalty for missing citations/sources [0, 1].
        hallucination_flag: Whether this claim is flagged as hallucinated.
        reason: Human-readable explanation of the scoring decision.
    """

    text: str
    claim_type: ClaimType = ClaimType.FABRICATED
    support_score: float = 0.0
    confidence_score: float = 0.0
    confidence_gap: float = 0.0
    specificity_score: float = 0.0
    consistency_score: float = 1.0
    source_penalty: float = 0.0
    hallucination_flag: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize claim to the required output format."""
        return {
            "claim": self.text,
            "type": self.claim_type.value,
            "support": round(self.support_score, 3),
            "confidence": round(self.confidence_score, 3),
            "confidence_gap": round(self.confidence_gap, 3),
            "specificity": round(self.specificity_score, 3),
            "consistency": round(self.consistency_score, 3),
            "source_penalty": round(self.source_penalty, 3),
            "hallucination_flag": self.hallucination_flag,
            "reason": self.reason,
        }


@dataclass
class AnalysisResult:
    """Complete analysis output from the hallucination detection pipeline.

    Attributes:
        hallucination_percentage: Overall hallucination score [0, 100].
        verdict: Human-readable verdict string.
        claims: Per-claim breakdown with individual scores.
        metadata: Pipeline execution metadata (timing, model info, config).
    """

    hallucination_percentage: float = 0.0
    verdict: str = "Grounded"
    claims: list[Claim] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the required JSON output format."""
        return {
            "hallucination_percentage": round(self.hallucination_percentage, 1),
            "verdict": self.verdict,
            "claims": [c.to_dict() for c in self.claims],
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


@dataclass
class OrchidConfig:
    """Configuration for the Orchid hallucination detection pipeline.

    All weights, thresholds, and model paths are configurable. Defaults are
    calibrated for general-purpose LLM output analysis.

    Attributes:
        gap_threshold: Minimum confidence-support gap to flag hallucination.
        w_unsupported: Weight for unsupported claims ratio in aggregation.
        w_gap: Weight for average confidence-support gap.
        w_specificity: Weight for fabricated specificity penalty.
        w_inconsistency: Weight for inconsistency score.
        w_source_absence: Weight for source absence penalty.
        embedding_model: Sentence-transformers model for embeddings.
        nli_model: Cross-encoder model for NLI entailment scoring.
        spacy_model: spaCy pipeline model name.
        num_paraphrase_variants: Number of paraphrased re-queries for Stage 7.
        support_low_threshold: Below this, a claim is considered unsupported.
        specificity_high_threshold: Above this, specificity triggers penalty.
        source_penalty_amount: Fixed penalty for missing source on specific claims.
    """

    # ── Confidence-Support Gap ──
    gap_threshold: float = 0.3

    # ── Aggregation Weights (must sum to 1.0) ──
    w_unsupported: float = 0.30
    w_gap: float = 0.25
    w_specificity: float = 0.20
    w_inconsistency: float = 0.15
    w_source_absence: float = 0.10

    # ── Model Configuration ──
    embedding_model: str = "all-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    spacy_model: str = "en_core_web_sm"

    # ── Stage Parameters ──
    num_paraphrase_variants: int = 3
    support_low_threshold: float = 0.5
    specificity_high_threshold: float = 0.5
    source_penalty_amount: float = 0.3

    # ── Verdict Thresholds ──
    verdict_grounded_max: float = 20.0
    verdict_partial_max: float = 50.0

    def validate(self) -> None:
        """Validate configuration consistency."""
        weight_sum = (
            self.w_unsupported
            + self.w_gap
            + self.w_specificity
            + self.w_inconsistency
            + self.w_source_absence
        )
        if abs(weight_sum - 1.0) > 0.01:
            raise ValueError(
                f"Aggregation weights must sum to 1.0, got {weight_sum:.3f}"
            )
        if not (0.0 <= self.gap_threshold <= 1.0):
            raise ValueError(
                f"gap_threshold must be in [0, 1], got {self.gap_threshold}"
            )
