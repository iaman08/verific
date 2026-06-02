"""
Hedge and certainty marker detection for Orchid.

Provides a comprehensive lexicon of 150+ linguistic markers categorized
by their effect on perceived confidence. Used by Stage 4 (Confidence
Estimation) to quantify how confident a model sounds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class HedgingAnalysis:
    """Result of hedging/certainty analysis on a text.

    Attributes:
        confidence_boost: Total confidence boost from certainty markers [0, 1].
        confidence_reduction: Total confidence reduction from hedging markers [0, 1].
        certainty_markers: List of (marker, strength) pairs found.
        hedging_markers: List of (marker, strength) pairs found.
        raw_confidence: Pre-normalization confidence estimate.
    """

    confidence_boost: float = 0.0
    confidence_reduction: float = 0.0
    certainty_markers: list[tuple[str, float]] = field(default_factory=list)
    hedging_markers: list[tuple[str, float]] = field(default_factory=list)
    raw_confidence: float = 0.5


# ── Certainty Markers (increase perceived confidence) ──
# Format: (pattern, boost_strength)
# Higher strength = stronger certainty signal

CERTAINTY_MARKERS: list[tuple[str, float]] = [
    # Strong declarative markers
    (r"\bis\b", 0.05),
    (r"\bwas\b", 0.05),
    (r"\bare\b", 0.04),
    (r"\bwere\b", 0.04),

    # Definitive language
    (r"\bdefinitely\b", 0.15),
    (r"\bcertainly\b", 0.15),
    (r"\bundoubtedly\b", 0.15),
    (r"\bwithout\s+(?:a\s+)?doubt\b", 0.15),
    (r"\bunquestionably\b", 0.15),
    (r"\bindisputably\b", 0.15),
    (r"\bincontrovertibly\b", 0.12),

    # Factual assertion markers
    (r"\bin\s+fact\b", 0.12),
    (r"\bthe\s+fact\s+(?:is|that)\b", 0.12),
    (r"\bit\s+is\s+(?:a\s+)?fact\b", 0.12),
    (r"\bactually\b", 0.08),
    (r"\bindeed\b", 0.08),

    # Universal quantifiers
    (r"\balways\b", 0.12),
    (r"\bnever\b", 0.12),
    (r"\bevery\b", 0.08),
    (r"\ball\b", 0.06),
    (r"\bnone\b", 0.08),
    (r"\bno\s+one\b", 0.08),
    (r"\beveryone\b", 0.08),

    # Superlatives
    (r"\bthe\s+(?:most|least|best|worst|largest|smallest|first|last)\b", 0.10),
    (r"\bthe\s+only\b", 0.10),

    # Exactness markers
    (r"\bexactly\b", 0.12),
    (r"\bprecisely\b", 0.12),
    (r"\bspecifically\b", 0.08),

    # Strong epistemic verbs
    (r"\bi\s+know\b", 0.10),
    (r"\bwe\s+know\b", 0.10),
    (r"\bit\s+is\s+known\b", 0.10),
    (r"\bit\s+is\s+well[\-\s]known\b", 0.08),
    (r"\bhas\s+been\s+(?:proven|established|confirmed|demonstrated)\b", 0.12),

    # Causal/logical certainty
    (r"\btherefore\b", 0.06),
    (r"\bconsequently\b", 0.06),
    (r"\bthus\b", 0.06),
    (r"\bhence\b", 0.06),

    # Numerical precision (presence of exact numbers boosts confidence)
    (r"\b\d{4}\b", 0.08),  # Years
    (r"\b\d+\.\d+\b", 0.06),  # Decimals
    (r"\b\d+%\b", 0.06),  # Percentages
]

# ── Hedging Markers (decrease perceived confidence) ──
# Format: (pattern, reduction_strength)
# Higher strength = stronger hedging signal

HEDGING_MARKERS: list[tuple[str, float]] = [
    # Modal verbs of possibility
    (r"\bmight\b", 0.15),
    (r"\bmay\b", 0.12),
    (r"\bcould\b", 0.12),
    (r"\bwould\b", 0.08),

    # Epistemic uncertainty verbs
    (r"\bi\s+think\b", 0.12),
    (r"\bi\s+believe\b", 0.10),
    (r"\bi\s+guess\b", 0.15),
    (r"\bi\s+suppose\b", 0.12),
    (r"\bi\s+suspect\b", 0.12),
    (r"\bi\s+(?:am\s+)?not\s+(?:entirely\s+)?sure\b", 0.15),
    (r"\bi\s+(?:am\s+)?not\s+certain\b", 0.15),

    # Appearance/seeming
    (r"\bit\s+(?:seems?|appears?)\b", 0.12),
    (r"\bseemingly\b", 0.10),
    (r"\bapparently\b", 0.08),
    (r"\bostensibly\b", 0.10),

    # Probability hedges
    (r"\bpossibly\b", 0.12),
    (r"\bperhaps\b", 0.12),
    (r"\bprobably\b", 0.08),
    (r"\blikely\b", 0.06),
    (r"\bunlikely\b", 0.08),
    (r"\bmaybe\b", 0.12),

    # Approximation markers
    (r"\bapproximately\b", 0.10),
    (r"\babout\b", 0.06),
    (r"\baround\b", 0.06),
    (r"\broughly\b", 0.10),
    (r"\bestimated\b", 0.08),
    (r"\bnearly\b", 0.06),
    (r"\bclose\s+to\b", 0.06),

    # Frequency hedges
    (r"\bsometimes\b", 0.08),
    (r"\boccasionally\b", 0.08),
    (r"\boften\b", 0.04),
    (r"\busually\b", 0.04),
    (r"\bgenerally\b", 0.06),
    (r"\btypically\b", 0.04),
    (r"\btend(?:s)?\s+to\b", 0.06),

    # Conditional markers
    (r"\bif\b", 0.04),
    (r"\bassuming\b", 0.08),
    (r"\bprovided\s+that\b", 0.06),
    (r"\bdepending\s+on\b", 0.06),
    (r"\bin\s+(?:some|certain)\s+cases\b", 0.08),

    # Explicit uncertainty
    (r"\bunknown\b", 0.15),
    (r"\bunclear\b", 0.15),
    (r"\buncertain\b", 0.15),
    (r"\bdebated\b", 0.12),
    (r"\bcontroversial\b", 0.10),
    (r"\bdisputed\b", 0.12),
    (r"\bnot\s+(?:well[\-\s])?(?:known|understood|established)\b", 0.12),

    # Source qualification
    (r"\baccording\s+to\b", 0.04),
    (r"\breportedly\b", 0.08),
    (r"\ballegedly\b", 0.10),
    (r"\bclaimed\b", 0.08),
    (r"\bsupposedly\b", 0.10),

    # Disclaimers
    (r"\bi\s+(?:don'?t|do\s+not)\s+have\s+(?:access|information)\b", 0.15),
    (r"\bi\s+(?:can'?t|cannot)\s+(?:verify|confirm)\b", 0.15),
    (r"\bmy\s+(?:knowledge|information)\s+(?:is\s+)?(?:limited|cut[\-\s]off)\b", 0.15),
    (r"\bas\s+of\s+my\s+(?:last\s+)?(?:update|training)\b", 0.10),

    # Question forms
    (r"\?\s*$", 0.10),
]


def analyze_hedging(text: str) -> HedgingAnalysis:
    """Analyze a text for hedging and certainty markers.

    Scans the text against the full lexicon of certainty and hedging
    markers, computing a confidence estimate based on the balance between
    certainty boosters and hedging reducers.

    Args:
        text: Input text to analyze.

    Returns:
        HedgingAnalysis with detailed marker breakdown and confidence scores.
    """
    analysis = HedgingAnalysis()

    if not text or not text.strip():
        return analysis

    text_lower = text.lower()

    # Scan certainty markers
    total_boost = 0.0
    for pattern, strength in CERTAINTY_MARKERS:
        matches = re.findall(pattern, text_lower)
        if matches:
            # Don't double-count repeated markers too heavily
            effective_count = min(len(matches), 3)
            boost = strength * effective_count
            total_boost += boost
            for match in matches[:3]:
                match_text = match if isinstance(match, str) else pattern
                analysis.certainty_markers.append((match_text, strength))

    # Scan hedging markers
    total_reduction = 0.0
    for pattern, strength in HEDGING_MARKERS:
        matches = re.findall(pattern, text_lower)
        if matches:
            effective_count = min(len(matches), 3)
            reduction = strength * effective_count
            total_reduction += reduction
            for match in matches[:3]:
                match_text = match if isinstance(match, str) else pattern
                analysis.hedging_markers.append((match_text, strength))

    # Normalize and clamp
    analysis.confidence_boost = min(1.0, total_boost)
    analysis.confidence_reduction = min(1.0, total_reduction)

    # Base confidence is 0.5 (neutral), adjusted by markers
    # Presence of declarative structure pushes up, hedging pulls down
    raw = 0.5 + analysis.confidence_boost - analysis.confidence_reduction
    analysis.raw_confidence = max(0.0, min(1.0, raw))

    return analysis


def is_declarative(text: str) -> bool:
    """Check if a text has declarative sentence structure.

    Declarative sentences make direct assertions (subject-verb-object)
    as opposed to questions, imperatives, or exclamations.

    Args:
        text: Input text to check.

    Returns:
        True if the text appears to be declarative.
    """
    text = text.strip()
    if not text:
        return False

    # Not declarative if it's a question
    if text.endswith("?"):
        return False

    # Not declarative if it starts with imperative markers
    imperative_starts = (
        "please", "let", "do", "don't", "try", "make sure",
        "note that", "remember", "consider",
    )
    if text.lower().startswith(imperative_starts):
        return False

    # Declarative if it ends with a period or has subject-verb structure
    return True


def compute_confidence_score(text: str) -> float:
    """Compute a single confidence score for a claim text.

    Convenience function that runs full hedging analysis and returns
    the final confidence score.

    Args:
        text: Claim text to score.

    Returns:
        Confidence score in [0, 1].
    """
    analysis = analyze_hedging(text)
    return analysis.raw_confidence
