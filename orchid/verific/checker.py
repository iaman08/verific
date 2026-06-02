"""
VERIFIC — Evidence compatibility checker.

Handles Step 3 (Claim Normalization) and Step 4 (Evidence Compatibility
Check) of the Stage 11 pipeline.

Step 3 — Claim Normalization:
    Converts each claim into minimal verifiable propositions suitable for
    comparison with retrieved evidence.  Does NOT rewrite meaning or merge
    propositions.

Step 4 — Evidence Compatibility Check:
    Classifies each proposition as SUPPORTED, CONTRADICTED, NOT_FOUND, or
    AMBIGUOUS using the provided web evidence ONLY.  Does NOT infer truth
    or assume completeness of evidence.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from orchid.verific.models import (
    ClaimAssessment,
    Evidence,
    EvidenceStatus,
    SearchResult,
)

logger = logging.getLogger(__name__)

# Minimum similarity to consider evidence relevant at all
_RELEVANCE_THRESHOLD = 0.25

# Thresholds for NLI-based classification
_ENTAILMENT_THRESHOLD = 0.55
_CONTRADICTION_THRESHOLD = 0.55

# Similarity thresholds for keyword-based fallback
_SIM_SUPPORT_THRESHOLD = 0.60
_SIM_CONTRADICT_KEYWORDS = [
    "not", "never", "false", "incorrect", "wrong", "inaccurate",
    "myth", "debunked", "disproven", "contrary", "however", "but actually",
    "in fact", "actually", "untrue",
]


class EvidenceChecker:
    """Performs claim normalization and evidence compatibility checks.

    Uses the Orchid NLI model (cross-encoder) when available for
    entailment/contradiction detection, with a keyword + similarity
    fallback when models are not loaded.
    """

    def __init__(self) -> None:
        self._nli_available: bool | None = None

    # ════════════════════════════════════════════════════════════════
    #  STEP 3 — Claim Normalization
    # ════════════════════════════════════════════════════════════════

    def normalize_claim(self, claim_text: str) -> list[str]:
        """Convert a claim into minimal verifiable propositions.

        Each proposition is independently evaluable.  We do NOT rewrite
        meaning or merge propositions.

        Rules:
        1. Split compound sentences at coordinating conjunctions.
        2. Extract appositive clauses as separate propositions.
        3. Separate items in enumeration/lists.
        4. Keep each proposition self-contained.

        Args:
            claim_text: The atomic claim text.

        Returns:
            List of minimal propositions.  May be a single-element list
            if the claim is already minimal.
        """
        if not claim_text or not claim_text.strip():
            return []

        propositions: list[str] = []
        text = claim_text.strip()

        # ── Split on coordinating conjunctions ──────────────────────
        # Only split at ", and ", ", but ", etc. that join independent clauses
        conj_pattern = re.compile(
            r",\s+(?:and|but|or|yet|so|while|whereas|although)\s+",
            re.IGNORECASE,
        )
        parts = conj_pattern.split(text)

        if len(parts) > 1:
            for part in parts:
                part = part.strip().rstrip(",.")
                if len(part) > 10:
                    propositions.append(part)
        else:
            # ── Split semicolons ────────────────────────────────────
            semi_parts = text.split(";")
            if len(semi_parts) > 1:
                for part in semi_parts:
                    part = part.strip().rstrip(",.")
                    if len(part) > 10:
                        propositions.append(part)
            else:
                propositions.append(text)

        # ── Extract parenthetical claims ────────────────────────────
        parens = re.findall(r"\(([^)]{15,})\)", text)
        for p in parens:
            p = p.strip()
            if p and p not in propositions:
                propositions.append(p)

        # Deduplicate
        seen: set[str] = set()
        unique: list[str] = []
        for prop in propositions:
            normalized = prop.lower().strip()
            if normalized not in seen:
                seen.add(normalized)
                unique.append(prop)

        return unique if unique else [text]

    # ════════════════════════════════════════════════════════════════
    #  STEP 4 — Evidence Compatibility Check
    # ════════════════════════════════════════════════════════════════

    def check_evidence(
        self,
        proposition: str,
        evidence_items: list[SearchResult],
        brain_scorer: Any = None,
        claim_text: str = "",
    ) -> tuple[EvidenceStatus, list[Evidence], list[Evidence], list[Evidence]]:
        """Classify a proposition against retrieved evidence.

        Using the provided web evidence ONLY, classify the proposition as:
        - SUPPORTED — evidence aligns with the claim
        - CONTRADICTED — evidence clearly disagrees
        - NOT_FOUND — no relevant evidence
        - AMBIGUOUS — mixed, unclear, or context-dependent evidence

        Does NOT infer truth.  Does NOT assume completeness of evidence.

        Args:
            proposition: The normalized proposition to check.
            evidence_items: SearchResult list from web search.
            brain_scorer: Optional VerificBrain for relevance scoring.
            claim_text: Original claim text for context.

        Returns:
            Tuple of (status, supporting, contradicting, ambiguous) evidence.
        """
        if not evidence_items:
            return EvidenceStatus.NOT_FOUND, [], [], []

        supporting: list[Evidence] = []
        contradicting: list[Evidence] = []
        ambiguous: list[Evidence] = []

        for item in evidence_items:
            # Combine snippet and full content for analysis
            evidence_text = item.snippet
            if item.full_content:
                evidence_text = f"{item.snippet} {item.full_content[:1000]}"

            if not evidence_text.strip():
                continue

            # Score relevance
            if brain_scorer:
                relevance = brain_scorer.score_evidence_relevance(
                    evidence_text, claim_text or proposition
                )
            else:
                relevance = self._keyword_relevance(proposition, evidence_text)

            if relevance < _RELEVANCE_THRESHOLD:
                continue

            # Classify this evidence item
            classification = self._classify_single_evidence(
                proposition, evidence_text
            )

            evidence = Evidence(
                text=evidence_text[:500],
                source_url=item.url,
                source_name=item.source,
                support_type=classification,
                similarity_score=relevance,
            )

            if classification == EvidenceStatus.SUPPORTED:
                supporting.append(evidence)
            elif classification == EvidenceStatus.CONTRADICTED:
                contradicting.append(evidence)
            elif classification == EvidenceStatus.AMBIGUOUS:
                ambiguous.append(evidence)

        # ── Determine overall status ───────────────────────────────
        status = self._aggregate_status(supporting, contradicting, ambiguous)

        logger.debug(
            "Evidence check: %s (S=%d, C=%d, A=%d) | %s",
            status.value, len(supporting), len(contradicting),
            len(ambiguous), proposition[:60],
        )
        return status, supporting, contradicting, ambiguous

    # ── Classification Internals ────────────────────────────────────

    def _classify_single_evidence(
        self, proposition: str, evidence_text: str
    ) -> EvidenceStatus:
        """Classify a single evidence text against a proposition.

        Uses NLI model if available, falls back to keyword + similarity.
        """
        # Try NLI-based classification first
        nli_result = self._nli_classify(proposition, evidence_text)
        if nli_result is not None:
            return nli_result

        # Fallback: keyword + similarity based classification
        return self._keyword_classify(proposition, evidence_text)

    def _nli_classify(
        self, proposition: str, evidence_text: str
    ) -> EvidenceStatus | None:
        """Classify using the NLI cross-encoder model.

        Returns None if the model is not available.
        """
        if self._nli_available is False:
            return None

        try:
            from orchid.models.embeddings import compute_nli_scores

            # Use evidence as premise, proposition as hypothesis
            # (Does the evidence entail/contradict the claim?)
            # Truncate evidence to avoid model length limits
            premise = evidence_text[:512]
            scores = compute_nli_scores(premise, [proposition])

            if not scores:
                return None

            result = scores[0]
            entailment = result.get("entailment", 0.0)
            contradiction = result.get("contradiction", 0.0)
            neutral = result.get("neutral", 0.0)

            self._nli_available = True

            if entailment > _ENTAILMENT_THRESHOLD and entailment > contradiction:
                return EvidenceStatus.SUPPORTED
            if contradiction > _CONTRADICTION_THRESHOLD and contradiction > entailment:
                return EvidenceStatus.CONTRADICTED
            if abs(entailment - contradiction) < 0.15:
                return EvidenceStatus.AMBIGUOUS
            return EvidenceStatus.AMBIGUOUS

        except Exception as exc:
            logger.debug("NLI model not available, using fallback: %s", exc)
            self._nli_available = False
            return None

    def _keyword_classify(
        self, proposition: str, evidence_text: str
    ) -> EvidenceStatus:
        """Classify using keyword overlap and contradiction markers."""
        prop_lower = proposition.lower()
        ev_lower = evidence_text.lower()

        # Check for contradiction markers near claim keywords
        prop_words = set(prop_lower.split()) - {"the", "a", "an", "is", "was", "are", "were", "of", "in", "to"}
        has_overlap = any(w in ev_lower for w in prop_words if len(w) > 3)

        if not has_overlap:
            return EvidenceStatus.NOT_FOUND

        # Check for contradiction signals
        contradiction_score = 0
        for marker in _SIM_CONTRADICT_KEYWORDS:
            if marker in ev_lower:
                # Check if the contradiction is near relevant keywords
                for word in prop_words:
                    if len(word) > 3 and word in ev_lower:
                        # Find position of word and marker
                        word_pos = ev_lower.find(word)
                        marker_pos = ev_lower.find(marker)
                        if abs(word_pos - marker_pos) < 100:
                            contradiction_score += 1

        # Compute simple similarity
        similarity = self._keyword_relevance(proposition, evidence_text)

        if contradiction_score >= 2:
            return EvidenceStatus.CONTRADICTED
        if similarity > _SIM_SUPPORT_THRESHOLD:
            return EvidenceStatus.SUPPORTED
        if similarity > 0.3 and contradiction_score > 0:
            return EvidenceStatus.AMBIGUOUS
        if similarity > 0.3:
            return EvidenceStatus.SUPPORTED

        return EvidenceStatus.AMBIGUOUS

    @staticmethod
    def _keyword_relevance(text_a: str, text_b: str) -> float:
        """Compute keyword-based relevance (Jaccard-like)."""
        stops = {"the", "a", "an", "is", "was", "are", "were", "of", "in",
                 "to", "and", "or", "but", "for", "with", "at", "by", "from",
                 "on", "it", "its", "this", "that", "he", "she", "they", "we"}
        words_a = set(text_a.lower().split()) - stops
        words_b = set(text_b.lower().split()) - stops
        if not words_a or not words_b:
            return 0.0
        intersection = len(words_a & words_b)
        union = len(words_a | words_b)
        return intersection / union if union else 0.0

    @staticmethod
    def _aggregate_status(
        supporting: list[Evidence],
        contradicting: list[Evidence],
        ambiguous: list[Evidence],
    ) -> EvidenceStatus:
        """Aggregate individual evidence classifications into an overall status.

        Conservative aggregation — contradiction takes precedence over support
        when both are present (AMBIGUOUS), and NOT_FOUND only when nothing
        relevant was found at all.
        """
        has_support = len(supporting) > 0
        has_contradiction = len(contradicting) > 0
        has_ambiguous = len(ambiguous) > 0

        if has_support and has_contradiction:
            # Mixed evidence → AMBIGUOUS
            return EvidenceStatus.AMBIGUOUS
        if has_contradiction:
            return EvidenceStatus.CONTRADICTED
        if has_support:
            return EvidenceStatus.SUPPORTED
        if has_ambiguous:
            return EvidenceStatus.AMBIGUOUS

        return EvidenceStatus.NOT_FOUND
