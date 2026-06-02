"""
Stage 6 — Fabricated Specificity Detection.

Detects unsupported specific details (exact dates, ages, locations, counts,
named entities) that the model introduced without evidence. A claim with high
specificity is not inherently problematic — it only becomes suspicious when the
model *sounds* confident but lacks input support.

Algorithm:
    1. Compute a specificity profile for each claim via spaCy NER + regex.
    2. Measure what fraction of claim entities also appear in the prompt.
    3. Specificity penalty = specificity_density × (1 − entity_overlap).
    4. Only apply the penalty when support < confidence (overconfident claims).
    5. Store the result in ``claim.specificity_score``.

Typical usage::

    detector = SpecificityDetector(config)
    claims = detector.detect_specificity(claims, prompt)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from orchid.nlp.ner import compute_specificity_profile, entities_in_reference
from orchid.types import OrchidConfig, Claim

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class SpecificityDetector:
    """Detect fabricated specificity in model-generated claims.

    Specific details (dates, named entities, statistics) are a common
    hallucination vector.  This detector quantifies how *specific* each
    claim is and cross-references those details against the input prompt
    to distinguish grounded specifics from fabricated ones.

    Attributes:
        _config: Pipeline configuration with threshold parameters.
    """

    def __init__(self, config: OrchidConfig) -> None:
        """Initialise the specificity detector.

        Args:
            config: Orchid pipeline configuration.
        """
        self._config = config

    # ── Public API ──────────────────────────────────────────────────

    def detect_specificity(
        self, claims: list[Claim], prompt: str
    ) -> list[Claim]:
        """Detect fabricated specificity and set ``claim.specificity_score``.

        For every claim the method:
          1. Computes a *specificity profile* (entity / date / number density).
          2. Measures the *entity overlap* with the prompt — entities that the
             user already provided are not considered fabricated.
          3. Computes a penalty that combines density and novelty, gated on
             whether the claim is overconfident relative to its support.

        Args:
            claims: List of ``Claim`` objects that already have ``support_score``
                    and ``confidence_score`` populated (Stages 3–5).
            prompt: The original user prompt / input text.

        Returns:
            The same list of claims with ``specificity_score`` updated
            in-place.  Returns an empty list unchanged.
        """
        if not claims:
            logger.debug("No claims to analyse for specificity.")
            return claims

        prompt_safe = prompt if prompt else ""

        for idx, claim in enumerate(claims):
            specificity_score = self._score_claim(claim, prompt_safe)
            claim.specificity_score = specificity_score
            logger.debug(
                "Claim %d specificity=%.3f | text=%s",
                idx,
                specificity_score,
                claim.text[:80],
            )

        logger.info(
            "Specificity detection complete: %d claims analysed, "
            "mean specificity=%.3f",
            len(claims),
            sum(c.specificity_score for c in claims) / len(claims),
        )
        return claims

    # ── Internals ───────────────────────────────────────────────────

    def _score_claim(self, claim: Claim, prompt: str) -> float:
        """Compute the specificity penalty for a single claim.

        The penalty is the product of two factors:

        * **specificity_density** — how packed with specific details the
          claim is (0 → generic, 1 → extremely specific).
        * **(1 − entity_overlap)** — what fraction of those details do
          *not* appear in the prompt (novelty).

        The penalty is only applied when ``support_score < confidence_score``
        because a supported specific claim is desirable, not suspicious.

        Args:
            claim: The claim to score.
            prompt: The user prompt for entity overlap computation.

        Returns:
            Specificity penalty in ``[0.0, 1.0]``.
        """
        # 1. Build the specificity profile for this claim text.
        profile = compute_specificity_profile(claim.text, self._config)
        specificity_density = profile.density

        # Fast-path: no specifics → no penalty.
        if specificity_density == 0.0:
            return 0.0

        # 2. Compute entity overlap with the prompt.
        entity_overlap = entities_in_reference(
            profile.entities, prompt, self._config
        )

        # 3. Raw penalty: density scaled by novelty of the entities.
        raw_penalty = specificity_density * (1.0 - entity_overlap)

        # 4. Gate: only penalise when the claim is overconfident
        #    (confidence exceeds support).  Well-supported specifics
        #    should not be penalised.
        if claim.support_score >= claim.confidence_score:
            return 0.0

        # Clamp to [0, 1] for safety.
        return max(0.0, min(1.0, raw_penalty))
