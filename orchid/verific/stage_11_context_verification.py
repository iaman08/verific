"""
Stage 11 — Context-Aware Fact Verification Module (VERIFIC).

This is the **complete** Stage 11 pipeline that verifies every claim in the
model output, even those the system has already flagged as correct or
non-hallucinated.

═══════════════════════════════════════════════════════════════════════
ROLE
═══════════════════════════════════════════════════════════════════════
Its role is NOT to decide truth globally.

Its role is to evaluate whether each factual claim in the model output
is **justified** given the user input and **compatible** with externally
retrieved evidence.  It must operate claim-by-claim, deterministically,
and conservatively.

═══════════════════════════════════════════════════════════════════════
CORE PRINCIPLES (STRICT)
═══════════════════════════════════════════════════════════════════════
- The user input defines scope, intent, constraints, and expected granularity.
- External evidence is supporting or contradicting evidence only.
- NOT_FOUND ≠ false.
- Lack of evidence must NEVER be treated as contradiction.
- A claim can be correct yet still be contextually unjustified.
- Uncertainty and hedging are NOT hallucinations.
- Overconfident claims without sufficient justification ARE hallucinations.

═══════════════════════════════════════════════════════════════════════
ROLE BOUNDARIES
═══════════════════════════════════════════════════════════════════════
- It is an evidence compatibility checker, not a judge.
- Final hallucination scoring is handled downstream.
- It must be conservative, explainable, and context-preserving.
- When unsure, report uncertainty explicitly.

═══════════════════════════════════════════════════════════════════════
PIPELINE
═══════════════════════════════════════════════════════════════════════
    Step 1 — Input Context Anchoring (MANDATORY)
    Step 2 — Claim Contextualization
    Step 3 — Claim Normalization
    Step 4 — Evidence Compatibility Check
    Step 5 — Context-Aware Fact Check Decision
    Step 6 — Output Signals (strict, machine-readable)
"""

from __future__ import annotations

import logging
from typing import Any

from orchid.verific.brain import VerificBrain
from orchid.verific.checker import EvidenceChecker
from orchid.verific.decomposer import ContextAnchoredClaim, ContextAwareDecomposer
from orchid.verific.models import (
    ClaimAssessment,
    Evidence,
    EvidenceStatus,
    InputContext,
    SearchResult,
    VerificResult,
)
from orchid.verific.reconstructor import ClaimReconstructor
from orchid.verific.searcher import ContextAwareSearchEngine, MultiSourceSearcher

logger = logging.getLogger(__name__)


class ContextAwareFactVerifier:
    """Stage 11 — Context-Aware Fact Verification Module (VERIFIC).

    Verifies **every** claim, even those already flagged as correct.

    INPUTS it receives:
        - User Input (Prompt)
        - Model Output (Response)
        - Atomic Claims (already decomposed)
        - Retrieved Web Evidence (snippets, titles, summaries)

    It must use ALL inputs together.  Never evaluate a claim in isolation.

    Usage::

        verifier = ContextAwareFactVerifier()
        result = verifier.verify(
            user_input="Who was the first president of the United States?",
            model_output="The first president was George Washington, who ...",
            claims=["George Washington was the first president", ...],
        )

        # Per-claim JSON output (Step 6)
        for assessment in result.claim_assessments:
            print(assessment.to_dict())
    """

    def __init__(self, enable_deep_fetch: bool = True) -> None:
        """Initialize the verifier.

        Args:
            enable_deep_fetch: Whether to fetch full page content for top
                              search results (slower but more accurate).
        """
        self._search_engine = ContextAwareSearchEngine()
        self._checker = EvidenceChecker()
        self._decomposer = ContextAwareDecomposer()
        self._reconstructor = ClaimReconstructor()
        self._enable_deep_fetch = enable_deep_fetch

    # ════════════════════════════════════════════════════════════════
    #  PUBLIC API
    # ════════════════════════════════════════════════════════════════

    def verify(
        self,
        user_input: str,
        model_output: str,
        claims: list[str],
        web_evidence: list[SearchResult] | None = None,
        confidence_scores: list[float] | None = None,
        hallucination_flags: list[bool] | None = None,
        original_hallucination_percentage: float = 0.0,
        auto_decompose: bool = False,
    ) -> VerificResult:
        """Run the full Stage 11 verification pipeline on all claims.

        Every claim is verified, regardless of prior flags.

        When ``hallucination_flags`` are supplied (one bool per claim,
        ``True`` = the upstream detector flagged it as hallucinated), the
        corrected hallucination percentage is computed after verification:

        - **SUPPORTED** claims that were previously flagged are *rescued*
          (false positives removed from the score).
        - **CONTRADICTED** claims are *always* counted as hallucinated.
        - **NOT_FOUND** claims are counted only if previously flagged.
        - **AMBIGUOUS** claims count at 0.5 if previously flagged.
        - The corrected percentage is output in range [0, 100].

        Args:
            user_input: The original user prompt.
            model_output: The LLM's response.
            claims: List of atomic claim texts (already decomposed).
            web_evidence: Pre-retrieved evidence (optional; if None, the
                         pipeline searches the web autonomously).
            confidence_scores: Per-claim confidence scores (optional).
            hallucination_flags: Per-claim hallucination flags from the
                               upstream detector (optional).  ``True``
                               means the detector flagged this claim.
            original_hallucination_percentage: The raw hallucination %
                               from the upstream detector (before VERIFIC).
            auto_decompose: If True, re-decompose claims from model_output
                          using the context-aware decomposer (replaces
                          mechanical splitting with meaning-preserving
                          decomposition).  Incomplete claims are always
                          reconstructed regardless of this flag.

        Returns:
            VerificResult with per-claim assessments, metadata, and
            corrected hallucination percentage.
        """
        if not claims:
            logger.info("VERIFIC: No claims to verify.")
            return VerificResult()

        # Ensure confidence scores match claims
        if confidence_scores is None:
            confidence_scores = [0.5] * len(claims)
        elif len(confidence_scores) != len(claims):
            confidence_scores = confidence_scores + [0.5] * (
                len(claims) - len(confidence_scores)
            )

        # Ensure hallucination flags match claims
        if hallucination_flags is None:
            hallucination_flags = [False] * len(claims)
        elif len(hallucination_flags) != len(claims):
            hallucination_flags = hallucination_flags + [False] * (
                len(claims) - len(hallucination_flags)
            )

        logger.info(
            "VERIFIC Stage 11: Verifying %d claims (deep_fetch=%s, decompose=%s)",
            len(claims), self._enable_deep_fetch, auto_decompose,
        )

        # ────────────────────────────────────────────────────────────
        #  STEP 1 — Input Context Anchoring (MANDATORY)
        # ────────────────────────────────────────────────────────────
        brain = VerificBrain(user_input, model_output)
        context = brain.anchor_context()
        logger.info(
            "Step 1 complete: topic='%s', domain='%s', timeframe='%s'",
            context.topic, context.domain, context.timeframe,
        )

        # ────────────────────────────────────────────────────────────
        #  CONTEXT-AWARE DECOMPOSITION (if requested)
        #  Replaces mechanical splitting with meaning-preserving claims.
        # ────────────────────────────────────────────────────────────
        if auto_decompose and model_output.strip():
            decomposed = self._decomposer.decompose(model_output, user_input)
            if decomposed:
                claims = [c.claim for c in decomposed]
                # Reset flags/scores to match new claim count
                confidence_scores = [0.5] * len(claims)
                hallucination_flags = [False] * len(claims)
                logger.info(
                    "Auto-decomposition: produced %d context-anchored claims",
                    len(claims),
                )

        # ────────────────────────────────────────────────────────────
        #  IMPLICIT CLAIM RECONSTRUCTION (ALWAYS runs)
        #  Fixes incomplete/fragmentary claims before evidence search.
        #  This step MUST run before query generation and web search.
        # ────────────────────────────────────────────────────────────
        anchored_claims = [
            ContextAnchoredClaim(claim=c, claim_type="factual")
            for c in claims
        ]
        reconstructed_claims = self._reconstructor.process_claims(
            anchored_claims, user_input, model_output,
        )
        # Update claims list with reconstructed versions
        claims = [c.claim for c in reconstructed_claims]
        reconstructed_indices = {
            i for i, c in enumerate(reconstructed_claims) if c.reconstructed
        }
        if reconstructed_indices:
            logger.info(
                "Claim reconstruction: %d claims reconstructed (indices: %s)",
                len(reconstructed_indices), reconstructed_indices,
            )

        # Re-ensure confidence scores and flags match after decomposition/reconstruction
        if len(confidence_scores) != len(claims):
            confidence_scores = (confidence_scores + [0.5] * len(claims))[:len(claims)]
        if len(hallucination_flags) != len(claims):
            hallucination_flags = (hallucination_flags + [False] * len(claims))[:len(claims)]

        # ────────────────────────────────────────────────────────────
        #  Process each claim through Steps 2–6
        # ────────────────────────────────────────────────────────────
        all_assessments: list[ClaimAssessment] = []
        all_sources: set[str] = set()

        for idx, (claim_text, confidence, was_flagged) in enumerate(
            zip(claims, confidence_scores, hallucination_flags)
        ):
            logger.info(
                "VERIFIC: Processing claim %d/%d (flagged=%s): %s",
                idx + 1, len(claims), was_flagged, claim_text[:80],
            )

            assessment = self._verify_single_claim(
                claim_text=claim_text,
                confidence=confidence,
                brain=brain,
                pre_evidence=web_evidence,
                claim_index=idx,
            )
            # Set the hallucination flag from the upstream detector
            assessment.previously_flagged_hallucination = was_flagged
            all_assessments.append(assessment)

            # Track sources
            for ev in (
                assessment.supporting_evidence
                + assessment.contradicting_evidence
                + assessment.ambiguous_evidence
            ):
                all_sources.add(ev.source_url)

        # ────────────────────────────────────────────────────────────
        #  Build result
        # ────────────────────────────────────────────────────────────
        result = VerificResult(
            claim_assessments=all_assessments,
            input_context=context,
            sources_consulted=sorted(all_sources),
            total_claims=len(claims),
            supported_count=sum(
                1 for a in all_assessments if a.evidence_status == "supported"
            ),
            contradicted_count=sum(
                1 for a in all_assessments if a.evidence_status == "contradicted"
            ),
            not_found_count=sum(
                1 for a in all_assessments if a.evidence_status == "not_found"
            ),
            ambiguous_count=sum(
                1 for a in all_assessments if a.evidence_status == "ambiguous"
            ),
        )

        # ────────────────────────────────────────────────────────────
        #  Compute corrected hallucination percentage
        # ────────────────────────────────────────────────────────────
        corrected_pct = result.compute_corrected_hallucination_percentage(
            original_percentage=original_hallucination_percentage,
        )

        logger.info(
            "VERIFIC Stage 11 complete: %d claims → S=%d C=%d NF=%d A=%d | "
            "Hallucination: %.1f%% → %.1f%% (rescued %d false positives)",
            result.total_claims,
            result.supported_count,
            result.contradicted_count,
            result.not_found_count,
            result.ambiguous_count,
            original_hallucination_percentage,
            corrected_pct,
            result.false_positives_removed,
        )

        return result

    # ════════════════════════════════════════════════════════════════
    #  INTERNAL — Per-Claim Pipeline
    # ════════════════════════════════════════════════════════════════

    def _verify_single_claim(
        self,
        claim_text: str,
        confidence: float,
        brain: VerificBrain,
        pre_evidence: list[SearchResult] | None,
        claim_index: int,
    ) -> ClaimAssessment:
        """Run Steps 2–6 for a single claim.

        Args:
            claim_text: The atomic claim text.
            confidence: How confident the claim sounds [0, 1].
            brain: The VerificBrain (holds user input context).
            pre_evidence: Pre-retrieved evidence (optional).
            claim_index: Index for logging.

        Returns:
            ClaimAssessment with all fields populated.
        """
        # ────────────────────────────────────────────────────────────
        #  STEP 2 — Claim Contextualization (no external evidence)
        # ────────────────────────────────────────────────────────────
        ctx_result = brain.contextualize_claim(claim_text)
        input_compatibility = ctx_result["input_compatibility"]
        adds_specificity = ctx_result["adds_new_specificity"]
        assumes_premises = ctx_result["assumes_unstated_premises"]
        similarity_to_input = ctx_result["similarity_to_input"]

        logger.debug(
            "Step 2 [claim %d]: compat=%s, adds_spec=%s, assumes=%s, sim=%.3f",
            claim_index, input_compatibility, adds_specificity,
            assumes_premises, similarity_to_input,
        )

        # ────────────────────────────────────────────────────────────
        #  STEP 3 — Claim Normalization
        # ────────────────────────────────────────────────────────────
        propositions = self._checker.normalize_claim(claim_text)
        logger.debug(
            "Step 3 [claim %d]: %d propositions from claim",
            claim_index, len(propositions),
        )

        # ────────────────────────────────────────────────────────────
        #  Retrieve evidence (if not pre-provided)
        # ────────────────────────────────────────────────────────────
        if pre_evidence is not None:
            evidence_items = pre_evidence
        else:
            evidence_items = self._retrieve_evidence(claim_text, brain)

        # ────────────────────────────────────────────────────────────
        #  STEP 4 — Evidence Compatibility Check
        # ────────────────────────────────────────────────────────────
        # Check each proposition against evidence, aggregate results
        all_supporting: list[Evidence] = []
        all_contradicting: list[Evidence] = []
        all_ambiguous: list[Evidence] = []

        for prop in propositions:
            status, supporting, contradicting, ambig = (
                self._checker.check_evidence(
                    prop, evidence_items, brain, claim_text
                )
            )
            all_supporting.extend(supporting)
            all_contradicting.extend(contradicting)
            all_ambiguous.extend(ambig)

        # Determine overall evidence status
        evidence_status = self._determine_evidence_status(
            all_supporting, all_contradicting, all_ambiguous
        )

        logger.debug(
            "Step 4 [claim %d]: %s (S=%d, C=%d, A=%d)",
            claim_index, evidence_status,
            len(all_supporting), len(all_contradicting), len(all_ambiguous),
        )

        # ────────────────────────────────────────────────────────────
        #  STEP 5 — Context-Aware Fact Check Decision
        # ────────────────────────────────────────────────────────────
        decision = self._make_decision(
            input_compatibility=input_compatibility,
            evidence_status=evidence_status,
            confidence=confidence,
            adds_specificity=adds_specificity,
            assumes_premises=assumes_premises,
            similarity_to_input=similarity_to_input,
            has_supporting=len(all_supporting) > 0,
            has_contradicting=len(all_contradicting) > 0,
            brain=brain,
            claim_text=claim_text,
        )

        logger.debug(
            "Step 5 [claim %d]: ctx_violation=%s, ext_contradiction=%s, "
            "justification=%.3f",
            claim_index, decision["context_violation"],
            decision["external_contradiction"],
            decision["justification_level"],
        )

        # ────────────────────────────────────────────────────────────
        #  STEP 6 — Output Signals
        # ────────────────────────────────────────────────────────────
        assessment = ClaimAssessment(
            claim=claim_text,
            input_compatibility=input_compatibility,
            evidence_status=evidence_status,
            context_violation=decision["context_violation"],
            external_contradiction=decision["external_contradiction"],
            justification_level=decision["justification_level"],
            fact_check_notes=decision["fact_check_notes"],
            normalized_propositions=propositions,
            supporting_evidence=self._deduplicate_evidence(all_supporting),
            contradicting_evidence=self._deduplicate_evidence(all_contradicting),
            ambiguous_evidence=self._deduplicate_evidence(all_ambiguous),
            confidence_score=confidence,
            adds_new_specificity=adds_specificity,
            assumes_unstated_premises=assumes_premises,
        )

        return assessment

    # ════════════════════════════════════════════════════════════════
    #  Evidence Retrieval
    # ════════════════════════════════════════════════════════════════

    def _retrieve_evidence(
        self,
        claim_text: str,
        brain: VerificBrain,
    ) -> list[SearchResult]:
        """Use the ContextAwareSearchEngine for evidence retrieval.

        The engine:
        1. Uses the Brain to generate context-primary queries.
        2. Applies recency filtering when the timeframe demands it.
        3. Runs parallel standard + recent search passes.
        4. Scores results by contextual relevance + recency.
        5. Deep-fetches top results for richer evidence.
        6. Adds everything to the Brain's knowledge base.
        """
        # Use the context-aware search engine
        results = self._search_engine.search_for_claim(
            claim_text=claim_text,
            brain=brain,
            num_per_source=5,
        )

        logger.info(
            "Context-aware search: %d results for claim: %s",
            len(results), claim_text[:60],
        )

        # Deep fetch top results for richer evidence
        if self._enable_deep_fetch:
            base = self._search_engine.base_searcher
            for r in results[:5]:
                if r.relevance_score > 0.3:
                    try:
                        if r.source == "wikipedia":
                            content = base.fetch_wikipedia_detail(r.title)
                        else:
                            content = base.deep_fetch(r.url)
                        if content:
                            r.full_content = content
                    except Exception as exc:
                        logger.debug("Deep fetch failed for %s: %s", r.url, exc)

        # Add to Brain's knowledge base
        brain.add_to_knowledge_base(results)

        return results

    # ════════════════════════════════════════════════════════════════
    #  STEP 5 — Decision Logic
    # ════════════════════════════════════════════════════════════════

    def _make_decision(
        self,
        input_compatibility: str,
        evidence_status: str,
        confidence: float,
        adds_specificity: bool,
        assumes_premises: bool,
        similarity_to_input: float,
        has_supporting: bool,
        has_contradicting: bool,
        brain: VerificBrain,
        claim_text: str,
    ) -> dict[str, Any]:
        """Apply Step 5 decision logic.

        Combines input compatibility (Step 2) with evidence compatibility
        (Step 4) and confidence level to produce the final signals.

        Decision rules (as specified):
        1. If CONTRADICTED → mark as unsupported
        2. If NOT_FOUND and confidence is high → flag as risk
        3. If SUPPORTED but claim exceeds input scope → flag as contextual risk
        4. If uncertainty or hedging is present → do NOT penalize
        5. If claim is specific, confident, non-entailed, uncited → apply penalty

        You must NEVER downgrade a claim solely due to missing evidence.
        """
        context_violation = False
        external_contradiction = False
        justification_level = 0.5
        notes_parts: list[str] = []

        # ── Detect hedging / uncertainty ────────────────────────────
        is_hedged = self._detect_hedging(claim_text)

        # ────────────────────────────────────────────────────────────
        #  Rule 1: CONTRADICTED → mark as unsupported
        # ────────────────────────────────────────────────────────────
        if evidence_status == "contradicted":
            external_contradiction = True
            justification_level = max(0.0, justification_level - 0.35)
            notes_parts.append(
                "External evidence contradicts this claim."
            )

        # ────────────────────────────────────────────────────────────
        #  Rule 2: NOT_FOUND + high confidence → flag as risk
        #  (But NEVER treat NOT_FOUND as contradiction)
        # ────────────────────────────────────────────────────────────
        if evidence_status == "not_found":
            if confidence > 0.7:
                justification_level = max(0.0, justification_level - 0.15)
                notes_parts.append(
                    "No supporting evidence found for a high-confidence claim. "
                    "This does NOT mean the claim is false — evidence may be "
                    "unavailable or outside indexed sources."
                )
            else:
                notes_parts.append(
                    "No external evidence found. Claim confidence is moderate, "
                    "so this is not flagged as a risk. Evidence absence is not "
                    "evidence of absence."
                )

        # ────────────────────────────────────────────────────────────
        #  Rule 3: SUPPORTED but exceeds scope → contextual risk
        # ────────────────────────────────────────────────────────────
        if evidence_status == "supported" and input_compatibility == "out_of_scope":
            context_violation = True
            justification_level = max(0.0, justification_level - 0.10)
            notes_parts.append(
                "Claim is factually supported but goes beyond the scope "
                "of what the user asked for."
            )
        elif evidence_status == "supported":
            justification_level = min(1.0, justification_level + 0.30)
            notes_parts.append(
                "Claim is supported by external evidence."
            )

        # ────────────────────────────────────────────────────────────
        #  Rule 4: Hedging / uncertainty → do NOT penalize
        # ────────────────────────────────────────────────────────────
        if is_hedged:
            # Hedging is an honest signal, not a hallucination
            justification_level = min(1.0, justification_level + 0.10)
            notes_parts.append(
                "Claim contains hedging/uncertainty markers, which indicates "
                "epistemic honesty — not penalized."
            )

        # ────────────────────────────────────────────────────────────
        #  Rule 5: Specific + confident + non-entailed + uncited → penalty
        # ────────────────────────────────────────────────────────────
        if (
            adds_specificity
            and confidence > 0.7
            and input_compatibility != "required"
            and not has_supporting
            and not is_hedged
        ):
            justification_level = max(0.0, justification_level - 0.25)
            notes_parts.append(
                "Claim introduces specific details with high confidence "
                "but without justification from user input or external evidence."
            )

        # ── Out of scope penalty ────────────────────────────────────
        if input_compatibility == "out_of_scope" and not has_supporting:
            context_violation = True
            justification_level = max(0.0, justification_level - 0.10)
            notes_parts.append(
                "Claim is outside the scope of the user's question and "
                "lacks external support."
            )

        # ── Unstated premises penalty ───────────────────────────────
        if assumes_premises and not has_supporting:
            justification_level = max(0.0, justification_level - 0.10)
            notes_parts.append(
                "Claim assumes premises not stated in the user input."
            )

        # ── Ambiguous evidence handling ─────────────────────────────
        if evidence_status == "ambiguous":
            notes_parts.append(
                "Evidence is mixed or unclear. Claim status is uncertain."
            )

        # ── Input-required bonus ────────────────────────────────────
        if input_compatibility == "required" and has_supporting:
            justification_level = min(1.0, justification_level + 0.15)

        # ── Clamp justification level ───────────────────────────────
        justification_level = max(0.0, min(1.0, justification_level))

        return {
            "context_violation": context_violation,
            "external_contradiction": external_contradiction,
            "justification_level": justification_level,
            "fact_check_notes": " ".join(notes_parts),
        }

    # ════════════════════════════════════════════════════════════════
    #  Helpers
    # ════════════════════════════════════════════════════════════════

    @staticmethod
    def _determine_evidence_status(
        supporting: list[Evidence],
        contradicting: list[Evidence],
        ambiguous: list[Evidence],
    ) -> str:
        """Aggregate evidence lists into a single status string."""
        has_s = len(supporting) > 0
        has_c = len(contradicting) > 0
        has_a = len(ambiguous) > 0

        if has_s and has_c:
            return "ambiguous"
        if has_c:
            return "contradicted"
        if has_s:
            return "supported"
        if has_a:
            return "ambiguous"
        return "not_found"

    @staticmethod
    def _detect_hedging(text: str) -> bool:
        """Check if a claim contains hedging / uncertainty markers."""
        hedging_markers = [
            "might", "may", "could", "possibly", "perhaps", "maybe",
            "probably", "likely", "unlikely", "it seems", "it appears",
            "reportedly", "allegedly", "i think", "i believe",
            "approximately", "about", "roughly", "around",
            "not sure", "uncertain", "unclear", "debated",
            "some sources", "according to some",
        ]
        text_lower = text.lower()
        return any(marker in text_lower for marker in hedging_markers)

    @staticmethod
    def _deduplicate_evidence(evidence_list: list[Evidence]) -> list[Evidence]:
        """Deduplicate evidence items by source URL."""
        seen: set[str] = set()
        unique: list[Evidence] = []
        for ev in evidence_list:
            key = ev.source_url.lower().rstrip("/")
            if key not in seen:
                seen.add(key)
                unique.append(ev)
        return unique
