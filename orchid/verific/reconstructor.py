"""
VERIFIC — Implicit Claim Reconstruction.

Detects incomplete or fragmentary claims (entity-only, no verb, ≤7 tokens)
and reconstructs them into full, independently verifiable assertions by
combining the user input intent with the model output.

This module runs BEFORE query generation and web search.  It ensures that
every claim entering the evidence pipeline is a complete factual statement
suitable for verification.

Design Principles:
    - Never fact-check fragments — always fact-check explicit assertions.
    - Preserve qualifiers from the input (time, role, scope).
    - If the input asks for a role, verify ENTITY + ROLE (+ TIME if implied).
    - Existence of claims in fiction/mythology ≠ factual verification.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from orchid.verific.decomposer import ContextAnchoredClaim

logger = logging.getLogger(__name__)

# ── Question-Type Patterns ──────────────────────────────────────────

_QUESTION_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # (pattern, template, question_type)
    # "Who is/was the X of Y?" → "{answer} is/was the X of Y"
    (re.compile(r"^who\s+(?:is|was)\s+(?:the\s+)?(.+?)[\?\.]?\s*$", re.I),
     "{answer} is {role}", "role_identity"),

    # "What is the X of Y?" → "The X of Y is {answer}"
    (re.compile(r"^what\s+(?:is|was)\s+(?:the\s+)?(.+?)[\?\.]?\s*$", re.I),
     "The {role} is {answer}", "attribute"),

    # "When did X happen?" / "When was X?" → "X happened/was on {answer}"
    (re.compile(r"^when\s+(?:did|was|were|is)\s+(.+?)[\?\.]?\s*$", re.I),
     "{role} was {answer}", "temporal"),

    # "Where is/was X?" → "X is/was in/at {answer}"
    (re.compile(r"^where\s+(?:is|was|are|were)\s+(.+?)[\?\.]?\s*$", re.I),
     "{role} is {answer}", "location"),

    # "How many X?" → "There are {answer} X"
    (re.compile(r"^how\s+many\s+(.+?)[\?\.]?\s*$", re.I),
     "There are {answer} {role}", "quantity"),

    # "How much X?" → "The amount of X is {answer}"
    (re.compile(r"^how\s+much\s+(.+?)[\?\.]?\s*$", re.I),
     "The amount of {role} is {answer}", "quantity"),

    # "How old is/was X?" → "X is/was {answer} years old"
    (re.compile(r"^how\s+old\s+(?:is|was)\s+(.+?)[\?\.]?\s*$", re.I),
     "{role} is {answer}", "age"),

    # "What year did/was X?" → "X was in {answer}"
    (re.compile(r"^(?:what|which)\s+year\s+(?:did|was|were|is)\s+(.+?)[\?\.]?\s*$", re.I),
     "{role} was in {answer}", "temporal"),

    # "Name the X of Y" / "Name X" → "{answer} is the X of Y"
    (re.compile(r"^name\s+(?:the\s+)?(.+?)[\?\.]?\s*$", re.I),
     "{answer} is the {role}", "naming"),

    # "Which X is/was Y?" → "{answer} is/was Y"
    (re.compile(r"^which\s+(.+?)\s+(?:is|was|are|were)\s+(.+?)[\?\.]?\s*$", re.I),
     "{answer} is the {role}", "selection"),
]

# ── Fiction / Mythology Source Indicators ───────────────────────────

_FICTION_INDICATORS = [
    "mythology", "myth", "fictional", "fiction", "legend",
    "fairy tale", "folklore", "superstition", "supernatural",
    "fantasy", "imaginary", "made-up", "comic book", "novel",
    "movie", "film", "tv show", "video game", "anime", "manga",
]


# ════════════════════════════════════════════════════════════════════
#  Claim Reconstructor
# ════════════════════════════════════════════════════════════════════


class ClaimReconstructor:
    """Reconstructs incomplete claims into full, verifiable assertions.

    Detects fragmentary claims (entity-only, no verb, ≤7 tokens, no
    question restated) and rebuilds them using the user input intent.

    This step MUST run before query generation and web search.

    Usage::

        reconstructor = ClaimReconstructor()
        processed = reconstructor.process_claims(
            claims=[...],
            user_input="Who is the PM of India?",
            model_output="Narendra Modi",
        )
    """

    def process_claims(
        self,
        claims: list[ContextAnchoredClaim],
        user_input: str,
        model_output: str,
    ) -> list[ContextAnchoredClaim]:
        """Process all claims, reconstructing incomplete ones.

        Args:
            claims: List of ContextAnchoredClaim objects.
            user_input: The original user prompt.
            model_output: The raw model output.

        Returns:
            List of claims with incomplete ones reconstructed.
        """
        processed: list[ContextAnchoredClaim] = []

        for claim in claims:
            claim_text = claim.claim

            if self._is_incomplete(claim_text, user_input):
                reconstructed = self._reconstruct(claim_text, user_input, model_output)
                if reconstructed and reconstructed != claim_text:
                    new_claim = ContextAnchoredClaim(
                        claim=reconstructed,
                        context_anchor=claim.context_anchor,
                        claim_type=claim.claim_type,
                        original_sentence=claim.original_sentence or claim_text,
                        reconstructed=True,
                        reconstruction_source="user_input+model_output",
                    )
                    logger.info(
                        "Claim reconstructed: '%s' → '%s'",
                        claim_text[:50], reconstructed[:80],
                    )
                    processed.append(new_claim)
                else:
                    processed.append(claim)
            else:
                processed.append(claim)

        # Also check if the entire model_output is a fragment and no claims
        # captured the core assertion
        if self._is_incomplete(model_output.strip(), user_input) and claims:
            full_reconstruction = self._reconstruct(
                model_output.strip(), user_input, model_output
            )
            if full_reconstruction:
                # Check if this reconstruction is already captured
                existing_texts = {c.claim.lower() for c in processed}
                if full_reconstruction.lower() not in existing_texts:
                    processed.insert(0, ContextAnchoredClaim(
                        claim=full_reconstruction,
                        context_anchor=f"Reconstructed from: {user_input[:60]}",
                        claim_type="factual",
                        original_sentence=model_output.strip(),
                        reconstructed=True,
                        reconstruction_source="full_output_reconstruction",
                    ))

        return processed

    # ── Incompleteness Detection ────────────────────────────────────

    def _is_incomplete(self, claim_text: str, user_input: str) -> bool:
        """Determine if a claim is incomplete and needs reconstruction.

        A claim is incomplete if it:
        - Has no verb
        - Is entity-only (name, number, place, title)
        - Is ≤ 7 tokens
        - Does not restate the question's intent
        """
        if not claim_text or not claim_text.strip():
            return True

        tokens = claim_text.split()
        num_tokens = len(tokens)

        # ≤ 7 tokens → likely incomplete
        if num_tokens <= 7:
            # But check if it's a complete short sentence like "He died."
            if self._has_verb(claim_text) and num_tokens >= 3:
                # Could be a valid short sentence — check if it restates intent
                if self._restates_input_intent(claim_text, user_input):
                    return False
            return True

        # No verb → definitely incomplete
        if not self._has_verb(claim_text):
            return True

        # Entity-only check (all words are proper nouns or numbers)
        if self._is_entity_only(claim_text):
            return True

        return False

    @staticmethod
    def _has_verb(text: str) -> bool:
        """Check if text contains a verb."""
        verb_pattern = re.compile(
            r"\b(?:is|are|was|were|has|have|had|does|did|do|can|will|would|"
            r"could|should|might|may|shall|must|been|being|be|"
            r"made|became|went|came|took|gave|said|told|found|known|"
            r"called|named|born|died|created|discovered|invented|"
            r"established|founded|built|wrote|published|developed|"
            r"introduced|led|won|lost|started|began|ended|lived|"
            r"ruled|served|played|worked|studied|graduated|"
            r"\w+ed|\w+es|\w+ing)\b",
            re.IGNORECASE,
        )
        return bool(verb_pattern.search(text))

    @staticmethod
    def _is_entity_only(text: str) -> bool:
        """Check if text is entity-only (just names, numbers, places)."""
        # Strip punctuation
        clean = re.sub(r"[.,!?;:\"'()\-]", " ", text).strip()
        tokens = clean.split()
        if not tokens:
            return True

        # Check if all tokens are proper nouns (capitalized) or numbers
        non_entity_count = 0
        for token in tokens:
            if not (token[0].isupper() or token.isdigit() or token in ("the", "of", "and", "in", "at", "on", "to", "for")):
                non_entity_count += 1

        # If >70% of tokens are entities/numbers, it's entity-only
        return non_entity_count < len(tokens) * 0.3

    @staticmethod
    def _restates_input_intent(claim_text: str, user_input: str) -> bool:
        """Check if the claim restates the key intent of the user input."""
        claim_lower = claim_text.lower()
        input_lower = user_input.lower()

        # Extract key content words from user input
        stops = {"who", "what", "when", "where", "how", "why", "is", "was",
                 "are", "were", "the", "a", "an", "of", "in", "to", "and",
                 "or", "do", "does", "did", "can", "will", "would", "could",
                 "tell", "me", "about", "please", "explain", "describe"}
        input_words = set(input_lower.split()) - stops
        claim_words = set(claim_lower.split())

        if not input_words:
            return False

        overlap = len(input_words & claim_words) / len(input_words)
        return overlap >= 0.5

    # ── Reconstruction Logic ────────────────────────────────────────

    def _reconstruct(
        self,
        claim_text: str,
        user_input: str,
        model_output: str,
    ) -> str:
        """Reconstruct a full factual assertion from a fragment.

        Combines user input intent + model output to produce an
        independently verifiable statement.
        """
        user_input_clean = user_input.strip().rstrip("?. ")
        claim_clean = claim_text.strip().rstrip(".")

        # ── Try question-pattern matching ───────────────────────────
        for pattern, template, q_type in _QUESTION_PATTERNS:
            match = pattern.match(user_input.strip())
            if match:
                role = match.group(1).strip()
                reconstructed = template.format(
                    answer=claim_clean, role=role
                )
                return self._clean_reconstruction(reconstructed)

        # ── Fallback: heuristic-based reconstruction ────────────────
        return self._heuristic_reconstruct(claim_clean, user_input_clean)

    def _heuristic_reconstruct(self, answer: str, question: str) -> str:
        """Heuristic-based reconstruction when patterns don't match.

        Strategy: Transform the question into a declarative statement
        and insert the answer.
        """
        q_lower = question.lower().strip()

        # Remove question words and reframe
        # "Who founded Microsoft?" → "Microsoft was founded by {answer}"
        founded_match = re.match(
            r"who\s+(?:founded|created|invented|discovered|established|started|built)\s+(.+)",
            q_lower, re.I,
        )
        if founded_match:
            subject = founded_match.group(1).strip()
            verb = re.search(r"who\s+(\w+)", q_lower, re.I)
            verb_word = verb.group(1) if verb else "founded"
            # Capitalize first letter of subject
            subject = subject[0].upper() + subject[1:] if subject else subject
            return f"{subject} was {verb_word} by {answer}"

        # "What is the capital of X?" → "The capital of X is {answer}"
        capital_match = re.match(
            r"what\s+is\s+(?:the\s+)?(.+?)(?:\s+of\s+(.+))?$",
            q_lower, re.I,
        )
        if capital_match:
            attr = capital_match.group(1).strip()
            of_what = capital_match.group(2)
            if of_what:
                return f"The {attr} of {of_what.strip()} is {answer}"
            return f"The {attr} is {answer}"

        # Generic fallback: "{question_as_statement} is/was {answer}"
        # Remove question words
        statement = re.sub(
            r"^(?:who|what|when|where|which|how|why)\s+(?:is|was|are|were|did|does|do)\s+",
            "", q_lower, flags=re.I,
        ).strip()

        if statement and statement != q_lower:
            statement = statement[0].upper() + statement[1:]
            return f"{statement} is {answer}"

        # Very last resort: just combine them
        return f"{answer} ({question})"

    @staticmethod
    def _clean_reconstruction(text: str) -> str:
        """Clean up a reconstructed claim."""
        # Capitalize first letter
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        # Ensure it ends with a period
        text = text.rstrip(".,!?;: ")
        # Remove double spaces
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # ── Reality & Source Guard ──────────────────────────────────────

    @staticmethod
    def is_fiction_based(claim_text: str) -> bool:
        """Check if a claim is based on fiction, mythology, or superstition.

        If a claim asserts an empirical fact, fiction/mythology sources
        CANNOT verify it.  Existence in such sources ≠ verification.
        """
        claim_lower = claim_text.lower()
        return any(indicator in claim_lower for indicator in _FICTION_INDICATORS)

    @staticmethod
    def get_source_reliability(claim_text: str) -> str:
        """Get source reliability category for a claim.

        Returns:
            "empirical" — requires real-world evidence
            "belief" — based on belief systems
            "fiction" — based on fictional sources
        """
        claim_lower = claim_text.lower()
        if any(i in claim_lower for i in _FICTION_INDICATORS):
            return "fiction"
        if any(i in claim_lower for i in ["belief", "superstition", "tradition",
                                           "according to", "is believed"]):
            return "belief"
        return "empirical"
