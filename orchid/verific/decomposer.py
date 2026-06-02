"""
VERIFIC — Context-Aware Claim Decomposition.

Replaces mechanical sentence-splitting with meaning-preserving decomposition.
Every claim produced retains the context needed for downstream fact-checking.

Design Principles:
    1. Claims must make sense independently.
    2. Qualifiers, conditions, framing, and scope are NEVER stripped.
    3. Prefer fewer meaningful claims over many fragments.
    4. Split only on factual assertions, not grammar.
    5. If removing context breaks meaning, keep the claim combined.

The decomposer builds a **Context Anchor** for each sentence before
splitting, capturing: subject, action, conditions, and statement type.
This anchor is carried into every derived claim.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ── Statement-Type Classification Markers ───────────────────────────

_BELIEF_MARKERS = [
    "according to belief", "superstition", "traditionally believed",
    "legend has it", "myth", "folklore", "is believed to",
    "is said to", "according to tradition", "it is thought that",
    "commonly believed", "popular belief", "religious belief",
    "spiritual belief", "culturally", "in mythology",
]

_HYPOTHETICAL_MARKERS = [
    "if ", "would ", "could ", "might ", "hypothetically",
    "in theory", "theoretically", "assuming ", "what if",
    "were to ", "suppose ", "let's say", "in a scenario",
    "potentially", "conceivably",
]

_EXPLANATION_MARKERS = [
    "because ", "since ", "due to ", "as a result of",
    "the reason ", "this is because", "caused by", "owing to",
    "therefore ", "thus ", "hence ", "consequently ",
    "this means ", "this implies ", "this explains ",
    "in other words", "that is to say",
]

_FRAMING_PATTERNS = [
    re.compile(r"^according to\s+(.+?),\s*", re.IGNORECASE),
    re.compile(r"^in the context of\s+(.+?),\s*", re.IGNORECASE),
    re.compile(r"^based on\s+(.+?),\s*", re.IGNORECASE),
    re.compile(r"^in\s+(\w+)\s+(?:belief|tradition|mythology|superstition),?\s*", re.IGNORECASE),
    re.compile(r"^(?:historically|scientifically|legally|medically),?\s*", re.IGNORECASE),
    re.compile(r"^as of\s+(.+?),\s*", re.IGNORECASE),
    re.compile(r"^under\s+(.+?),\s*", re.IGNORECASE),
    re.compile(r"^per\s+(.+?),\s*", re.IGNORECASE),
]


# ── Context Anchor ──────────────────────────────────────────────────


@dataclass
class ContextAnchor:
    """Captures the semantic context of a sentence or paragraph.

    Attributes:
        subject: Who or what the sentence is about.
        action: The main assertion or action.
        conditions: Conditions, qualifiers, or scope markers.
        framing: "According to…", "In the context of…" prefixes.
        statement_type: factual | belief | explanation | hypothetical.
        original_sentence: The verbatim source sentence.
    """
    subject: str = ""
    action: str = ""
    conditions: list[str] = field(default_factory=list)
    framing: str = ""
    statement_type: str = "factual"
    original_sentence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "action": self.action,
            "conditions": self.conditions,
            "framing": self.framing,
            "statement_type": self.statement_type,
        }


@dataclass
class ContextAnchoredClaim:
    """A claim that preserves its contextual meaning.

    Attributes:
        claim: The full, independently understandable claim text.
        context_anchor: Human-readable context anchor string.
        claim_type: factual | belief | explanation | hypothetical.
        original_sentence: The source sentence this claim was derived from.
        reconstructed: Whether this claim was reconstructed from a fragment.
        reconstruction_source: How it was reconstructed (if applicable).
    """
    claim: str
    context_anchor: str = ""
    claim_type: str = "factual"
    original_sentence: str = ""
    reconstructed: bool = False
    reconstruction_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "claim": self.claim,
            "context_anchor": self.context_anchor,
            "claim_type": self.claim_type,
        }
        if self.reconstructed:
            d["reconstructed"] = True
        return d


# ════════════════════════════════════════════════════════════════════
#  Context-Aware Decomposer
# ════════════════════════════════════════════════════════════════════


class ContextAwareDecomposer:
    """Decomposes model output into context-preserving, fact-checkable claims.

    Unlike mechanical sentence-splitting, this decomposer:

    1. Builds a **Context Anchor** for each sentence (who, what, conditions,
       framing, statement type).
    2. Extracts factual assertions while preserving their context.
    3. Never produces claims that cannot stand on their own.
    4. Keeps qualifiers, conditions, and framing attached.

    Usage::

        decomposer = ContextAwareDecomposer()
        claims = decomposer.decompose(model_output, user_input)
        for c in claims:
            print(c.to_dict())
    """

    def decompose(
        self,
        model_output: str,
        user_input: str = "",
    ) -> list[ContextAnchoredClaim]:
        """Decompose model output into context-preserving claims.

        Args:
            model_output: The LLM's full response text.
            user_input: The original user prompt (for context inference).

        Returns:
            List of ContextAnchoredClaim objects, each independently
            understandable and suitable for fact-checking.
        """
        if not model_output or not model_output.strip():
            return []

        sentences = self._segment_into_sentences(model_output)
        all_claims: list[ContextAnchoredClaim] = []

        for sentence in sentences:
            if len(sentence.strip()) < 5:
                continue

            # Step 1: Build the context anchor
            anchor = self._build_context_anchor(sentence, user_input)

            # Step 2: Extract context-preserving claims
            claims = self._extract_claims(sentence, anchor)
            all_claims.extend(claims)

        # Deduplicate preserving order
        seen: set[str] = set()
        unique: list[ContextAnchoredClaim] = []
        for c in all_claims:
            key = c.claim.lower().strip()
            if key not in seen and len(key) > 5:
                seen.add(key)
                unique.append(c)

        logger.info(
            "Context-aware decomposition: %d sentences → %d claims",
            len(sentences), len(unique),
        )
        return unique

    # ── Sentence Segmentation ───────────────────────────────────────

    def _segment_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences, preserving paragraph structure.

        Uses regex-based splitting to avoid spaCy dependency here
        (spaCy is used in the Brain for deeper analysis).
        """
        # Normalize line breaks
        text = re.sub(r"\r\n", "\n", text)

        # Split on paragraph boundaries first
        paragraphs = re.split(r"\n\s*\n", text)

        sentences: list[str] = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Handle bullet points and numbered lists
            lines = para.split("\n")
            for line in lines:
                line = line.strip()
                # Remove list markers but keep the content
                line = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-•*]\s*)", "", line)
                if not line:
                    continue

                # Split on sentence boundaries (careful with abbreviations)
                # Don't split on Dr., Mr., Mrs., etc.
                sent_parts = re.split(
                    r'(?<=[.!?])\s+(?=[A-Z])'
                    r'(?<!Mr\.\s)(?<!Mrs\.\s)(?<!Dr\.\s)(?<!Jr\.\s)'
                    r'(?<!Sr\.\s)(?<!vs\.\s)(?<!etc\.\s)',
                    line
                )
                for s in sent_parts:
                    s = s.strip()
                    if len(s) > 5:
                        sentences.append(s)

        return sentences

    # ── Context Anchor Building ─────────────────────────────────────

    def _build_context_anchor(
        self, sentence: str, user_input: str
    ) -> ContextAnchor:
        """Build a context anchor for a sentence.

        Captures: subject, action, conditions, framing, statement type.
        """
        anchor = ContextAnchor(original_sentence=sentence)

        sentence_lower = sentence.lower().strip()

        # ── Detect framing phrases ──────────────────────────────────
        framing = self._extract_framing(sentence)
        anchor.framing = framing

        # ── Classify statement type ─────────────────────────────────
        anchor.statement_type = self._classify_statement_type(sentence_lower)

        # ── Extract subject ─────────────────────────────────────────
        anchor.subject = self._extract_subject(sentence)

        # ── Extract main action / assertion ─────────────────────────
        anchor.action = self._extract_action(sentence)

        # ── Extract conditions and qualifiers ───────────────────────
        anchor.conditions = self._extract_conditions(sentence)

        return anchor

    def _extract_framing(self, sentence: str) -> str:
        """Extract framing phrases like 'According to X', 'In the context of Y'."""
        for pattern in _FRAMING_PATTERNS:
            match = pattern.search(sentence)
            if match:
                return match.group(0).rstrip(", ")
        return ""

    def _classify_statement_type(self, text_lower: str) -> str:
        """Classify: factual | belief | explanation | hypothetical."""
        if any(m in text_lower for m in _BELIEF_MARKERS):
            return "belief"
        if any(m in text_lower for m in _HYPOTHETICAL_MARKERS):
            return "hypothetical"
        if any(m in text_lower for m in _EXPLANATION_MARKERS):
            return "explanation"
        return "factual"

    def _extract_subject(self, sentence: str) -> str:
        """Extract the main subject (who or what the sentence is about)."""
        # Try to find the subject before the main verb
        # Use pattern matching for common structures

        # "X is/was/are/were ..."
        match = re.match(
            r"^(?:According to [^,]+,\s*|In [^,]+,\s*)?"
            r"([A-Z][^,]*?)\s+(?:is|was|are|were|has|have|had|does|did|can|will|would|could|should|might|may)\s",
            sentence,
        )
        if match:
            return match.group(1).strip()

        # "The X of Y ..."
        match = re.match(
            r"^(?:The\s+)?([A-Z][\w\s]+?)(?:\s+(?:is|was|are|were|has|have)\s)",
            sentence,
        )
        if match:
            return match.group(1).strip()

        # Fallback: first capitalized phrase
        match = re.match(r"^([A-Z][^,.!?]+?)(?:[,.!?]|\s+(?:is|was|are|were)\s)", sentence)
        if match:
            return match.group(1).strip()

        # Last resort: first few words
        words = sentence.split()
        return " ".join(words[:min(4, len(words))])

    def _extract_action(self, sentence: str) -> str:
        """Extract the main action or assertion."""
        # Find the main verb phrase
        verb_pattern = re.search(
            r"\b(is|was|are|were|has|have|had|does|did|can|will|would|could|"
            r"should|might|may|shall|must)\b\s+([\w\s]+?)(?:[,.\n]|$)",
            sentence, re.IGNORECASE,
        )
        if verb_pattern:
            return f"{verb_pattern.group(1)} {verb_pattern.group(2)}".strip()

        # Fallback: verb + object
        verb_match = re.search(
            r"\b(\w+ed|\w+ing|\w+s)\b\s+([\w\s]+?)(?:[,.\n]|$)",
            sentence,
        )
        if verb_match:
            return f"{verb_match.group(1)} {verb_match.group(2)}".strip()

        return ""

    def _extract_conditions(self, sentence: str) -> list[str]:
        """Extract conditions, qualifiers, and scope markers."""
        conditions: list[str] = []

        # Temporal qualifiers
        temporal = re.findall(
            r"\b(?:in \d{4}|since \d{4}|before \d{4}|after \d{4}|"
            r"during the \w+|at the time of|as of \d{4}|"
            r"in the \d+(?:st|nd|rd|th) century)\b",
            sentence, re.IGNORECASE,
        )
        conditions.extend(temporal)

        # Conditional clauses
        conditionals = re.findall(
            r"\b(?:if|unless|provided that|assuming|given that)\s+[^,]+",
            sentence, re.IGNORECASE,
        )
        conditions.extend(conditionals)

        # Scope markers
        scopes = re.findall(
            r"\b(?:in (?:some|certain|most|all|many) (?:cases|instances|countries|regions))\b",
            sentence, re.IGNORECASE,
        )
        conditions.extend(scopes)

        return conditions

    # ── Claim Extraction ────────────────────────────────────────────

    def _extract_claims(
        self, sentence: str, anchor: ContextAnchor
    ) -> list[ContextAnchoredClaim]:
        """Extract fact-checkable claims from a sentence, preserving context.

        Rules:
        - Do NOT create claims that cannot stand on their own.
        - Do NOT remove qualifiers, conditions, or framing.
        - Split only on factual assertions, not grammar.
        - If removing context breaks meaning, keep the claim combined.
        """
        claims: list[ContextAnchoredClaim] = []
        framing = anchor.framing
        claim_type = anchor.statement_type

        # Build the context anchor string for downstream use
        anchor_str_parts = []
        if anchor.subject:
            anchor_str_parts.append(f"Subject: {anchor.subject}")
        if anchor.action:
            anchor_str_parts.append(f"Assertion: {anchor.action}")
        if anchor.conditions:
            anchor_str_parts.append(f"Conditions: {'; '.join(anchor.conditions)}")
        if framing:
            anchor_str_parts.append(f"Framing: {framing}")
        context_anchor_str = " | ".join(anchor_str_parts) if anchor_str_parts else sentence[:80]

        # ── Try to split on independent factual assertions ──────────
        # Only split if we can do so without losing meaning

        # Check for conjunction-joined independent clauses
        # Pattern: "X did A, and Y did B" or "X is A; Y is B"
        conj_parts = self._try_split_independent_clauses(sentence)

        if len(conj_parts) > 1:
            for part in conj_parts:
                # Re-attach framing to each part if it was stripped
                if framing and not part.lower().startswith(framing.lower()[:10]):
                    full_claim = f"{framing}, {part[0].lower()}{part[1:]}" if part else part
                else:
                    full_claim = part

                # Ensure the claim is meaningful
                if len(full_claim.strip()) > 10 and self._has_assertion(full_claim):
                    claims.append(ContextAnchoredClaim(
                        claim=full_claim.strip(),
                        context_anchor=context_anchor_str,
                        claim_type=claim_type,
                        original_sentence=sentence,
                    ))
        else:
            # Keep the sentence as a single claim — it's already atomic
            # or splitting would lose meaning
            claims.append(ContextAnchoredClaim(
                claim=sentence.strip(),
                context_anchor=context_anchor_str,
                claim_type=claim_type,
                original_sentence=sentence,
            ))

        # If no claims were produced, use the full sentence
        if not claims:
            claims.append(ContextAnchoredClaim(
                claim=sentence.strip(),
                context_anchor=context_anchor_str,
                claim_type=claim_type,
                original_sentence=sentence,
            ))

        return claims

    def _try_split_independent_clauses(self, sentence: str) -> list[str]:
        """Try to split on conjunctions that join truly independent clauses.

        Only splits when both parts have their own subject-verb structure.
        Returns the original sentence as a single-element list if splitting
        would break meaning.
        """
        # Split patterns: ", and ", "; ", ", but ", ", while ", ", whereas "
        split_pattern = re.compile(
            r"[,;]\s+(?:and|but|while|whereas|however|yet)\s+(?=[A-Z])",
            re.IGNORECASE,
        )

        parts = split_pattern.split(sentence)
        if len(parts) < 2:
            return [sentence]

        # Verify each part has a subject and verb (is an independent clause)
        independent_parts: list[str] = []
        for part in parts:
            part = part.strip().rstrip(",;")
            if len(part) > 10 and self._has_subject_verb(part):
                independent_parts.append(part)
            else:
                # Part is not independent — don't split
                return [sentence]

        return independent_parts if len(independent_parts) > 1 else [sentence]

    @staticmethod
    def _has_subject_verb(text: str) -> bool:
        """Check if a text fragment has a subject-verb structure."""
        # Quick heuristic: must have at least one noun-like word followed by a verb-like word
        has_verb = bool(re.search(
            r"\b(?:is|are|was|were|has|have|had|does|did|do|can|will|would|could|"
            r"should|might|may|shall|must|made|became|went|came|took|gave|said|"
            r"found|known|called|named|born|died|created|discovered|invented|"
            r"established|founded|built|wrote|published|developed|introduced|"
            r"\w+ed|\w+es)\b",
            text, re.IGNORECASE,
        ))
        has_noun = bool(re.search(r"\b[A-Z][a-z]+\b", text)) or bool(re.search(r"\b(?:the|a|an|this|that|these|those)\s+\w+", text, re.IGNORECASE))
        return has_verb and has_noun

    @staticmethod
    def _has_assertion(text: str) -> bool:
        """Check if a text makes a factual assertion (not just a fragment)."""
        # Must have a verb
        has_verb = bool(re.search(
            r"\b(?:is|are|was|were|has|have|had|does|did|do|can|will|would|"
            r"should|might|may|shall|must|\w+ed|\w+es|\w+ing)\b",
            text, re.IGNORECASE,
        ))
        return has_verb and len(text.split()) >= 3
