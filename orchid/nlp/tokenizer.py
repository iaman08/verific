"""
Sentence splitting and claim boundary detection for Orchid.

Uses spaCy for sentence segmentation and dependency parsing to split
compound sentences into atomic factual claims.
"""

from __future__ import annotations

import re
import logging

from orchid.models.model_manager import ModelManager
from orchid.types import OrchidConfig

logger = logging.getLogger(__name__)

# Coordinating conjunctions that may join independent clauses
_COORD_CONJUNCTIONS = {"and", "but", "or", "yet", "so", "nor"}

# Patterns indicating list items
_LIST_PATTERN = re.compile(r"^\s*(?:\d+[\.\)]\s*|-\s*|•\s*|\*\s*)")


def split_into_sentences(text: str, config: OrchidConfig | None = None) -> list[str]:
    """Split text into sentences using spaCy's sentence boundary detection.

    Handles edge cases including:
    - Numbered and bulleted lists
    - Multi-paragraph text
    - Abbreviations (Dr., Mr., etc.)

    Args:
        text: Input text to split.
        config: Optional Orchid configuration.

    Returns:
        List of sentence strings, stripped of leading/trailing whitespace.
    """
    if not text or not text.strip():
        return []

    manager = ModelManager.instance(config)
    nlp = manager.get_spacy()

    # Handle very long texts by increasing max_length if needed
    if len(text) > nlp.max_length:
        nlp.max_length = len(text) + 1000

    doc = nlp(text)
    sentences = []

    for sent in doc.sents:
        sent_text = sent.text.strip()
        if sent_text:
            sentences.append(sent_text)

    # Also handle list items as separate claims
    lines = text.split("\n")
    list_items = []
    for line in lines:
        line = line.strip()
        if _LIST_PATTERN.match(line):
            # Remove list markers
            clean = _LIST_PATTERN.sub("", line).strip()
            if clean and clean not in sentences:
                list_items.append(clean)

    # If we found list items that weren't captured by sentence splitting,
    # add them (avoiding duplicates)
    if list_items:
        existing_lower = {s.lower() for s in sentences}
        for item in list_items:
            if item.lower() not in existing_lower:
                sentences.append(item)

    return sentences


def decompose_into_claims(
    text: str, config: OrchidConfig | None = None
) -> list[str]:
    """Decompose text into atomic factual claims.

    Goes beyond sentence splitting by breaking compound sentences into
    minimal factual units. Each claim should be independently verifiable
    or refutable.

    Algorithm:
    1. Split into sentences via spaCy
    2. For each sentence, analyze dependency structure
    3. Split at coordinating conjunctions joining independent clauses
    4. Extract appositive phrases as separate claims
    5. Handle relative clauses

    Args:
        text: Input text to decompose.
        config: Optional Orchid configuration.

    Returns:
        List of atomic claim strings.
    """
    if not text or not text.strip():
        return []

    manager = ModelManager.instance(config)
    nlp = manager.get_spacy()

    sentences = split_into_sentences(text, config)
    claims = []

    for sentence in sentences:
        sub_claims = _decompose_sentence(sentence, nlp)
        claims.extend(sub_claims)

    # Deduplicate while preserving order
    seen = set()
    unique_claims = []
    for claim in claims:
        normalized = claim.lower().strip()
        if normalized not in seen and len(normalized) > 2:
            seen.add(normalized)
            unique_claims.append(claim)

    return unique_claims


def _decompose_sentence(sentence: str, nlp) -> list[str]:
    """Decompose a single sentence into atomic claims.

    Uses dependency parsing to identify splitting points:
    - Coordinating conjunctions joining independent clauses
    - Appositive phrases
    - Relative clauses that make independent assertions

    Args:
        sentence: A single sentence to decompose.
        nlp: Loaded spaCy model.

    Returns:
        List of atomic claims from this sentence.
    """
    doc = nlp(sentence)
    claims = []

    # Strategy 1: Split on coordinating conjunctions joining independent clauses
    conj_splits = _split_on_conjunctions(doc)
    if len(conj_splits) > 1:
        for split in conj_splits:
            claims.append(split.strip())
    else:
        claims.append(sentence.strip())

    # Strategy 2: Extract appositive phrases as separate claims
    appositives = _extract_appositives(doc)
    claims.extend(appositives)

    # Strategy 3: Extract relative clauses making independent assertions
    rel_clauses = _extract_relative_clauses(doc)
    claims.extend(rel_clauses)

    # Filter out very short or empty claims
    claims = [c for c in claims if len(c.strip()) > 5]

    return claims if claims else [sentence.strip()]


def _split_on_conjunctions(doc) -> list[str]:
    """Split a sentence at coordinating conjunctions joining independent clauses.

    Only splits when 'and', 'but', etc. connect two clauses that each have
    their own subject-verb structure (i.e., independent clauses).

    Args:
        doc: spaCy Doc object.

    Returns:
        List of clause strings. Returns single-element list if no split found.
    """
    text = doc.text
    splits = []
    last_end = 0

    for token in doc:
        if (
            token.dep_ == "cc"
            and token.text.lower() in _COORD_CONJUNCTIONS
            and token.head.dep_ in ("ROOT", "conj")
        ):
            # Check if the conjoined element has its own subject
            conj_tokens = [t for t in doc if t.head == token.head and t.dep_ == "conj"]
            for conj in conj_tokens:
                has_subject = any(
                    child.dep_ in ("nsubj", "nsubjpass")
                    for child in conj.children
                )
                if has_subject:
                    # Split at the conjunction
                    split_point = token.idx
                    clause = text[last_end:split_point].strip().rstrip(",")
                    if clause:
                        splits.append(clause)
                    last_end = split_point + len(token.text)
                    # Skip whitespace after conjunction
                    while last_end < len(text) and text[last_end] == " ":
                        last_end += 1
                    break

    # Add the remaining text
    remaining = text[last_end:].strip()
    if remaining:
        splits.append(remaining)

    return splits if len(splits) > 1 else [text]


def _extract_appositives(doc) -> list[str]:
    """Extract appositive phrases as separate claims.

    An appositive provides additional identifying information about a noun,
    e.g., "John, a software engineer, lives in NYC" → "John is a software engineer"

    Args:
        doc: spaCy Doc object.

    Returns:
        List of claims derived from appositives.
    """
    claims = []
    for token in doc:
        if token.dep_ == "appos":
            # The head of the appositive is the noun it describes
            head_text = token.head.text
            # Collect the full appositive span
            appos_span = _get_subtree_text(token)
            if appos_span and head_text:
                claim = f"{head_text} is {appos_span}"
                claims.append(claim)
    return claims


def _extract_relative_clauses(doc) -> list[str]:
    """Extract relative clauses that make independent factual assertions.

    E.g., "The company, which was founded in 2010, is profitable"
    → "The company was founded in 2010"

    Args:
        doc: spaCy Doc object.

    Returns:
        List of claims derived from relative clauses.
    """
    claims = []
    for token in doc:
        if token.dep_ == "relcl":
            # The head is the noun the relative clause modifies
            head_text = token.head.text
            # Get the relative clause text
            rel_tokens = sorted(token.subtree, key=lambda t: t.i)
            rel_text_parts = []
            for t in rel_tokens:
                # Skip the relative pronoun itself
                if t.dep_ not in ("relcl",) and t.text.lower() not in (
                    "who",
                    "which",
                    "that",
                    "whom",
                    "whose",
                ):
                    rel_text_parts.append(t.text)

            if rel_text_parts:
                rel_text = " ".join(rel_text_parts)
                claim = f"{head_text} {rel_text}"
                if len(claim) > 10:
                    claims.append(claim)
    return claims


def _get_subtree_text(token) -> str:
    """Get the full text of a token's subtree.

    Args:
        token: spaCy Token object.

    Returns:
        Text of the subtree, reconstructed with proper spacing.
    """
    subtree_tokens = sorted(token.subtree, key=lambda t: t.i)
    return " ".join(t.text for t in subtree_tokens)
