"""
Named Entity Recognition utilities for Orchid.

Wraps spaCy's NER pipeline to extract and categorize named entities
for specificity detection in Stage 6 of the hallucination pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from orchid.models.model_manager import ModelManager
from orchid.types import OrchidConfig


@dataclass
class EntityInfo:
    """Information about a detected named entity.

    Attributes:
        text: The entity text as it appears in the document.
        label: spaCy entity label (PERSON, ORG, DATE, GPE, etc.).
        start: Character offset start position.
        end: Character offset end position.
    """

    text: str
    label: str
    start: int
    end: int


@dataclass
class SpecificityProfile:
    """Profile of specific details found in a text.

    Quantifies how many specific/fabricatable details appear in a claim,
    broken down by category.

    Attributes:
        entities: List of detected named entities.
        dates: List of date strings found.
        numbers: List of numeric values found.
        percentages: List of percentage values found.
        ages: List of age references found.
        total_count: Total number of specific elements.
        density: Specificity density score [0, 1].
    """

    entities: list[EntityInfo] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    percentages: list[str] = field(default_factory=list)
    ages: list[str] = field(default_factory=list)
    total_count: int = 0
    density: float = 0.0


# ── Regex Patterns for Specific Detail Detection ──

# Year patterns: 4-digit years from 1000–2099
_YEAR_PATTERN = re.compile(r"\b(1\d{3}|20\d{2})\b")

# Full date patterns
_DATE_PATTERN = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2}(?:,?\s+\d{4})?\b",
    re.IGNORECASE,
)

# Numeric date patterns (MM/DD/YYYY, DD-MM-YYYY, etc.)
_NUMERIC_DATE = re.compile(r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b")

# Age patterns
_AGE_PATTERN = re.compile(
    r"\b(\d{1,3})\s*(?:years?\s*old|year[\-\s]old|yo)\b", re.IGNORECASE
)

# Percentage patterns
_PERCENT_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s*%")

# Large number patterns (with commas, e.g., 1,234,567)
_LARGE_NUMBER = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")

# Decimal numbers
_DECIMAL_PATTERN = re.compile(r"\b\d+\.\d+\b")

# Count patterns (e.g., "47 people", "3 companies")
_COUNT_PATTERN = re.compile(
    r"\b(\d+)\s+(?:people|persons|employees|companies|countries|cities|"
    r"students|patients|items|units|members|years|months|days|hours|"
    r"minutes|seconds|miles|kilometers|meters|feet|pounds|kilograms|"
    r"dollars|euros|percent)\b",
    re.IGNORECASE,
)

# Maximum expected specific elements in a single claim for normalization
_MAX_SPECIFICITY_ELEMENTS = 6


# Entity labels that indicate high-specificity, potentially fabricatable details
_HIGH_SPECIFICITY_LABELS = {
    "PERSON",    # People names
    "ORG",       # Organizations
    "GPE",       # Geopolitical entities (countries, cities)
    "LOC",       # Non-GPE locations
    "FAC",       # Facilities (airports, buildings)
    "PRODUCT",   # Products
    "EVENT",     # Named events
    "WORK_OF_ART",  # Titles of works
    "DATE",      # Date expressions
    "MONEY",     # Monetary values
    "QUANTITY",  # Quantities
    "ORDINAL",   # Ordinal numbers (first, second)
    "CARDINAL",  # Cardinal numbers
}


def extract_entities(
    text: str, config: OrchidConfig | None = None
) -> list[EntityInfo]:
    """Extract named entities from text using spaCy NER.

    Args:
        text: Input text to analyze.
        config: Optional Orchid configuration.

    Returns:
        List of EntityInfo objects for each detected entity.
    """
    if not text or not text.strip():
        return []

    manager = ModelManager.instance(config)
    nlp = manager.get_spacy()
    doc = nlp(text)

    entities = []
    for ent in doc.ents:
        entities.append(
            EntityInfo(
                text=ent.text,
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
            )
        )
    return entities


def compute_specificity_profile(
    text: str, config: OrchidConfig | None = None
) -> SpecificityProfile:
    """Compute a detailed specificity profile for a text.

    Identifies and categorizes all specific details (dates, names, numbers,
    percentages, ages) that could indicate fabricated specificity if unsupported.

    Args:
        text: Input text to analyze.
        config: Optional Orchid configuration.

    Returns:
        SpecificityProfile with categorized specific elements and density score.
    """
    profile = SpecificityProfile()

    if not text or not text.strip():
        return profile

    # Extract named entities
    profile.entities = extract_entities(text, config)

    # Extract dates
    dates = _DATE_PATTERN.findall(text)
    dates += _NUMERIC_DATE.findall(text)
    years = _YEAR_PATTERN.findall(text)
    profile.dates = dates + years

    # Extract ages
    profile.ages = _AGE_PATTERN.findall(text)

    # Extract percentages
    profile.percentages = _PERCENT_PATTERN.findall(text)

    # Extract significant numbers (counts, large numbers, decimals)
    numbers = _COUNT_PATTERN.findall(text)
    numbers += _LARGE_NUMBER.findall(text)
    numbers += _DECIMAL_PATTERN.findall(text)
    profile.numbers = numbers

    # Compute total count of specific elements
    high_spec_entities = [
        e for e in profile.entities if e.label in _HIGH_SPECIFICITY_LABELS
    ]
    profile.total_count = (
        len(high_spec_entities)
        + len(profile.dates)
        + len(profile.ages)
        + len(profile.percentages)
        + len(profile.numbers)
    )

    # Compute density score [0, 1]
    profile.density = min(
        1.0, profile.total_count / _MAX_SPECIFICITY_ELEMENTS
    )

    return profile


def entities_in_reference(
    claim_entities: list[EntityInfo],
    reference_text: str,
    config: OrchidConfig | None = None,
) -> float:
    """Compute what fraction of claim entities appear in the reference text.

    This helps distinguish between entities that are supported by the input
    (grounded) and entities that were introduced by the model (potentially
    fabricated).

    Args:
        claim_entities: Entities found in the claim.
        reference_text: The reference text (input prompt) to check against.
        config: Optional Orchid configuration.

    Returns:
        Fraction of claim entities found in reference [0, 1].
        Returns 1.0 if claim has no entities (no specificity to penalize).
    """
    if not claim_entities:
        return 1.0

    ref_lower = reference_text.lower()
    found = sum(1 for e in claim_entities if e.text.lower() in ref_lower)
    return found / len(claim_entities)
