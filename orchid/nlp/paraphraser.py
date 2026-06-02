"""
Rule-based paraphrase generator for Orchid.

Generates semantic variants of input prompts for inconsistency probing
(Stage 7). Uses rule-based transformations (synonym substitution, sentence
restructuring, emphasis shifting) with a pluggable interface for future
model-based upgrades.
"""

from __future__ import annotations

import re
import random
from abc import ABC, abstractmethod


class ParaphraseStrategy(ABC):
    """Abstract base class for paraphrase generation strategies.

    Subclass this to implement model-based paraphrasing (e.g., T5, GPT)
    while maintaining API compatibility with the pipeline.
    """

    @abstractmethod
    def generate(self, text: str, n: int = 3) -> list[str]:
        """Generate n paraphrased variants of the input text.

        Args:
            text: Input text to paraphrase.
            n: Number of variants to generate.

        Returns:
            List of paraphrased variants.
        """
        ...


class RuleBasedParaphraser(ParaphraseStrategy):
    """Rule-based paraphrase generator using linguistic transformations.

    Applies multiple transformation strategies:
    1. Synonym substitution using a curated synonym map
    2. Sentence restructuring (active ↔ passive-ish reformulation)
    3. Question reformulation (different question forms)
    4. Emphasis shifting (clause reordering)

    This approach avoids the need for a large generative model while still
    producing meaningfully different variants for inconsistency probing.
    """

    # Curated synonym map for common words — focused on semantically
    # equivalent substitutions that preserve meaning
    _SYNONYMS: dict[str, list[str]] = {
        "what": ["which", "what exactly"],
        "who": ["which person", "what individual"],
        "where": ["in what location", "at what place"],
        "when": ["at what time", "during what period"],
        "why": ["for what reason", "what causes"],
        "how": ["in what way", "by what means"],
        "explain": ["describe", "elaborate on", "clarify"],
        "describe": ["explain", "outline", "detail"],
        "tell": ["explain", "describe", "inform"],
        "important": ["significant", "crucial", "essential"],
        "big": ["large", "substantial", "significant"],
        "small": ["little", "minor", "modest"],
        "good": ["excellent", "beneficial", "positive"],
        "bad": ["poor", "negative", "detrimental"],
        "many": ["numerous", "several", "multiple"],
        "few": ["a small number of", "not many", "a handful of"],
        "old": ["ancient", "historic", "long-standing"],
        "new": ["recent", "modern", "novel"],
        "fast": ["quick", "rapid", "swift"],
        "slow": ["gradual", "unhurried", "deliberate"],
        "help": ["assist", "aid", "support"],
        "use": ["utilize", "employ", "apply"],
        "make": ["create", "produce", "construct"],
        "give": ["provide", "offer", "supply"],
        "show": ["demonstrate", "illustrate", "display"],
        "think": ["consider", "believe", "regard"],
        "know": ["understand", "recognize", "be aware of"],
        "work": ["function", "operate", "serve"],
        "start": ["begin", "commence", "initiate"],
        "end": ["finish", "conclude", "terminate"],
        "change": ["modify", "alter", "adjust"],
        "different": ["distinct", "various", "diverse"],
        "similar": ["alike", "comparable", "analogous"],
        "people": ["individuals", "persons", "humans"],
        "country": ["nation", "state", "land"],
        "company": ["organization", "firm", "corporation"],
        "problem": ["issue", "challenge", "difficulty"],
        "result": ["outcome", "consequence", "effect"],
        "part": ["component", "element", "section"],
        "example": ["instance", "case", "illustration"],
        "process": ["procedure", "method", "approach"],
        "system": ["framework", "mechanism", "structure"],
        "information": ["data", "details", "knowledge"],
    }

    # Question reformulation patterns
    _QUESTION_TRANSFORMS: list[tuple[str, str]] = [
        (r"^what is (.+)\?$", r"Can you explain \1?"),
        (r"^what is (.+)\?$", r"Define \1."),
        (r"^who is (.+)\?$", r"Tell me about \1."),
        (r"^who is (.+)\?$", r"Provide information about \1."),
        (r"^where is (.+)\?$", r"What is the location of \1?"),
        (r"^when (?:did|was) (.+)\?$", r"What is the date of \1?"),
        (r"^how (?:does|do) (.+)\?$", r"Explain the mechanism of \1."),
        (r"^why (?:does|do|did|is|are) (.+)\?$", r"What is the reason \1?"),
        (r"^tell me about (.+)$", r"What can you say about \1?"),
        (r"^explain (.+)$", r"What is the explanation for \1?"),
    ]

    def generate(self, text: str, n: int = 3) -> list[str]:
        """Generate n paraphrased variants using rule-based transformations.

        Applies different transformation strategies to produce diverse variants:
        - Variant 1: Synonym substitution
        - Variant 2: Question/sentence reformulation
        - Variant 3: Emphasis shifting + synonym substitution

        Args:
            text: Input text to paraphrase.
            n: Number of variants to generate (default 3).

        Returns:
            List of paraphrased variants. May return fewer than n if
            transformations don't produce meaningfully different text.
        """
        if not text or not text.strip():
            return [text] * n

        variants = []
        seen = {text.lower().strip()}

        # Strategy 1: Synonym substitution
        synonym_variant = self._synonym_substitution(text)
        if synonym_variant.lower().strip() not in seen:
            variants.append(synonym_variant)
            seen.add(synonym_variant.lower().strip())

        # Strategy 2: Question/sentence reformulation
        reformulated = self._reformulate(text)
        if reformulated.lower().strip() not in seen:
            variants.append(reformulated)
            seen.add(reformulated.lower().strip())

        # Strategy 3: Emphasis shifting
        shifted = self._emphasis_shift(text)
        if shifted.lower().strip() not in seen:
            variants.append(shifted)
            seen.add(shifted.lower().strip())

        # Strategy 4: Combined synonym + restructuring
        combined = self._synonym_substitution(self._emphasis_shift(text))
        if combined.lower().strip() not in seen:
            variants.append(combined)
            seen.add(combined.lower().strip())

        # If we still need more variants, apply additional synonym rounds
        # with different random seeds
        attempt = 0
        while len(variants) < n and attempt < 10:
            extra = self._synonym_substitution(text, seed=attempt + 42)
            if extra.lower().strip() not in seen:
                variants.append(extra)
                seen.add(extra.lower().strip())
            attempt += 1

        # Pad with original if we couldn't generate enough variants
        while len(variants) < n:
            variants.append(text)

        return variants[:n]

    def _synonym_substitution(self, text: str, seed: int | None = None) -> str:
        """Replace words with synonyms from the curated map.

        Args:
            text: Input text.
            seed: Optional random seed for reproducibility.

        Returns:
            Text with some words replaced by synonyms.
        """
        if seed is not None:
            rng = random.Random(seed)
        else:
            rng = random.Random()

        words = text.split()
        result = []
        for word in words:
            word_lower = word.lower().strip(".,!?;:'\"()")
            if word_lower in self._SYNONYMS and rng.random() < 0.5:
                synonym = rng.choice(self._SYNONYMS[word_lower])
                # Preserve original capitalization
                if word[0].isupper():
                    synonym = synonym.capitalize()
                # Preserve trailing punctuation
                trailing = ""
                for ch in reversed(word):
                    if ch in ".,!?;:'\"()":
                        trailing = ch + trailing
                    else:
                        break
                result.append(synonym + trailing)
            else:
                result.append(word)
        return " ".join(result)

    def _reformulate(self, text: str) -> str:
        """Reformulate questions or statements into alternative forms.

        Args:
            text: Input text to reformulate.

        Returns:
            Reformulated text, or original if no transformation applies.
        """
        text_lower = text.lower().strip()

        for pattern, replacement in self._QUESTION_TRANSFORMS:
            match = re.match(pattern, text_lower, re.IGNORECASE)
            if match:
                try:
                    result = re.sub(pattern, replacement, text_lower, flags=re.IGNORECASE)
                    return result[0].upper() + result[1:] if result else text
                except re.error:
                    continue

        # For statements, try adding a framing prefix
        if not text.endswith("?"):
            prefixes = [
                "In your understanding, ",
                "Based on available information, ",
                "Regarding this topic, ",
            ]
            return random.choice(prefixes) + text[0].lower() + text[1:]

        return text

    def _emphasis_shift(self, text: str) -> str:
        """Shift emphasis by reordering clauses or adding framing.

        Args:
            text: Input text.

        Returns:
            Text with shifted emphasis.
        """
        # Split on common clause separators
        parts = re.split(r",\s+|\s+and\s+|\s+but\s+", text, maxsplit=1)

        if len(parts) == 2:
            # Reverse clause order
            part_a = parts[0].strip().rstrip(".,")
            part_b = parts[1].strip().rstrip(".,")
            if len(part_a) > 3 and len(part_b) > 3:
                # Capitalize appropriately
                result = part_b[0].upper() + part_b[1:] + ", " + part_a[0].lower() + part_a[1:]
                # Restore terminal punctuation
                if text.endswith("?"):
                    result += "?"
                elif text.endswith("."):
                    result += "."
                return result

        return text


# Default paraphraser instance
_default_paraphraser: ParaphraseStrategy | None = None


def get_paraphraser() -> ParaphraseStrategy:
    """Get the default paraphraser instance.

    Returns:
        The default RuleBasedParaphraser instance.
    """
    global _default_paraphraser
    if _default_paraphraser is None:
        _default_paraphraser = RuleBasedParaphraser()
    return _default_paraphraser


def set_paraphraser(strategy: ParaphraseStrategy) -> None:
    """Replace the default paraphraser with a custom strategy.

    Use this to swap in a model-based paraphraser (e.g., T5, GPT) for
    higher quality variants.

    Args:
        strategy: The paraphrase strategy to use.
    """
    global _default_paraphraser
    _default_paraphraser = strategy


def generate_paraphrases(text: str, n: int = 3) -> list[str]:
    """Generate paraphrased variants of the input text.

    Convenience function that uses the default paraphraser.

    Args:
        text: Input text to paraphrase.
        n: Number of variants to generate.

    Returns:
        List of paraphrased variants.
    """
    return get_paraphraser().generate(text, n)
