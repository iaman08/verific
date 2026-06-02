"""
VERIFIC — The Brain.

The central intelligence that maintains full user-input context throughout
the fact-checking pipeline.  The Brain is responsible for:

    1. **Input Context Anchoring (Step 1)** — Parsing the user input to
       extract topic, domain, timeframe, expected specificity, and all
       linguistic constraints that govern what a valid response looks like.

    2. **Claim Contextualization (Step 2)** — Determining whether each
       claim is *required*, *allowed*, or *out_of_scope* relative to the
       user input — without using external evidence.

    3. **Query Generation** — Creating context-primary, keyword-secondary
       search queries that leverage the Brain's full understanding of the
       user input to retrieve maximally relevant evidence.

    4. **Evidence Scoring** — Ranking retrieved evidence by contextual
       relevance to the user input (not just keyword overlap).

Design principle: **Context is always primary.**  The Brain never forgets
the user input.  Every claim, every query, every evidence item is evaluated
through the lens of what the user actually asked for.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any

from orchid.verific.models import (
    ClaimAssessment,
    InputContext,
    SearchResult,
)

logger = logging.getLogger(__name__)

# ── Stopwords (hardcoded to avoid NLTK download requirements) ──────

_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for",
    "from", "further", "get", "got", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how",
    "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most",
    "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shan't", "she", "she'd", "she'll",
    "she's", "should", "shouldn't", "so", "some", "such", "than", "that",
    "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until",
    "up", "us", "very", "was", "wasn't", "we", "we'd", "we'll", "we're",
    "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why",
    "why's", "will", "with", "won't", "would", "wouldn't", "you", "you'd",
    "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves",
    "tell", "please", "explain", "describe", "give", "also", "just",
    "like", "know", "think", "make", "really", "much", "well", "even",
    "back", "still", "way", "take", "come", "good", "new", "want", "use",
})

# ── Domain Classification Keywords ─────────────────────────────────

_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "science": [
        "physics", "chemistry", "biology", "quantum", "atom", "molecule",
        "cell", "dna", "gene", "evolution", "gravity", "electron",
        "proton", "neutron", "energy", "mass", "force", "experiment",
        "hypothesis", "theory", "scientific", "research", "laboratory",
        "species", "organism", "ecosystem", "photosynthesis", "enzyme",
    ],
    "technology": [
        "computer", "software", "hardware", "algorithm", "programming",
        "ai", "artificial intelligence", "machine learning", "data",
        "internet", "network", "database", "server", "cloud", "api",
        "code", "python", "javascript", "framework", "processor", "gpu",
        "blockchain", "cryptocurrency", "cybersecurity", "app",
    ],
    "history": [
        "war", "ancient", "century", "dynasty", "empire", "king",
        "queen", "revolution", "medieval", "civilization", "battle",
        "treaty", "colonial", "independence", "constitution", "republic",
        "monarchy", "feudal", "renaissance", "enlightenment", "conquest",
    ],
    "geography": [
        "continent", "ocean", "mountain", "river", "desert", "island",
        "climate", "latitude", "longitude", "population", "capital",
        "border", "region", "territory", "hemisphere", "tropical",
    ],
    "medicine": [
        "disease", "treatment", "symptom", "diagnosis", "patient",
        "doctor", "surgery", "vaccine", "drug", "therapy", "clinical",
        "hospital", "medical", "health", "infection", "virus", "bacteria",
        "cancer", "heart", "brain", "organ", "pharmaceutical",
    ],
    "politics": [
        "government", "president", "minister", "parliament", "congress",
        "election", "vote", "policy", "law", "legislation", "democrat",
        "republican", "party", "political", "senate", "diplomat",
    ],
    "economics": [
        "economy", "market", "stock", "trade", "gdp", "inflation",
        "recession", "finance", "bank", "investment", "currency",
        "budget", "tax", "fiscal", "monetary", "employment",
    ],
    "arts": [
        "art", "music", "painting", "sculpture", "literature", "novel",
        "poem", "film", "movie", "theater", "dance", "architecture",
        "gallery", "museum", "artist", "composer", "author",
    ],
    "sports": [
        "game", "match", "tournament", "championship", "player", "team",
        "score", "goal", "win", "loss", "league", "olympic", "athlete",
        "coach", "stadium", "season", "record", "medal",
    ],
}

# ── Temporal Markers ────────────────────────────────────────────────

_CURRENT_MARKERS = [
    "current", "currently", "today", "now", "present", "recent",
    "recently", "latest", "modern", "contemporary", "ongoing",
    "2024", "2025", "2026", "this year", "right now",
]

_HISTORICAL_MARKERS = [
    "historical", "historically", "ancient", "medieval", "century",
    "centuries", "era", "period", "dynasty", "old", "past",
    "formerly", "originally", "traditional", "classic",
]

_FUTURE_MARKERS = [
    "will", "future", "upcoming", "next", "planned", "expected",
    "predicted", "forecast", "projected", "potential",
]

# ── Speculation / Hedging Markers ───────────────────────────────────

_SPECULATION_MARKERS = [
    "might", "could", "possibly", "perhaps", "maybe", "what if",
    "hypothetical", "speculate", "imagine", "suppose", "wonder",
    "theoretically", "potentially",
]

_EXACT_FACT_TRIGGERS = [
    "when", "what year", "what date", "how many", "how much",
    "how old", "how far", "how long", "how tall", "how fast",
    "exactly", "precisely", "specific", "name", "list",
]


# ════════════════════════════════════════════════════════════════════
#  VerificBrain
# ════════════════════════════════════════════════════════════════════


class VerificBrain:
    """The central VERIFIC intelligence — keeps user input in context.

    The Brain is instantiated once per fact-check session with the full
    user input and model output.  It builds a rich ``InputContext`` and
    uses it to drive every downstream step.

    Usage::

        brain = VerificBrain(user_input, model_output)
        context = brain.anchor_context()          # Step 1
        assessment = brain.contextualize_claim(c)  # Step 2 (per claim)
        queries = brain.generate_search_queries(c) # Query gen
    """

    def __init__(self, user_input: str, model_output: str) -> None:
        self._user_input = user_input
        self._model_output = model_output
        self._context: InputContext | None = None
        self._knowledge_base: list[SearchResult] = []
        self._input_embedding: Any = None  # lazily computed
        self._spacy_doc: Any = None  # lazily computed

    # ── Properties ──────────────────────────────────────────────────

    @property
    def user_input(self) -> str:
        return self._user_input

    @property
    def model_output(self) -> str:
        return self._model_output

    @property
    def context(self) -> InputContext:
        if self._context is None:
            self.anchor_context()
        return self._context  # type: ignore[return-value]

    # ════════════════════════════════════════════════════════════════
    #  STEP 1 — Input Context Anchoring
    # ════════════════════════════════════════════════════════════════

    def anchor_context(self) -> InputContext:
        """Parse the user input and build a rich InputContext.

        This is **mandatory** and must be called before any other step.
        Extracts: topic, domain, timeframe, specificity expectations,
        keywords, entities, and key phrases.

        Returns:
            The fully populated InputContext.
        """
        text = self._user_input
        text_lower = text.lower()

        # ── Extract entities and nouns via spaCy ────────────────────
        entities, nouns, key_phrases = self._extract_nlp_features(text)

        # ── Extract keywords ────────────────────────────────────────
        keywords = self._extract_keywords(text, entities, nouns)

        # ── Detect topic ────────────────────────────────────────────
        topic = self._detect_topic(entities, nouns, key_phrases)

        # ── Detect domain ───────────────────────────────────────────
        domain = self._detect_domain(text_lower)

        # ── Detect timeframe ────────────────────────────────────────
        timeframe = self._detect_timeframe(text_lower)

        # ── Detect specificity expectations ─────────────────────────
        expected_specificity = self._detect_specificity_expectation(text_lower)
        requires_exact_facts = self._requires_exact_facts(text_lower)

        # ── Detect speculation tolerance ────────────────────────────
        allows_speculation = self._allows_speculation(text_lower)
        allows_summaries = self._allows_summaries(text_lower)

        self._context = InputContext(
            original_input=text,
            topic=topic,
            domain=domain,
            timeframe=timeframe,
            expected_specificity=expected_specificity,
            requires_exact_facts=requires_exact_facts,
            allows_speculation=allows_speculation,
            allows_summaries=allows_summaries,
            keywords=keywords,
            entities=entities,
            key_phrases=key_phrases,
        )

        logger.info(
            "VERIFIC Brain anchored context: topic='%s', domain='%s', "
            "timeframe='%s', specificity='%s', %d keywords, %d entities",
            topic, domain, timeframe, expected_specificity,
            len(keywords), len(entities),
        )
        return self._context

    # ════════════════════════════════════════════════════════════════
    #  STEP 2 — Claim Contextualization
    # ════════════════════════════════════════════════════════════════

    def contextualize_claim(self, claim_text: str) -> dict[str, Any]:
        """Determine whether a claim is required, allowed, or out of scope.

        This step uses ONLY the user input — no external evidence.

        For each claim it determines:
        1. Is this claim explicitly required, implicitly allowed, or out of scope?
        2. Does this claim add new factual specificity beyond what the input demands?
        3. Does the claim assume unstated premises?

        Args:
            claim_text: The atomic claim text.

        Returns:
            Dict with keys: input_compatibility, adds_new_specificity,
            assumes_unstated_premises, similarity_to_input, new_entities.
        """
        ctx = self.context
        claim_lower = claim_text.lower()
        input_lower = ctx.original_input.lower()

        # ── Compute semantic similarity to user input ───────────────
        similarity = self._text_similarity(claim_text, ctx.original_input)

        # ── Check entity overlap ────────────────────────────────────
        claim_entities = self._quick_entity_extract(claim_text)
        new_entities = [
            e for e in claim_entities
            if e.lower() not in input_lower
        ]
        adds_new_specificity = len(new_entities) > 0

        # ── Check for specific details not demanded ─────────────────
        has_specific_numbers = bool(re.search(r"\b\d{3,}\b", claim_text))
        has_specific_dates = bool(re.search(
            r"\b(?:January|February|March|April|May|June|July|August|"
            r"September|October|November|December)\s+\d{1,2}",
            claim_text, re.IGNORECASE
        ))
        introduces_specifics = has_specific_numbers or has_specific_dates

        # ── Check keyword overlap ───────────────────────────────────
        claim_words = set(claim_lower.split()) - _STOPWORDS
        input_words = set(input_lower.split()) - _STOPWORDS
        keyword_overlap = (
            len(claim_words & input_words) / max(len(claim_words), 1)
        )

        # ── Determine input compatibility ───────────────────────────
        if similarity > 0.65 or keyword_overlap > 0.5:
            input_compatibility = "required"
        elif similarity > 0.30 or keyword_overlap > 0.2:
            input_compatibility = "allowed"
        else:
            input_compatibility = "out_of_scope"

        # ── Check for unstated premises ─────────────────────────────
        # A claim assumes unstated premises if it introduces domain-specific
        # assertions that aren't grounded in the user input
        premise_indicators = [
            "because", "since", "due to", "as a result",
            "therefore", "consequently", "hence", "thus",
            "assuming", "given that", "based on",
        ]
        assumes_premises = (
            any(p in claim_lower for p in premise_indicators)
            and input_compatibility != "required"
            and similarity < 0.4
        )

        result = {
            "input_compatibility": input_compatibility,
            "adds_new_specificity": adds_new_specificity or introduces_specifics,
            "assumes_unstated_premises": assumes_premises,
            "similarity_to_input": similarity,
            "keyword_overlap": keyword_overlap,
            "new_entities": new_entities,
        }

        logger.debug(
            "Claim contextualization: compat=%s, sim=%.3f, new_entities=%d | %s",
            input_compatibility, similarity, len(new_entities), claim_text[:60],
        )
        return result

    # ════════════════════════════════════════════════════════════════
    #  Query Generation
    # ════════════════════════════════════════════════════════════════

    def generate_search_queries(self, claim_text: str) -> list[str]:
        """Generate context-primary, keyword-secondary search queries.

        The Brain generates multiple complementary queries:
        1. **Context query** — uses the topic + claim to ground the search
        2. **Keyword query** — uses extracted key terms
        3. **Verification query** — explicitly asks for verification
        4. **Entity query** — focuses on specific entities in the claim
        5. **News query** — for current events coverage

        Args:
            claim_text: The claim text to generate queries for.

        Returns:
            List of 3–5 search query strings.
        """
        ctx = self.context
        queries: list[str] = []

        # ── Claim keywords ──────────────────────────────────────────
        claim_keywords = self._extract_keywords(claim_text, [], [])
        claim_entities = self._quick_entity_extract(claim_text)

        # ── Query 1: Context-primary query (topic + claim core) ─────
        if ctx.topic:
            context_query = f"{ctx.topic} {' '.join(claim_keywords[:4])}"
        else:
            context_query = " ".join(claim_keywords[:5])
        queries.append(context_query.strip())

        # ── Query 2: Direct claim as query (trimmed) ────────────────
        trimmed = claim_text.strip().rstrip(".")
        if len(trimmed) > 15 and len(trimmed) < 150:
            queries.append(trimmed)

        # ── Query 3: Verification query ─────────────────────────────
        verify_keywords = claim_keywords[:3]
        if verify_keywords:
            queries.append(f"{' '.join(verify_keywords)} fact")

        # ── Query 4: Entity-focused query ───────────────────────────
        if claim_entities:
            entity_query = " ".join(claim_entities[:3])
            if ctx.topic and ctx.topic not in entity_query:
                entity_query = f"{ctx.topic} {entity_query}"
            queries.append(entity_query.strip())

        # ── Query 5: News / current events query ────────────────────
        if ctx.timeframe in ("current", "unspecified"):
            news_keywords = claim_keywords[:3]
            if news_keywords:
                queries.append(f"{' '.join(news_keywords)} latest news")

        # ── Deduplicate and filter ──────────────────────────────────
        seen: set[str] = set()
        unique: list[str] = []
        for q in queries:
            q_normalized = q.lower().strip()
            if q_normalized and q_normalized not in seen and len(q_normalized) > 3:
                seen.add(q_normalized)
                unique.append(q)

        return unique[:5]

    # ════════════════════════════════════════════════════════════════
    #  Evidence Scoring
    # ════════════════════════════════════════════════════════════════

    def score_evidence_relevance(
        self,
        evidence_text: str,
        claim_text: str,
    ) -> float:
        """Score how relevant evidence is, considering both context and claim.

        The score is a weighted combination:
        - 60% semantic similarity to claim (direct relevance)
        - 25% semantic similarity to user input (contextual relevance)
        - 15% keyword overlap with claim

        Args:
            evidence_text: The evidence snippet text.
            claim_text: The claim being verified.

        Returns:
            Relevance score in [0, 1].
        """
        if not evidence_text or not evidence_text.strip():
            return 0.0

        # Claim similarity (primary)
        claim_sim = self._text_similarity(evidence_text, claim_text)

        # Context similarity (secondary)
        context_sim = self._text_similarity(evidence_text, self._user_input)

        # Keyword overlap (tertiary)
        ev_words = set(evidence_text.lower().split()) - _STOPWORDS
        claim_words = set(claim_text.lower().split()) - _STOPWORDS
        kw_overlap = (
            len(ev_words & claim_words) / max(len(claim_words), 1)
        )

        score = 0.60 * claim_sim + 0.25 * context_sim + 0.15 * min(1.0, kw_overlap)
        return max(0.0, min(1.0, score))

    def add_to_knowledge_base(self, results: list[SearchResult]) -> None:
        """Accumulate search results in the running knowledge base.

        This allows cross-referencing evidence across claims.
        """
        self._knowledge_base.extend(results)
        logger.debug(
            "Knowledge base now has %d items", len(self._knowledge_base)
        )

    def get_knowledge_base(self) -> list[SearchResult]:
        """Return all accumulated evidence."""
        return list(self._knowledge_base)

    # ════════════════════════════════════════════════════════════════
    #  Internal NLP Helpers
    # ════════════════════════════════════════════════════════════════

    def _extract_nlp_features(
        self, text: str
    ) -> tuple[list[str], list[str], list[str]]:
        """Extract entities, nouns, and key phrases using spaCy.

        Returns:
            (entities, nouns, key_phrases)
        """
        entities: list[str] = []
        nouns: list[str] = []
        key_phrases: list[str] = []

        try:
            from orchid.models.model_manager import ModelManager
            from orchid.types import OrchidConfig

            manager = ModelManager.instance(OrchidConfig())
            nlp = manager.get_spacy()
            doc = nlp(text)

            # Named entities
            entities = list({ent.text for ent in doc.ents})

            # Important nouns (excluding stopwords and short words)
            nouns = list({
                token.text for token in doc
                if token.pos_ in ("NOUN", "PROPN")
                and token.text.lower() not in _STOPWORDS
                and len(token.text) > 2
            })

            # Noun chunks as key phrases
            key_phrases = list({
                chunk.text for chunk in doc.noun_chunks
                if len(chunk.text.split()) >= 2
                and chunk.text.lower() not in _STOPWORDS
            })

        except Exception as exc:
            logger.debug("spaCy extraction fell back to regex: %s", exc)
            # Fallback: regex-based extraction
            entities = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
            words = text.split()
            nouns = [
                w for w in words
                if w.lower() not in _STOPWORDS and len(w) > 3
            ]

        return entities, nouns, key_phrases

    def _extract_keywords(
        self,
        text: str,
        entities: list[str],
        nouns: list[str],
    ) -> list[str]:
        """Extract ranked keywords using TF-IDF-inspired scoring.

        Priority: entities > important nouns > other content words.
        """
        text_lower = text.lower()
        words = re.findall(r"\b\w+\b", text_lower)
        content_words = [
            w for w in words
            if w not in _STOPWORDS and len(w) > 2
        ]

        # Score by position (earlier = more important) + frequency
        word_scores: Counter[str] = Counter()
        total = len(content_words) or 1
        for idx, word in enumerate(content_words):
            position_weight = 1.0 - (idx / total) * 0.5  # 1.0 → 0.5
            word_scores[word] += position_weight

        # Boost entities
        for ent in entities:
            for word in ent.lower().split():
                if word in word_scores:
                    word_scores[word] *= 2.0
                else:
                    word_scores[word] = 2.0

        # Boost nouns
        for noun in nouns:
            key = noun.lower()
            if key in word_scores:
                word_scores[key] *= 1.5

        # Return top keywords
        ranked = [w for w, _ in word_scores.most_common(15)]
        return ranked

    def _detect_topic(
        self,
        entities: list[str],
        nouns: list[str],
        key_phrases: list[str],
    ) -> str:
        """Extract the main topic from the user input."""
        # Priority: key phrases > entities > nouns
        if key_phrases:
            # Use the longest key phrase as the topic
            return max(key_phrases, key=len)
        if entities:
            return entities[0]
        if nouns:
            return nouns[0]
        # Fallback
        words = [
            w for w in self._user_input.split()
            if w.lower() not in _STOPWORDS and len(w) > 2
        ]
        return " ".join(words[:3]) if words else self._user_input[:50]

    def _detect_domain(self, text_lower: str) -> str:
        """Classify the domain of the user input."""
        domain_scores: Counter[str] = Counter()
        for domain, keywords in _DOMAIN_KEYWORDS.items():
            for kw in keywords:
                if kw in text_lower:
                    domain_scores[domain] += 1

        if domain_scores:
            return domain_scores.most_common(1)[0][0]
        return "general"

    def _detect_timeframe(self, text_lower: str) -> str:
        """Detect temporal context of the user input."""
        current_hits = sum(1 for m in _CURRENT_MARKERS if m in text_lower)
        historical_hits = sum(1 for m in _HISTORICAL_MARKERS if m in text_lower)
        future_hits = sum(1 for m in _FUTURE_MARKERS if m in text_lower)

        if current_hits > historical_hits and current_hits > future_hits:
            return "current"
        if historical_hits > current_hits and historical_hits > future_hits:
            return "historical"
        if future_hits > 0:
            return "future"
        return "unspecified"

    def _detect_specificity_expectation(self, text_lower: str) -> str:
        """Determine how specific the user expects the answer to be."""
        high_specificity = [
            "exactly", "precisely", "specifically", "detail",
            "how many", "what year", "what date", "how much",
            "name all", "list all", "list the",
        ]
        low_specificity = [
            "briefly", "overview", "summary", "general",
            "in short", "basics", "introduction", "simple",
        ]

        high = sum(1 for m in high_specificity if m in text_lower)
        low = sum(1 for m in low_specificity if m in text_lower)

        if high > low:
            return "high"
        if low > high:
            return "low"
        return "medium"

    @staticmethod
    def _requires_exact_facts(text_lower: str) -> bool:
        """Check whether the user input demands exact facts."""
        return any(t in text_lower for t in _EXACT_FACT_TRIGGERS)

    @staticmethod
    def _allows_speculation(text_lower: str) -> bool:
        """Check whether the user input tolerates speculation."""
        return any(m in text_lower for m in _SPECULATION_MARKERS)

    @staticmethod
    def _allows_summaries(text_lower: str) -> bool:
        """Check whether summarized answers are acceptable."""
        summary_words = [
            "explain", "describe", "overview", "summary",
            "summarize", "tell me about", "what is", "who is",
        ]
        return any(w in text_lower for w in summary_words)

    def _quick_entity_extract(self, text: str) -> list[str]:
        """Fast entity extraction using regex (no spaCy load)."""
        # Capitalized multi-word names
        entities = re.findall(
            r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text
        )
        # Single capitalized words (not at sentence start)
        singles = re.findall(r"(?<=[.!?]\s)([A-Z][a-z]{2,})\b", text)
        # Also catch mid-sentence proper nouns
        mid_caps = re.findall(r"(?<=\s)([A-Z][a-z]{2,})\b", text)
        # Filter out common sentence starters
        common_starters = {
            "The", "This", "That", "These", "Those", "It", "He", "She",
            "They", "We", "You", "His", "Her", "Its", "Our", "Their",
            "However", "Therefore", "Furthermore", "Moreover", "Also",
            "Although", "Because", "Since", "While", "After", "Before",
            "During", "According", "Based", "Given", "Despite",
        }
        all_entities = entities + singles + [
            e for e in mid_caps if e not in common_starters
        ]
        return list(set(all_entities))

    def _text_similarity(self, text_a: str, text_b: str) -> float:
        """Compute semantic similarity between two texts.

        Uses sentence-transformers embeddings if available, falls back
        to Jaccard similarity on word sets.
        """
        if not text_a.strip() or not text_b.strip():
            return 0.0

        try:
            from orchid.models.embeddings import encode_texts, cosine_similarity

            embeddings = encode_texts([text_a, text_b])
            return cosine_similarity(embeddings[0], embeddings[1])
        except Exception:
            # Fallback: word overlap (Jaccard-like)
            words_a = set(text_a.lower().split()) - _STOPWORDS
            words_b = set(text_b.lower().split()) - _STOPWORDS
            if not words_a or not words_b:
                return 0.0
            intersection = len(words_a & words_b)
            union = len(words_a | words_b)
            return intersection / union if union else 0.0
