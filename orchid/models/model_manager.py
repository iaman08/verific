"""
Lazy-loading model manager for Orchid.

Provides a singleton-pattern model manager that lazily loads and caches
NLP models (spaCy, sentence-transformers, cross-encoder) on first access.
This avoids loading ~400MB of models until they are actually needed.
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import spacy
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.cross_encoder import CrossEncoder

from orchid.types import OrchidConfig

logger = logging.getLogger(__name__)


class ModelManager:
    """Singleton model manager with lazy loading and caching.

    Models are loaded on first access and reused for the session lifetime.
    This is critical for performance — loading transformers is expensive
    (~1-3 seconds each) but inference is fast once loaded.

    Usage:
        manager = ModelManager.instance(config)
        nlp = manager.get_spacy()
        embedder = manager.get_embedding_model()
        nli = manager.get_nli_model()
    """

    _instance: ModelManager | None = None
    _config: OrchidConfig | None = None

    def __init__(self, config: OrchidConfig) -> None:
        self._config = config
        self._spacy_model: Any = None
        self._embedding_model: Any = None
        self._nli_model: Any = None

    @classmethod
    def instance(cls, config: OrchidConfig | None = None) -> ModelManager:
        """Get or create the singleton ModelManager instance.

        Args:
            config: Configuration for model paths. Required on first call,
                    optional on subsequent calls (uses cached config).

        Returns:
            The singleton ModelManager instance.

        Raises:
            ValueError: If no config is provided and no instance exists.
        """
        if cls._instance is None:
            if config is None:
                config = OrchidConfig()
            cls._instance = cls(config)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance. Useful for testing."""
        cls._instance = None

    def get_spacy(self) -> spacy.Language:
        """Load and return the spaCy NLP pipeline.

        Uses en_core_web_sm by default — a small but capable pipeline with
        tokenizer, tagger, parser, NER, and sentence boundary detection.

        Returns:
            A loaded spaCy Language model.
        """
        if self._spacy_model is None:
            import spacy

            model_name = self._config.spacy_model
            logger.info("Loading spaCy model: %s", model_name)
            try:
                self._spacy_model = spacy.load(model_name)
            except OSError:
                logger.warning(
                    "spaCy model '%s' not found. Attempting download...",
                    model_name,
                )
                from spacy.cli import download

                download(model_name)
                self._spacy_model = spacy.load(model_name)
            logger.info("spaCy model loaded successfully")
        return self._spacy_model

    def get_embedding_model(self) -> SentenceTransformer:
        """Load and return the sentence embedding model.

        Uses all-MiniLM-L6-v2 by default — a fast, lightweight model
        (22M params) optimized for semantic similarity tasks.

        Returns:
            A loaded SentenceTransformer model.
        """
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer

            model_name = self._config.embedding_model
            logger.info("Loading embedding model: %s", model_name)
            self._embedding_model = SentenceTransformer(model_name)
            logger.info("Embedding model loaded successfully")
        return self._embedding_model

    def get_nli_model(self) -> CrossEncoder:
        """Load and return the NLI cross-encoder model.

        Uses cross-encoder/nli-deberta-v3-xsmall by default — a compact
        (22M params) model for natural language inference with three-way
        classification: contradiction, entailment, neutral.

        The output labels are ordered as: [contradiction, entailment, neutral]

        Returns:
            A loaded CrossEncoder model.
        """
        if self._nli_model is None:
            from sentence_transformers.cross_encoder import CrossEncoder

            model_name = self._config.nli_model
            logger.info("Loading NLI model: %s", model_name)
            self._nli_model = CrossEncoder(model_name)
            logger.info("NLI model loaded successfully")
        return self._nli_model
