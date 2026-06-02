"""
Sentence embedding utilities for Orchid.

Provides convenience functions for computing embeddings and similarities
using the sentence-transformers model managed by ModelManager.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from orchid.models.model_manager import ModelManager
from orchid.types import OrchidConfig


def encode_texts(
    texts: list[str], config: OrchidConfig | None = None
) -> NDArray[np.float32]:
    """Encode a list of texts into dense embedding vectors.

    Args:
        texts: List of text strings to encode.
        config: Optional configuration. Uses default if not provided.

    Returns:
        A 2D numpy array of shape (len(texts), embedding_dim).
    """
    manager = ModelManager.instance(config)
    model = manager.get_embedding_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(embeddings, dtype=np.float32)


def cosine_similarity(vec_a: NDArray[np.float32], vec_b: NDArray[np.float32]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector.

    Returns:
        Cosine similarity score in [-1, 1], clamped to [0, 1] for
        non-negative similarity interpretation.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    similarity = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    # Clamp to [0, 1] — negative similarity indicates contradiction
    # but we model that separately via NLI
    return max(0.0, min(1.0, similarity))


def compute_pairwise_similarities(
    claims: list[str], reference: str, config: OrchidConfig | None = None
) -> list[float]:
    """Compute cosine similarity between each claim and a reference text.

    Args:
        claims: List of claim texts.
        reference: Reference text (typically the input prompt).
        config: Optional configuration.

    Returns:
        List of similarity scores, one per claim.
    """
    if not claims:
        return []

    all_texts = [reference] + claims
    embeddings = encode_texts(all_texts, config)
    ref_embedding = embeddings[0]
    claim_embeddings = embeddings[1:]

    similarities = []
    for claim_emb in claim_embeddings:
        sim = cosine_similarity(ref_embedding, claim_emb)
        similarities.append(sim)

    return similarities


def compute_nli_scores(
    premise: str, hypotheses: list[str], config: OrchidConfig | None = None
) -> list[dict[str, float]]:
    """Compute NLI entailment scores for premise-hypothesis pairs.

    Uses a cross-encoder model to score whether the premise entails,
    contradicts, or is neutral with respect to each hypothesis.

    Args:
        premise: The premise text (typically the input prompt).
        hypotheses: List of hypothesis texts (typically claims).
        config: Optional configuration.

    Returns:
        List of dicts with keys 'contradiction', 'entailment', 'neutral',
        each mapping to a probability in [0, 1].
    """
    if not hypotheses:
        return []

    manager = ModelManager.instance(config)
    nli_model = manager.get_nli_model()

    pairs = [(premise, h) for h in hypotheses]
    raw_scores = nli_model.predict(pairs)

    # Handle both single and batch predictions
    if len(hypotheses) == 1:
        raw_scores = [raw_scores]

    results = []
    for scores in raw_scores:
        # Softmax normalization
        scores = np.asarray(scores, dtype=np.float64)
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / exp_scores.sum()

        # Label order for nli-deberta-v3-xsmall: contradiction, entailment, neutral
        results.append(
            {
                "contradiction": float(probs[0]),
                "entailment": float(probs[1]),
                "neutral": float(probs[2]),
            }
        )

    return results
