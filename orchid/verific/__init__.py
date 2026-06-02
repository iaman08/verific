"""
VERIFIC — Context-Aware Fact Verification for Orchid.

A fact-checking layer that verifies LLM claims against real-world evidence
using free web search (no API keys required).  The Brain keeps the user
input in context throughout the entire verification pipeline.

Public API:
    - ``VerificBrain``  — The central intelligence (context anchor).
    - ``ContextAwareFactVerifier`` — The Stage 11 pipeline.
    - ``ContextAwareDecomposer`` — Context-preserving claim decomposition.
    - ``ClaimReconstructor`` — Implicit claim reconstruction.
    - ``ContextAwareSearchEngine`` — Recency-aware, context-driven search.
    - ``MultiSourceSearcher`` — Multi-source web search engine.
    - ``EvidenceChecker`` — NLI-based evidence compatibility checker.
    - ``VerificResult`` — Complete fact-check result container.
    - ``ClaimAssessment`` — Per-claim Step 6 output.
    - ``InputContext`` — Brain's context representation.
    - ``SearchResult`` — Individual search result.
    - ``Evidence`` — Processed evidence item.
    - ``EvidenceStatus`` — Evidence classification enum.
    - ``InputCompatibility`` — Input compatibility enum.
    - ``ContextAnchoredClaim`` — Context-preserving claim.
    - ``ContextAnchor`` — Sentence context anchor.
"""

from orchid.verific.models import (
    ClaimAssessment,
    Evidence,
    EvidenceStatus,
    InputCompatibility,
    InputContext,
    SearchResult,
    VerificResult,
)
from orchid.verific.brain import VerificBrain
from orchid.verific.checker import EvidenceChecker
from orchid.verific.decomposer import (
    ContextAnchor,
    ContextAnchoredClaim,
    ContextAwareDecomposer,
)
from orchid.verific.reconstructor import ClaimReconstructor
from orchid.verific.searcher import ContextAwareSearchEngine, MultiSourceSearcher
from orchid.verific.stage_11_context_verification import ContextAwareFactVerifier

__all__ = [
    "VerificBrain",
    "ContextAwareFactVerifier",
    "ContextAwareDecomposer",
    "ClaimReconstructor",
    "ContextAwareSearchEngine",
    "MultiSourceSearcher",
    "EvidenceChecker",
    "VerificResult",
    "ClaimAssessment",
    "InputContext",
    "SearchResult",
    "Evidence",
    "EvidenceStatus",
    "InputCompatibility",
    "ContextAnchor",
    "ContextAnchoredClaim",
]
