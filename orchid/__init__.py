"""
Orchid — Hallucination Detection Engine

A confidence-justification auditor that detects hallucinations in LLM outputs
by analyzing the gap between how confident a response sounds and how justified
that confidence actually is.
"""

__version__ = "0.1.0"

from orchid.types import AnalysisResult, Claim, ClaimType, OrchidConfig

try:
    from orchid.engine import HallucinationDetector  # noqa: F401
except ImportError:
    HallucinationDetector = None  # engine.py not yet implemented

__all__ = [
    "HallucinationDetector",
    "AnalysisResult",
    "Claim",
    "ClaimType",
    "OrchidConfig",
]
