"""Utilities for beat-wise ECG template matching and onset detection."""

from .detector import (
    DetectionResult,
    beat_correlations,
    detect_onset,
    normalized_correlation,
)

__all__ = [
    "DetectionResult",
    "beat_correlations",
    "detect_onset",
    "normalized_correlation",
]
