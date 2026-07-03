"""Core ECG template-matching routines.

The detector splits an ECG into fixed-length beats, compares each beat with a
healthy template using normalized correlation, and returns the first strict
threshold breach.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class DetectionResult:
    """Output of beat-wise arrhythmia-onset detection."""

    onset_index: int
    sampling_rate: float
    threshold: float
    beat_starts: IntArray
    scores: FloatArray

    @property
    def onset_time_seconds(self) -> float | None:
        """Return onset time in seconds, or ``None`` when no onset is found."""
        if self.onset_index < 0:
            return None
        return self.onset_index / self.sampling_rate


def _as_finite_vector(values: ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def normalized_correlation(
    reference: ArrayLike,
    segment: ArrayLike,
    *,
    demean: bool = True,
) -> float:
    """Return the normalized correlation between two equal-length vectors.

    Parameters
    ----------
    reference, segment:
        One-dimensional vectors with equal lengths.
    demean:
        Subtract each vector's mean before comparison. This makes matching less
        sensitive to constant baseline offsets while retaining the [-1, 1]
        interpretation.
    """
    reference_array = _as_finite_vector(reference, name="reference")
    segment_array = _as_finite_vector(segment, name="segment")

    if reference_array.size != segment_array.size:
        raise ValueError("reference and segment must have the same length")

    if demean:
        reference_array = reference_array - reference_array.mean()
        segment_array = segment_array - segment_array.mean()

    denominator = np.linalg.norm(reference_array) * np.linalg.norm(segment_array)
    if denominator == 0:
        return 0.0

    score = float(np.dot(reference_array, segment_array) / denominator)
    # Floating-point roundoff can produce values just outside the valid range.
    return float(np.clip(score, -1.0, 1.0))


def beat_correlations(
    ecg_signal: ArrayLike,
    template: ArrayLike,
    *,
    step: int | None = None,
    demean: bool = True,
) -> tuple[IntArray, FloatArray]:
    """Compute template correlations at fixed intervals across an ECG signal.

    By default, ``step`` equals the template length, so the comparison advances
    one complete beat at a time.
    """
    signal_array = _as_finite_vector(ecg_signal, name="ecg_signal")
    template_array = _as_finite_vector(template, name="template")

    template_length = template_array.size
    if signal_array.size < template_length:
        raise ValueError("ecg_signal must be at least as long as template")

    if step is None:
        step = template_length
    if step <= 0:
        raise ValueError("step must be a positive integer")

    starts = np.arange(
        0,
        signal_array.size - template_length + 1,
        step,
        dtype=np.int64,
    )
    scores = np.fromiter(
        (
            normalized_correlation(
                template_array,
                signal_array[start : start + template_length],
                demean=demean,
            )
            for start in starts
        ),
        dtype=np.float64,
        count=starts.size,
    )
    return starts, scores


def detect_onset(
    ecg_signal: ArrayLike,
    template: ArrayLike,
    *,
    sampling_rate: float,
    threshold: float = 0.5,
    step: int | None = None,
    demean: bool = True,
) -> DetectionResult:
    """Detect the first beat whose correlation is strictly below ``threshold``."""
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive")
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [-1, 1]")

    starts, scores = beat_correlations(
        ecg_signal,
        template,
        step=step,
        demean=demean,
    )
    breaches = np.flatnonzero(scores < threshold)
    onset_index = int(starts[breaches[0]]) if breaches.size else -1

    return DetectionResult(
        onset_index=onset_index,
        sampling_rate=float(sampling_rate),
        threshold=float(threshold),
        beat_starts=starts,
        scores=scores,
    )
