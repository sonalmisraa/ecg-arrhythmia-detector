import numpy as np
import pytest

from ecg_arrhythmia import beat_correlations, detect_onset, normalized_correlation


def test_normalized_correlation_extremes() -> None:
    template = np.array([0.0, 1.0, 0.0, -1.0])
    assert normalized_correlation(template, template) == pytest.approx(1.0)
    assert normalized_correlation(template, -template) == pytest.approx(-1.0)


def test_detects_first_inverted_beat() -> None:
    template = np.array([0.0, 0.5, 1.0, 0.5, 0.0])
    signal = np.concatenate([template, template, -template, -template])
    result = detect_onset(
        signal,
        template,
        sampling_rate=10.0,
        threshold=0.5,
    )
    assert result.onset_index == 10
    assert result.onset_time_seconds == pytest.approx(1.0)


def test_no_breach_returns_minus_one() -> None:
    template = np.array([0.0, 1.0, 0.0])
    signal = np.tile(template, 4)
    result = detect_onset(
        signal,
        template,
        sampling_rate=3.0,
        threshold=0.5,
    )
    assert result.onset_index == -1
    assert result.onset_time_seconds is None


def test_step_defaults_to_template_length() -> None:
    template = np.array([0.0, 1.0, 0.0])
    signal = np.tile(template, 3)
    starts, scores = beat_correlations(signal, template)
    np.testing.assert_array_equal(starts, np.array([0, 3, 6]))
    np.testing.assert_allclose(scores, np.ones(3))


def test_invalid_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="threshold"):
        detect_onset([1, 2], [1], sampling_rate=1.0, threshold=1.5)
