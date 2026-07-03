"""Plotting helpers for ECG onset-detection results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
from scipy import signal

from .detector import DetectionResult, normalized_correlation


def _prepare_output(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def plot_signal_with_onset(
    ecg_signal: ArrayLike,
    result: DetectionResult,
    output_path: str | Path,
) -> None:
    """Save the full ECG waveform with the detected onset marked."""
    ecg = np.asarray(ecg_signal, dtype=float).reshape(-1)
    time = np.arange(ecg.size) / result.sampling_rate

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(time, ecg, linewidth=0.8, label="ECG")
    if result.onset_time_seconds is not None:
        ax.axvline(
            result.onset_time_seconds,
            linestyle="--",
            label=f"Detected onset = {result.onset_time_seconds:.1f} s",
        )
    ax.set(title="ECG recording with detected arrhythmia onset", xlabel="Time (s)", ylabel="Amplitude")
    ax.legend()
    fig.tight_layout()
    fig.savefig(_prepare_output(output_path), dpi=180)
    plt.close(fig)


def plot_correlations(result: DetectionResult, output_path: str | Path) -> None:
    """Save beat-wise normalized correlation scores."""
    beat_times = result.beat_starts / result.sampling_rate

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(beat_times, result.scores, marker="o", linewidth=1.2, label="Beat correlation")
    ax.axhline(result.threshold, linestyle="--", label=f"Threshold = {result.threshold:g}")
    if result.onset_time_seconds is not None:
        ax.axvline(
            result.onset_time_seconds,
            linestyle=":",
            label=f"Onset = {result.onset_time_seconds:.1f} s",
        )
    ax.set(
        title="Beat-by-beat normalized correlation",
        xlabel="Beat start time (s)",
        ylabel="Correlation",
        ylim=(-1.08, 1.08),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(_prepare_output(output_path), dpi=180)
    plt.close(fig)


def plot_spectrogram(
    ecg_signal: ArrayLike,
    result: DetectionResult,
    output_path: str | Path,
    *,
    nperseg: int = 800,
    noverlap: int = 700,
    max_frequency: float = 45.0,
) -> None:
    """Save a spectrogram used as an independent visual check."""
    ecg = np.asarray(ecg_signal, dtype=float).reshape(-1)
    frequencies, times, power = signal.spectrogram(
        ecg,
        fs=result.sampling_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        mode="psd",
    )
    power_db = 10.0 * np.log10(power + np.finfo(float).eps)
    keep = frequencies <= max_frequency

    fig, ax = plt.subplots(figsize=(11, 4.5))
    image = ax.pcolormesh(times, frequencies[keep], power_db[keep], shading="auto")
    if result.onset_time_seconds is not None:
        ax.axvline(result.onset_time_seconds, linestyle="--", label="Correlation onset")
        ax.legend()
    ax.set(
        title=f"ECG spectrogram (nperseg={nperseg}, noverlap={noverlap})",
        xlabel="Time (s)",
        ylabel="Frequency (Hz)",
    )
    fig.colorbar(image, ax=ax, label="Power (dB)")
    fig.tight_layout()
    fig.savefig(_prepare_output(output_path), dpi=180)
    plt.close(fig)


def plot_template_comparison(
    ecg_signal: ArrayLike,
    template: ArrayLike,
    result: DetectionResult,
    output_path: str | Path,
    *,
    demean: bool = True,
) -> None:
    """Compare the template with one healthy and the first abnormal beat."""
    ecg = np.asarray(ecg_signal, dtype=float).reshape(-1)
    template_array = np.asarray(template, dtype=float).reshape(-1)
    length = template_array.size

    healthy_start = int(result.beat_starts[0])
    abnormal_start = result.onset_index if result.onset_index >= 0 else int(result.beat_starts[-1])
    healthy = ecg[healthy_start : healthy_start + length]
    abnormal = ecg[abnormal_start : abnormal_start + length]
    time = np.arange(length) / result.sampling_rate

    healthy_score = normalized_correlation(template_array, healthy, demean=demean)
    abnormal_score = normalized_correlation(template_array, abnormal, demean=demean)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    axes[0].plot(time, template_array)
    axes[0].set_title("Healthy template")
    axes[1].plot(time, healthy)
    axes[1].set_title(f"Healthy beat (r={healthy_score:.3f})")
    axes[2].plot(time, abnormal)
    axes[2].set_title(f"First abnormal beat (r={abnormal_score:.3f})")
    for ax in axes:
        ax.set_xlabel("Time within beat (s)")
    axes[0].set_ylabel("Amplitude")
    fig.suptitle("Template matching: healthy versus abnormal morphology")
    fig.tight_layout()
    fig.savefig(_prepare_output(output_path), dpi=180)
    plt.close(fig)
