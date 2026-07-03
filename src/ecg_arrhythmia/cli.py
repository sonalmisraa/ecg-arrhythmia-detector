"""Command-line interface for ECG arrhythmia-onset analysis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .detector import detect_onset
from .visualization import (
    plot_correlations,
    plot_signal_with_onset,
    plot_spectrogram,
    plot_template_comparison,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect the first abnormal ECG beat using template correlation."
    )
    parser.add_argument("--ecg", type=Path, required=True, help="Path to a 1D ECG .npy file")
    parser.add_argument("--template", type=Path, required=True, help="Path to a 1D template .npy file")
    parser.add_argument("--sampling-rate", type=float, default=250.0, help="Sampling rate in Hz")
    parser.add_argument("--threshold", type=float, default=0.5, help="Strict correlation threshold")
    parser.add_argument("--step", type=int, default=None, help="Stride in samples; defaults to template length")
    parser.add_argument("--no-demean", action="store_true", help="Disable baseline centering before correlation")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for plots and files")
    parser.add_argument("--nperseg", type=int, default=800, help="Spectrogram window length")
    parser.add_argument("--noverlap", type=int, default=700, help="Spectrogram overlap")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ecg = np.load(args.ecg).astype(float).reshape(-1)
    template = np.load(args.template).astype(float).reshape(-1)
    demean = not args.no_demean

    result = detect_onset(
        ecg,
        template,
        sampling_rate=args.sampling_rate,
        threshold=args.threshold,
        step=args.step,
        demean=demean,
    )

    output_dir = args.output_dir
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_signal_with_onset(ecg, result, figures_dir / "signal_overview.png")
    plot_correlations(result, figures_dir / "correlation_scores.png")
    plot_spectrogram(
        ecg,
        result,
        figures_dir / "spectrogram.png",
        nperseg=args.nperseg,
        noverlap=args.noverlap,
    )
    plot_template_comparison(
        ecg,
        template,
        result,
        figures_dir / "template_comparison.png",
        demean=demean,
    )

    with (output_dir / "beat_correlations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["beat_start_sample", "beat_start_seconds", "correlation", "below_threshold"])
        for start, score in zip(result.beat_starts, result.scores):
            writer.writerow(
                [
                    int(start),
                    float(start / result.sampling_rate),
                    float(score),
                    bool(score < result.threshold),
                ]
            )

    healthy_scores = result.scores[result.beat_starts < max(result.onset_index, 0)]
    summary = {
        "signal_samples": int(ecg.size),
        "template_samples": int(template.size),
        "sampling_rate_hz": result.sampling_rate,
        "threshold": result.threshold,
        "demean_before_correlation": demean,
        "onset_sample": result.onset_index,
        "onset_time_seconds": result.onset_time_seconds,
        "healthy_mean_correlation": (
            float(healthy_scores.mean()) if healthy_scores.size else None
        ),
        "healthy_min_correlation": (
            float(healthy_scores.min()) if healthy_scores.size else None
        ),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if result.onset_time_seconds is None:
        print("No threshold breach detected.")
    else:
        onset_position = int(np.where(result.beat_starts == result.onset_index)[0][0])
        print(f"Detected onset sample: {result.onset_index}")
        print(f"Detected onset time:   {result.onset_time_seconds:.2f} s")
        print(f"Correlation at onset:  {result.scores[onset_position]:.4f}")
    print(f"Outputs written to:    {output_dir.resolve()}")


if __name__ == "__main__":
    main()
