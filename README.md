# ECG Arrhythmia Onset Detection

[![Tests](https://github.com/sonalmisraa/ecg-arrhythmia-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/sonalmisraa/ecg-arrhythmia-detector/actions/workflows/tests.yml)

A compact signal-processing pipeline that detects the first abnormal heartbeat in an ECG recording using a healthy-beat template. The detector uses **beat-wise normalized correlation** for onset localization and a **spectrogram** as an independent time-frequency check.

> Educational prototype only. It is not a medical device and must not be used for clinical diagnosis.

## Key result

For the supplied 20-second ECG recording sampled at 250 Hz, the system detects the first abnormal beat at:

| Quantity | Result |
|---|---:|
| Onset sample | **2400** |
| Onset time | **9.6 s** |
| Healthy-beat correlation | approximately **0.99** |
| First abnormal-beat correlation | approximately **-0.985** |
| Decision threshold | **0.5** |

The sharp transition from correlations near +1 to a strongly negative value indicates an inverted or substantially changed beat morphology.

![Beat-by-beat correlation](results/figures/correlation_scores.png)

![ECG spectrogram](results/figures/spectrogram.png)

## Method

1. Load a 5,000-sample ECG signal and a 200-sample healthy-beat template.
2. Split the signal into non-overlapping 200-sample beats.
3. Remove each segment's mean to reduce sensitivity to baseline offset.
4. Compute normalized correlation with the template.
5. Declare onset at the first beat with correlation below 0.5.
6. Verify the change using the full waveform and a Hann-window spectrogram.

The spectrogram uses an 800-sample window (3.2 seconds) with 700-sample overlap. This gives 0.3125 Hz frequency-bin spacing, making the healthy 1.25 Hz harmonic structure visible while retaining a reasonably smooth time display.

## Repository structure

```text
ecg-arrhythmia-detector/
├── data/                       # ECG and healthy template arrays
├── docs/                       # Original technical report
├── notebooks/                  # Reproducible analysis notebook
├── results/
│   ├── beat_correlations.csv
│   ├── summary.json
│   └── figures/
├── scripts/run_analysis.py     # One-command analysis
├── src/ecg_arrhythmia/
│   ├── detector.py             # Correlation and onset logic
│   ├── visualization.py        # Plots
│   └── cli.py                  # Command-line interface
├── tests/                      # Unit tests
└── .github/workflows/tests.yml # CI across Python versions
```

## Quick start

```bash
git clone https://github.com/sonalmisraa/ecg-arrhythmia-detector.git
cd ecg-arrhythmia-detector

python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/run_analysis.py
python -m pytest
```

The analysis writes plots, a CSV of beat-level scores, and a JSON summary to `results/`.

## Command-line usage

After installation, run:

```bash
ecg-arrhythmia \
  --ecg data/patient_ecg.npy \
  --template data/template.npy \
  --sampling-rate 250 \
  --threshold 0.5 \
  --output-dir results
```

Useful options:

```text
--step N        comparison stride in samples; defaults to template length
--no-demean     reproduce energy normalization without baseline centering
--nperseg N     spectrogram window length
--noverlap N    spectrogram overlap
```

## Design decisions

- **Normalized correlation instead of raw dot product:** reduces sensitivity to beat amplitude.
- **Mean removal before matching:** improves robustness to constant baseline shifts.
- **Beat-wise stride:** keeps the detector simple and interpretable; the returned index is the beginning of the first anomalous beat.
- **Independent spectrogram check:** shows the loss of stable harmonic bands after the detected onset.
- **Threshold sensitivity:** thresholds from 0.3 to 0.7 detect the same onset on the supplied recording, while an excessively high threshold can fire on harmless variation.

## Limitations and next steps

This prototype assumes a fixed beat length and alignment. A production-quality system would first detect R-peaks, align beats dynamically, filter baseline wander and power-line interference, evaluate on multiple patients, and report sensitivity and specificity against expert labels.

## Background

This project was developed from an EE200 Signals, Systems and Networks course exercise at IIT Kanpur and was reorganized into a tested, reusable Python package suitable for independent reproduction.
