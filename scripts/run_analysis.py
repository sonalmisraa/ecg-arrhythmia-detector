"""Run the detector on the repository's ECG sample."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    command = [
        sys.executable,
        "-m",
        "ecg_arrhythmia.cli",
        "--ecg",
        str(ROOT / "data" / "patient_ecg.npy"),
        "--template",
        str(ROOT / "data" / "template.npy"),
        "--sampling-rate",
        "250",
        "--threshold",
        "0.5",
        "--output-dir",
        str(ROOT / "results"),
    ]
    subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
