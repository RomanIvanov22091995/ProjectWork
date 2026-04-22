from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "eda.py",
    "regression_ic50.py",
    "regression_cc50.py",
    "regression_si.py",
    "classification_ic50_median.py",
    "classification_cc50_median.py",
    "classification_si_median.py",
    "classification_si_gt8.py",
    "build_final_report.py",
]


def main() -> None:
    base = Path(__file__).resolve().parent
    for script in SCRIPTS:
        print(f"\n=== RUN {script} ===")
        subprocess.run([sys.executable, str(base / script)], check=True)


if __name__ == "__main__":
    main()
