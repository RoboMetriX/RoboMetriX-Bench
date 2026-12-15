"""Run RoboMetricX policy evaluation from a source checkout."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robometricx.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main(PROJECT_ROOT))
