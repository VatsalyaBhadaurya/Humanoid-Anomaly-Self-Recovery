"""CLI: calibrate mode-stratified anomaly thresholds (BLUEPRINT §8.6, §9)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sar.models.threshold import main  # noqa: E402

if __name__ == "__main__":
    main()
