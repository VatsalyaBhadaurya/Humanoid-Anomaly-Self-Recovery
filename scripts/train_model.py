"""CLI: train the Dense Autoencoder on healthy windows (BLUEPRINT §8)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sar.models.train import main  # noqa: E402

if __name__ == "__main__":
    main()
