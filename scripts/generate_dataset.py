"""CLI: generate the synthetic semi-humanoid CAN dataset (BLUEPRINT §3-4)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sar.generator.dataset import generate_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--n-healthy-train", type=int, default=24)
    parser.add_argument("--n-healthy-val", type=int, default=10)
    parser.add_argument("--n-healthy-test", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    manifest = generate_dataset(
        args.out_dir,
        n_healthy_train=args.n_healthy_train,
        n_healthy_val=args.n_healthy_val,
        n_healthy_test=args.n_healthy_test,
        seed=args.seed,
    )
    print(manifest["split"].value_counts())
    print(f"Wrote {len(manifest)} scenarios to {args.out_dir}")


if __name__ == "__main__":
    main()
