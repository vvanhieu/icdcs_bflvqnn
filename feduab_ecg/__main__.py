"""Run shared ECG experiments from a JSON configuration."""

import argparse
from pathlib import Path

from .config import Config
from .experiment import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to the JSON experiment configuration.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Root for unique comparison runs.")
    args = parser.parse_args()
    try:
        config = Config.load(args.config)
        run_dir = run(config, args.output_dir.resolve())
    except (OSError, ValueError) as error:
        parser.exit(2, f"Experiment failed: {error}\n")
    print(f"Comparison saved to {run_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
