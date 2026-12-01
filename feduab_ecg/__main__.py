"""Train ECG baselines and validate saved MIT-BIH models on external cohorts."""

import argparse
from dataclasses import replace
from pathlib import Path

from .config import Config
from .data import DATASET_DIRECTORIES, EXTERNAL_DATASETS
from .experiment import run
from .external import cohort_paths, validate_saved_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="JSON configuration for training.")
    mode.add_argument("--validate-run", type=Path, help="Completed MIT-BIH run directory to validate.")
    parser.add_argument("--data-root", type=Path, help="Parent directory containing the extracted PhysioNet folders.")
    parser.add_argument("--external", nargs="+", choices=EXTERNAL_DATASETS,
                        help="External cohorts to evaluate. With --validate-run the default is both.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Root for training results.")
    args = parser.parse_args()
    try:
        if args.validate_run:
            paths = cohort_paths(args.data_root or Path("data"), tuple(args.external or EXTERNAL_DATASETS))
            external_run = validate_saved_run(args.validate_run, paths)
            print(f"External comparison saved to {external_run / 'comparison.csv'}")
            return

        config = Config.load(args.config)
        if (args.data_root or args.external) and config.dataset != "mitdb":
            raise ValueError("--data-root and --external with --config require dataset=mitdb.")
        if args.data_root:
            config = replace(config, data_dir=str(args.data_root / DATASET_DIRECTORIES["mitdb"]))
        paths = cohort_paths(Path(config.data_dir).parent, tuple(args.external)) if args.external else {}
        run_dir = run(config, args.output_dir.resolve())
        print(f"Comparison saved to {run_dir / 'comparison.csv'}", flush=True)
        if paths:
            external_run = validate_saved_run(run_dir, paths)
            print(f"External comparison saved to {external_run / 'comparison.csv'}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Experiment failed: {error}\n")


if __name__ == "__main__":
    main()
