"""Train ECG baselines and validate saved MIT-BIH models on external cohorts."""

import argparse
from dataclasses import replace
from pathlib import Path

from .config import Config, VQNN_BACKENDS
from .data import DATASET_DIRECTORIES, EXTERNAL_DATASETS, OFFICIAL_DATASETS, RELEASE_RECORD_COUNTS, resolve_dataset_folder
from .experiment import run
from .external import cohort_paths, validate_saved_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="JSON configuration for training.")
    mode.add_argument("--validate-run", type=Path, help="Completed MIT-BIH run directory to validate.")
    mode.add_argument("--check-data", action="store_true", help="Check the dataset folders and required files before training.")
    parser.add_argument("--data-root", type=Path, help="Parent directory containing the extracted PhysioNet folders.")
    for dataset in OFFICIAL_DATASETS:
        parser.add_argument(f"--{dataset}-dir", type=Path, help=f"Exact folder containing the {dataset} WFDB files.")
    parser.add_argument("--external", nargs="+", choices=EXTERNAL_DATASETS,
                        help="External cohorts to include. For --validate-run and --check-data the default is both.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Root for training results.")
    parser.add_argument("--vqnn-backend", choices=VQNN_BACKENDS, help="Select the circuit backend for a training config.")
    args = parser.parse_args()
    overrides = {dataset: path for dataset in OFFICIAL_DATASETS
                 if (path := getattr(args, f"{dataset}_dir")) is not None}
    external = tuple(args.external or (EXTERNAL_DATASETS if args.validate_run or args.check_data else ()))
    if len(external) != len(set(external)):
        parser.error("Choose each external dataset once.")
    allowed_overrides = (set(external) if args.validate_run else
                         {"mitdb", *external} if args.check_data else set(OFFICIAL_DATASETS))
    if unused := overrides.keys() - allowed_overrides:
        parser.error(f"Folder overrides must name selected datasets. Unused {', '.join(sorted(unused))}.")
    if args.vqnn_backend and args.config is None:
        parser.error("--vqnn-backend requires --config.")
    try:
        if args.check_data:
            failures = []
            for dataset in ("mitdb", *external):
                try:
                    path = resolve_dataset_folder(args.data_root or Path("data"), dataset, overrides.get(dataset))
                except (OSError, ValueError) as error:
                    failures.append(f"{dataset} {error}")
                else:
                    print(f"{dataset} OK ({RELEASE_RECORD_COUNTS[dataset]} records) {path}", flush=True)
            if failures:
                parser.exit(2, "\n".join(failures) + "\n")
            return

        if args.validate_run:
            paths = cohort_paths(args.data_root or Path("data"), external, overrides)
            external_run = validate_saved_run(args.validate_run, paths)
            print(f"External comparison saved to {external_run / 'comparison.csv'}")
            return

        config = Config.load(args.config)
        if args.vqnn_backend:
            config = replace(config, vqnn_backend=args.vqnn_backend)
        if external and config.dataset != "mitdb":
            raise ValueError("Whole-cohort external scoring with --config requires dataset=mitdb.")
        selected = {config.dataset, *external}
        if overrides.keys() - selected:
            raise ValueError("Dataset folder overrides must name selected cohorts.")
        if args.data_root and config.dataset not in (*OFFICIAL_DATASETS, "combined"):
            raise ValueError("--data-root requires a PhysioNet single-cohort or combined configuration.")
        paths = {}
        if config.dataset in OFFICIAL_DATASETS:
            dataset = config.dataset
            configured = Path(config.data_dir).expanduser()
            data_root = args.data_root or configured.parent
            exact = overrides.get(dataset)
            if exact is None and args.data_root is None and configured.name != DATASET_DIRECTORIES[dataset]:
                exact = configured
            primary = resolve_dataset_folder(data_root, dataset, exact)
            config = replace(config, data_dir=str(primary))
            paths = cohort_paths(data_root, external, overrides) if external else {}
        elif config.dataset == "combined" and args.data_root:
            config = replace(config, data_dir=str(args.data_root.resolve()))
        run_dir = run(config, args.output_dir.resolve())
        print(f"Comparison saved to {run_dir / 'comparison.csv'}", flush=True)
        if paths:
            external_run = validate_saved_run(run_dir, paths)
            print(f"External comparison saved to {external_run / 'comparison.csv'}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Experiment failed: {error}\n")


if __name__ == "__main__":
    main()
