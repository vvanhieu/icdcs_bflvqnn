"""Train ECG baselines and validate saved MIT-BIH models on external cohorts."""

import argparse
from dataclasses import replace
from pathlib import Path

from .config import Config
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
    args = parser.parse_args()
    overrides = {dataset: path for dataset in OFFICIAL_DATASETS
                 if (path := getattr(args, f"{dataset}_dir")) is not None}
    external = tuple(args.external or (EXTERNAL_DATASETS if args.validate_run or args.check_data else ()))
    if len(external) != len(set(external)):
        parser.error("Choose each external dataset once.")
    allowed_overrides = set(external) if args.validate_run else {"mitdb", *external}
    if unused := overrides.keys() - allowed_overrides:
        parser.error(f"Folder overrides must name selected datasets. Unused {', '.join(sorted(unused))}.")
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
        if (args.data_root or external or overrides) and config.dataset != "mitdb":
            raise ValueError("Dataset folder options and --external with --config require dataset=mitdb.")
        paths = {}
        if config.dataset == "mitdb":
            configured = Path(config.data_dir).expanduser()
            data_root = args.data_root or configured.parent
            explicit_mitdb = overrides.get("mitdb")
            if explicit_mitdb is None and args.data_root is None and configured.name != DATASET_DIRECTORIES["mitdb"]:
                explicit_mitdb = configured
            primary = resolve_dataset_folder(data_root, "mitdb", explicit_mitdb)
            config = replace(config, data_dir=str(primary))
            paths = cohort_paths(data_root, external, overrides) if external else {}
        run_dir = run(config, args.output_dir.resolve())
        print(f"Comparison saved to {run_dir / 'comparison.csv'}", flush=True)
        if paths:
            external_run = validate_saved_run(run_dir, paths)
            print(f"External comparison saved to {external_run / 'comparison.csv'}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Experiment failed: {error}\n")


if __name__ == "__main__":
    main()
