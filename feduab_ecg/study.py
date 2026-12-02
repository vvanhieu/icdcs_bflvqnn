"""Complete a matched seed study and an exploratory signed R-sample ablation."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from .config import Config
from .data import EXTERNAL_DATASETS, feature_names, record_names, sha256_file
from .experiment import run, write_csv, write_json
from .external import validate_saved_run


SEEDS = (42, 43, 44, 45, 46)
COHORTS = ("mitdb", *EXTERNAL_DATASETS)
METRICS = ("average_precision", "negative_log_likelihood", "brier", "ece", "precision", "sensitivity", "specificity")


@dataclass(frozen=True)
class Reference:
    run_dir: Path
    external_dir: Path
    config: Config
    paths: dict[str, Path]
    inventories: dict[str, dict]
    observation_hash: str
    transform: dict


@dataclass(frozen=True)
class SavedRun:
    run_dir: Path
    external_dir: Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def completed(path: Path) -> bool:
    try:
        return read_json(path / "status.json")["state"] == "completed"
    except (OSError, ValueError, KeyError):
        return False


def inventory(path: Path) -> dict:
    return read_json(path / "dataset.json")["inventory"]


def external_runs(run_dir: Path):
    """Yield completed two-cohort evaluations bound to this run's saved configuration."""
    for path in sorted((run_dir / "external").glob("*")):
        if not completed(path):
            continue
        try:
            protocol = read_json(path / "protocol.json")
            if (set(protocol["cohorts"]) == set(EXTERNAL_DATASETS)
                    and protocol["training_config_sha256"] == sha256_file(run_dir / "config.json")
                    and protocol["transform_sha256"] == sha256_file(run_dir / "transform.json")):
                yield path
        except (OSError, ValueError, KeyError):
            continue


def load_reference(run_dir: Path, external_dir: Path | None) -> Reference:
    run_dir = run_dir.resolve()
    if not completed(run_dir):
        raise ValueError(f"Choose a completed MIT-BIH baseline run. Checked {run_dir}.")
    config = Config.load(run_dir / "config.json")
    if config.dataset != "mitdb" or config.drop_r_sample or config.seed != 42:
        raise ValueError("The reference must be the original seed-42 MIT-BIH run with all features.")
    evaluations = list(external_runs(run_dir))
    external_dir = external_dir.resolve() if external_dir else next(iter(evaluations), None)
    if external_dir not in evaluations:
        raise ValueError("The reference needs a completed two-cohort external evaluation with its original config and transform.")
    protocol = read_json(external_dir / "protocol.json")
    paths = {"mitdb": Path(config.data_dir).resolve()}
    paths.update({name: Path(protocol["cohorts"][name]).resolve() for name in EXTERNAL_DATASETS})
    recorded = {"mitdb": inventory(run_dir)}
    recorded.update({name: inventory(external_dir / name) for name in EXTERNAL_DATASETS})
    transform = read_json(run_dir / "transform.json")
    if tuple(transform["feature_names"]) != feature_names(config) or transform["fitted_on_split"] != "train":
        raise ValueError("The reference transform must contain the original 14 features.")
    return Reference(run_dir, external_dir, config, paths, recorded,
                     sha256_file(run_dir / "observation_splits.csv"), transform)


def verify_input_files(reference: Reference) -> None:
    for cohort, root in reference.paths.items():
        recorded = reference.inventories[cohort]
        if set(record_names(root, cohort)) != set(recorded):
            raise ValueError(f"The {cohort} record list differs from the reference run.")
        for record in recorded.values():
            for name, expected_hash in record["files_sha256"].items():
                path = root / name
                if sha256_file(path) != expected_hash:
                    raise ValueError(f"The file {path} differs from the reference run.")


def matching_training(run_dir: Path, config: Config, reference: Reference) -> bool:
    try:
        saved = Config.load(run_dir / "config.json")
        if replace(saved, data_dir=config.data_dir) != config:
            return False
        transform = read_json(run_dir / "transform.json")
        return (
            tuple(transform["feature_names"]) == feature_names(config)
            and transform["fitted_on_split"] == "train"
            and transform["fitted_observations"] == reference.transform["fitted_observations"]
            and (config.drop_r_sample or transform == reference.transform)
            and sha256_file(run_dir / "observation_splits.csv") == reference.observation_hash
            and inventory(run_dir) == reference.inventories["mitdb"]
        )
    except (OSError, ValueError, KeyError):
        return False


def same_external_inventories(path: Path, reference: Reference) -> bool:
    return all(inventory(path / cohort) == reference.inventories[cohort] for cohort in EXTERNAL_DATASETS)


def matching_evaluation(run_dir: Path, reference: Reference) -> Path | None:
    for path in external_runs(run_dir):
        try:
            if same_external_inventories(path, reference):
                return path
        except (OSError, ValueError, KeyError):
            continue
    return None


def find_or_run(candidates: list[Path], config: Config, reference: Reference, output: Path) -> SavedRun:
    if config.seed == 42 and not config.drop_r_sample:
        print(f"Reusing supplied seed-42 baseline from {reference.run_dir}", flush=True)
        return SavedRun(reference.run_dir, reference.external_dir)
    training = None
    for path in candidates:
        if not matching_training(path, config, reference):
            continue
        evaluation = matching_evaluation(path, reference)
        if evaluation is not None:
            print(f"Reusing seed {config.seed} from {path}", flush=True)
            return SavedRun(path, evaluation)
        if training is None:
            training = path

    if training is None:
        print(f"Training seed {config.seed}", flush=True)
        training = run(config, output / f"seed-{config.seed}")
        if not matching_training(training, config, reference):
            raise ValueError(f"The new run at {training} differs from the reference split, features, or recordings.")
    else:
        print(f"Reusing seed {config.seed} training from {training} for external evaluation", flush=True)
    evaluation = validate_saved_run(training, {name: reference.paths[name] for name in EXTERNAL_DATASETS})
    if not same_external_inventories(evaluation, reference):
        raise ValueError(f"The external evaluation at {evaluation} differs from the reference recordings.")
    return SavedRun(training, evaluation)


def collect_metrics(saved: SavedRun, config: Config) -> list[dict]:
    rows = []
    for cohort in COHORTS:
        directory, split = (saved.run_dir, "test") if cohort == "mitdb" else (saved.external_dir / cohort, "external")
        for method in config.methods:
            metrics = read_json(directory / method / "metrics.json")[split]
            rows.append({
                "seed": config.seed, "dataset": cohort, "method": method,
                **{name: metrics[name] for name in ("observations", "positives", "threshold", *METRICS)},
                "training_run": str(saved.run_dir), "external_run": str(saved.external_dir),
            })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["method"]].append(row)
    summary = []
    for (dataset, method), group in sorted(grouped.items()):
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            summary.append({
                "dataset": dataset, "method": method, "metric": metric, "n_seeds": len(values),
                "mean": mean(values) if values else None, "sample_sd": stdev(values) if len(values) > 1 else None,
            })
    return summary


def metric_difference(left: dict, right: dict, label: str) -> dict:
    if any(left[name] != right[name] for name in ("seed", "dataset", "observations", "positives", "threshold")):
        raise ValueError(f"Cannot pair results with different evaluation data or thresholds for {label}.")
    return {
        "dataset": left["dataset"], "method": label,
        **{name: left[name] - right[name] if left[name] is not None and right[name] is not None else None
           for name in METRICS},
    }


def save_reports(output: Path, rows: list[dict], differences: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    # Keep each report readable if another process interrupts the write.
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        for name, contents in (
            ("per_seed.csv", rows), ("summary.csv", summarize(rows)),
            ("paired_differences.csv", summarize(differences)),
        ):
            if contents:
                write_csv(staging / name, contents)
                (staging / name).replace(output / name)
    print(f"Summary saved to {output / 'summary.csv'}", flush=True)


def study(reference: Reference, results: Path, output: Path, seeds: tuple[int, ...], baseline_only: bool) -> None:
    verify_input_files(reference)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", {
        "reference_run": str(reference.run_dir), "reference_external": str(reference.external_dir),
        "seeds": seeds, "feature_removed": "r_sample_mv",
        "ablation_scope": "Exploratory. Motivated by inspection of SVDB results and applied to all cohorts.",
    })
    candidates = {
        path.parent.resolve()
        for root in (results, output)
        for path in root.rglob("config.json")
        if path.parent.parent.name == "mitdb" and completed(path.parent)
    }
    candidates = sorted(candidates, key=lambda path: (path.name, str(path)))
    baseline, ablation = [], []
    schedules = {}
    for dropped, phase, rows in ((False, "baseline", baseline), (True, "ablation", ablation)):
        if dropped and baseline_only:
            break
        print(f"Running {phase} phase", flush=True)
        for seed in seeds:
            config = replace(reference.config, data_dir=str(reference.paths["mitdb"]), seed=seed, drop_r_sample=dropped)
            saved = find_or_run(candidates, config, reference, output / phase)
            schedule = read_json(saved.run_dir / "clients.json")["schedule"]
            if dropped and schedule != schedules[seed]:
                raise ValueError(f"The ablation client schedule differs for seed {seed}.")
            schedules[seed] = schedule
            rows.extend(collect_metrics(saved, config))

        reference_rows = {(row["seed"], row["dataset"], row["method"]): row for row in baseline}
        if dropped:
            differences = [metric_difference(
                row, reference_rows[row["seed"], row["dataset"], row["method"]], row["method"],
            ) for row in ablation]
        else:
            differences = [
                metric_difference(row, reference_rows[row["seed"], row["dataset"], other], f"feduab_minus_{other}")
                for row in baseline if row["method"] == "feduab"
                for other in ("fedavg", "random_forest") if other in reference.config.methods
            ]
        save_reports(output / phase, rows, differences)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path, help="Completed seed-42 MIT-BIH baseline directory.")
    parser.add_argument("--reference-external", type=Path, help="Use a specific completed external evaluation of the reference.")
    parser.add_argument("--results-dir", type=Path, help="Search here for completed seeds. Defaults to the reference results root.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to r-sample-study under the results root.")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="Training seeds. Defaults to 42 through 46.")
    parser.add_argument("--baseline-only", action="store_true", help="Complete and summarize the baseline phase.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Supply distinct, valid training seeds.")
    try:
        reference = load_reference(args.reference_run, args.reference_external)
        results = (args.results_dir or reference.run_dir.parent.parent).resolve()
        output = (args.output_dir or results / "r-sample-study").resolve()
        study(reference, results, output, tuple(args.seeds), args.baseline_only)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Study failed: {error}\n")


if __name__ == "__main__":
    main()
