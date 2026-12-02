"""Run the classical preprocessing, federation and client stress experiments."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from .config import Config
from .data import EXTERNAL_DATASETS, prepare, read_group_map, record_names
from .experiment import run, write_csv, write_json
from .external import validate_saved_run
from .reference import capture
from .study import COHORTS, completed, external_runs, inventory
from .training import fit_tabular


def preprocessing(base: Config, output: Path, smoke: bool) -> Path:
    budgets = (4, 8, 0) if smoke else (4, 8, 16, 32, 64, 0)
    variants = [base, replace(base, window_mode="fixed")]
    variants.extend(replace(base, window_mode="training", feature_budget=budget) for budget in budgets)
    variants.append(replace(base, window_mode="record"))
    rows = []
    for config in variants:
        print(f"Validation preprocessing {config.window_mode}, feature budget {config.feature_budget or 'full'}", flush=True)
        start = perf_counter()
        observations = prepare(config)
        seconds = perf_counter() - start
        result = fit_tabular("logistic", observations, config).validation
        rows.append({
            "window_mode": config.window_mode, "requested_features": config.feature_budget or "full",
            "selected_features": observations.features.shape[1], "validation_observations": result["observations"],
            "validation_average_precision": result["average_precision"],
            "validation_nll": result["negative_log_likelihood"], "preparation_seconds": seconds,
        })
        label = f"{config.window_mode}-{config.feature_budget or 'full'}"
        directory = output / label
        directory.mkdir(exist_ok=True)
        write_json(directory / "transform.json", observations.transform)
        write_json(directory / "window_scores.json", observations.manifest.get("window_scores", {}))
    primary = [i for i, config in enumerate(variants) if config.window_mode != "record"]
    best = max(primary, key=lambda i: (rows[i]["validation_average_precision"], -rows[i]["selected_features"]))
    write_json(output / "selected_config.json", asdict(variants[best]))
    write_csv(output / "validation.csv", rows)
    return output


def settings(base: Config, reference: dict, output: Path, args) -> list[tuple[str, Config]]:
    if args.stage == "selected-features":
        return [("selected", base)]
    if args.stage == "clients":
        small = min(2, base.clients_per_round - 1)
        if small < 1:
            raise ValueError("Client participation comparison requires a baseline with at least two participants.")
        return [(f"{partition}-{label}", replace(base, client_partition=partition, clients_per_round=count))
                for partition in ("balanced", "quantity_imbalanced")
                for label, count in (("reference-participation", base.clients_per_round), ("lower-participation", small))]

    paths = {cohort: Path(reference["datasets"][cohort]["data_dir"]) for cohort in COHORTS}
    mapping = {"svdb": args.svdb_groups, "incartdb": args.incartdb_groups}
    if not args.record_groups and any(path is None for path in mapping.values()):
        raise ValueError("Provide --svdb-groups and --incartdb-groups, or choose exploratory --record-groups.")
    combined_path = output / "combined-groups.csv"
    links = []
    for cohort in EXTERNAL_DATASETS:
        names = record_names(paths[cohort], cohort)
        groups = read_group_map(mapping[cohort], names) if mapping[cohort] else {name: name for name in names}
        links.extend({"record_id": f"{cohort}:{name}", "group_id": groups[name]} for name in names)
    write_csv(combined_path, links)
    variants = [("mitdb", base)]
    for cohort in EXTERNAL_DATASETS:
        selected = mapping[cohort]
        variants.append((cohort, replace(base, dataset=cohort, data_dir=str(paths[cohort]),
                                        groups_csv=str(selected.resolve()) if selected else None,
                                        record_groups=selected is None)))
    root = args.data_root or paths["mitdb"].parent
    variants.append(("combined", replace(base, dataset="combined", data_dir=str(root.resolve()),
                                         groups_csv=str(combined_path), client_partition="cohort",
                                         record_groups=any(value is None for value in mapping.values()))))
    return variants


def run_matrix(base: Config, reference: dict, output: Path, args) -> Path:
    seeds = reference["training_seeds"][:1] if args.smoke else reference["training_seeds"]
    baseline_methods = ("fedavg", "feduab") if args.smoke else base.methods
    if args.stage == "clients":
        baseline_methods = tuple(method for method in baseline_methods if method in ("fedavg", "fedprox", "feduab"))
    base = replace(base, methods=baseline_methods)
    if args.smoke:
        base = replace(base, rounds=2, local_epochs=1, central_epochs=1, train_mc_samples=1, eval_mc_samples=2)
    cohort_inventories = {
        cohort: inventory(Path(reference["datasets"][cohort]["manifest"]["path"]).parent)
        for cohort in EXTERNAL_DATASETS
    }
    rows = []
    for label, options in settings(base, reference, output, args):
        for seed in seeds:
            config = replace(options, seed=seed)
            folder = output / label
            existing = next((path.parent for path in sorted(folder.glob("*/*/config.json"))
                             if completed(path.parent) and Config.load(path) == config), None)
            original = Path(reference["runs"][str(seed)]["config"]["path"])
            if existing is None and config.dataset == "mitdb" and config == replace(
                Config.load(original), data_dir=config.data_dir,
            ):
                existing = original.parent
            result = existing or run(config, folder)
            evaluation = None
            if args.stage == "selected-features" and config.dataset == "mitdb":
                paths = {cohort: Path(reference["datasets"][cohort]["data_dir"]) for cohort in EXTERNAL_DATASETS}
                evaluation = next((path for path in external_runs(result) if all(
                    inventory(path / cohort) == expected for cohort, expected in cohort_inventories.items()
                )), None) or validate_saved_run(result, paths)
            rows.append({"setting": label, "seed": seed, "training_run": str(result),
                         "comparison": str(result / "comparison.csv"),
                         "external_run": str(evaluation) if evaluation else "", "smoke": args.smoke})
            write_csv(output / "runs.csv", rows)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("preprocessing", "selected-features", "federation", "clients"), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-root", type=Path, help="Parent of the three cohort folders for the combined run.")
    parser.add_argument("--svdb-groups", type=Path)
    parser.add_argument("--incartdb-groups", type=Path)
    parser.add_argument("--record-groups", action="store_true", help="Use exploratory record groups where verified IDs are unavailable.")
    args = parser.parse_args()
    try:
        study = args.study_dir.resolve()
        reference = capture(study)
        base = Config.load(Path(reference["runs"][str(reference["training_seeds"][0])]["config"]["path"]))
        if args.stage == "selected-features":
            profile = "smoke" if args.smoke else "full"
            base = Config.load(study / "classical-studies" / "preprocessing" / profile / "selected_config.json")
        output = (args.output_dir or study / "classical-studies" / args.stage / ("smoke" if args.smoke else "full")).resolve()
        output.mkdir(parents=True, exist_ok=True)
        if args.stage == "preprocessing":
            preprocessing(base, output, args.smoke)
        else:
            run_matrix(base, reference, output, args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Classical study failed. {error}\n")
    print(f"Classical {args.stage} reports saved to {output}")


if __name__ == "__main__":
    main()
