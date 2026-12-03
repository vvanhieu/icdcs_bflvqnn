"""Compare Dense-Angle VQNNs and classical controls on the saved FedUAB benchmark."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from .config import BAYESIAN, Config, VQNN_PROFILES
from .data import EXTERNAL_DATASETS
from .experiment import COMPARISON_METRICS, create_run_directory, run, write_csv, write_json
from .external import validate_saved_run
from .reference import REFERENCE_FILE, capture
from .study import load_reference, read_json, verify_input_files
from .uncertainty import analyze_predictions


METHODS = ("fedavg", "fedavg_vqnn", "feduab", "feduab_vqnn")


def save_scores(output: Path, rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["method"]].append(row)
    summary = []
    for (dataset, method), group in groups.items():
        for metric in COMPARISON_METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            summary.append({
                "dataset": dataset, "method": method, "metric": metric, "n_seeds": len(values),
                "mean": mean(values) if values else None, "sample_sd": stdev(values) if len(values) > 1 else None,
            })
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "summary.csv", summary)


def run_study(study_dir: Path, profile: str, requested_seeds: list[int] | None, smoke: bool,
              external: bool, output_root: Path | None) -> Path:
    reference = capture(study_dir)
    saved_reference = study_dir / REFERENCE_FILE
    if saved_reference.exists() and read_json(saved_reference) != reference:
        raise ValueError("The saved classical reference differs from the current study artifacts.")
    available = reference["training_seeds"]
    seeds = requested_seeds or (available[:1] if smoke else available)
    if len(set(seeds)) != len(seeds) or set(seeds) - set(available):
        raise ValueError("Choose distinct training seeds from the saved classical reference.")
    paths = {dataset: Path(reference["datasets"][dataset]["data_dir"]) for dataset in EXTERNAL_DATASETS}
    if external:
        protocol = read_json(study_dir / "protocol.json")
        verify_input_files(load_reference(Path(protocol["reference_run"]), Path(protocol["reference_external"])))

    root = output_root or study_dir / "vqnn" / profile / ("smoke" if smoke else "full")
    output = create_run_directory(root)
    write_json(output / REFERENCE_FILE, reference)
    write_json(output / "protocol.json", {
        "profile": profile, "methods": list(METHODS), "training_seeds": seeds, "smoke": smoke,
        "external": list(paths) if external else [],
        "checkpoint_selection": "MIT-BIH validation average precision",
        "threshold_selection": "MIT-BIH validation balanced accuracy on a 201-point grid",
    })
    print(f"VQNN study directory {output}", flush=True)
    runs, rows, detection, risk_coverage = [], [], [], []
    for seed in seeds:
        archived = Config.load(Path(reference["runs"][str(seed)]["config"]["path"]))
        config = replace(
            archived, data_dir=reference["datasets"]["mitdb"]["data_dir"], methods=METHODS,
            vqnn_profile=profile, vqnn_reupload=True, optimizer="adamw", learning_rate=0.001,
            weight_decay=0.0001, gradient_clip_norm=1.0, threshold_selection="balanced_accuracy",
        )
        if smoke:
            config = replace(config, rounds=1, local_epochs=1, train_mc_samples=1, eval_mc_samples=4)
        print(f"Training {profile} and matched controls for seed {seed}", flush=True)
        training = run(config, output, reference=reference)
        evaluation = validate_saved_run(training, paths) if external else None
        runs.append({"seed": seed, "training_run": str(training), "external_run": str(evaluation) if evaluation else ""})
        cohorts = {"mitdb": (training, "test")}
        if evaluation is not None:
            cohorts.update({dataset: (evaluation / dataset, "external") for dataset in paths})
        for method in METHODS:
            for dataset, (folder, split) in cohorts.items():
                context = {"seed": seed, "dataset": dataset, "method": method}
                metrics = read_json(folder / method / "metrics.json")[split]
                rows.append({**context,
                             **{key: metrics[key] for key in ("observations", "threshold", *COMPARISON_METRICS)}})
                if method in BAYESIAN:
                    _, scores, points = analyze_predictions(folder / method, split)
                    detection.extend({**context, **row} for row in scores)
                    risk_coverage.extend({**context, **row} for row in points)
        write_csv(output / "runs.csv", runs)
        save_scores(output, rows)
        write_csv(output / "error_detection.csv", detection)
        write_csv(output / "risk_coverage.csv", risk_coverage)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=VQNN_PROFILES, default="q6-l4")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true", help="Use one round and one local epoch on the saved MIT-BIH split.")
    parser.add_argument("--external", action="store_true", help="Score SVDB and INCART from the saved reference.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        output = run_study(args.study_dir.resolve(), args.profile, args.seeds, args.smoke,
                           args.external, args.output_dir.resolve() if args.output_dir else None)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"VQNN study failed. {error}\n")
    print(f"VQNN comparison saved to {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
