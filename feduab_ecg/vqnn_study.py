"""Compare Dense-Angle VQNNs and classical controls on the saved FedUAB benchmark."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from .config import ANGLE_MAPPINGS, BAYESIAN, Config, VQNN_BACKENDS, VQNN_PROFILES
from .data import EXTERNAL_DATASETS
from .experiment import COMPARISON_METRICS, create_run_directory, run, write_csv, write_json
from .external import validate_saved_run
from .reference import REFERENCE_FILE, capture
from .study import load_reference, read_json, verify_input_files
from .uncertainty import analyze_predictions


METHODS = ("fedavg", "fedavg_vqnn", "feduab", "feduab_vqnn")
CENTRAL_METHODS = ("mlp", "vqnn")
MATCHED_METHODS = ("vqnn", "fedavg_vqnn")
STUDY_METRICS = (*COMPARISON_METRICS, "accuracy")


def save_scores(output: Path, rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["method"]].append(row)
    summary = []
    for (dataset, method), group in groups.items():
        for metric in STUDY_METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            summary.append({
                "dataset": dataset, "method": method, "metric": metric, "n_seeds": len(values),
                "mean": mean(values) if values else None, "sample_sd": stdev(values) if len(values) > 1 else None,
            })
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "summary.csv", summary)


def print_comparison(path: Path) -> None:
    print("\nSeed  Dataset    Split       Method           Best step   Accuracy   Balanced acc.   AP")
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            accuracy, balanced, ap = (
                f"{float(row[metric]):.4f}" if row[metric] else "n/a"
                for metric in ("accuracy", "balanced_accuracy", "average_precision")
            )
            print(f"{row['seed']:>4}  {row['dataset']:<9}  {row['evaluation_split']:<10}  {row['method']:<15}"
                  f"  {row['best_step']:>9}   {accuracy:>8}   {balanced:>13}   {ap:>6}")


def run_study(study_dir: Path, profile: str, requested_seeds: list[int] | None, smoke: bool,
              external: bool, output_root: Path | None, *, rounds: int | None = None,
              validation_only: bool = False, central_epochs: int | None = None,
              matched_passes: int | None = None, angle_mapping: str = "pi_times_tanh",
              backend: str = "torch_statevector") -> Path:
    if rounds is not None and rounds < 1:
        raise ValueError("Choose at least one federated round.")
    if central_epochs is not None and (central_epochs < 1 or rounds is not None):
        raise ValueError("Choose a positive number of centralized epochs or a federated round budget.")
    matched = matched_passes is not None
    if matched and (matched_passes < 1 or rounds is not None or central_epochs is not None):
        raise ValueError("Choose a positive budget for the pooled versus full-participation comparison.")
    validation_only = validation_only or matched
    if validation_only and external:
        raise ValueError("Choose validation-only scoring or external scoring for this run.")
    reference = capture(study_dir)
    saved_reference = study_dir / REFERENCE_FILE
    if saved_reference.exists() and read_json(saved_reference) != reference:
        raise ValueError("The saved classical reference differs from the current study artifacts.")
    available = reference["training_seeds"]
    seeds = requested_seeds or (available[:1] if smoke else available)
    if len(set(seeds)) != len(seeds) or set(seeds) - set(available):
        raise ValueError("Choose distinct training seeds from the saved classical reference.")
    archived_configs = {seed: Config.load(Path(reference["runs"][str(seed)]["config"]["path"])) for seed in seeds}
    if rounds is not None and any(rounds > config.rounds for config in archived_configs.values()):
        raise ValueError("The round budget exceeds the saved client schedule for at least one requested seed.")
    paths = {dataset: Path(reference["datasets"][dataset]["data_dir"]) for dataset in EXTERNAL_DATASETS}
    if external:
        protocol = read_json(study_dir / "protocol.json")
        verify_input_files(load_reference(Path(protocol["reference_run"]), Path(protocol["reference_external"])))

    evaluation_split = "validation" if validation_only else "test"
    centralized = central_epochs is not None
    methods = CENTRAL_METHODS if centralized else METHODS
    phase = "validation" if validation_only else ("smoke" if smoke else "full")
    if matched:
        phase = "matched-validation"
        methods = MATCHED_METHODS
    elif centralized:
        phase = f"centralized-{phase}"
    root = output_root or study_dir / "vqnn" / profile / phase
    output = create_run_directory(root)
    write_json(output / REFERENCE_FILE, reference)
    write_json(output / "protocol.json", {
        "profile": profile, "methods": list(methods), "training_seeds": seeds, "smoke": smoke,
        "evaluation_split": evaluation_split, "rounds_override": rounds, "central_epochs_override": central_epochs,
        "matched_passes": matched_passes, "angle_mapping": angle_mapping, "vqnn_backend": backend,
        "external": list(paths) if external else [],
        "checkpoint_selection": "MIT-BIH validation average precision",
        "threshold_selection": "MIT-BIH validation balanced accuracy on a 201-point grid",
    })
    print(f"VQNN study directory {output}", flush=True)
    runs, rows, detection, risk_coverage, curve = [], [], [], [], []
    for seed in seeds:
        archived = archived_configs[seed]
        config = replace(
            archived, data_dir=reference["datasets"]["mitdb"]["data_dir"], methods=methods,
            vqnn_profile=profile, vqnn_reupload=True, vqnn_angle_mapping=angle_mapping, vqnn_backend=backend,
            optimizer="adamw", learning_rate=0.001,
            weight_decay=0.0001, gradient_clip_norm=1.0, threshold_selection="balanced_accuracy",
        )
        if smoke:
            config = replace(config, rounds=1, local_epochs=1, train_mc_samples=1, eval_mc_samples=4)
        if rounds is not None:
            config = replace(config, rounds=rounds)
        if matched:
            config = replace(config, rounds=matched_passes, central_epochs=matched_passes, local_epochs=1)
            budget = f"{matched_passes} training passes per method"
        elif centralized:
            config = replace(config, central_epochs=central_epochs)
            budget = f"{central_epochs} centralized epochs"
        else:
            units = "round" if config.rounds == 1 else "rounds"
            budget = (f"{config.rounds} {units}, {config.local_epochs} local epochs per round, "
                      f"{config.train_mc_samples} training and {config.eval_mc_samples} evaluation draws for Bayesian models")
        print(f"Training {profile} and matched controls for seed {seed}, {budget}", flush=True)
        training = run(config, output, reference=reference, evaluation_split=evaluation_split,
                       full_participation=matched)
        evaluation = validate_saved_run(training, paths) if external else None
        runs.append({"seed": seed, "training_run": str(training), "external_run": str(evaluation) if evaluation else ""})
        cohorts = {"mitdb": (training, evaluation_split)}
        if evaluation is not None:
            cohorts.update({dataset: (evaluation / dataset, "external") for dataset in paths})
        if validation_only:
            validation = read_json(training / "splits.json")["validation"]
            prevalence = validation["positives"] / validation["observations"]
            print(f"Validation constant-score AP {prevalence:.4f} ({validation['positives']}/{validation['observations']} abnormal)",
                  flush=True)
        for method in methods:
            if validation_only:
                seen, updates = 0, 0
                with (training / method / "history.csv").open(newline="", encoding="utf-8") as stream:
                    for row in csv.DictReader(stream):
                        if matched:
                            seen += int(row["training_observations"])
                            updates += int(row["optimizer_steps"])
                            row["cumulative_training_observations"] = seen
                            row["cumulative_optimizer_steps"] = updates
                        curve.append({"seed": seed, "method": method, "constant_score_ap": prevalence, **row})
            for dataset, (folder, split) in cohorts.items():
                context = {"seed": seed, "dataset": dataset, "method": method}
                saved_metrics = read_json(folder / method / "metrics.json")
                metrics = saved_metrics[split]
                training_metrics = saved_metrics.get("train", {})
                training_summary = ({"train_average_precision": training_metrics["average_precision"],
                                     "train_auroc": training_metrics["auroc"]} if training_metrics else {})
                rows.append({**context,
                             **{key: metrics[key] for key in ("observations", "threshold", *COMPARISON_METRICS)},
                             **training_summary, "accuracy": metrics["accuracy"], "evaluation_split": split,
                             "best_step": saved_metrics.get("best_step", saved_metrics.get("mitdb_best_step"))})
                if method in BAYESIAN:
                    _, scores, points = analyze_predictions(folder / method, split)
                    detection.extend({**context, **row} for row in scores)
                    risk_coverage.extend({**context, **row} for row in points)
        write_csv(output / "runs.csv", runs)
        save_scores(output, rows)
        write_csv(output / "error_detection.csv", detection)
        write_csv(output / "risk_coverage.csv", risk_coverage)
        if validation_only:
            columns = dict.fromkeys(key for row in curve for key in row)
            write_csv(output / "validation_curve.csv", ({key: row.get(key) for key in columns} for row in curve))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=VQNN_PROFILES, default="q6-l4")
    parser.add_argument("--angle-mapping", choices=ANGLE_MAPPINGS, default="pi_times_tanh")
    parser.add_argument("--backend", choices=VQNN_BACKENDS, default="torch_statevector",
                        help="Use qiskit_aer with the qiskit extra to execute circuits in Aer.")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true", help="Use a short budget on the saved MIT-BIH split.")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--rounds", type=int, help="Override the round budget using a prefix of the saved schedule.")
    budget.add_argument("--central-epochs", type=int, help="Compare a pooled-data MLP and VQNN for this many epochs.")
    budget.add_argument("--matched-passes", type=int,
                        help="Compare pooled VQNN and all-client FedAvg-VQNN for this many passes, using validation.")
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--external", action="store_true", help="Score SVDB and INCART from the saved reference.")
    scoring.add_argument("--validation-only", action="store_true", help="Score MIT-BIH validation and save the learning curve.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        output = run_study(args.study_dir.resolve(), args.profile, args.seeds, args.smoke,
                           args.external, args.output_dir.resolve() if args.output_dir else None,
                           rounds=args.rounds, validation_only=args.validation_only, central_epochs=args.central_epochs,
                           matched_passes=args.matched_passes, angle_mapping=args.angle_mapping, backend=args.backend)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"VQNN study failed. {error}\n")
    print_comparison(output / "per_seed.csv")
    print(f"Per-seed comparison saved to {output / 'per_seed.csv'}")
    print(f"VQNN summary saved to {output / 'summary.csv'}")
    if args.validation_only or args.matched_passes is not None:
        print(f"Validation curve saved to {output / 'validation_curve.csv'}")


if __name__ == "__main__":
    main()
