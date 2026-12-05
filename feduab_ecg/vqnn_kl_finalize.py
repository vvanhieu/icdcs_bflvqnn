"""Complete the pending KL confirmation and evaluate saved VQNNs on MIT-BIH test beats."""

import argparse
from dataclasses import replace
from json import JSONDecodeError
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from time import sleep

from .config import Config
from .data import prepare, sha256_file
from .experiment import (
    COMPARISON_METRICS, create_run_directory, environment, save_evaluation, setup_device,
    write_csv, write_json,
)
from .external import load_saved_model
from .reference import capture, file_reference, pinned_json
from .study import read_json
from .training import derive_seed, predict_model
from .vqnn_kl_study import METHOD, confirm_kl, load_selection, scores
from .vqnn_verify import read_rows


CONDITIONS = ("reference", "trial")
METRICS = (*COMPARISON_METRICS, "accuracy", "precision")
COMPLETION_REPORT = "paired_seed_differences.csv"


def confirmation_seed(folder: Path, source: dict) -> int | None:
    protocol = read_json(folder / "protocol.json")
    if all(protocol[key]["sha256"] == artifact["sha256"] for key, artifact in source.items()):
        return protocol["confirmation_seed"]
    return None


def confirmation_finished(folder: Path, seed: int) -> bool:
    report = folder / COMPLETION_REPORT
    return report.is_file() and any(
        row["metric"] == "average_precision" and row["confirmation_seed"] == str(seed)
        for row in read_rows(report)
    )


def wait_for_confirmation(folder: Path, seed: int) -> None:
    if not confirmation_finished(folder, seed):
        print(f"Waiting for seed {seed} to finish in {folder}", flush=True)
    while not confirmation_finished(folder, seed):
        for status_path in folder.glob("*/mitdb/*/status.json"):
            try:
                status = read_json(status_path)
            except JSONDecodeError:
                continue  # The training process may be replacing its status.
            if status["state"] == "failed":
                raise ValueError(f"Seed {seed} failed in {status_path.parent}. {status.get('error', '')}")
        sleep(30)
    print(f"Seed {seed} confirmation complete.", flush=True)


def saved_checkpoint(
    row: dict, expected: Config, clients: dict, files: dict, rounds: int,
) -> dict:
    training = Path(row["training_run"])
    if read_json(training / "status.json") != {"state": "completed", "evaluation_split": "validation"}:
        raise ValueError(f"Use a completed validation run in {training}.")
    if Config.load(training / "config.json") != expected:
        raise ValueError(f"The configuration in {training} differs from the selected KL protocol.")
    if read_json(training / "clients.json") != {**clients, "schedule": clients["schedule"][:expected.rounds]}:
        raise ValueError(f"The client schedule in {training} differs from the archived schedule.")
    for name in ("transform.json", "observation_splits.csv"):
        if sha256_file(training / name) != files[name]["sha256"]:
            raise ValueError(f"The {name} in {training} differs from the KL reference.")
    if read_json(training / "dataset.json")["inventory"] != pinned_json(files["dataset.json"])["inventory"]:
        raise ValueError(f"The recording fingerprints in {training} differ from the KL reference.")

    selected, _ = scores(training, expected.kl_weight, rounds, row["condition"])
    if not selected["checkpoint_scored"]:
        raise ValueError(f"The checkpoint for validation-best round {selected['best_step']} "
                         f"in the first {rounds} rounds is missing from {training}.")
    if int(row["best_step"]) != selected["best_step"] or not isclose(
        float(row["average_precision"]), selected["average_precision"], rel_tol=0, abs_tol=1e-12,
    ):
        raise ValueError(f"The saved validation report differs from the checkpoint in {training}.")
    metric_path = training / METHOD / "metrics.json"
    return {
        "seed": expected.seed, "condition": row["condition"], "kl_weight": expected.kl_weight,
        "rounds": rounds, "best_step": selected["best_step"], "training_run": str(training),
        "validation_average_precision": selected["average_precision"],
        "threshold": read_json(metric_path)["validation"]["threshold"],
        "evaluation_seed": derive_seed(expected.seed, 64), "evaluation_draws": expected.eval_mc_samples,
        "checkpoint": file_reference(training / METHOD / "model.pt"), "validation_metrics": file_reference(metric_path),
    }


def save_comparison(output: Path, rows: list[dict]) -> None:
    write_csv(output / "comparison.csv", rows)
    by_condition = {condition: {row["seed"]: row for row in rows if row["condition"] == condition}
                    for condition in CONDITIONS}
    reference, trial = (by_condition[condition] for condition in CONDITIONS)
    paired, summary = [], []
    for metric in METRICS:
        differences = []
        for seed in reference:
            before, after = reference[seed][metric], trial[seed][metric]
            if before is not None and after is not None:
                differences.append(after - before)
                paired.append({"seed": seed, "metric": metric, "reference": before, "trial": after,
                               "trial_minus_reference": after - before})
        counts = {condition: [row[metric] for row in group.values() if row[metric] is not None]
                  for condition, group in by_condition.items()}
        summary.append({
            "metric": metric, "n_seed_pairs": len(differences),
            **{f"{condition}_mean": mean(values) if values else None for condition, values in counts.items()},
            **{f"{condition}_sample_sd": stdev(values) if len(values) > 1 else None
               for condition, values in counts.items()},
            "paired_mean_change": mean(differences) if differences else None,
            "paired_sample_sd": stdev(differences) if len(differences) > 1 else None,
        })
    write_csv(output / COMPLETION_REPORT, paired)
    write_csv(output / "summary.csv", summary)


def evaluate_heldout(
    selection: Path, original: Config, files: dict, source: dict, checkpoints: list[dict],
) -> Path:
    transform = pinned_json(files["transform.json"])
    if "dense_angle" not in transform:
        raise ValueError("Use the saved Dense-Angle transform from the KL selection run.")
    print("Preparing the frozen MIT-BIH held-out split", flush=True)
    beats = prepare(original, transform)
    if beats.manifest["inventory"] != pinned_json(files["dataset.json"])["inventory"]:
        raise ValueError("The MIT-BIH recording fingerprints differ from the KL reference.")
    split_file = Path(files["observation_splits.csv"]["path"])
    test = beats.splits["test"]
    rows = [beats.rows[i] for i in test]
    saved_rows = [(row["observation_id"], int(row["label"])) for row in read_rows(split_file) if row["split"] == "test"]
    if saved_rows != [(row["observation_id"], row["label"]) for row in rows]:
        raise ValueError("The reconstructed MIT-BIH test beats differ from the saved split.")
    features, labels = beats.features[test], beats.labels[test]
    device = setup_device(original)
    output = create_run_directory(selection / "heldout-test")
    print(f"Held-out report directory {output}", flush=True)
    write_json(output / "protocol.json", {
        **source, "method": METHOD, "dataset": "mitdb", "evaluation_split": "test",
        "selection_seed": original.seed, "training_seeds": sorted({row["seed"] for row in checkpoints}),
        "profile": original.vqnn_profile, "angle_mapping": original.vqnn_angle_mapping,
        "checkpoint_selection": "validation average precision", "threshold_selection": "saved validation threshold",
        "test_observations": len(test), "test_positives": int(labels.sum()),
        "data_reference": {name: files[name] for name in ("dataset.json", "observation_splits.csv", "transform.json")},
        "checkpoints": checkpoints,
    })
    write_json(output / "environment.json", environment(device))
    results = []
    for entry in checkpoints:
        seed, condition = entry["seed"], entry["condition"]
        checkpoint = Path(entry["checkpoint"]["path"])
        folder = output / f"seed-{seed}" / condition
        folder.mkdir(parents=True)
        config = Config.load(Path(entry["training_run"]) / "config.json")
        print(f"Scoring seed {seed}, KL {entry['kl_weight']:g}, round {entry['best_step']}", flush=True)
        model = load_saved_model(METHOD, checkpoint, config, features.shape[1], device)
        prediction = predict_model(model, features, config, device, entry["evaluation_seed"])
        metrics = save_evaluation(folder, labels, prediction, rows, config, entry["threshold"])
        write_json(folder / "metrics.json", {"method": METHOD, "best_step": entry["best_step"], "test": metrics})
        results.append({
            **{key: entry[key] for key in (
                "seed", "condition", "kl_weight", "rounds", "best_step", "training_run",
                "validation_average_precision", "evaluation_draws",
            )},
            "dataset": "mitdb", "evaluation_split": "test",
            **{key: metrics[key] for key in ("observations", "positives", "threshold", *METRICS)},
        })
        if metrics["average_precision"] is not None:
            print(f"  test AP {metrics['average_precision']:.4f} | Brier {metrics['brier']:.4f}", flush=True)
    save_comparison(output, results)
    return output


def finalize(selection: Path, study_dir: Path, wait_for: Path | None, train_seed: int | None) -> Path:
    protocol, original, selected_pair, _ = load_selection(selection)
    if original.dataset != "mitdb" or original.vqnn_profile is None or protocol["evaluation_split"] != "validation":
        raise ValueError("Use a completed MIT-BIH validation KL comparison.")
    rounds, selection_seed = protocol["rounds"], protocol["seed"]
    files = protocol["reference_files"]
    archived = capture(study_dir)
    seeds = archived["training_seeds"]
    if archived["observation_splits"]["sha256"] != files["observation_splits.csv"]["sha256"]:
        raise ValueError("The classical archive and the KL selection used different beat splits or client assignments.")
    if selection_seed not in seeds or (train_seed is not None and (train_seed == selection_seed or train_seed not in seeds)):
        raise ValueError("The selection and any requested confirmation must use distinct archived training seeds.")

    source = {"selection": file_reference(selection / "protocol.json"),
              "selection_comparison": file_reference(selection / "comparison.csv")}
    waiting_seed = None
    if wait_for is not None:
        waiting_seed = confirmation_seed(wait_for, source)
        if waiting_seed not in seeds or waiting_seed == selection_seed:
            raise ValueError(f"The requested confirmation in {wait_for} belongs to a different KL study or seed.")
        wait_for_confirmation(wait_for, waiting_seed)

    completed = {}
    for path in sorted((selection / "confirmation").glob(f"*/{COMPLETION_REPORT}")):
        seed = confirmation_seed(path.parent, source)
        if seed in seeds and confirmation_finished(path.parent, seed):
            completed[seed] = path.parent
    if wait_for is not None:
        completed[waiting_seed] = wait_for
    missing = set(seeds) - {selection_seed, train_seed} - completed.keys()
    if missing:
        raise ValueError(f"Missing completed KL confirmations for seeds {', '.join(map(str, sorted(missing)))}.")
    pending = [train_seed] if train_seed is not None and train_seed not in completed else []
    checkpoints = []
    weights = {row["condition"]: row["kl_weight"] for row in selected_pair}
    for seed in [*(seed for seed in seeds if seed not in pending), *pending]:
        if seed in pending:
            completed[seed] = confirm_kl(selection, study_dir, seed)
        pair = selected_pair if seed == selection_seed else [
            row for row in read_rows(completed[seed] / "comparison.csv") if int(row["seed"]) == seed
        ]
        if sorted(row["condition"] for row in pair) != sorted(CONDITIONS):
            raise ValueError(f"Seed {seed} needs one saved run for each KL weight.")
        clients = pinned_json(archived["runs"][str(seed)]["clients"])
        for row in sorted(pair, key=lambda row: row["condition"]):
            condition = row["condition"]
            weight = weights[condition]
            if float(row["kl_weight"]) != weight or int(row["rounds"]) != rounds:
                raise ValueError(f"The report for seed {seed}, {condition} uses a different KL weight or round budget.")
            expected = original if seed == selection_seed and condition == "reference" else replace(
                original, methods=(METHOD,), rounds=rounds, seed=seed, kl_weight=weight,
            )
            checkpoints.append(saved_checkpoint(row, expected, clients, files, rounds))
    checkpoints.sort(key=lambda row: (row["seed"], row["condition"]))
    return evaluate_heldout(selection, original, files, source, checkpoints)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kl-study", type=Path, required=True, help="Completed KL comparison directory.")
    parser.add_argument("--study-dir", type=Path, required=True, help="Classical study with the archived seed schedules.")
    parser.add_argument("--wait-for", type=Path, help="Confirmation directory for an already running seed.")
    parser.add_argument("--train-seed", type=int, help="Train this confirmation seed if its pair is still missing.")
    args = parser.parse_args()
    try:
        output = finalize(args.kl_study.resolve(), args.study_dir.resolve(),
                          args.wait_for.resolve() if args.wait_for else None, args.train_seed)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"VQNN KL evaluation failed. {error}\n")
    print(f"Held-out comparison saved to {output / 'comparison.csv'}")
    print(f"Held-out seed summary saved to {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
