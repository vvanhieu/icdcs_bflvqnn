"""Replay fixed FedUAB checkpoints with different posterior sampling budgets."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .config import Config
from .data import prepare, prepare_external
from .experiment import setup_device, write_csv
from .metrics import Prediction, entropy, score
from .operating_point import study_runs
from .reference import capture
from .study import COHORTS, read_json
from .training import derive_seed, make_neural_model, predict_model, probability_draws


DEFAULT_DRAWS = (1, 2, 5, 10, 20, 30, 50, 100)
METRICS = ("average_precision", "auroc", "negative_log_likelihood", "brier", "ece", "sensitivity", "specificity")


def saved_resources(baseline: dict) -> list[dict]:
    rows = []
    for seed, saved in sorted(baseline.items()):
        resources = read_json(saved.run_dir / "timing.json")
        with (saved.run_dir / "comparison.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                rows.append({"seed": seed, "data_preparation_seconds": resources["data_preparation_seconds"], **row})
    return rows


def saved_round_history(baseline: dict) -> list[dict]:
    rows = []
    for seed, saved in sorted(baseline.items()):
        config = Config.load(saved.run_dir / "config.json")
        for method in ("fedavg", "fedprox", "feduab"):
            if method not in config.methods:
                continue
            folder = saved.run_dir / method
            best = read_json(folder / "metrics.json")["best_step"]
            with (folder / "history.csv").open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    rows.append({"seed": seed, "method": method, "selected_checkpoint": int(row["step"]) == best, **row})
    return rows


def sweep(study_dir: Path, draws: tuple[int, ...], cohorts: tuple[str, ...]) -> Path:
    if not draws or len(set(draws)) != len(draws) or min(draws) < 1:
        raise ValueError("Choose distinct positive posterior sample counts.")
    reference = capture(study_dir)
    baseline = study_runs(study_dir, "baseline")
    config = Config.load(Path(reference["runs"][str(min(baseline))]["config"]["path"]))
    transform = read_json(Path(reference["transform"]["path"]))
    reports = []
    maximum = max(draws)
    for cohort in cohorts:
        entry = reference["datasets"][cohort]
        expected = read_json(Path(entry["manifest"]["path"]))["inventory"]
        if cohort == "mitdb":
            beats = prepare(config, transform)
            with Path(reference["observation_splits"]["path"]).open(encoding="utf-8", newline="") as stream:
                saved_ids = [row["observation_id"] for row in csv.DictReader(stream) if row["split"] == "test"]
            if saved_ids != [beats.rows[index]["observation_id"] for index in beats.splits["test"]]:
                raise ValueError("The reconstructed MIT-BIH held-out observations differ from the saved split.")
            features, labels = beats.features[beats.splits["test"]], beats.labels[beats.splits["test"]]
        else:
            beats = prepare_external(config, cohort, Path(entry["data_dir"]), transform)
            features, labels = beats.features, beats.labels
        if beats.manifest["inventory"] != expected:
            raise ValueError(f"The reconstructed {cohort} inventory differs from the saved run.")
        for seed, saved in sorted(baseline.items()):
            print(f"Posterior sweep for {cohort}, seed {seed}", flush=True)
            run = Config.load(saved.run_dir / "config.json")
            device = setup_device(run)
            model = make_neural_model("feduab", features.shape[1], run, device)
            model.load_state_dict(torch.load(saved.run_dir / "feduab/model.pt", map_location=device, weights_only=True))
            prediction_seed = derive_seed(seed, 64)
            threshold = read_json(saved.run_dir / "feduab/metrics.json")["validation"]["threshold"]
            reference_prediction = None
            rows = []
            for count in sorted(draws, reverse=True):
                options = replace(run, eval_mc_samples=count)
                start = perf_counter()
                if count == 1:
                    sample = next(probability_draws(model, torch.from_numpy(features).to(device), options, prediction_seed))
                    prediction = Prediction(np.asarray(sample, dtype=np.float64))
                else:
                    prediction = predict_model(model, features, options, device, prediction_seed)
                seconds = perf_counter() - start
                if reference_prediction is None:
                    reference_prediction = prediction.probability
                metrics, _ = score(labels, prediction, run.calibration_bins, threshold)
                p = prediction.probability
                rows.append({
                    "dataset": cohort, "seed": seed, "draws": count, "reference_draws": maximum,
                    "observations": len(labels), **{key: metrics[key] for key in METRICS},
                    "mean_predictive_variance": float((p * (1 - p)).mean()),
                    "mean_predictive_entropy": float(entropy(p).mean()),
                    "mean_epistemic_variance": metrics.get("mean_epistemic_variance"),
                    "mean_aleatoric_variance": metrics.get("mean_aleatoric_variance"),
                    "mean_absolute_probability_difference": float(np.abs(p - reference_prediction).mean()),
                    "inference_seconds": seconds,
                })
            reports.extend(reversed(rows))
    output = study_dir / "posterior-sweep"
    output.mkdir(exist_ok=True)
    write_csv(output / "posterior_samples.csv", reports)
    write_csv(output / "training_resources.csv", saved_resources(baseline))
    write_csv(output / "round_history.csv", saved_round_history(baseline))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--draws", nargs="+", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=COHORTS)
    args = parser.parse_args()
    try:
        output = sweep(args.study_dir.resolve(), args.draws, args.cohorts)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Posterior sweep failed. {error}\n")
    print(f"Posterior and resource reports saved to {output}")


if __name__ == "__main__":
    main()
