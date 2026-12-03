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
from .experiment import create_run_directory, setup_device, write_csv, write_json
from .external import load_saved_model
from .metrics import Prediction, entropy, posterior_prediction, score
from .operating_point import study_runs
from .reference import capture, file_reference
from .study import COHORTS, read_json
from .training import derive_seed, make_neural_model, predict_model, probability_draws
from .vqnn_verify import read_rows


DEFAULT_DRAWS = (1, 2, 5, 10, 20, 30, 50, 100)
VQNN_DRAWS = (10, 30, 50, 100)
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


def sweep_vqnn(run: Path, draws: tuple[int, ...]) -> Path:
    if not draws or len(set(draws)) != len(draws) or min(draws) < 1:
        raise ValueError("Choose distinct positive posterior sample counts.")
    status = read_json(run / "status.json")
    if status.get("state") != "completed" or status.get("evaluation_split") != "validation":
        raise ValueError("Use the training run directory of a completed validation-only VQNN study.")
    config_path, transform_path = run / "config.json", run / "transform.json"
    config = Config.load(config_path)
    if config.vqnn_profile is None or "feduab_vqnn" not in config.methods:
        raise ValueError("The run must contain a trained Gaussian FedUAB-VQNN.")
    folder = run / "feduab_vqnn"
    checkpoint = folder / "model.pt"
    predictions_path = folder / "predictions.csv"
    saved = read_json(folder / "metrics.json")
    beats = prepare(config, read_json(transform_path))
    if beats.manifest["inventory"] != read_json(run / "dataset.json")["inventory"]:
        raise ValueError("The recording fingerprints differ from the saved run.")
    valid = beats.splits["validation"]
    saved_rows = read_rows(predictions_path)
    if {row["split"] for row in saved_rows} != {"validation"} or [
        (row["observation_id"], int(row["label"])) for row in saved_rows
    ] != [(beats.rows[index]["observation_id"], int(beats.labels[index])) for index in valid]:
        raise ValueError("The saved predictions and reconstructed validation beats do not align.")
    saved_probabilities = np.array([float(row["positive_probability"]) for row in saved_rows])
    if not np.isfinite(saved_probabilities).all() or np.any((saved_probabilities < 0) | (saved_probabilities > 1)):
        raise ValueError("The saved validation predictions contain invalid probabilities.")

    device = setup_device(config)
    inputs = torch.from_numpy(beats.features[valid]).to(device)
    model = load_saved_model("feduab_vqnn", checkpoint, config, inputs.shape[1], device)
    model.eval()
    seed = derive_seed(config.seed, 32)
    budgets = sorted({*draws, config.eval_mc_samples})
    print(f"Replaying round {saved['best_step']} on {len(valid)} validation beats", flush=True)
    samples = list(probability_draws(model, inputs, replace(config, eval_mc_samples=max(budgets)), seed))
    predictive = {
        count: posterior_prediction(samples[:count]) if count > 1 else Prediction(samples[0])
        for count in budgets
    }
    replay_error = float(np.max(np.abs(predictive[config.eval_mc_samples].probability - saved_probabilities)))
    if replay_error > 2e-5:
        raise ValueError(f"Replayed predictions differ from the saved checkpoint by up to {replay_error:.3g}.")
    mean_parameters = (model.rotations_mu, model.couplings_mu, model.readout.weight_mu, model.readout.bias_mu)
    with torch.no_grad():
        mean_prediction = Prediction(torch.cat([
            model.logits_for_draw(batch, mean_parameters).squeeze(-1).sigmoid()
            for batch in inputs.split(max(config.batch_size, 256))
        ]).cpu().numpy())

    threshold = saved["validation"]["threshold"]
    rows = []
    for count, prediction in [(0, mean_prediction), *predictive.items()]:
        metrics, _ = score(beats.labels[valid], prediction, config.calibration_bins, threshold)
        rows.append({
            "mode": "posterior_predictive" if count else "posterior_mean_parameters",
            "draws": count, "saved_draw_budget": count == config.eval_mc_samples,
            "observations": len(valid), "threshold": threshold,
            **{key: metrics[key] for key in (*METRICS, "accuracy", "balanced_accuracy")},
            "mean_epistemic_variance": metrics.get("mean_epistemic_variance"),
            "mean_absolute_probability_difference_from_saved": float(
                np.abs(prediction.probability - saved_probabilities).mean()
            ),
        })

    output = create_run_directory(run / "posterior-sweep")
    write_json(output / "protocol.json", {
        "training_run": str(run), "profile": config.vqnn_profile, "angle_mapping": config.vqnn_angle_mapping,
        "seed": config.seed, "evaluation_seed": seed, "evaluation_split": "validation",
        "best_step": saved["best_step"], "saved_evaluation_draws": config.eval_mc_samples,
        "saved_validation_ap": saved["validation"]["average_precision"], "replay_max_probability_error": replay_error,
        "draw_budgets": budgets, "threshold": threshold, "checkpoint": file_reference(checkpoint),
        "input_transform": file_reference(transform_path), "saved_predictions": file_reference(predictions_path),
    })
    write_csv(output / "posterior_samples.csv", rows)
    print("\nPrediction                            Draws       AP      AUROC       NLL     Brier")
    for row in rows:
        values = "  ".join(f"{row[key]:>8.4f}" for key in ("average_precision", "auroc", "negative_log_likelihood", "brier"))
        print(f"{row['mode']:<36}  {row['draws']:>5}  {values}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--study-dir", type=Path, help="Sweep the saved classical FedUAB study.")
    source.add_argument("--vqnn-run", type=Path, help="Replay a completed validation-only Gaussian VQNN run.")
    parser.add_argument("--draws", nargs="+", type=int)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, help="Cohorts for the classical study.")
    args = parser.parse_args()
    if args.vqnn_run and args.cohorts:
        parser.error("--vqnn-run uses the saved validation split. Use --cohorts with --study-dir.")
    try:
        if args.vqnn_run:
            output = sweep_vqnn(args.vqnn_run.resolve(), args.draws or VQNN_DRAWS)
        else:
            output = sweep(args.study_dir.resolve(), args.draws or DEFAULT_DRAWS, args.cohorts or COHORTS)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Posterior sweep failed. {error}\n")
    if args.vqnn_run:
        print(f"Validation posterior comparison saved to {output / 'posterior_samples.csv'}")
    else:
        print(f"Posterior and resource reports saved to {output}")


if __name__ == "__main__":
    main()
