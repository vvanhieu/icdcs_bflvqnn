"""Evaluate completed MIT-BIH runs on whole external WFDB cohorts."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import torch

from .config import Config, TABULAR
from .data import EXTERNAL_DATASETS, prepare_external, resolve_dataset_folder, sha256_file
from .experiment import (
    COMPARISON_METRICS, create_run_directory, environment, save_evaluation, setup_device, write_csv, write_json,
)
from .training import derive_seed, make_neural_model, predict_model


def cohort_paths(data_root: Path, datasets: tuple[str, ...], overrides: dict[str, Path] | None = None) -> dict[str, Path]:
    if not datasets or len(set(datasets)) != len(datasets) or any(name not in EXTERNAL_DATASETS for name in datasets):
        raise ValueError("Choose SVDB, INCART, or both as external datasets without duplicates.")
    overrides = overrides or {}
    return {dataset: resolve_dataset_folder(data_root, dataset, overrides.get(dataset)) for dataset in datasets}


def validation_row(
    dataset: str, evaluation: str, method: str, best_step: int, metrics: dict, inference_seconds: float,
) -> dict:
    return {
        "dataset": dataset, "evaluation": evaluation, "method": method, "mitdb_best_step": best_step,
        **{name: metrics[name] for name in ("observations", "positives", "threshold", *COMPARISON_METRICS)},
        "inference_seconds": inference_seconds,
    }


def load_saved_model(method: str, model_path: Path, config: Config, inputs: int, device):
    if method in TABULAR:
        return joblib.load(model_path)
    model = make_neural_model(method, inputs, config, device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model


def validate_saved_run(training_run: Path, paths: dict[str, Path]) -> Path:
    training_run = training_run.resolve()
    status = json.loads((training_run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") != "completed":
        raise ValueError(f"Use a completed MIT-BIH training run. Current run status is {status.get('state')}.")
    if status.get("evaluation_split") == "validation":
        raise ValueError("External scoring requires a run with a saved MIT-BIH held-out evaluation.")
    config = Config.load(training_run / "config.json")
    if config.dataset != "mitdb":
        raise ValueError("External validation requires a run trained on MIT-BIH (dataset=mitdb).")
    transform_path = training_run / "transform.json"
    transform = json.loads(transform_path.read_text(encoding="utf-8"))
    device = setup_device(config)
    run_dir = create_run_directory(training_run / "external")
    print(f"External validation directory {run_dir}", flush=True)
    write_json(run_dir / "status.json", {"state": "running"})
    try:
        evaluate_cohorts(training_run, paths, config, transform, transform_path, device, run_dir)
    except (Exception, KeyboardInterrupt) as error:
        write_json(run_dir / "status.json", {"state": "failed", "error": str(error)})
        raise
    write_json(run_dir / "status.json", {"state": "completed"})
    return run_dir


def evaluate_cohorts(
    training_run: Path, paths: dict[str, Path], config: Config, transform: dict,
    transform_path: Path, device: torch.device, run_dir: Path,
) -> None:
    models, checkpoints, selected, summary = {}, {}, {}, []
    inputs = len(transform.get("dense_angle", transform)["feature_names"])
    for method in config.methods:
        method_dir = training_run / method
        model_path = method_dir / ("model.joblib" if method in TABULAR else "model.pt")
        models[method] = load_saved_model(method, model_path, config, inputs, device)
        checkpoints[method] = {"file": str(model_path.relative_to(training_run)), "sha256": sha256_file(model_path)}
        outcome = json.loads((method_dir / "metrics.json").read_text(encoding="utf-8"))
        selected[method] = outcome
        summary.append(validation_row(
            "mitdb", "holdout", method, outcome["best_step"], outcome["test"],
            outcome["resources"]["test_inference_seconds"],
        ))

    seed = derive_seed(config.seed, 64)
    write_json(run_dir / "protocol.json", {
        "training_run": str(training_run),
        "training_config_sha256": sha256_file(training_run / "config.json"),
        "transform_sha256": sha256_file(transform_path),
        "model_checkpoints": checkpoints,
        "evaluation_seed": seed,
        "evaluation_mc_samples": config.eval_mc_samples,
        "cohorts": {name: str(path) for name, path in paths.items()},
    })
    write_json(run_dir / "environment.json", environment(device))
    for dataset, path in paths.items():
        print(f"Preparing all eligible {dataset} beats...", flush=True)
        start = perf_counter()
        beats = prepare_external(config, dataset, path, transform)
        cohort_dir = run_dir / dataset
        cohort_dir.mkdir()
        preparation_seconds = perf_counter() - start
        write_json(cohort_dir / "dataset.json", beats.manifest)
        write_json(cohort_dir / "timing.json", {"data_preparation_seconds": preparation_seconds})
        print(f"Prepared {len(beats.labels)} beats across {beats.manifest['scored_records']} {dataset} records.", flush=True)
        for method in config.methods:
            method_dir = cohort_dir / method
            method_dir.mkdir()
            outcome = selected[method]
            threshold = outcome["validation"]["threshold"]
            start = perf_counter()
            prediction = predict_model(models[method], beats.features, config, device, seed)
            inference_seconds = perf_counter() - start
            metrics = save_evaluation(method_dir, beats.labels, prediction, beats.rows, config, threshold)
            write_json(method_dir / "metrics.json", {
                "dataset": dataset, "method": method, "mitdb_best_step": outcome["best_step"],
                "external": metrics, "inference_seconds": inference_seconds,
            })
            summary.append(validation_row(dataset, "external", method, outcome["best_step"], metrics, inference_seconds))
            ap = metrics["average_precision"]
            display_ap = "undefined" if ap is None else f"{ap:.4f}"
            print(f"  {dataset} {method} | AP {display_ap}", flush=True)
        del beats, prediction
    write_csv(run_dir / "comparison.csv", summary)
