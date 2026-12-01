"""Run matched comparisons and save the evidence needed to audit each run."""

from dataclasses import asdict
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import torch

from .config import Config, FEDERATED
from .data import Observations, prepare, sha256_file
from .metrics import Prediction, score
from .training import derive_seed, fit_neural, fit_tabular, predict_torch


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment(device: torch.device) -> dict:
    root = Path(__file__).resolve().parent.parent
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
    ) if (root / ".git").exists() else None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "packages": {name: version(name) for name in ("torch", "scikit-learn", "numpy", "scipy", "pandas", "wfdb")},
        "git_commit": git_commit.stdout.strip() if git_commit and git_commit.returncode == 0 else None,
        "source_sha256": {
            str(path.relative_to(root)): sha256_file(path)
            for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
        },
    }


def save_data_manifests(run_dir: Path, observations: Observations, schedule: list[list[int]]) -> None:
    client_by_row = {int(index): client for client, indices in enumerate(observations.clients) for index in indices}
    write_csv(run_dir / "observation_splits.csv", [
        {**row, "client": client_by_row.get(index)}
        for index, row in enumerate(observations.rows)
    ])
    write_json(run_dir / "splits.json", {
        split: {
            "observations": len(indices), "positives": int(observations.labels[indices].sum()),
            "record_ids": sorted({observations.rows[index]["record_id"] for index in indices}),
            "group_ids": sorted({observations.rows[index]["group_id"] for index in indices}),
        }
        for split, indices in observations.splits.items()
    })
    write_json(run_dir / "clients.json", {
        "clients": [
            {
                "client": client, "observations": len(indices),
                "positives": int(observations.labels[indices].sum()),
                "group_ids": sorted({observations.rows[index]["group_id"] for index in indices}),
                "record_ids": sorted({observations.rows[index]["record_id"] for index in indices}),
            }
            for client, indices in enumerate(observations.clients)
        ],
        "schedule": schedule,
    })
    write_json(run_dir / "dataset.json", observations.manifest)
    write_json(run_dir / "transform.json", observations.transform)


def run(config: Config, output: Path) -> Path:
    config.validate()
    if config.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch installation. Set device to cpu.")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output / config.dataset / f"{timestamp}-{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run directory {run_dir}", flush=True)
    write_json(run_dir / "status.json", {"state": "running"})
    try:
        execute(config, device, run_dir)
    except (Exception, KeyboardInterrupt) as error:
        write_json(run_dir / "status.json", {"state": "failed", "error": str(error)})
        raise
    write_json(run_dir / "status.json", {"state": "completed"})
    return run_dir


def execute(config: Config, device: torch.device, run_dir: Path) -> None:
    start = perf_counter()
    resolved = asdict(config)
    for name in ("data_dir", "groups_csv"):
        if resolved[name] is not None:
            resolved[name] = str(Path(resolved[name]).resolve())
    write_json(run_dir / "config.json", resolved)
    write_json(run_dir / "environment.json", environment(device))
    observations = prepare(config)
    n_clients = len(observations.clients)
    num_participants = min(n_clients, config.clients_per_round)
    federated = any(method in FEDERATED for method in config.methods)
    rng = np.random.default_rng(derive_seed(config.seed, 96))
    schedule = [rng.choice(n_clients, size=num_participants, replace=False).tolist()
                for _ in range(config.rounds)] if federated else []
    save_data_manifests(run_dir, observations, schedule)
    features = torch.from_numpy(observations.features).to(device)
    labels = torch.as_tensor(observations.labels, dtype=torch.float32, device=device)
    test = observations.splits["test"]
    preprocessing_seconds = perf_counter() - start
    summary = []
    print(f"Prepared {len(observations.labels)} beats across {n_clients} training clients.", flush=True)
    for method in config.methods:
        print(f"Training {method}...", flush=True)
        method_start = perf_counter()
        method_dir = run_dir / method
        method_dir.mkdir()
        tabular = method in ("logistic", "random_forest")
        if tabular:
            fitted = fit_tabular(method, observations, config)
            inference_started = perf_counter()
            predicted = Prediction(fitted.model.predict_proba(observations.features[test])[:, 1])
        else:
            fitted = fit_neural(method, observations, config, features, labels, schedule)
            inference_started = perf_counter()
            predicted = predict_torch(fitted.model, features[test], config, derive_seed(config.seed, 64))
        inference_seconds = perf_counter() - inference_started
        metrics, bins = score(observations.labels[test], predicted, config.calibration_bins)
        predictions = []
        for row_number, index in enumerate(test):
            probability = float(predicted.probability[row_number])
            predictions.append({
                **observations.rows[index], "positive_probability": probability,
                "predicted_label": int(probability >= metrics["threshold"]),
                **({name: float(values[row_number]) for name, values in predicted.uncertainty.items()}
                   if predicted.uncertainty is not None else {}),
            })
        write_csv(method_dir / "predictions.csv", predictions)
        write_csv(method_dir / "calibration_bins.csv", bins)
        write_csv(method_dir / "history.csv", fitted.history)
        write_csv(method_dir / "client_history.csv", fitted.client_history)
        if tabular:
            joblib.dump(fitted.model, method_dir / "model.joblib")
        else:
            torch.save({name: val.cpu() for name, val in fitted.model.state_dict().items()}, method_dir / "model.pt")

        resources = {
            "training_seconds": sum(row["training_seconds"] for row in fitted.history),
            "test_inference_seconds": inference_seconds,
            "total_seconds": perf_counter() - method_start,
            "trainable_parameters": fitted.trainable_parameters,
            "parameter_payload_bytes": sum(row.get("parameter_payload_bytes", 0) for row in fitted.history),
        }
        write_json(method_dir / "metrics.json", {
            "method": method, "best_step": fitted.best_step, "validation": fitted.validation,
            "test": metrics, "resources": resources,
        })
        summary.append({
            "method": method, "best_step": fitted.best_step,
            "validation_average_precision": fitted.validation["average_precision"],
            **{f"test_{name}": metrics[name] for name in (
                "average_precision", "auroc", "balanced_accuracy", "sensitivity", "specificity",
                "negative_log_likelihood", "brier", "ece",
            )},
            **resources,
        })
        print(f"  validation AP {fitted.validation['average_precision']:.4f} | test AP {metrics['average_precision']:.4f}",
              flush=True)

    write_csv(run_dir / "comparison.csv", summary)
    write_json(run_dir / "timing.json", {
        "data_preparation_seconds": preprocessing_seconds, "total_seconds": perf_counter() - start,
    })
