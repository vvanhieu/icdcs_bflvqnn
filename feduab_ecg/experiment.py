"""Run matched comparisons and save the evidence needed to audit each run."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, replace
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

from .config import BAYESIAN, Config, FEDERATED, TABULAR, VQNN_METHODS, VQNN_PROFILES
from .data import Observations, prepare, sha256_file
from .metrics import Prediction, score
from .training import derive_seed, fit_neural, fit_tabular, predict_model


COMPARISON_METRICS = (
    "average_precision", "auroc", "balanced_accuracy", "sensitivity", "specificity",
    "negative_log_likelihood", "brier", "ece",
)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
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
    write_csv(run_dir / "observation_splits.csv", (
        {**row, "client": client_by_row.get(index)}
        for index, row in enumerate(observations.rows)
    ))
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
    write_csv(run_dir / "client_profile.csv", (
        {"client": number, "dataset": cohort, "annotation_group": group, "beats": count}
        for number, indices in enumerate(observations.clients)
        for (cohort, group), count in sorted(Counter(
            (observations.rows[index].get("source_dataset", observations.rows[index]["dataset"]),
             observations.rows[index]["annotation_group"]) for index in indices
        ).items())
    ))
    if observations.transform.get("profile") == "multidomain":
        from .multidomain import feature_dictionary

        write_csv(run_dir / "feature_dictionary.csv", feature_dictionary(observations.transform))


def setup_device(config: Config) -> torch.device:
    if config.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch installation. Set device to cpu.")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    return device


def create_run_directory(parent: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = parent / f"{timestamp}-{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_evaluation(
    output: Path, labels: np.ndarray, prediction: Prediction, rows: Iterable[dict],
    config: Config, threshold: float,
) -> dict:
    metrics, bins = score(labels, prediction, config.calibration_bins, threshold)
    write_csv(output / "predictions.csv", (
        {
            **row, "positive_probability": float(probability), "predicted_label": int(float(probability) >= threshold),
            **({name: float(values[index]) for name, values in prediction.uncertainty.items()}
               if prediction.uncertainty is not None else {}),
        }
        for index, (row, probability) in enumerate(zip(rows, prediction.probability, strict=True))
    ))
    write_csv(output / "calibration_bins.csv", bins)
    return metrics


def run(config: Config, output: Path, *, reference: dict | None = None, evaluation_split: str = "test",
        full_participation: bool = False) -> Path:
    if full_participation:
        config = replace(config, clients_per_round=config.clients)
    config.validate()
    if evaluation_split not in ("test", "validation"):
        raise ValueError("Choose the validation or test split for saved predictions.")
    device = setup_device(config)
    run_dir = create_run_directory(output / config.dataset)
    print(f"Run directory {run_dir}", flush=True)
    scope = {"evaluation_split": evaluation_split} if evaluation_split == "validation" else {}
    write_json(run_dir / "status.json", {"state": "running", **scope})
    try:
        execute(config, device, run_dir, reference=reference, evaluation_split=evaluation_split,
                full_participation=full_participation)
    except (Exception, KeyboardInterrupt) as error:
        write_json(run_dir / "status.json", {"state": "failed", "error": str(error), **scope})
        raise
    write_json(run_dir / "status.json", {"state": "completed", **scope})
    return run_dir


def execute(config: Config, device: torch.device, run_dir: Path, *, reference: dict | None = None,
            evaluation_split: str = "test", full_participation: bool = False) -> None:
    start = perf_counter()
    resolved = asdict(config)
    for name in ("data_dir", "groups_csv"):
        if resolved[name] is not None:
            resolved[name] = str(Path(resolved[name]).resolve())
    write_json(run_dir / "config.json", resolved)
    write_json(run_dir / "environment.json", environment(device))
    print(f"Preparing {config.dataset} ECG features...", flush=True)
    transform = None
    if reference is not None:
        from .reference import pinned_json

        transform = pinned_json(reference["transform"])
        pinned_clients = pinned_json(reference["runs"][str(config.seed)]["clients"])
    observations = prepare(config, transform)
    n_clients = len(observations.clients)
    num_participants = min(n_clients, config.clients_per_round)
    federated = any(method in FEDERATED for method in config.methods)
    if full_participation and federated:
        schedule = [list(range(n_clients)) for _ in range(config.rounds)]
    elif reference is not None:
        schedule = pinned_clients["schedule"][:config.rounds] if federated else []
        if federated and (len(schedule) != config.rounds or any(
            len(set(clients)) != num_participants or len(clients) != num_participants
            or not set(clients) <= set(range(n_clients)) for clients in schedule
        )):
            raise ValueError("The requested federated budget differs from the saved client schedule.")
    else:
        rng = np.random.default_rng(derive_seed(config.seed, 96))
        schedule = [rng.choice(n_clients, size=num_participants, replace=False).tolist()
                    for _ in range(config.rounds)] if federated else []
    if reference is not None:
        expected = pinned_json(reference["datasets"]["mitdb"]["manifest"])["inventory"]
        if observations.manifest["inventory"] != expected:
            raise ValueError("The prepared MIT-BIH recordings differ from the saved reference.")
    save_data_manifests(run_dir, observations, schedule)
    if reference is not None:
        if sha256_file(run_dir / "observation_splits.csv") != reference["observation_splits"]["sha256"]:
            raise ValueError("The beat split or client membership differs from the saved reference.")
    if config.vqnn_profile is not None:
        qubits, layers = VQNN_PROFILES[config.vqnn_profile]
        print(f"{config.vqnn_profile} using {observations.features.shape[1]} shared Dense-Angle inputs", flush=True)
        circuit = {
            "backend": config.vqnn_backend, "gradient_backend": "torch_autograd", "qubits": qubits, "layers": layers,
            "reupload": config.vqnn_reupload, "entanglement": "nearest-neighbor CZ and trainable RZZ",
            "quantum_parameters": layers * (3 * qubits - 1),
            "z_zz_observables": qubits * (qubits + 1) // 2, "shots": None,
        }
        if config.vqnn_backend == "qiskit_aer" and set(config.methods).intersection(VQNN_METHODS):
            from .vqnn_qiskit import simulator

            simulator(qubits, layers, config.vqnn_reupload, config.cpu_threads)
            circuit["packages"] = {name: version(name) for name in ("qiskit", "qiskit-aer")}
            print("Quantum backend Qiskit Aer exact statevector with PyTorch gradients", flush=True)
        write_json(run_dir / "circuit.json", circuit)
    features = torch.from_numpy(observations.features).to(device)
    labels = torch.as_tensor(observations.labels, dtype=torch.float32, device=device)
    train = observations.splits["train"]
    evaluated = observations.splits[evaluation_split]
    training_diagnostic = (
        config.vqnn_profile is not None and evaluation_split == "validation" and (full_participation or not federated)
    )
    evaluation_seed = derive_seed(config.seed, 32 if evaluation_split == "validation" else 64)
    preprocessing_seconds = perf_counter() - start
    summary, by_cohort = [], []
    print(f"Prepared {len(observations.labels)} beats across {n_clients} training clients.", flush=True)
    for method in config.methods:
        print(f"Training {method}...", flush=True)
        method_start = perf_counter()
        method_dir = run_dir / method
        method_dir.mkdir()
        tabular = method in TABULAR
        if tabular:
            fitted = fit_tabular(method, observations, config)
        else:
            fitted = fit_neural(method, observations, config, features, labels, schedule)
        inference_started = perf_counter()
        predicted = predict_model(fitted.model, observations.features[evaluated], config, device, evaluation_seed)
        inference_seconds = perf_counter() - inference_started
        metrics = save_evaluation(method_dir, observations.labels[evaluated], predicted,
                                  (observations.rows[index] for index in evaluated), config, fitted.validation["threshold"])
        write_csv(method_dir / "history.csv", fitted.history)
        write_csv(method_dir / "client_history.csv", fitted.client_history)
        if tabular:
            joblib.dump(fitted.model, method_dir / "model.joblib")
        else:
            torch.save({name: val.cpu() for name, val in fitted.model.state_dict().items()}, method_dir / "model.pt")

        resources = {
            "training_seconds": sum(row["training_seconds"] for row in fitted.history),
            f"{evaluation_split}_inference_seconds": inference_seconds,
            "trainable_parameters": fitted.trainable_parameters,
            "parameter_payload_bytes": sum(row.get("parameter_payload_bytes", 0) for row in fitted.history),
        }
        if config.vqnn_profile is not None:
            quantum = method in VQNN_METHODS
            train_draws = config.train_mc_samples if method in BAYESIAN else 1
            eval_draws = config.eval_mc_samples if method in BAYESIAN else 1
            training_rows = sum(row.get("training_observations", len(train)) for row in fitted.history)
            epochs_per_step = config.local_epochs if method in FEDERATED else 1
            resources.update({
                "training_statevector_evolutions": training_rows * epochs_per_step * train_draws if quantum else None,
                f"{evaluation_split}_statevector_evolutions": len(evaluated) * eval_draws if quantum else None,
            })
        scores = {"validation": fitted.validation}
        scores[evaluation_split] = metrics
        train_summary = {}
        if training_diagnostic:
            started = perf_counter()
            train_prediction = predict_model(fitted.model, observations.features[train], config, device, evaluation_seed)
            train_metrics, _ = score(observations.labels[train], train_prediction, config.calibration_bins,
                                     fitted.validation["threshold"])
            scores["train"] = train_metrics
            resources["train_diagnostic_seconds"] = perf_counter() - started
            train_summary = {f"train_{name}": train_metrics[name] for name in ("average_precision", "auroc")}
        resources["total_seconds"] = perf_counter() - method_start
        write_json(method_dir / "metrics.json", {
            "method": method, "best_step": fitted.best_step, **scores, "resources": resources,
        })
        summary.append({
            "method": method, "best_step": fitted.best_step,
            "validation_average_precision": fitted.validation["average_precision"],
            **{f"{evaluation_split}_{name}": metrics[name] for name in COMPARISON_METRICS},
            **train_summary, **resources,
        })
        if config.dataset == "combined":
            source = np.array([observations.rows[index]["source_dataset"] for index in evaluated])
            for cohort in config.cohorts:
                subset = source == cohort
                selected = Prediction(predicted.probability[subset])
                cohort_metrics, _ = score(observations.labels[evaluated][subset], selected,
                                          config.calibration_bins, fitted.validation["threshold"])
                by_cohort.append({"dataset": cohort, "method": method, "observations": int(subset.sum()),
                                  **{key: cohort_metrics[key] for key in COMPARISON_METRICS}})
        result = f"  validation AP {fitted.validation['average_precision']:.4f}"
        if training_diagnostic:
            result += f" | training AP {scores['train']['average_precision']:.4f}"
        if evaluation_split == "test":
            result += f" | test AP {metrics['average_precision']:.4f}"
        if config.vqnn_profile is not None:
            result += (f" | {evaluation_split} accuracy {metrics['accuracy']:.4f}"
                       f" | balanced accuracy {metrics['balanced_accuracy']:.4f} | best step {fitted.best_step}")
        print(result, flush=True)

    write_csv(run_dir / "comparison.csv", summary)
    if by_cohort:
        write_csv(run_dir / "cohort_comparison.csv", by_cohort)
    write_json(run_dir / "timing.json", {
        "data_preparation_seconds": preprocessing_seconds, "total_seconds": perf_counter() - start,
    })
