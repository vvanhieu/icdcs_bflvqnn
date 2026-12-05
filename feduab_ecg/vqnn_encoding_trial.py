"""Train and record one quantum-only encoding trial."""

from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .config import BAYESIAN, FEDERATED, VQNN_METHODS, Config
from .data import Observations
from .experiment import COMPARISON_METRICS, save_evaluation, write_csv, write_json
from .metrics import balanced_accuracy_threshold, score
from .models import aggregate
from .training import derive_seed, make_neural_model, make_optimizer, predict_torch, update_model
from .vqnn_weighted_update import update_weighted_quantum, validate_positive_weight


METRICS = (*COMPARISON_METRICS, "accuracy", "precision")


def snapshot(model: torch.nn.Module) -> dict:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def train_case(
    output: Path, config: Config, beats: Observations, schedule: list[list[int]], device: torch.device, *,
    positive_weight: float | None = None, stratify_batches: bool = False,
) -> tuple[dict, list[dict]]:
    if len(config.methods) != 1 or config.methods[0] not in VQNN_METHODS:
        raise ValueError("An encoding trial requires exactly one quantum method.")
    config.validate()
    method, = config.methods
    bayesian = method in BAYESIAN
    federated = method in FEDERATED
    if len(schedule) != (config.rounds if federated else 0):
        raise ValueError("The trial budget and archived client schedule disagree.")
    update = update_model
    objective = None
    if stratify_batches:
        if positive_weight not in (None, 1.0):
            raise ValueError("Use standard BCE for the stratified minibatch comparison.")
        positive_weight = 1.0
    if positive_weight is not None:
        validate_positive_weight(positive_weight)
        update = partial(update_weighted_quantum, positive_weight=positive_weight, stratify_batches=stratify_batches)
        objective = {"loss": "binary_cross_entropy_with_logits" if stratify_batches else "weighted_bce_with_logits",
                     "positive_weight": positive_weight, "batch_order": "stratified" if stratify_batches else "shuffle",
                     "negative_weight": 1.0, "reduction": "mean", "kl_weight": config.kl_weight if bayesian else 0.0}

    output.mkdir(parents=True)
    write_json(output / "config.json", asdict(config))
    write_json(output / "transform.json", beats.transform)
    write_json(output / "schedule.json", schedule)
    if objective is not None:
        write_json(output / "training_objective.json", objective)
    started = perf_counter()
    train, validation = (beats.splits[split] for split in ("train", "validation"))
    features = torch.from_numpy(beats.features).to(device)
    targets = torch.as_tensor(beats.labels, dtype=torch.float32, device=device)
    valid_inputs = features[validation]
    valid_labels = beats.labels[validation]
    torch.manual_seed(config.seed)
    model = make_neural_model(method, features.shape[1], config, device)
    central_optimizer = make_optimizer(model, config) if not federated and config.persist_central_optimizer else None
    central_prior = snapshot(model) if bayesian and not federated else None
    evaluation_seed = derive_seed(config.seed, 32)
    traces, history, client_history, batch_classes = [], [], [], []
    best_ap, best_step = -1.0, 0
    total_visits, total_steps = 0, 0
    history_file = output / "history.csv"
    pending_history = output / "history.tmp"

    def record(trace: dict, step: int, client: int | None) -> None:
        traces.append({"step": step, "client": client, **trace})

    def record_batch(trace: dict, step: int, client: int | None) -> None:
        batch_classes.append({"step": step, "client": client, **trace})

    def diagnostics(step: int, client: int | None) -> dict:
        requested = {"trace": partial(record, step=step, client=client), "trace_interval": 32}
        if objective is not None:
            requested["batch_trace"] = partial(record_batch, step=step, client=client)
        return requested

    for step in range(1, (config.rounds if federated else config.central_epochs) + 1):
        start = perf_counter()
        payload = 0
        if federated:
            prior = snapshot(model)
            updates, counts, losses = [], [], []
            for client in schedule[step - 1]:
                local = deepcopy(model)
                rows = beats.clients[client]
                loss = update(
                    local, features, targets, rows, config, config.local_epochs, derive_seed(config.seed, step, client),
                    prior=prior, **diagnostics(step, client),
                )
                updates.append(local.state_dict())
                counts.append(len(rows))
                losses.append(loss)
                client_history.append({"step": step, "client": client, "training_beats": len(rows),
                                       "abnormal_beats": int(beats.labels[rows].sum()), **loss})
            model.load_state_dict(aggregate(updates, counts, bayesian))
            visits = sum(counts) * config.local_epochs
            payload = 2 * len(counts) * sum(value.numel() * value.element_size() for value in prior.values())
            loss = {key: float(np.average([row[key] for row in losses], weights=counts))
                    for key in losses[0] if key != "optimizer_steps"}
            loss["optimizer_steps"] = sum(row["optimizer_steps"] for row in losses)
        else:
            visits = len(train)
            loss = update(
                model, features, targets, train, config, 1, derive_seed(config.seed, step), prior=central_prior,
                optimizer=central_optimizer, **diagnostics(step, None),
            )
        training_seconds = perf_counter() - start
        start = perf_counter()
        prediction = predict_torch(model, valid_inputs, config, evaluation_seed)
        metrics, _ = score(valid_labels, prediction, config.calibration_bins)
        validation_seconds = perf_counter() - start
        total_visits += visits
        total_steps += loss["optimizer_steps"]
        history.append({
            "step": step, "training_beat_visits": visits, "cumulative_training_beat_visits": total_visits,
            "cumulative_optimizer_steps": total_steps, **loss, "training_seconds": training_seconds,
            "validation_seconds": validation_seconds, "parameter_payload_bytes": payload,
            **{f"validation_{name}": metrics[name] for name in METRICS},
        })
        write_csv(pending_history, history)
        pending_history.replace(history_file)
        ap = metrics["average_precision"]
        if ap > best_ap:
            best_ap, best_step = ap, step
            best_state, best_prediction = snapshot(model), prediction
        print(f"  {method} {step} | validation AP {ap:.4f} | training beats seen {total_visits}", flush=True)

    torch.save(snapshot(model), output / "final_model.pt")
    torch.save(best_state, output / "model.pt")
    cutoff = balanced_accuracy_threshold(valid_labels, best_prediction.probability)
    best = save_evaluation(output, valid_labels, best_prediction, (beats.rows[i] for i in validation), config, cutoff)
    final, _ = score(valid_labels, prediction, config.calibration_bins, cutoff)
    model.load_state_dict(best_state)
    start = perf_counter()
    training_prediction = predict_torch(model, features[train], config, evaluation_seed)
    training, _ = score(beats.labels[train], training_prediction, config.calibration_bins, cutoff)
    training_inference_seconds = perf_counter() - start
    write_csv(output / "client_history.csv", client_history)
    write_csv(output / "batch_trace.csv", traces)
    write_csv(output / "batch_class_distribution.csv", batch_classes)

    draws = config.eval_mc_samples if bayesian else 1
    resources = {
        "training_beat_visits": total_visits, "optimizer_steps": total_steps,
        "global_aggregations": config.rounds if federated else 0,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": sum(row["training_seconds"] for row in history),
        "validation_inference_seconds": sum(row["validation_seconds"] for row in history),
        "training_set_inference_seconds": training_inference_seconds,
        "wall_seconds": perf_counter() - started,
        "training_circuit_evaluations": total_visits * (config.train_mc_samples if bayesian else 1),
        "validation_circuit_evaluations": len(validation) * draws * len(history),
        "training_set_inference_circuit_evaluations": len(train) * draws,
        "parameter_payload_bytes": sum(row["parameter_payload_bytes"] for row in history),
    }
    write_json(output / "metrics.json", {
        "seed": config.seed, "method": method, "evaluation_split": "validation", "evaluation_seed": evaluation_seed,
        "best_step": best_step, "final_step": history[-1]["step"], "validation": best, "final_validation": final,
        "train": training, "resources": resources,
    })
    summary = {
        "seed": config.seed, "method": method, "mapping": config.vqnn_angle_mapping, "best_step": best_step,
        "step_unit": "round" if federated else "epoch", "final_step": history[-1]["step"],
        "training_average_precision": training["average_precision"],
        "final_validation_average_precision": final["average_precision"],
        **{f"validation_{key}": best[key] for key in METRICS},
        **resources,
    }
    return summary, history
