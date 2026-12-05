"""Shared training and model selection for the classical and federated baselines."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F

from .config import BAYESIAN, Config, FEDERATED, VQNN_METHODS, VQNN_PROFILES
from .data import Observations
from .metrics import Prediction, balanced_accuracy_threshold, posterior_prediction, score
from .models import MIN_STD, BayesianMLP, GaussianModel, aggregate, deterministic_mlp, standard_deviation


@dataclass
class Fitted:
    model: object
    best_step: int
    validation: dict
    history: list[dict]
    client_history: list[dict]
    trainable_parameters: int | None


def derive_seed(*values: int) -> int:
    return int(np.random.SeedSequence(values).generate_state(1)[0])


def make_neural_model(method: str, inputs: int, config: Config, device: torch.device) -> nn.Module:
    if method in VQNN_METHODS:
        from .vqnn import DenseAngleVQNN, GaussianVQNN

        qubits, layers = VQNN_PROFILES[config.vqnn_profile]
        if inputs != 2 * qubits:
            raise ValueError(f"{config.vqnn_profile} needs {2 * qubits} Dense-Angle inputs.")
        circuit = None
        if config.vqnn_backend == "qiskit_aer":
            from .vqnn_qiskit import QiskitDenseAngleCircuit

            circuit = QiskitDenseAngleCircuit(qubits, layers, config.vqnn_reupload, config.cpu_threads)
        model = DenseAngleVQNN(qubits, layers, config.vqnn_reupload, circuit=circuit)
        if method in BAYESIAN:
            model = GaussianVQNN(model, config.initial_variance, config.variance_reduction)
        return model.to(device)
    model = deterministic_mlp(inputs, config.hidden_sizes)
    if method == "feduab":
        model = BayesianMLP(model, config.initial_variance, config.variance_reduction)
    return model.to(device)


def make_optimizer(model: nn.Module, config: Config) -> torch.optim.Optimizer:
    optimizer_class = torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.SGD
    return optimizer_class(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


@torch.no_grad()
def parameter_diagnostics(model: nn.Module, before: dict[str, torch.Tensor]) -> dict:
    parameters = dict(model.named_parameters())
    statistics = {}
    for group, prefix in (("rotation", "rotations"), ("coupling", "couplings"), ("readout", "readout")):
        names = [name for name in parameters if name.startswith(prefix)]
        if names:
            values = torch.cat([parameters[name].detach().reshape(-1) for name in names])
            statistics.update({
                f"{group}_update_norm": sum((parameters[name] - before[name]).square().sum().item()
                                           for name in names) ** 0.5,
                f"{group}_parameter_min": values.min().item(),
                f"{group}_parameter_max": values.max().item(),
            })
    if isinstance(model, GaussianModel):
        scales = torch.cat([standard_deviation(parameter).reshape(-1)
                            for name, parameter in parameters.items() if name.endswith("_rho")])
        means = torch.cat([parameter.reshape(-1) for name, parameter in parameters.items() if name.endswith("_mu")])
        statistics.update({
            "posterior_mean_norm": means.norm().item(), "posterior_scale_mean": scales.mean().item(),
            "posterior_scale_median": scales.median().item(), "posterior_scale_max": scales.max().item(),
            "posterior_scale_near_floor_fraction": (scales <= 10 * MIN_STD).float().mean().item(),
        })
    return statistics


def gradient_diagnostics(model: nn.Module) -> dict:
    squared = {name: parameter.grad.detach().square().sum().item()
               for name, parameter in model.named_parameters() if parameter.grad is not None}
    return {
        "gradient_norm": sum(squared.values()) ** 0.5,
        **{f"{group}_gradient_norm": sum(value for name, value in squared.items() if name.startswith(prefix)) ** 0.5
           for group, prefix in (("rotation", "rotations"), ("coupling", "couplings"), ("readout", "readout"))},
    }


def update_model(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    config: Config,
    epochs: int,
    seed: int,
    prior: dict[str, torch.Tensor] | None = None,
    proximal: float = 0.0,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    trace: Callable[[dict], None] | None = None,
    trace_interval: int = 1,
) -> dict:
    optimizer = optimizer if optimizer is not None else make_optimizer(model, config)
    shuffle = torch.Generator().manual_seed(seed)
    noise = torch.Generator(device=features.device).manual_seed(derive_seed(seed, 1))
    rows = torch.as_tensor(indices, device=features.device)
    model.train()
    total = torch.zeros(2, device=features.device, dtype=torch.float64)
    bayesian = isinstance(model, GaussianModel)
    if bayesian and prior is None:
        raise ValueError("Gaussian training needs a fixed prior for the local or centralized update.")
    optimizer_steps = 0
    processed = 0
    for epoch in range(1, epochs + 1):
        order = rows[torch.randperm(len(rows), generator=shuffle).to(features.device)]
        for batch in order.split(config.batch_size):
            x, y = features[batch], labels[batch]
            optimizer.zero_grad()
            regularizer = y.new_zeros(())
            record = trace is not None and optimizer_steps % trace_interval == 0
            if bayesian:
                samples = [
                    F.binary_cross_entropy_with_logits(model(x, noise).squeeze(-1), y)
                    for _ in range(config.train_mc_samples)
                ]
                nll = torch.stack(samples).mean()
                if record:
                    kl = model.kl_components(prior)
                    regularizer = config.kl_weight * torch.stack(tuple(kl.values())).sum()
                else:
                    regularizer = config.kl_weight * model.kl_divergence(prior)
            else:
                nll = F.binary_cross_entropy_with_logits(model(x).squeeze(-1), y)
                if proximal:
                    distance = sum((weights - prior[name]).square().sum() for name, weights in model.named_parameters())
                    regularizer = 0.5 * proximal * distance
            (nll + regularizer).backward()
            if record:
                gradients = gradient_diagnostics(model)
                before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            if config.gradient_clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            optimizer_steps += 1
            processed += len(batch)
            total += torch.stack((nll.detach(), regularizer.detach())).double() * len(batch)
            if record:
                trace({
                    "local_epoch": epoch, "optimizer_step": optimizer_steps, "training_observations": processed,
                    "batch_size": len(batch), "learning_rate": optimizer.param_groups[0]["lr"],
                    "bce": nll.item(), "regularizer": regularizer.item(), "objective": (nll + regularizer).item(),
                    "gradient_clipped": config.gradient_clip_norm is not None
                    and gradients["gradient_norm"] > config.gradient_clip_norm,
                    "train_mc_samples": config.train_mc_samples if bayesian else 1,
                    "evaluation_mc_samples": config.eval_mc_samples if bayesian else 1,
                    **({"circuit_kl": sum(value.item() for name, value in kl.items() if not name.startswith("readout")),
                        "readout_kl": sum(value.item() for name, value in kl.items() if name.startswith("readout"))}
                       if bayesian else {}),
                    **gradients, **parameter_diagnostics(model, before),
                })
    loss = (total / (epochs * len(rows))).tolist()
    if not np.isfinite(loss).all() or any(not parameter.isfinite().all() for parameter in model.parameters()):
        raise ValueError("Training produced a nonfinite loss or parameter. Check data, learning rate, and KL weight.")
    return {"train_nll": loss[0], "train_regularizer": loss[1], "optimizer_steps": optimizer_steps}


@torch.no_grad()
def probability_draws(model: GaussianModel, inputs: torch.Tensor, config: Config, seed: int):
    model.eval()
    rng = torch.Generator(device=inputs.device).manual_seed(seed)
    batches = inputs.split(max(config.batch_size, 256))
    for _ in range(config.eval_mc_samples):
        draw = model.draw(rng)
        probabilities = [model.logits_for_draw(batch, draw).squeeze(-1).sigmoid() for batch in batches]
        yield torch.cat(probabilities).cpu().numpy()


@torch.no_grad()
def predict_torch(
    model: nn.Module, inputs: torch.Tensor, config: Config, seed: int,
) -> Prediction:
    model.eval()
    if isinstance(model, GaussianModel):
        return posterior_prediction(probability_draws(model, inputs, config, seed))
    batches = inputs.split(max(config.batch_size, 256))
    return Prediction(torch.cat([model(batch).squeeze(-1).sigmoid() for batch in batches]).cpu().numpy())


def predict_model(model: object, features: np.ndarray, config: Config, device: torch.device, seed: int) -> Prediction:
    if isinstance(model, nn.Module):
        inputs = torch.from_numpy(features).to(device)
        return predict_torch(model, inputs, config, seed)
    return Prediction(model.predict_proba(features)[:, 1])


def fit_tabular(method: str, observations: Observations, config: Config) -> Fitted:
    if method == "logistic":
        model = LogisticRegression(max_iter=1000, random_state=config.seed)
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=config.seed, n_jobs=config.cpu_threads)
    train, valid = (observations.splits[name] for name in ("train", "validation"))
    start = perf_counter()
    model.fit(observations.features[train], observations.labels[train])
    train_seconds = perf_counter() - start
    labels = observations.labels[valid]
    prediction = Prediction(model.predict_proba(observations.features[valid])[:, 1])
    threshold = balanced_accuracy_threshold(labels, prediction.probability) if config.threshold_selection == "balanced_accuracy" else 0.5
    validation, _ = score(labels, prediction, config.calibration_bins, threshold)
    return Fitted(model, 1, validation, [{"step": 1, "training_seconds": train_seconds}], [], None)


def fit_neural(
    method: str, observations: Observations, config: Config,
    features: torch.Tensor, labels: torch.Tensor, schedule: list[list[int]],
    *,
    trace: Callable[[dict], None] | None = None,
    trace_interval: int = 1,
    train_monitor: np.ndarray | None = None,
    client_monitor: bool = False,
) -> Fitted:
    bayesian = method in BAYESIAN
    federated = method in FEDERATED
    torch.manual_seed(config.seed)
    model = make_neural_model(method, features.shape[1], config, features.device)
    optimizer = make_optimizer(model, config) if not federated and config.persist_central_optimizer else None
    fixed_prior = (
        {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        if bayesian and not federated else None
    )

    train, valid = (observations.splits[name] for name in ("train", "validation"))
    valid_features = features[valid]
    selection_seed = derive_seed(config.seed, 32)
    history, client_history = [], []
    best_state, best_validation = None, None
    best_step = 0
    steps = config.rounds if federated else config.central_epochs
    def trace_context(row, step, client):
        trace({"step": step, "client": client, **row})

    if client_monitor and federated:
        before, _ = score(observations.labels[valid], predict_torch(model, valid_features, config, selection_seed),
                          config.calibration_bins)
        monitor = np.random.default_rng(derive_seed(config.seed, 90))
        probe = monitor.choice(valid, min(512, len(valid)), replace=False)
        probe_positions = np.searchsorted(valid, probe)
    for step in range(1, steps + 1):
        start = perf_counter()
        if federated:
            chosen = schedule[step - 1]
            global_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            states, counts, local_metrics = [], [], []
            for client in chosen:
                local = deepcopy(model)
                indices = observations.clients[client]
                client_start = perf_counter()
                loss = update_model(
                    local, features, labels, indices, config, config.local_epochs,
                    derive_seed(config.seed, step, client), prior=global_state,
                    proximal=config.prox_mu if method == "fedprox" else 0.0,
                    trace=partial(trace_context, step=step, client=client) if trace else None,
                    trace_interval=trace_interval,
                )
                counts.append(len(indices))
                states.append(local.state_dict())
                local_metrics.append(loss)
                client_details = {
                    "round": step, "client": client, "observations": len(indices),
                    **loss, "training_seconds": perf_counter() - client_start,
                }
                if client_monitor:
                    client_train = monitor.choice(indices, min(512, len(indices)), replace=False)
                    for split, sample in (("train", client_train), ("validation", probe)):
                        local_scores, _ = score(observations.labels[sample],
                                                predict_torch(local, features[sample], config, selection_seed),
                                                config.calibration_bins)
                        client_details[f"{split}_average_precision"] = local_scores["average_precision"]
                        client_details[f"{split}_observations"] = len(sample)
                client_history.append(client_details)
            aggregation_start = perf_counter()
            merged = aggregate(states, counts, bayesian)
            model.load_state_dict(merged)
            payload = sum(value.numel() * value.element_size() for value in global_state.values())
            round_details = {
                **{key: float(np.average([loss[key] for loss in local_metrics], weights=counts))
                   for key in ("train_nll", "train_regularizer")},
                "participating_clients": len(chosen), "training_observations": sum(counts),
                "optimizer_steps": sum(loss["optimizer_steps"] for loss in local_metrics),
                "aggregation_seconds": perf_counter() - aggregation_start,
                "parameter_payload_bytes": 2 * payload * len(chosen),
            }
            if client_monitor:
                round_details["pre_aggregation_validation_ap"] = before["average_precision"]
                round_details["aggregation_update_norm"] = sum(
                    (value - global_state[key]).square().sum().item() for key, value in merged.items()
                ) ** 0.5
        else:
            round_details = update_model(
                model, features, labels, train, config, 1, derive_seed(config.seed, step), prior=fixed_prior,
                optimizer=optimizer, trace=partial(trace_context, step=step, client=None) if trace else None,
                trace_interval=trace_interval,
            )
            round_details["training_observations"] = len(train)
        training_seconds = perf_counter() - start
        validation_start = perf_counter()
        predictions = predict_torch(model, valid_features, config, selection_seed)
        validation, _ = score(observations.labels[valid], predictions, config.calibration_bins)
        if client_monitor and federated:
            before = validation
            probe_scores, _ = score(observations.labels[probe], Prediction(predictions.probability[probe_positions]),
                                    config.calibration_bins)
            for row in client_history[-len(chosen):]:
                row["global_validation_probe_ap_after"] = probe_scores["average_precision"]
        if train_monitor is not None:
            train_metrics, _ = score(observations.labels[train_monitor],
                                     predict_torch(model, features[train_monitor], config, selection_seed),
                                     config.calibration_bins)
            round_details.update({
                "training_score_observations": len(train_monitor),
                "training_average_precision": train_metrics["average_precision"],
                "training_predictive_nll": train_metrics["negative_log_likelihood"],
                "training_brier": train_metrics["brier"],
                "validation_brier": validation["brier"], "validation_ece": validation["ece"],
            })
        history.append({
            "step": step, **round_details, "training_seconds": training_seconds,
            "validation_seconds": perf_counter() - validation_start,
            "validation_average_precision": validation["average_precision"],
            "validation_nll": validation["negative_log_likelihood"],
            **({"validation_auroc": validation["auroc"]} if config.vqnn_profile is not None else {}),
        })
        if best_validation is None or validation["average_precision"] > best_validation["average_precision"]:
            best_step, best_validation = step, validation
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if (steps > 10 or config.vqnn_profile is not None) and (
            step == 1 or step % max(1, steps // 10) == 0 or step == steps
        ):
            print(f"  {method} {step}/{steps} | validation AP {validation['average_precision']:.4f}", flush=True)
    model.load_state_dict(best_state)
    if config.threshold_selection == "balanced_accuracy":
        prediction = predict_torch(model, valid_features, config, selection_seed)
        valid_labels = observations.labels[valid]
        cutoff = balanced_accuracy_threshold(valid_labels, prediction.probability)
        best_validation, _ = score(valid_labels, prediction, config.calibration_bins, cutoff)

    return Fitted(model, best_step, best_validation, history, client_history,
                  sum(parameter.numel() for parameter in model.parameters()))
