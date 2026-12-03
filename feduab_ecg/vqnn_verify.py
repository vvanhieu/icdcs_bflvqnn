"""Independent checks for saved VQNN scores and the statevector circuit."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

from .config import BAYESIAN, Config, VQNN_PROFILES
from .data import SYMBOL_GROUP, prepare, sha256_file
from .experiment import setup_device
from .external import load_saved_model
from .study import read_json
from .training import derive_seed, probability_draws
from .vqnn import DenseAngleCircuit


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def probabilities_by_class(labels: np.ndarray, p: np.ndarray, bins: int) -> dict:
    """Compute AP from tied score groups and AUROC from average ranks."""
    n_pos, n_neg = int(labels.sum()), len(labels) - int(labels.sum())
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = labels[order].cumsum()[ends]
    assigned = np.minimum(np.floor(p * bins).astype(int), bins - 1)
    ece = sum(abs(np.sum(p[assigned == i] - labels[assigned == i])) for i in range(bins)) / len(p)
    chosen = np.where(labels == 1, p, 1 - p)
    return {
        "average_precision": float((np.diff(np.r_[0, tp]) * tp / (ends + 1)).sum() / n_pos) if n_pos and n_neg else None,
        "auroc": float((rankdata(p)[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        if n_pos and n_neg else None,
        "negative_log_likelihood": float(-np.log(np.maximum(chosen, np.finfo(float).eps)).mean()),
        "brier": float(np.mean((p - labels) ** 2)),
        "ece": float(ece),
    }


def audit_predictions(run: Path, replay: bool = False) -> list[dict]:
    status = read_json(run / "status.json")
    if status.get("state") != "completed" or status.get("evaluation_split") != "validation":
        raise ValueError(f"Use a completed validation-only run for the prediction audit. Found {run}.")
    config = Config.load(run / "config.json")
    rows = [row for row in read_rows(run / "observation_splits.csv") if row["split"] == "validation"]
    identity = ("observation_id", "record_id", "group_id", "annotation", "annotation_group", "label")
    expected = [tuple(row[key] for key in identity) for row in rows]
    labels = np.array([int(row["label"]) for row in rows])
    if not rows or len({row["observation_id"] for row in rows}) != len(rows):
        raise ValueError(f"Validation observation identities are missing or duplicated in {run}.")
    for row, label in zip(rows, labels, strict=True):
        group = SYMBOL_GROUP.get(row["annotation"])
        if group not in ("N", "S", "V", "F") or group != row["annotation_group"] or int(group != "N") != label:
            raise ValueError(f"Unexpected binary beat mapping for {row['observation_id']}.")

    if replay:
        observations = prepare(config, read_json(run / "transform.json"))
        valid = observations.splits["validation"]
        if [observations.rows[i]["observation_id"] for i in valid] != [row["observation_id"] for row in rows]:
            raise ValueError(f"Reconstructed validation rows differ from {run}.")
        device = setup_device(config)
        inputs = torch.from_numpy(observations.features[valid]).to(device)

    output = []
    for method in config.methods:
        folder = run / method
        predictions = read_rows(folder / "predictions.csv")
        if [tuple(row[key] for key in identity) for row in predictions] != expected:
            raise ValueError(f"Predictions do not align with validation observations for {method} in {run}.")
        if {row["split"] for row in predictions} != {"validation"}:
            raise ValueError(f"The predictions for {method} in {run} contain a different split.")
        p = np.array([float(row["positive_probability"]) for row in predictions])
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f"Invalid positive probabilities for {method} in {run}.")
        saved = read_json(folder / "metrics.json")
        threshold = saved["validation"]["threshold"]
        if [int(row["predicted_label"]) for row in predictions] != (p >= threshold).astype(int).tolist():
            raise ValueError(f"Saved threshold decisions differ for {method} in {run}.")
        metrics = probabilities_by_class(labels, p, config.calibration_bins)
        for key, value in metrics.items():
            archived = saved["validation"][key]
            if value is None and archived is None:
                continue
            if value is None or archived is None or not np.isclose(value, archived, atol=1e-10, rtol=0):
                raise ValueError(f"Recomputed {key} differs for {method} in {run}.")
        history = read_rows(folder / "history.csv")
        best = max(history, key=lambda row: float(row["validation_average_precision"]))
        if int(best["step"]) != saved["best_step"] or not np.isclose(
            float(best["validation_average_precision"]), metrics["average_precision"], atol=1e-10, rtol=0,
        ):
            raise ValueError(f"Selected checkpoint does not match the validation history for {method} in {run}.")
        checkpoint = folder / "model.pt"
        error = None
        if replay:
            model = load_saved_model(method, checkpoint, config, inputs.shape[1], device)
            model.eval()
            with torch.no_grad():
                if method in BAYESIAN:
                    draws = probability_draws(model, inputs, config, derive_seed(config.seed, 32))
                    restored = np.stack(list(draws), dtype=np.float64).mean(axis=0)
                else:
                    restored = torch.cat([
                        torch.special.expit(model(batch).squeeze(-1))
                        for batch in inputs.split(max(config.batch_size, 256))
                    ]).cpu().numpy()
            error = float(np.max(np.abs(restored - p)))
            if error > 2e-5:
                raise ValueError(f"Reloaded checkpoint differs from saved probabilities for {method} in {run}.")
        reverse_ap = probabilities_by_class(labels, 1 - p, config.calibration_bins)["average_precision"]
        quantiles = np.quantile(p, (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1))
        unique = len(np.unique(p))
        output.append({
            "run": str(run), "method": method, "best_step": saved["best_step"], "observations": len(p),
            "positive_prevalence": float(labels.mean()), "probability_mean": float(p.mean()),
            "probability_sd": float(p.std()), "unique_probabilities": unique,
            "predicted_positive_rate": float(np.mean(p >= threshold)),
            "probability_label_correlation": float(np.corrcoef(p, labels)[0, 1]) if p.std() > 0 and labels.std() > 0 else None,
            **{f"probability_{name}": value for name, value in zip(
                ("min", "q05", "q25", "median", "q75", "q95", "max"), quantiles, strict=True,
            )},
            **metrics, "reversed_average_precision": reverse_ap, "near_constant": bool(p.std() <= 1e-6),
            "auroc_below_half": metrics["auroc"] is not None and metrics["auroc"] < 0.5,
            "checkpoint_sha256": sha256_file(checkpoint), "checkpoint_probability_max_error": error,
        })
    return output


def kron_gate(matrix: np.ndarray, wire: int, qubits: int) -> np.ndarray:
    result = np.ones((1, 1))
    for index in reversed(range(qubits)):
        result = np.kron(result, matrix if index == wire else np.eye(2))
    return result


def reference_states(x: np.ndarray, rotations: np.ndarray, couplings: np.ndarray, reupload: bool) -> list[np.ndarray]:
    """Apply explicit matrices in little-endian order, one gate at a time."""
    qubits = rotations.shape[1]

    def ry(angle):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        return np.array(((c, -s), (s, c)))

    def rz(angle):
        return np.diag(np.exp(-0.5j * angle * np.array([1, -1])))

    state = np.eye(1, 2 ** qubits, dtype=np.complex128).ravel()
    pairs = [(kron_gate(np.diag([0, 1]), wire, qubits).diagonal(),
              kron_gate(np.diag([0, 1]), wire + 1, qubits).diagonal()) for wire in range(qubits - 1)]
    states = []
    for layer, (rotation, coupling) in enumerate(zip(rotations, couplings, strict=True)):
        if layer == 0 or reupload:
            for wire in range(qubits):
                state = kron_gate(ry(x[2 * wire]), wire, qubits) @ state
                state = kron_gate(rz(x[2 * wire + 1]), wire, qubits) @ state
        for wire in range(qubits):
            state = kron_gate(rz(rotation[wire, 0]), wire, qubits) @ state
        for angle, (left, right) in zip(coupling, pairs, strict=True):
            state = np.diag(1 - 2 * left * right) @ state
            state = np.diag(np.exp(-0.5j * angle * (1 - 2 * left) * (1 - 2 * right))) @ state
        for wire in range(qubits):
            state = kron_gate(ry(rotation[wire, 1]), wire, qubits) @ state
        states.append(state)
    return states


def verify_circuit(profile: str, seed: int = 42) -> tuple[dict, list[dict]]:
    q, layers = VQNN_PROFILES[profile]
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.uniform(-2, 2, (3, 2 * q)))
    rotations = torch.tensor(rng.uniform(-0.7, 0.7, (layers, q, 2)), requires_grad=True)
    couplings = torch.tensor(rng.uniform(-0.7, 0.7, (layers, q - 1)), requires_grad=True)
    width = q * (q + 1) // 2
    weight = torch.tensor(rng.uniform(-0.4, 0.4, width), requires_grad=True)
    bias = torch.tensor(0.13, dtype=torch.float64, requires_grad=True)
    z = [kron_gate(np.diag([1, -1]), wire, q).diagonal() for wire in range(q)]
    observables = np.array(z + [left * right for left, right in combinations(z, 2)]).T
    matrix_error, norm_error, readout_error = 0.0, 0.0, 0.0
    for reupload in (False, True):
        states = np.array([reference_states(row, rotations.detach().numpy(), couplings.detach().numpy(), reupload)
                           for row in x.numpy()])
        for prefix in range(1, layers + 1):
            circuit = DenseAngleCircuit(q, prefix, reupload).double()
            actual = circuit.statevector(x, rotations[:prefix], couplings[:prefix]).detach().numpy()
            matrix_error = max(matrix_error, float(np.max(np.abs(actual - states[:, prefix - 1]))))
            norm_error = max(norm_error, float(np.max(np.abs((np.abs(actual) ** 2).sum(axis=1) - 1))))
        measured = circuit(x, rotations, couplings).detach().numpy()
        readout_error = max(readout_error, float(np.max(np.abs(measured - (np.abs(states[:, -1]) ** 2) @ observables))))
        if np.max(np.abs(measured)) > 1 + 1e-12:
            raise AssertionError(f"{profile} gave an expectation outside [-1, 1].")
    basis = torch.zeros((2, 2 * q), dtype=torch.float64)
    basis[1, 0] = torch.pi
    known = DenseAngleCircuit(q, layers, False).double()(basis, torch.zeros_like(rotations), torch.zeros_like(couplings))
    np.testing.assert_allclose(known.numpy(), observables[[0, 1]], atol=1e-12, rtol=0)
    names = ("rotations", "couplings", "readout_weight", "readout_bias")
    params = (rotations, couplings, weight, bias)

    def objective(batch):
        return (circuit(batch, rotations, couplings) @ weight + bias).square().sum()

    analytic = torch.autograd.grad(objective(x), params)
    per_row = torch.autograd.grad(sum(objective(row.unsqueeze(0)) for row in x), params)
    gradients = []
    for name, param, gradient, separate in zip(names, params, analytic, per_row, strict=True):
        numeric = torch.empty_like(param)
        epsilon = 1e-6
        with torch.no_grad():
            for index in range(param.numel()):
                flat = param.view(-1)
                original = flat[index].item()
                flat[index] = original + epsilon
                plus = objective(x).item()
                flat[index] = original - epsilon
                minus = objective(x).item()
                flat[index] = original
                numeric.view(-1)[index] = (plus - minus) / (2 * epsilon)
        torch.testing.assert_close(gradient, numeric, atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(gradient, separate, atol=1e-11, rtol=0)
        gradients.append({
            "profile": profile, "parameter_group": name, "parameters": param.numel(),
            "gradient_norm": gradient.norm().item(), "max_finite_difference_error": (gradient - numeric).abs().max().item(),
            "max_batch_gradient_error": (gradient - separate).abs().max().item(),
            "parameters_with_nonzero_gradient": int((gradient.abs() > 1e-9).sum()),
        })
    if max(matrix_error, norm_error, readout_error) > 1e-11:
        raise AssertionError(f"{profile} failed the independent gate or norm check.")
    with torch.no_grad():
        terminal = rotations.detach().clone()
        terminal[-1, :, 1] = 0
        shifted = couplings.detach().clone()
        shifted[-1] += 0.37
        phase_only_error = (circuit(x, terminal, couplings) - circuit(x, terminal, shifted)).abs().max().item()
        mixed_effect = (circuit(x, rotations, couplings) - circuit(x, rotations, shifted)).abs().max().item()
    if phase_only_error > 1e-11 or mixed_effect <= 1e-7:
        raise AssertionError(f"{profile} failed the terminal phase and mixing check.")
    return {
        "profile": profile, "qubits": q, "layers": layers, "statevector_width": 2 ** q, "observables": width,
        "circuit_parameters": rotations.numel() + couplings.numel(),
        "deterministic_parameters": sum(param.numel() for param in params),
        "gaussian_parameters": 2 * sum(param.numel() for param in params),
        "maximum_statevector_error": matrix_error, "maximum_layer_norm_error": norm_error,
        "maximum_readout_error": readout_error, "checked_reupload": [False, True],
        "terminal_rzz_effect_without_mixing": phase_only_error, "terminal_rzz_effect_with_mixing": mixed_effect,
    }, gradients
