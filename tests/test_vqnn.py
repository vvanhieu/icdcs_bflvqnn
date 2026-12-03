import csv
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from feduab_ecg.config import Config
from feduab_ecg.data import load_records, prepare
from feduab_ecg.experiment import run
from feduab_ecg.external import load_saved_model
from feduab_ecg.models import aggregate
from feduab_ecg.posterior_sweep import sweep_vqnn
from feduab_ecg.study import read_json
from feduab_ecg.training import derive_seed, predict_model
from feduab_ecg.vqnn import DenseAngleCircuit, DenseAngleVQNN, GaussianVQNN
from feduab_ecg.vqnn_kl_study import compare_kl


def explicit_two_qubit_readout(x, rotations, couplings, reupload):
    def ry(angle):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        return np.array([[c, -s], [s, c]])

    def rz(angle):
        return np.diag(np.exp(-0.5j * angle * np.array([1, -1])))

    state = np.array([1, 0, 0, 0], dtype=np.complex128)
    zz = np.array([1, -1, -1, 1])
    for index, (rotation, coupling) in enumerate(zip(rotations, couplings, strict=True)):
        if index == 0 or reupload:
            state = np.kron(rz(x[3]) @ ry(x[2]), rz(x[1]) @ ry(x[0])) @ state
        state = np.kron(rz(rotation[1, 0]), rz(rotation[0, 0])) @ state
        state = np.array([1, 1, 1, -1]) * state
        state = np.exp(-0.5j * coupling[0] * zz) * state
        state = np.kron(ry(rotation[1, 1]), ry(rotation[0, 1])) @ state
    probabilities = abs(state) ** 2
    return probabilities @ np.stack(([1, -1, 1, -1], [1, 1, -1, -1], zz), axis=1)


class VQNNTests(unittest.TestCase):
    def test_dense_angle_readout_matches_explicit_gate_matrices(self):
        inputs = np.array([[0.2, 0.5, -0.9, 0.7], [-0.3, 0.5, 1.0, 0.1]])
        rotations = np.arange(8).reshape(2, 2, 2) * 0.08 - 0.16
        couplings = np.array([[0.7], [-0.5]])
        for reupload in (True, False):
            circuit = DenseAngleCircuit(2, 2, reupload).double()
            result = circuit(torch.from_numpy(inputs), torch.from_numpy(rotations), torch.from_numpy(couplings))
            expected = np.stack([explicit_two_qubit_readout(x, rotations, couplings, reupload) for x in inputs])
            np.testing.assert_allclose(result.numpy(), expected, rtol=0, atol=1e-12)

    def test_gaussian_circuit_and_readout_learn_and_fuse(self):
        torch.manual_seed(29)
        model = GaussianVQNN(DenseAngleVQNN(4, 2), 0.01, 2)
        prior = {key: value.clone() for key, value in model.state_dict().items()}
        self.assertEqual(model.kl_divergence(prior).item(), 0.0)
        x = torch.randn(5, 8, generator=torch.Generator().manual_seed(33))
        logits = model(x, torch.Generator().manual_seed(42))
        logits.square().mean().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(parameter.grad.isfinite().all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        self.assertTrue(torch.all(model.couplings_mu.grad.abs().sum(dim=1) > 0))
        other = {name: value + 0.4 if name.endswith("_mu") else value for name, value in prior.items()}
        fused = aggregate([prior, other], [1, 3], True)
        self.assertEqual(fused.keys(), prior.keys())
        for name, values in fused.items():
            torch.testing.assert_close(values, prior[name] + 0.3 if name.endswith("_mu") else prior[name])
        model.load_state_dict(fused)
        self.assertGreater(model.kl_divergence(prior).item(), 0.0)

    def test_input_ranking_is_independent_of_held_out_signal(self):
        config = Config(vqnn_profile="q6-l4")
        original = prepare(config)
        records, manifest = load_records(config)
        held_out = {original.rows[index]["record_id"] for index in original.splits["test"]}
        stronger = [replace(record, signal=record.signal * 3) if record.id in held_out else record for record in records]
        with patch("feduab_ecg.data.load_training_records", return_value=(stronger, manifest)):
            updated = prepare(config)
        self.assertEqual(original.transform, updated.transform)
        self.assertEqual(original.features.shape[1], 12)
        np.testing.assert_array_equal(original.features[original.splits["train"]], updated.features[updated.splits["train"]])
        self.assertLessEqual(float(np.abs(original.features).max()), float(np.float32(np.pi)))

    def test_smoke_checkpoint_replays_posterior_probabilities(self):
        path = Path(__file__).resolve().parents[1] / "configs/vqnn-smoke.json"
        config = Config.load(path)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = run(config, Path(directory))
            saved = read_json(result / "transform.json")
            observations = prepare(config, saved)
            test = observations.splits["test"]
            method_dir = result / "feduab_vqnn"
            device = torch.device("cpu")
            model = load_saved_model("feduab_vqnn", method_dir / "model.pt", config, 8, device)
            prediction = predict_model(model, observations.features[test], config, device, derive_seed(config.seed, 64))
            with (method_dir / "predictions.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            np.testing.assert_array_equal(prediction.probability, [float(row["positive_probability"]) for row in rows])
            p = prediction.probability
            u = prediction.uncertainty
            np.testing.assert_allclose(u["aleatoric_variance"] + u["epistemic_variance"], p * (1 - p), atol=1e-12)
            validation = observations.splits["validation"]
            p_valid = predict_model(model, observations.features[validation], config, device, derive_seed(config.seed, 32)).probability
            labels = observations.labels[validation]
            best = max(
                ((p_valid[labels == 1] >= cutoff).mean() + (p_valid[labels == 0] < cutoff).mean()) / 2
                for cutoff in np.linspace(0, 1, 201)
            )
            self.assertAlmostEqual(best, read_json(method_dir / "metrics.json")["validation"]["balanced_accuracy"])
            self.assertEqual(read_json(result / "status.json")["state"], "completed")

    def test_validation_only_exports_validation_predictions_and_round_history(self):
        path = Path(__file__).resolve().parents[1] / "configs/vqnn-smoke.json"
        config = replace(Config.load(path), methods=("feduab_vqnn",), rounds=2)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = run(config, Path(directory), evaluation_split="validation")
            saved = read_json(result / "status.json")
            self.assertEqual(saved, {"state": "completed", "evaluation_split": "validation"})
            method_dir = result / "feduab_vqnn"
            metrics = read_json(method_dir / "metrics.json")
            self.assertNotIn("test", metrics)
            with (method_dir / "predictions.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), metrics["validation"]["observations"])
            self.assertEqual({row["split"] for row in rows}, {"validation"})
            with (method_dir / "history.csv").open(newline="") as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual([int(row["step"]) for row in history], [1, 2])
            self.assertIn("validation_auroc", history[0])
            self.assertAlmostEqual(float(history[metrics["best_step"] - 1]["validation_average_precision"]),
                                   metrics["validation"]["average_precision"])

            posterior = sweep_vqnn(result, (2, 5))
            protocol = read_json(posterior / "protocol.json")
            self.assertEqual(protocol["best_step"], metrics["best_step"])
            self.assertEqual(protocol["draw_budgets"], [2, 4, 5])
            self.assertEqual(protocol["replay_max_probability_error"], 0)
            with (posterior / "posterior_samples.csv").open(newline="") as stream:
                estimates = {int(row["draws"]): row for row in csv.DictReader(stream)}
            self.assertEqual(estimates[0]["mode"], "posterior_mean_parameters")
            self.assertEqual(estimates[4]["saved_draw_budget"], "True")
            self.assertEqual(float(estimates[4]["average_precision"]), metrics["validation"]["average_precision"])
            self.assertEqual({float(row["threshold"]) for row in estimates.values()}, {metrics["validation"]["threshold"]})

    def test_centralized_validation_scores_selected_models_on_pooled_training_beats(self):
        path = Path(__file__).resolve().parents[1] / "configs/vqnn-smoke.json"
        config = replace(Config.load(path), methods=("mlp", "vqnn"), central_epochs=2)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = run(config, Path(directory), evaluation_split="validation")
            self.assertEqual(read_json(result / "clients.json")["schedule"], [])
            train_count = read_json(result / "splits.json")["train"]["observations"]
            with (result / "comparison.csv").open(newline="") as stream:
                comparison = {row["method"]: row for row in csv.DictReader(stream)}
            for method in config.methods:
                method_dir = result / method
                metrics = read_json(method_dir / "metrics.json")
                self.assertEqual(metrics["train"]["observations"], train_count)
                self.assertNotIn("test", metrics)
                self.assertEqual(float(comparison[method]["train_average_precision"]),
                                 metrics["train"]["average_precision"])
                self.assertEqual(metrics["resources"]["parameter_payload_bytes"], 0)
                with (method_dir / "history.csv").open(newline="") as stream:
                    history = list(csv.DictReader(stream))
                self.assertEqual([int(row["step"]) for row in history], [1, 2])
            quantum_resources = read_json(result / "vqnn" / "metrics.json")["resources"]
            self.assertEqual(quantum_resources["training_statevector_evolutions"], 2 * train_count)

    def test_kl_trial_reuses_saved_split_and_matches_round_budget(self):
        path = Path(__file__).resolve().parents[1] / "configs/vqnn-smoke.json"
        config = replace(Config.load(path), methods=("fedavg", "feduab_vqnn"), rounds=2, local_epochs=2,
                         train_mc_samples=2)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            reference = run(config, Path(directory), evaluation_split="validation")
            study = compare_kl(reference, 2, (0.00003,))
            with (study / "comparison.csv").open(newline="") as stream:
                baseline, trial = csv.DictReader(stream)
            trained = Path(trial["training_run"])
            self.assertEqual(baseline["condition"], "reference")
            self.assertEqual(Path(baseline["training_run"]), reference)
            self.assertEqual(Config.load(trained / "config.json"),
                             replace(config, methods=("feduab_vqnn",), kl_weight=0.00003))
            self.assertEqual(read_json(trained / "status.json"), {"state": "completed", "evaluation_split": "validation"})
            self.assertEqual(read_json(trained / "clients.json"), read_json(reference / "clients.json"))
            self.assertEqual((trained / "observation_splits.csv").read_bytes(),
                             (reference / "observation_splits.csv").read_bytes())
            self.assertEqual(read_json(trained / "transform.json"), read_json(reference / "transform.json"))
            with (study / "validation_curve.csv").open(newline="") as stream:
                curve = list(csv.DictReader(stream))
            self.assertEqual(len(curve), 4)
            for original, changed in zip(curve[:2], curve[2:], strict=True):
                for field in ("step", "training_observations", "optimizer_steps"):
                    self.assertEqual(original[field], changed[field])
            self.assertAlmostEqual(float(trial["ap_change"]),
                                   float(trial["average_precision"]) - float(baseline["average_precision"]))
