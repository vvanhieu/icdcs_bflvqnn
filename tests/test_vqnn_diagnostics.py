from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from feduab_ecg.config import Config
from feduab_ecg.data import prepare
from feduab_ecg.experiment import run, setup_device, write_csv
from feduab_ecg.models import standard_deviation
from feduab_ecg.study import read_json
from feduab_ecg.training import fit_neural, make_neural_model
from feduab_ecg.vqnn_diagnostics import DiagnosticStudy
from feduab_ecg.vqnn_verify import audit_predictions, read_rows, verify_circuit


class VQNNDiagnosticTests(unittest.TestCase):
    def test_independent_circuit_and_finite_difference_checks_for_both_profiles(self):
        torch.set_num_threads(1)
        for profile, circuit_parameters, observables in (("q4-l2", 22, 10), ("q6-l4", 68, 21)):
            with self.subTest(profile=profile):
                result, gradients = verify_circuit(profile)
                self.assertEqual(result["circuit_parameters"], circuit_parameters)
                self.assertEqual(result["observables"], observables)
                self.assertLess(result["maximum_statevector_error"], 1e-11)
                for group in gradients:
                    self.assertEqual(group["parameters_with_nonzero_gradient"], group["parameters"])
                    self.assertLess(group["max_finite_difference_error"], 1e-7)

    def test_alternate_mappings_keep_training_rank_and_replay_exactly(self):
        config = Config(vqnn_profile="q6-l4", methods=("vqnn",))
        original = prepare(config)
        names = original.transform["dense_angle"]["feature_names"]
        for mapping in ("half_pi_times_tanh", "clipped_linear"):
            alternative = replace(config, vqnn_angle_mapping=mapping)
            mapped = prepare(alternative)
            fitted = mapped.transform["dense_angle"]
            self.assertEqual(fitted["feature_names"], names)
            self.assertEqual(fitted["fitted_observations"], len(original.splits["train"]))
            self.assertEqual(fitted["scale"], original.transform["dense_angle"]["scale"])
            np.testing.assert_array_equal(mapped.features, prepare(alternative, mapped.transform).features)
            if mapping == "half_pi_times_tanh":
                np.testing.assert_array_equal(mapped.features, original.features / 2)
            else:
                self.assertEqual(len(fitted["clip_at"]), 12)
                self.assertLessEqual(np.abs(mapped.features).max(), np.float32(np.pi))
            with self.assertRaisesRegex(ValueError, "differs from the configured mapping"):
                prepare(config, mapped.transform)

    def test_central_gaussian_training_trace_preserves_optimization(self):
        config = Config(vqnn_profile="q4-l2", methods=("gaussian_vqnn",), optimizer="adamw",
                        central_epochs=2, persist_central_optimizer=True, train_mc_samples=2, eval_mc_samples=4)
        device = setup_device(config)
        observations = prepare(config)
        features = torch.from_numpy(observations.features)
        labels = torch.as_tensor(observations.labels, dtype=torch.float32)
        torch.manual_seed(config.seed)
        initial = make_neural_model("gaussian_vqnn", features.shape[1], config, device)
        trace = []
        with redirect_stdout(io.StringIO()):
            plain = fit_neural("gaussian_vqnn", observations, config, features, labels, [])
            instrumented = fit_neural("gaussian_vqnn", observations, config, features, labels, [], trace=trace.append)
        self.assertEqual(plain.best_step, instrumented.best_step)
        self.assertEqual(plain.validation, instrumented.validation)
        for name, parameter in plain.model.state_dict().items():
            torch.testing.assert_close(parameter, instrumented.model.state_dict()[name], atol=0, rtol=0)
            self.assertFalse(torch.equal(parameter, initial.state_dict()[name]))
            if name.endswith("_rho"):
                self.assertTrue(torch.all(standard_deviation(parameter) > 0))
        self.assertEqual(len(trace), sum(row["optimizer_steps"] for row in plain.history))
        self.assertTrue(all(row["circuit_kl"] >= -1e-6 and row["readout_kl"] >= -1e-6 for row in trace))
        self.assertGreater(max(row["coupling_update_norm"] for row in trace), 0)

    def test_audit_replays_probability_metrics_and_rejects_misaligned_rows(self):
        config = Config(vqnn_profile="q4-l2", methods=("vqnn", "gaussian_vqnn"),
                        central_epochs=1, eval_mc_samples=4, threshold_selection="balanced_accuracy")
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = run(config, Path(directory), evaluation_split="validation")
            records = audit_predictions(result, replay=True)
            self.assertEqual({row["method"] for row in records}, set(config.methods))
            for row in records:
                self.assertLessEqual(row["checkpoint_probability_max_error"], 1e-12)
                self.assertGreater(row["unique_probabilities"], 1)
            predictions = result / "vqnn" / "predictions.csv"
            rows = read_rows(predictions)
            rows[0], rows[1] = rows[1], rows[0]
            write_csv(predictions, rows)
            with self.assertRaisesRegex(ValueError, "Predictions do not align"):
                audit_predictions(result)

    def test_one_client_checkpoint_matches_the_direct_local_update(self):
        config = Config(vqnn_profile="q4-l2", methods=("vqnn",), optimizer="adamw",
                        learning_rate=0.001, eval_mc_samples=4)
        device = setup_device(config)
        observations = prepare(config)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            study = DiagnosticStudy(output, {"pi_times_tanh": observations}, device, trace_interval=4)
            study.one_client(config)
            for result in read_json(output / "one_client_equivalence.json").values():
                self.assertEqual(result["maximum_parameter_difference"], 0)
                self.assertEqual(result["maximum_probability_difference"], 0)
                self.assertGreater(result["optimizer_steps"], 0)
