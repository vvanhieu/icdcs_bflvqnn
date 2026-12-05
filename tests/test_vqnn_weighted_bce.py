from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from feduab_ecg.config import Config
from feduab_ecg.data import prepare
from feduab_ecg.experiment import setup_device
from feduab_ecg.training import derive_seed, make_neural_model, update_model
from feduab_ecg.vqnn_encoding_trial import snapshot
from feduab_ecg.vqnn_weighted_bce import audit_imbalance
from feduab_ecg.vqnn_weighted_update import update_weighted_quantum, validate_positive_weight


class WeightedQuantumTests(unittest.TestCase):
    def test_weight_one_matches_original_updates_for_both_posterior_types(self):
        features = torch.linspace(-1, 1, 48).reshape(6, 8)
        labels = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
        for method in ("vqnn", "gaussian_vqnn"):
            with self.subTest(method=method):
                config = Config(methods=(method,), vqnn_profile="q4-l2", batch_size=2, train_mc_samples=3)
                device = setup_device(config)
                torch.manual_seed(45)
                standard = make_neural_model(method, 8, config, device)
                weighted = deepcopy(standard)
                prior = snapshot(standard)
                rows = np.arange(len(labels))
                expected = update_model(standard, features, labels, rows, config, 2, 65, prior=prior)
                batches = []
                actual = update_weighted_quantum(weighted, features, labels, rows, config, 2, 65, prior=prior,
                                                positive_weight=1.0, batch_trace=batches.append)
                self.assertEqual({key: actual[key] for key in expected}, expected)
                self.assertEqual(actual["train_unweighted_bce"], expected["train_nll"])
                self.assertEqual(sum(row["abnormal_beats"] for row in batches), 6)
                for name, state in standard.state_dict().items():
                    torch.testing.assert_close(weighted.state_dict()[name], state, rtol=0, atol=0)

    def test_weighted_logits_are_finite_for_single_class_batches_and_invalid_weights_fail(self):
        config = Config(methods=("vqnn",), vqnn_profile="q4-l2", batch_size=2)
        features = torch.tensor([[-1000.0], [1000.0]])
        for label in (0.0, 1.0):
            labels = torch.full((2,), label)
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(1.0)
                expected = F.binary_cross_entropy_with_logits(model(features).squeeze(-1), labels,
                                                              pos_weight=torch.tensor(4.0)).item()
            actual = update_weighted_quantum(model, features, labels, np.arange(2), config, 1, 45,
                                             positive_weight=4.0)
            self.assertEqual(actual["train_nll"], expected)
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_positive_weight(invalid)
        with self.assertRaisesRegex(ValueError, "requires exactly one quantum method"):
            update_weighted_quantum(model, features, labels, np.arange(2), replace(config, methods=("mlp",)),
                                    1, 45, positive_weight=2.0)

    def test_gaussian_weight_averages_sampled_bce_and_adds_the_original_kl_once(self):
        config = Config(methods=("gaussian_vqnn",), vqnn_profile="q4-l2", batch_size=3, train_mc_samples=3)
        device = setup_device(config)
        torch.manual_seed(45)
        model = make_neural_model("gaussian_vqnn", 8, config, device)
        prior = {name: value + 0.01 if name.endswith("_mu") else value for name, value in snapshot(model).items()}
        rows = np.arange(3)
        features = torch.linspace(-1, 1, 24).reshape(3, 8)
        labels = torch.tensor([1.0, 0.0, 1.0])
        seed = 65
        order = torch.randperm(3, generator=torch.Generator().manual_seed(seed))
        noise = torch.Generator().manual_seed(derive_seed(seed, 1))
        with torch.no_grad():
            logits = [model(features[order], noise).squeeze(-1) for _ in range(config.train_mc_samples)]
            bce = torch.stack([F.binary_cross_entropy_with_logits(value, labels[order], pos_weight=torch.tensor(2.0))
                               for value in logits]).mean()
            kl = config.kl_weight * model.kl_divergence(prior)
        batches = []
        result = update_weighted_quantum(model, features, labels, rows, config, 1, seed, prior=prior,
                                         positive_weight=2.0, batch_trace=batches.append)
        self.assertGreater(kl.item(), 0)
        self.assertAlmostEqual(result["train_nll"], bce.item(), places=6)
        self.assertAlmostEqual(result["train_regularizer"], kl.item(), places=8)
        self.assertAlmostEqual(batches[0]["objective"], (bce + kl).item(), places=6)

    def test_class_audit_ignores_validation_and_holdout_labels(self):
        config = Config(methods=("vqnn",), vqnn_profile="q4-l2")
        beats = prepare(config)
        modified_labels = beats.labels.copy()
        for split in ("validation", "test"):
            modified_labels[beats.splits[split]] = 1 - modified_labels[beats.splits[split]]
        with TemporaryDirectory() as directory:
            original, altered = (Path(directory) / folder for folder in ("original", "altered"))
            original.mkdir()
            altered.mkdir()
            audit_imbalance(original, beats, [[0, 1]], config)
            audit_imbalance(altered, replace(beats, labels=modified_labels), [[0, 1]], config)
            for file in original.iterdir():
                self.assertEqual(file.read_bytes(), (altered / file.name).read_bytes())
