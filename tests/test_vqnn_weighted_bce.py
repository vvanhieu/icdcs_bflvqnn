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
from feduab_ecg.experiment import setup_device, write_csv
from feduab_ecg.training import derive_seed, make_neural_model, update_model
from feduab_ecg.vqnn_encoding_trial import snapshot
from feduab_ecg.vqnn_weighted_bce import audit_imbalance, batch_order_counts, matched_recall
from feduab_ecg.vqnn_weighted_update import stratified_minibatches, update_weighted_quantum, validate_positive_weight


class WeightedQuantumTests(unittest.TestCase):
    def test_stratification_preserves_local_rows_and_covers_as_many_batches_as_possible(self):
        rows = torch.arange(1, 22, 2)
        for batch_size in (1, 4, 5, 20):
            for positives in (0, 2, 3, 7, len(rows)):
                with self.subTest(batch_size=batch_size, positives=positives):
                    labels = torch.ones(23)
                    labels[rows[positives:]] = 0
                    first, repeat = (stratified_minibatches(rows, labels, batch_size, torch.Generator().manual_seed(45))
                                     for _ in range(2))
                    self.assertEqual([len(batch) for batch in first], [len(batch) for batch in rows.split(batch_size)])
                    self.assertEqual(torch.cat(first).sort().values.tolist(), rows.tolist())
                    self.assertEqual([batch.tolist() for batch in first], [batch.tolist() for batch in repeat])
                    self.assertEqual(sum(not labels[batch].any().item() for batch in first), max(0, len(first) - positives))

    def test_stratified_federated_updates_keep_bce_and_report_matched_exposure(self):
        features = torch.linspace(-1, 1, 80).reshape(10, 8)
        labels = torch.tensor([0., 1., 0., 0., 0., 1., 0., 0., 0., 1.])
        client_rows = np.arange(8)
        for method in ("fedavg_vqnn", "feduab_vqnn"):
            with self.subTest(method=method), TemporaryDirectory() as directory:
                config = Config(seed=45, methods=(method,), vqnn_profile="q4-l2", batch_size=3, local_epochs=2)
                device = setup_device(config)
                torch.manual_seed(config.seed)
                model = make_neural_model(method, 8, config, device)
                batches = []
                result = update_weighted_quantum(
                    model, features, labels, client_rows, config, config.local_epochs, derive_seed(config.seed, 1, 0),
                    prior=snapshot(model), positive_weight=1.0, batch_trace=batches.append, stratify_batches=True,
                )
                self.assertEqual(result["train_nll"], result["train_unweighted_bce"])
                self.assertEqual(result["optimizer_steps"], 6)
                self.assertEqual([row["training_observations"] for row in batches], [3, 6, 8, 11, 14, 16])

                output = Path(directory)
                beats = replace(prepare(config), labels=labels.numpy(), clients=[client_rows])
                write_csv(output / "batch_class_distribution.csv", ({"step": 1, "client": 0, **row} for row in batches))
                report = batch_order_counts(output, beats, [[0]], config)
                self.assertEqual(report["total_batches"], 6)
                self.assertGreaterEqual(report["baseline_zero_abnormal_batches"], 2)
                self.assertEqual(report["stratified_zero_abnormal_batches"], 2)
                batches[0]["client"] = 1
                write_csv(output / "batch_class_distribution.csv", ({"step": 1, "client": 0, **row} for row in batches))
                with self.assertRaisesRegex(ValueError, "changed exposure"):
                    batch_order_counts(output, beats, [[0]], config)

    def test_matched_recall_uses_the_same_validation_beats(self):
        with TemporaryDirectory() as directory:
            baseline, trial = (Path(directory) / name for name in ("control", "trial"))
            for folder, scores in ((baseline, [0.85, 0.8, 0.4, 0.3]), (trial, [0.6, 0.9, 0.5, 0.8])):
                folder.mkdir()
                write_csv(folder / "predictions.csv", (
                    {"observation_id": index, "label": label, "split": "validation", "positive_probability": score}
                    for index, (label, score) in enumerate(zip((0, 1, 0, 1), scores, strict=True))
                ))
            control = {"run_directory": baseline, "threshold": 0.5}
            intervention = {"run_directory": trial}
            report = matched_recall(control, intervention)
            self.assertEqual((report["target_true_positives"], report["baseline_matched_recall"],
                              report["stratified_matched_recall"]), (1, 0.5, 0.5))
            self.assertEqual(report["delta_fp_at_baseline_recall"], -1)
            path = trial / "predictions.csv"
            path.write_text(path.read_text().replace("0,0,validation", "4,0,validation"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same validation beats"):
                matched_recall(control, intervention)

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
