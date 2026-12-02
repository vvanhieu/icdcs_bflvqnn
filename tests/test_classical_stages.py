from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from feduab_ecg.config import Config
from feduab_ecg.data import load_records, prepare
from feduab_ecg.multidomain import CANDIDATES, CRITERIA
from feduab_ecg.noise_robustness import add_noise
from feduab_ecg.uncertainty import selective_scores


class ClassicalStageTests(unittest.TestCase):
    def test_selective_curve_retains_equal_uncertainties_together(self):
        labels = np.array([1, 0, 1, 0])
        predictions = np.array([True, True, False, False])
        metrics, points = selective_scores(labels, predictions, np.array([0.1, 0.1, 0.5, 0.9]))
        self.assertEqual(points[0]["coverage"], 0.5)
        self.assertEqual(points[0]["risk"], 0.5)
        self.assertEqual(points[0]["sensitivity"], 1.0)
        self.assertEqual(points[0]["specificity"], 0.0)
        self.assertEqual(points[-1]["coverage"], 1.0)
        self.assertAlmostEqual(metrics["aurc"], 0.5 * 0.5 + 0.25 * (2 / 3) + 0.25 * 0.5)

    def test_training_window_and_feature_fit_ignore_validation_signal(self):
        config = Config(window_mode="training", feature_budget=4)
        original = prepare(config)
        records, inventory = load_records(config)
        validation = {original.rows[index]["record_id"] for index in original.splits["validation"]}
        changed = [replace(record, signal=record.signal * 3) if record.id in validation else record for record in records]
        with patch("feduab_ecg.data.load_training_records", return_value=(changed, inventory)):
            updated = prepare(config)
        self.assertEqual(original.transform, updated.transform)
        self.assertEqual(original.rows, updated.rows)
        self.assertEqual(original.features.shape[1], 4)
        np.testing.assert_array_equal(original.features[original.splits["train"]], updated.features[updated.splits["train"]])
        windows = original.manifest["window_scores"]["training"]
        self.assertEqual([row["seconds"] for row in windows], list(CANDIDATES))
        self.assertEqual(set(windows[0]["raw"]), set(CRITERIA))

    def test_injected_noise_uses_centered_power_at_requested_snr(self):
        signal = 2 + np.sin(np.linspace(0, 20, 500))
        trace = np.cos(np.linspace(0, 40, 313)) + 3
        noisy = add_noise(signal, trace, 6, 40)
        self.assertAlmostEqual(10 * np.log10(np.var(signal) / np.var(noisy - signal)), 6)
        self.assertAlmostEqual(float((noisy - signal).mean()), 0)
        self.assertEqual(noisy.shape, signal.shape)
