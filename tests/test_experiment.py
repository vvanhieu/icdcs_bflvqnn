from collections import defaultdict
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from feduab_ecg.config import Config
from feduab_ecg.experiment import run
from feduab_ecg.models import BayesianMLP, deterministic_mlp


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class ExperimentTests(unittest.TestCase):
    def test_smoke_comparison_and_repeatability(self):
        config = Config.load(ROOT / "configs" / "smoke.json")
        with TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            output = Path(temporary)
            first, second = run(config, output), run(config, output)
            self.assertNotEqual(first, second)
            self.assertEqual(load_json(first / "status.json")["state"], "completed")
            self.assertEqual(load_json(first / "clients.json"), load_json(second / "clients.json"))
            self.assertEqual(load_csv(first / "observation_splits.csv"), load_csv(second / "observation_splits.csv"))
            self.assertEqual([row["method"] for row in load_csv(first / "comparison.csv")], list(config.methods))
            baseline_ids = [row["observation_id"] for row in load_csv(first / "logistic" / "predictions.csv")]
            schedule = load_json(first / "clients.json")["schedule"]
            self.assertEqual(len(schedule), config.rounds)
            for method in config.methods:
                a, b = first / method, second / method
                preds = load_csv(a / "predictions.csv")
                self.assertEqual([row["observation_id"] for row in preds], baseline_ids)
                self.assertEqual(preds, load_csv(b / "predictions.csv"))
                metrics = load_json(a / "metrics.json")
                self.assertEqual(metrics["test"], load_json(b / "metrics.json")["test"])
                self.assertEqual("epistemic_variance" in preds[0], method == "feduab")
                if method in ("mlp", "fedavg", "fedprox", "feduab"):
                    history = load_csv(a / "history.csv")
                    best = max(history, key=lambda row: float(row["validation_average_precision"]))
                    self.assertEqual(metrics["best_step"], int(best["step"]))
                if method in ("fedavg", "fedprox", "feduab"):
                    rounds = defaultdict(list)
                    for row in load_csv(a / "client_history.csv"):
                        rounds[int(row["round"])].append(int(row["client"]))
                    self.assertEqual(list(rounds.values()), schedule)
                    self.assertEqual(len(history), config.rounds)
                if method == "feduab":
                    p = np.array([float(row["positive_probability"]) for row in preds])
                    uncertainty = np.array([
                        float(row["aleatoric_variance"]) + float(row["epistemic_variance"]) for row in preds
                    ])
                    np.testing.assert_allclose(p * (1 - p), uncertainty, atol=1e-12)
                    state = torch.load(a / "model.pt", weights_only=True)
                    torch.manual_seed(config.seed)
                    feature_count = len(load_json(first / "transform.json")["feature_names"])
                    initial_mlp = deterministic_mlp(feature_count, config.hidden_sizes)
                    initial = BayesianMLP(initial_mlp, config.initial_variance, config.variance_reduction).state_dict()
                    for suffix in ("_mu", "_rho"):
                        self.assertTrue(any(
                            not torch.equal(initial[key], value) for key, value in state.items() if key.endswith(suffix)
                        ))
            self.assertEqual(
                load_json(first / "feduab" / "metrics.json")["resources"]["parameter_payload_bytes"],
                2 * load_json(first / "fedavg" / "metrics.json")["resources"]["parameter_payload_bytes"],
            )
