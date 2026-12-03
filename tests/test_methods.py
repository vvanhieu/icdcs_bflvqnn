from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.utils.data import TensorDataset

from feduab_ecg.data import sha256_file
from feduab_ecg.metrics import Prediction, posterior_prediction, score
from feduab_ecg.models import BayesianMLP, aggregate, deterministic_mlp, inverse_softplus, standard_deviation


ARCHIVE = Path(__file__).resolve().parents[1] / "reference" / "FedUAB-main.zip"


class MethodTests(unittest.TestCase):
    def test_weighted_gaussian_conflation(self):
        states = [
            {"w_mu": torch.tensor([0.0]), "w_rho": inverse_softplus(torch.tensor([1.0]))},
            {"w_mu": torch.tensor([4.0]), "w_rho": inverse_softplus(torch.tensor([2.0]))},
        ]
        result = aggregate(states, [1, 3], bayesian=True)
        torch.testing.assert_close(result["w_mu"], torch.tensor([12 / 7]))
        torch.testing.assert_close(standard_deviation(result["w_rho"]).square(), torch.tensor([16 / 7]))
        single = aggregate(states[:1], [1], bayesian=True)
        for name, value in states[0].items():
            torch.testing.assert_close(single[name], value)

    def test_extreme_dispersion_is_finite(self):
        state = {
            "bias_mu": torch.tensor([3.0, -5.0]),
            "bias_rho": torch.tensor([-1000.0, 1000.0]),
        }
        fused = aggregate([state, state], [5, 17], bayesian=True)
        self.assertTrue(torch.isfinite(fused["bias_rho"]).all())
        torch.testing.assert_close(standard_deviation(fused["bias_rho"]), standard_deviation(state["bias_rho"]))

    def test_single_client_round_preserves_raw_posterior_parameters(self):
        state = {
            "bias_mu": torch.tensor([3.0, -5.0]),
            "bias_rho": torch.tensor([-1000.0, -2.0]),
        }
        fused = aggregate([state], [7], bayesian=True)
        for key, parameter in state.items():
            torch.testing.assert_close(fused[key], parameter, rtol=0, atol=0)

    def test_bayesian_objective_trains_mean_and_dispersion(self):
        torch.manual_seed(7)
        deterministic = deterministic_mlp(3, (4, 2))
        model = BayesianMLP(deterministic, initial_variance=0.01, variance_reduction=2)
        prior = {key: value.clone() for key, value in model.state_dict().items()}
        self.assertEqual(model.kl_divergence(prior).item(), 0)
        std = [standard_deviation(layer.bias_rho)[0].square().item() for layer in model.layers]
        np.testing.assert_allclose(std, [0.01, 0.005, 0.0025], rtol=1e-6)
        features = torch.tensor([[1.0, 2.0, -3.0], [1.0, 0.0, 1.0]])
        rng = torch.Generator().manual_seed(9)
        first, second = model(features, rng), model(features, rng)
        self.assertFalse(torch.equal(first, second))
        loss = (first - 1).square().mean() + 0.0001 * model.kl_divergence(prior)
        loss.backward()
        for name in ("weight_mu", "weight_rho", "bias_mu", "bias_rho"):
            gradient = getattr(model.layers[-1], name).grad
            self.assertTrue(gradient.isfinite().all())
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_posterior_uncertainty_and_single_class(self):
        draws = np.array([[0.05, 0.90, 0.7], [0.45, 0.60, 0.7], [0.75, 0.50, 0.7]])
        prediction = posterior_prediction(draws)
        p = prediction.probability
        np.testing.assert_allclose(p, draws.mean(axis=0))
        np.testing.assert_allclose(
            prediction.uncertainty["aleatoric_variance"] + prediction.uncertainty["epistemic_variance"],
            p * (1 - p),
        )
        result, reliability = score(np.array([0, 0, 0]), prediction, 10)
        self.assertIsNone(result["auroc"])
        self.assertIsNone(result["average_precision"])
        self.assertEqual(sum(row["count"] for row in reliability), 3)
        metrics, _ = score(np.array([0, 1]), Prediction(np.array([0.2, 0.8])), 10)
        self.assertAlmostEqual(metrics["brier"], 0.04)
        self.assertAlmostEqual(metrics["ece"], 0.2)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)


class OriginalArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive_path = f"{ARCHIVE}/FedUAB-main"
        sys.path.insert(0, cls.archive_path)

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.archive_path)

    def test_archive_integrity_and_original_aggregation_agree(self):
        from FL_FedUAB import FedUABServer

        self.assertEqual(sha256_file(ARCHIVE), "c8804f1345883328c7c2b5a0695320f8f433552f2c939d304fa98e449a7c8ed6")
        rng = torch.Generator().manual_seed(108)
        states = [{
            "W_mu": torch.randn(2, 3, generator=rng),
            "W_rho": -2 + torch.randn(2, 3, generator=rng),
            "bias_mu": torch.randn(2, generator=rng),
            "bias_rho": -2 + torch.randn(2, generator=rng),
        } for _ in range(3)]
        counts = [7, 14, 9]
        original = FedUABServer.aggregate_parameters(None, [
            {"trained_model_parameters": state, "train_data_quantity": count}
            for state, count in zip(states, counts, strict=True)
        ], sum(counts))
        updated = aggregate(states, counts, bayesian=True)
        for key in original:
            torch.testing.assert_close(original[key], updated[key], rtol=2e-6, atol=2e-6)

    def test_original_fedavg_and_feduab_round(self):
        from FL_FedAvg import FedAvgServer
        from FL_FedUAB import FedUABServer

        torch.set_num_threads(1)
        torch.manual_seed(13)
        configuration = {
            "dataset_name": "mnist", "model_name": "fcn_mnist", "num_client": 2, "k": 2,
            "global_epochs": 1, "local_epochs": 1, "lr": 0.05, "batch_size": 8, "kl_division": 0.0001,
        }
        train = TensorDataset(torch.rand(24, 1, 28, 28), torch.arange(24) % 10)
        test = TensorDataset(torch.rand(16, 1, 28, 28), torch.arange(16) % 10)
        train.targets = train.tensors[1]
        test.targets = test.tensors[1]
        for server_type in (FedAvgServer, FedUABServer):
            with self.subTest(server=server_type.__name__), redirect_stdout(io.StringIO()):
                server = server_type(
                    configuration, train, test, [None, None], [list(range(8)), list(range(8, 24))],
                    [list(range(8)), list(range(8, 16))],
                )
                initial = {name: value.clone() for name, value in server.global_model.state_dict().items()}
                uploads, count = server.broadcast_train_upload()
                fused = server.aggregate_parameters(uploads, count)
                self.assertEqual(count, 24)
                self.assertTrue(any(not torch.equal(initial[name], value) for name, value in fused.items()))
                server.global_model.load_state_dict(fused)
                server.global_model_eval()
                self.assertTrue(np.isfinite(server.train_eval_records.loc[0, "global_eval_loss"]))
