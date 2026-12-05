from contextlib import redirect_stdout
import csv
from dataclasses import replace
from importlib.util import find_spec
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from feduab_ecg.config import Config, VQNN_PROFILES
from feduab_ecg.data import prepare
from feduab_ecg.experiment import run
from feduab_ecg.external import load_saved_model
from feduab_ecg.study import read_json
from feduab_ecg.training import derive_seed, predict_model
from feduab_ecg.vqnn import DenseAngleCircuit


@unittest.skipUnless(find_spec("qiskit") and find_spec("qiskit_aer"), "Install the qiskit extra")
class QiskitTests(unittest.TestCase):
    def test_qiskit_readout_and_gradient_match_dense_angle_circuit(self):
        from feduab_ecg.vqnn_qiskit import QiskitDenseAngleCircuit

        generator = torch.Generator().manual_seed(29)
        for qubits, layers in VQNN_PROFILES.values():
            shapes = ((5, 2 * qubits), (layers, qubits, 2), (layers, qubits - 1))
            values = tuple(torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True)
                           for shape in shapes)
            directions = tuple(torch.randn(shape, generator=generator, dtype=torch.float64) for shape in shapes)
            for reupload in (True, False):
                reference = DenseAngleCircuit(qubits, layers, reupload).double()
                circuit = QiskitDenseAngleCircuit(qubits, layers, reupload, 1).double()
                expected, actual = reference(*values), circuit(*values)
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)

                weights = torch.randn(actual.shape, generator=generator, dtype=torch.float64)
                gradients = torch.autograd.grad((actual * weights).sum(), values)
                analytic = sum((gradient * direction).sum() for gradient, direction in zip(
                    gradients, directions, strict=True,
                ))
                step = 1e-5
                with torch.no_grad():
                    before = circuit(*(value - step * direction for value, direction in zip(values, directions, strict=True)))
                    after = circuit(*(value + step * direction for value, direction in zip(values, directions, strict=True)))
                finite_difference = ((after - before) * weights).sum() / (2 * step)
                torch.testing.assert_close(analytic, finite_difference, rtol=1e-6, atol=1e-7)

    def test_saved_federated_checkpoint_reloads_with_aer(self):
        from feduab_ecg.vqnn_qiskit import QiskitDenseAngleCircuit

        path = Path(__file__).resolve().parents[1] / "configs/vqnn-smoke.json"
        config = replace(Config.load(path), vqnn_backend="qiskit_aer", methods=("feduab_vqnn",))
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            folder = run(config, Path(directory))
            circuit = read_json(folder / "circuit.json")
            self.assertEqual(circuit["backend"], "qiskit_aer")
            self.assertEqual(circuit["gradient_backend"], "torch_autograd")
            self.assertIn("qiskit-aer", circuit["packages"])
            saved_config = Config.load(folder / "config.json")
            beats = prepare(saved_config, read_json(folder / "transform.json"))
            device = torch.device("cpu")
            checkpoint = folder / "feduab_vqnn/model.pt"
            model = load_saved_model("feduab_vqnn", checkpoint, saved_config, beats.features.shape[1], device)
            self.assertIsInstance(model.circuit, QiskitDenseAngleCircuit)
            test = beats.splits["test"]
            prediction = predict_model(model, beats.features[test], saved_config, device, derive_seed(saved_config.seed, 64))
            with (checkpoint.parent / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                saved = [float(row["positive_probability"]) for row in csv.DictReader(stream)]
            self.assertEqual(prediction.probability.tolist(), saved)
