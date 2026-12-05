from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from feduab_ecg.config import VQNN_METHODS, Config
from feduab_ecg.data import prepare
from feduab_ecg.experiment import setup_device, write_json
from feduab_ecg.external import load_saved_model
from feduab_ecg.metrics import score
from feduab_ecg.reference import file_reference
from feduab_ecg.study import read_json
from feduab_ecg.training import fit_neural, predict_model
from feduab_ecg.vqnn_diagnostics import prepared_angles
from feduab_ecg.vqnn_encoding import encoding_config, training_schedules
from feduab_ecg.vqnn_encoding_trial import train_case
from feduab_ecg.vqnn_reference import verify_files
from feduab_ecg.vqnn_verify import read_rows


class EncodingStudyTests(unittest.TestCase):
    def test_long_budget_keeps_training_settings_and_uses_archived_rounds(self):
        original = Config(dataset="mitdb", data_dir="mitdb", vqnn_profile="q6-l4", clients=10, clients_per_round=5)
        short = encoding_config(original, 1, 2, 1)
        longer = encoding_config(original, 15, 15, 1)
        self.assertEqual(replace(longer, central_epochs=1, rounds=2), short)
        with TemporaryDirectory() as directory:
            source = Path(directory)
            membership = [{"client": client} for client in range(10)]
            rounds = [[(step + client) % 10 for client in range(5)] for step in range(16)]
            archived = source / "45.json"
            write_json(source / "clients.json", {"clients": membership, "schedule": rounds[:2]})
            write_json(archived, {"clients": membership, "schedule": rounds})
            reference = file_reference(archived)
            schedules, budget = training_schedules(source, longer, {"45": reference})
            self.assertEqual(schedules, {45: rounds[:15]})
            self.assertEqual(budget, {"45": {"archived_rounds": 16, "requested_rounds": 15}})
            self.assertEqual(file_reference(archived), reference)

    def test_step_history_is_saved_before_later_evaluation_fails(self):
        config = Config(vqnn_profile="q4-l2", methods=("vqnn",), central_epochs=2)
        device = setup_device(config)
        beats = prepare(config)
        from feduab_ecg.training import predict_torch

        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "case"

            def stop_after_one_step(*args):
                if (output / "history.csv").is_file():
                    raise RuntimeError("interrupted second evaluation")
                return predict_torch(*args)

            with patch("feduab_ecg.vqnn_encoding_trial.predict_torch", side_effect=stop_after_one_step):
                with self.assertRaisesRegex(RuntimeError, "interrupted second evaluation"):
                    train_case(output, config, beats, [], device)
            history = read_rows(output / "history.csv")
            self.assertEqual([row["step"] for row in history], ["1"])
            self.assertGreaterEqual(float(history[0]["validation_average_precision"]), 0)

    def test_frozen_file_guard_detects_a_changed_checkpoint(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "archived-model.pt"
            checkpoint.write_bytes(b"original")
            pinned = [file_reference(checkpoint)]
            verify_files(pinned)
            self.assertEqual(checkpoint.read_bytes(), b"original")
            checkpoint.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "frozen reference file changed"):
                verify_files(pinned)

    def test_angles_reuse_saved_ranking_and_ignore_evaluation_inputs_when_fitting(self):
        config = Config(vqnn_profile="q6-l4", methods=("vqnn",))
        original = prepare(config)
        raw = prepare(replace(config, vqnn_profile=None))
        altered = raw.features.copy()
        for split in ("validation", "test"):
            altered[raw.splits[split]] *= 100
        settings = original.transform["dense_angle"]
        with TemporaryDirectory() as directory:
            output = Path(directory)
            variants = prepared_angles(raw, "q6-l4", output, selected_features=settings)
            changed = prepared_angles(replace(raw, features=altered), "q6-l4", output, selected_features=settings)
        self.assertEqual(variants["pi_times_tanh"].transform, original.transform)
        np.testing.assert_array_equal(variants["pi_times_tanh"].features, original.features)
        np.testing.assert_array_equal(variants["half_pi_times_tanh"].features, original.features / 2)
        for mapping, beats in variants.items():
            self.assertEqual(beats.transform, changed[mapping].transform)
            self.assertEqual(beats.transform["dense_angle"]["selected_columns"], settings["selected_columns"])

    def test_quantum_trials_match_existing_updates_and_replay_both_checkpoints(self):
        config = Config(vqnn_profile="q4-l2", methods=VQNN_METHODS, optimizer="adamw", learning_rate=0.001,
                        rounds=2, central_epochs=2, train_mc_samples=1, eval_mc_samples=4,
                        threshold_selection="balanced_accuracy")
        device = setup_device(config)
        beats = prepare(config)
        val = beats.splits["validation"]
        schedule = [[0, 1, 2], [1, 2, 3]]
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "exactly one quantum method"):
                train_case(root / "classical", replace(config, methods=("mlp",)), beats, [], device)
            self.assertFalse((root / "classical").exists())
            for method in VQNN_METHODS:
                current = replace(config, methods=(method,))
                selected = schedule if method.startswith("fed") else []
                archived = fit_neural(method, beats, current, torch.from_numpy(beats.features),
                                      torch.as_tensor(beats.labels, dtype=torch.float32), selected)
                report, history = train_case(root / method, current, beats, selected, device)
                saved = read_json(root / method / "metrics.json")
                self.assertEqual(saved["best_step"], archived.best_step)
                self.assertEqual(saved["validation"], archived.validation)
                self.assertEqual(report["training_beat_visits"], history[-1]["cumulative_training_beat_visits"])
                for filename, section in (("model.pt", "validation"), ("final_model.pt", "final_validation")):
                    model = load_saved_model(method, root / method / filename, current, beats.features.shape[1], device)
                    prediction = predict_model(model, beats.features[val], current, device, saved["evaluation_seed"])
                    metrics, _ = score(beats.labels[val], prediction, config.calibration_bins, saved["validation"]["threshold"])
                    self.assertEqual(metrics, saved[section])
                self.assertEqual({row["split"] for row in read_rows(root / method / "predictions.csv")}, {"validation"})
