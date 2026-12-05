from contextlib import redirect_stdout
from dataclasses import replace
import io
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from feduab_ecg.config import Config
from feduab_ecg.data import DATASET_DIRECTORIES, INCART_RECORDS, MITDB_RECORDS, sha256_file
from feduab_ecg.experiment import run, write_json
from feduab_ecg.external import validate_saved_run
from feduab_ecg.operating_point import compare, threshold_for_target
from feduab_ecg.reference import check_run, freeze, REFERENCE_FILE
from feduab_ecg.study import main, METRICS
from feduab_ecg.svdb_bootstrap import bootstrap, summarize as summarize_bootstrap
from feduab_ecg.svdb_errors import audit as audit_svdb_errors
from feduab_ecg.vqnn_kl_finalize import main as finalize_kl_main, wait_for_confirmation
from feduab_ecg.vqnn_kl_study import compare_kl, main as kl_main
from feduab_ecg.vqnn_study import print_comparison, run_study as run_vqnn_study
from test_external import read_csv, read_json, write_recordings


class StudyTests(unittest.TestCase):
    def test_wait_for_kl_confirmation_uses_completion_report(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            confirmation = Path(directory)
            training = confirmation / "trial/mitdb/training"
            training.mkdir(parents=True)
            status = training / "status.json"
            write_json(status, {"state": "running"})

            def finish(_):
                write_json(status, {"state": "completed"})
                (confirmation / "paired_seed_differences.csv").write_text(
                    "metric,confirmation_seed\naverage_precision,45\n", encoding="utf-8",
                )

            with patch("feduab_ecg.vqnn_kl_finalize.sleep", side_effect=finish) as wait:
                wait_for_confirmation(confirmation, 45)
            wait.assert_called_once()

            (confirmation / "paired_seed_differences.csv").unlink()
            write_json(status, {"state": "failed", "error": "interrupted"})
            with self.assertRaisesRegex(ValueError, "Seed 45 failed.*interrupted"):
                wait_for_confirmation(confirmation, 45)

    def test_study_reuses_old_runs_and_matches_new_ablation(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            paths = {name: root / "data" / folder for name, folder in DATASET_DIRECTORIES.items()}
            write_recordings(paths["mitdb"], "mitdb", sorted(MITDB_RECORDS), 360)
            write_recordings(paths["svdb"], "svdb", [str(number) for number in range(800, 878)], 128)
            write_recordings(paths["incartdb"], "incartdb", sorted(INCART_RECORDS), 257)
            results = root / "results"
            reference = run(Config(
                dataset="mitdb", data_dir=str(paths["mitdb"]), rounds=1, central_epochs=1,
                local_epochs=1, clients=4, batch_size=128, train_mc_samples=1, eval_mc_samples=2,
                hidden_sizes=(5,),
            ), results)
            validation = validate_saved_run(reference, {name: paths[name] for name in ("svdb", "incartdb")})

            # Earlier release configs did not have a drop_r_sample key.
            legacy = read_json(reference / "config.json")
            del legacy["drop_r_sample"]
            write_json(reference / "config.json", legacy)
            protocol = read_json(validation / "protocol.json")
            protocol["training_config_sha256"] = sha256_file(reference / "config.json")
            write_json(validation / "protocol.json", protocol)

            output = results / "study"
            command = [
                "feduab_ecg.study", "--reference-run", str(reference),
                "--output-dir", str(output), "--seeds", "42", "43",
            ]
            with patch("sys.argv", [*command, "--baseline-only"]):
                main()
            self.assertFalse((output / "ablation").exists())
            self.assertFalse((output / "baseline/seed-42").exists())

            with patch("sys.argv", command):
                main()
            baseline = read_csv(output / "baseline/per_seed.csv")
            ablation = read_csv(output / "ablation/per_seed.csv")
            self.assertEqual(len(baseline), 36)
            self.assertEqual(len(ablation), 36)
            self.assertEqual({row["metric"] for row in read_csv(output / "ablation/summary.csv")}, set(METRICS))

            before = {row["seed"]: Path(row["training_run"]) for row in baseline}
            after = {row["seed"]: Path(row["training_run"]) for row in ablation}
            before_external = {row["seed"]: Path(row["external_run"]) for row in baseline}
            after_external = {row["seed"]: Path(row["external_run"]) for row in ablation}
            for seed in ("42", "43"):
                self.assertEqual(
                    sha256_file(before[seed] / "observation_splits.csv"),
                    sha256_file(after[seed] / "observation_splits.csv"),
                )
                self.assertEqual(read_json(before[seed] / "clients.json"), read_json(after[seed] / "clients.json"))
                transform = read_json(after[seed] / "transform.json")
                self.assertEqual(len(transform["feature_names"]), 13)
                self.assertNotIn("r_sample_mv", transform["feature_names"])

            manifest_path = output / REFERENCE_FILE
            frozen = freeze(output, manifest_path)
            self.assertEqual(frozen["training_seeds"], [42, 43])
            self.assertEqual(len(frozen["feature_names"]), 14)
            self.assertIn("r_sample_mv", frozen["feature_names"])
            self.assertEqual(frozen, read_json(manifest_path))
            self.assertEqual(frozen, freeze(output, manifest_path))
            self.assertEqual(check_run(frozen, before["43"], before_external["43"]), 43)
            with self.assertRaisesRegex(ValueError, "14-feature training transform differs"):
                check_run(frozen, after["43"], after_external["43"])

            pilot = run_vqnn_study(output, "q4-l2", [42], False, False, None, matched_passes=2)
            pooled_comparison = Path(read_csv(pilot / "runs.csv")[0]["training_run"])
            self.assertEqual(sha256_file(pooled_comparison / "observation_splits.csv"),
                             frozen["observation_splits"]["sha256"])
            clients = read_json(pooled_comparison / "clients.json")
            self.assertEqual(clients["clients"], read_json(before["42"] / "clients.json")["clients"])
            self.assertEqual(clients["schedule"], [[0, 1, 2, 3], [0, 1, 2, 3]])
            self.assertEqual(read_json(pooled_comparison / "status.json")["evaluation_split"], "validation")
            train_count = read_json(pooled_comparison / "splits.json")["train"]["observations"]
            batch_size = read_json(pooled_comparison / "config.json")["batch_size"]
            expected_updates = {
                "vqnn": ceil(train_count / batch_size),
                "fedavg_vqnn": sum(ceil(client["observations"] / batch_size) for client in clients["clients"]),
            }
            curve = read_csv(pilot / "validation_curve.csv")
            self.assertEqual(len(curve), 4)
            for row in curve:
                self.assertEqual(int(row["training_observations"]), train_count)
                self.assertEqual(int(row["optimizer_steps"]), expected_updates[row["method"]])
                self.assertEqual(int(row["cumulative_training_observations"]), train_count * int(row["step"]))
                self.assertEqual(int(row["cumulative_optimizer_steps"]), expected_updates[row["method"]] * int(row["step"]))
            for row in read_csv(pilot / "per_seed.csv"):
                self.assertTrue(row["train_average_precision"])
                self.assertNotIn("test", read_json(pooled_comparison / row["method"] / "metrics.json"))

            full = run_vqnn_study(output, "q4-l2", [42], False, False, None,
                                  validation_only=True, angle_mapping="pi_times_tanh")
            full_run = Path(read_csv(full / "runs.csv")[0]["training_run"])
            original_budget = Config.load(before["42"] / "config.json")
            full_budget = Config.load(full_run / "config.json")
            for field in ("rounds", "local_epochs", "train_mc_samples", "eval_mc_samples"):
                self.assertEqual(getattr(full_budget, field), getattr(original_budget, field))
            self.assertEqual(read_json(full_run / "clients.json"), read_json(before["42"] / "clients.json"))
            self.assertEqual(read_json(full_run / "transform.json")["dense_angle"]["angle_mapping"], "pi_times_tanh")
            scores = read_csv(full / "per_seed.csv")
            self.assertEqual({row["method"] for row in scores}, {"fedavg", "fedavg_vqnn", "feduab", "feduab_vqnn"})
            for row in scores:
                saved = read_json(full_run / row["method"] / "metrics.json")
                self.assertEqual(row["evaluation_split"], "validation")
                self.assertEqual(int(row["best_step"]), saved["best_step"])
                self.assertEqual(float(row["accuracy"]), saved["validation"]["accuracy"])
            with redirect_stdout(io.StringIO()) as comparison:
                print_comparison(full / "per_seed.csv")
            self.assertIn("Balanced acc.", comparison.getvalue())
            self.assertIn("feduab_vqnn", comparison.getvalue())

            selection = compare_kl(full_run, 1, (0.00003,))
            with patch("sys.argv", [
                "feduab_ecg.vqnn_kl_study", "--confirm-study", str(selection),
                "--study-dir", str(output), "--seed", "43",
            ]):
                kl_main()
            confirmation, = (selection / "confirmation").iterdir()
            paired_runs = read_csv(confirmation / "comparison.csv")
            self.assertEqual([row["seed"] for row in paired_runs], ["42", "42", "43", "43"])
            for row, weight in zip(paired_runs[2:], (full_budget.kl_weight, 0.00003), strict=True):
                trained = Path(row["training_run"])
                self.assertEqual(Config.load(trained / "config.json"),
                                 replace(full_budget, seed=43, methods=("feduab_vqnn",), kl_weight=weight))
                self.assertEqual(read_json(trained / "clients.json"), read_json(before["43"] / "clients.json"))
                self.assertEqual(read_json(trained / "transform.json"), read_json(full_run / "transform.json"))
                self.assertEqual(read_json(trained / "status.json"), {"state": "completed", "evaluation_split": "validation"})
            paired = {row["metric"]: row for row in read_csv(confirmation / "paired_seed_differences.csv")}
            ap = [float(row["average_precision"]) for row in paired_runs]
            self.assertAlmostEqual(float(paired["average_precision"]["selection_delta"]), ap[1] - ap[0])
            self.assertAlmostEqual(float(paired["average_precision"]["confirmation_delta"]), ap[3] - ap[2])

            with patch("sys.argv", [
                "feduab_ecg.vqnn_kl_finalize", "--kl-study", str(selection), "--study-dir", str(output),
                "--wait-for", str(confirmation), "--train-seed", "43",
            ]), patch("feduab_ecg.vqnn_kl_finalize.confirm_kl", side_effect=AssertionError("Retrained")):
                finalize_kl_main()
            heldout, = (selection / "heldout-test").iterdir()
            predictions = read_csv(heldout / "comparison.csv")
            self.assertEqual(len(predictions), 4)
            test_ids = [row["observation_id"] for row in read_csv(full_run / "observation_splits.csv")
                        if row["split"] == "test"]
            for comparison_row, validation_row in zip(predictions, paired_runs, strict=True):
                seed, condition = comparison_row["seed"], comparison_row["condition"]
                self.assertEqual(comparison_row["training_run"], validation_row["training_run"])
                self.assertEqual(comparison_row["best_step"], validation_row["best_step"])
                source = read_json(Path(validation_row["training_run"]) / "feduab_vqnn/metrics.json")
                threshold = source["validation"]["threshold"]
                self.assertEqual(float(comparison_row["threshold"]), threshold)
                test_rows = read_csv(heldout / f"seed-{seed}" / condition / "predictions.csv")
                self.assertEqual([row["observation_id"] for row in test_rows], test_ids)
                self.assertEqual({row["split"] for row in test_rows}, {"test"})
                self.assertTrue(all(int(row["predicted_label"]) == int(float(row["positive_probability"]) >= threshold)
                                    for row in test_rows))
            heldout_ap = [float(row["average_precision"]) for row in predictions]
            heldout_summary = {row["metric"]: row for row in read_csv(heldout / "summary.csv")}
            self.assertEqual(heldout_summary["average_precision"]["n_seed_pairs"], "2")
            self.assertAlmostEqual(float(heldout_summary["average_precision"]["paired_mean_change"]),
                                   (heldout_ap[1] - heldout_ap[0] + heldout_ap[3] - heldout_ap[2]) / 2)

            feduab_delta = next(row for row in read_csv(output / "ablation/paired_differences.csv")
                                if (row["dataset"], row["method"], row["metric"]) == (
                                    "svdb", "feduab", "average_precision",
                                ))
            baseline_ap = [float(row["average_precision"]) for row in baseline if row["dataset"] == "svdb"
                           and row["method"] == "feduab"]
            ablation_ap = [float(row["average_precision"]) for row in ablation if row["dataset"] == "svdb"
                           and row["method"] == "feduab"]
            self.assertEqual(feduab_delta["n_seeds"], "2")
            self.assertAlmostEqual(float(feduab_delta["mean"]), (sum(ablation_ap) - sum(baseline_ap)) / 2)

            with patch("sys.argv", command), patch("feduab_ecg.study.run", side_effect=AssertionError("Retrained")), patch(
                "feduab_ecg.study.validate_saved_run", side_effect=AssertionError("Rescored"),
            ):
                main()

            matched = compare(output)
            thresholds = {row["seed"]: row for row in read_csv(matched / "thresholds.csv")}
            self.assertEqual(set(thresholds), {"42", "43"})
            for seed, row in thresholds.items():
                original_metrics = read_json(before[seed] / "feduab/metrics.json")["validation"]
                target = float(row["target_validation_sensitivity"])
                self.assertEqual(target, original_metrics["sensitivity"])
                self.assertGreaterEqual(float(row["baseline_validation_sensitivity"]), target)
                self.assertGreaterEqual(float(row["ablation_validation_sensitivity"]), target)

            decisions = read_csv(matched / "per_seed.csv")
            self.assertEqual(len(decisions), 6)
            for result in (row for row in decisions if row["dataset"] == "svdb"):
                seed = result["seed"]
                for variant, study_rows in (("baseline", baseline), ("ablation", ablation)):
                    study_row = next(row for row in study_rows if (
                        row["seed"], row["dataset"], row["method"],
                    ) == (seed, "svdb", "feduab"))
                    predictions = read_csv(Path(study_row["external_run"]) / "svdb/feduab/predictions.csv")
                    cutoff = float(thresholds[seed][f"{variant}_cutoff"])
                    self.assertEqual(int(result[f"{variant}_fp"]), sum(
                        row["label"] == "0" and float(row["positive_probability"]) >= cutoff for row in predictions
                    ))
            summary = read_csv(matched / "summary.csv")
            self.assertEqual(len(summary), 15)
            self.assertEqual({row["n_seeds"] for row in summary if row["metric"] == "sensitivity"}, {"2"})

            error_report = audit_svdb_errors(output)
            groups = {row["annotation_group"]: row for row in read_csv(error_report / "by_beat_group.csv")}
            records = read_csv(error_report / "by_record.csv")
            self.assertEqual(set(groups), {"N", "S", "V", "F"})
            self.assertEqual(len(records), 78)
            self.assertEqual(groups["F"]["baseline_rate"], "")
            svdb = {row["metric"]: float(row["paired_mean_change"]) for row in summary if row["dataset"] == "svdb"}
            self.assertAlmostEqual(float(groups["N"]["mean_error_change"]), svdb["fp"])
            self.assertAlmostEqual(float(groups["V"]["mean_error_change"]), -svdb["tp"])
            self.assertAlmostEqual(sum(float(row["mean_fp_change"]) for row in records), svdb["fp"])
            self.assertAlmostEqual(sum(float(row["mean_fn_change"]) for row in records), -svdb["tp"])

            intervals = {row["annotation_group"]: row for row in read_csv(bootstrap(output))}
            self.assertEqual(intervals["all_abnormal"]["n_training_seeds"], "2")
            self.assertEqual(intervals["all_abnormal"]["n_records"], "78")
            self.assertAlmostEqual(float(intervals["all_abnormal"]["change_pp"]), 100 * svdb["sensitivity"])
            self.assertAlmostEqual(float(intervals["N"]["change_pp"]), -100 * svdb["specificity"])
            self.assertEqual(intervals["F"]["lower_95_pp"], "")

    def test_validation_cutoff_counts_all_scores_tied_at_target(self):
        scores = np.array([0.90, 0.70, 0.70, 0.25])
        cutoff = threshold_for_target(scores, 2)
        self.assertEqual(cutoff, 0.70)
        self.assertEqual(int((scores >= cutoff).sum()), 3)
        self.assertLess(int((scores > cutoff).sum()), 2)

    def test_bootstrap_resamples_paired_record_counts(self):
        # S counts represent two training seeds on two records with unequal support.
        pooled = np.zeros((2, 4, 3), dtype=np.int64)
        pooled[:, 1] = [(20, 12, 8), (80, 76, 52)]
        pooled[0, 3] = [2, 2, 0]
        summary = {row["annotation_group"]: row for row in summarize_bootstrap(pooled, 2)}
        supraventricular = summary["S"]
        self.assertEqual(supraventricular["beats"], 50)
        self.assertEqual(supraventricular["change_pp"], -28.0)
        self.assertEqual(supraventricular["lower_95_pp"], -30.0)
        self.assertEqual(supraventricular["upper_95_pp"], -20.0)
        self.assertAlmostEqual(summary["all_abnormal"]["change_pp"], 100 * -30 / 102)
        self.assertEqual(summary["F"]["records_with_group"], 1)
        self.assertIsNone(summary["F"]["lower_95_pp"])
