from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from feduab_ecg.config import Config
from feduab_ecg.data import DATASET_DIRECTORIES, INCART_RECORDS, MITDB_RECORDS, sha256_file
from feduab_ecg.experiment import run, write_json
from feduab_ecg.external import validate_saved_run
from feduab_ecg.study import main, METRICS
from test_external import read_csv, read_json, write_recordings


class StudyTests(unittest.TestCase):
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
            for seed in ("42", "43"):
                self.assertEqual(
                    sha256_file(before[seed] / "observation_splits.csv"),
                    sha256_file(after[seed] / "observation_splits.csv"),
                )
                self.assertEqual(read_json(before[seed] / "clients.json"), read_json(after[seed] / "clients.json"))
                transform = read_json(after[seed] / "transform.json")
                self.assertEqual(len(transform["feature_names"]), 13)
                self.assertNotIn("r_sample_mv", transform["feature_names"])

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
