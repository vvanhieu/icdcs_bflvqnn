from contextlib import redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly
import wfdb

from feduab_ecg.__main__ import main
from feduab_ecg.config import METHODS
from feduab_ecg.data import DATASET_DIRECTORIES, INCART_RECORDS, MITDB_RECORDS, sha256_file, synthetic_records
from feduab_ecg.external import cohort_paths


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_recordings(root: Path, dataset: str, names: list[str], frequency: int) -> int:
    root.mkdir(parents=True)
    records = synthetic_records()
    divisor = math.gcd(256, frequency)
    eligible = 0
    for index, name in enumerate(names):
        record = records[index % len(records)]
        signal = resample_poly(record.signal, frequency // divisor, 256 // divisor)
        samples = np.rint(record.samples * frequency / 256).astype(int)
        if dataset == "mitdb":
            if name in ("102", "104"):
                leads = ["V5", "V2"]
            elif name == "114":
                leads = ["V1", "MLII"]
            else:
                leads = ["MLII", "V1"]
        elif dataset == "svdb":
            leads = ["ECG1", "ECG2"]
        else:
            leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        signals = np.column_stack([signal * (1 + column / 10) for column in range(len(leads))])
        wfdb.wrsamp(name, fs=frequency, units=["mV"] * len(leads), sig_name=leads,
                    p_signal=signals, fmt=["16"] * len(leads), write_dir=str(root))
        wfdb.wrann(name, "atr", sample=np.r_[1, samples], symbol=["Q", *record.symbols], write_dir=str(root))
        eligible += len(samples)
    if dataset != "incartdb":
        (root / "RECORDS").write_text("\n".join(names) + "\n")
    return eligible


class ExternalValidationTests(unittest.TestCase):
    def test_train_and_validate_all_three_complete_cohort_layouts(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data = root / "data"
            folders = {
                "mitdb": data / "mitdb",
                "svdb": data / "physionet.org" / "files" / "svdb" / "1.0.0",
                "incartdb": data / DATASET_DIRECTORIES["incartdb"] / "wfdb",
            }
            eligible = {
                "mitdb": write_recordings(folders["mitdb"], "mitdb", sorted(MITDB_RECORDS), 360),
                "svdb": write_recordings(folders["svdb"], "svdb",
                                         [str(number) for number in range(800, 878)], 128),
                "incartdb": write_recordings(folders["incartdb"], "incartdb",
                                             sorted(INCART_RECORDS), 257),
            }
            diagnostics = io.StringIO()
            with patch("sys.argv", ["feduab_ecg", "--check-data", "--data-root", str(data)]), redirect_stdout(diagnostics):
                main()
            for dataset, folder in folders.items():
                self.assertIn(f"{dataset} OK", diagnostics.getvalue())
                self.assertIn(str(folder.resolve()), diagnostics.getvalue())
            config_file = root / "settings.json"
            config_file.write_text(json.dumps({
                "dataset": "mitdb", "data_dir": "overridden-by-cli", "rounds": 2, "central_epochs": 1,
                "local_epochs": 1, "batch_size": 128, "hidden_sizes": [6], "eval_mc_samples": 3,
            }))
            result_root = root / "results"
            with patch("sys.argv", [
                "feduab_ecg", "--config", str(config_file), "--data-root", str(data),
                "--output-dir", str(result_root), "--external", "svdb", "incartdb",
            ]):
                main()
            training_run, = (result_root / "mitdb").iterdir()
            validation_run, = (training_run / "external").iterdir()
            self.assertEqual(read_json(training_run / "status.json")["state"], "completed")
            self.assertEqual(read_json(validation_run / "status.json")["state"], "completed")
            primary = read_json(training_run / "dataset.json")["inventory"]
            self.assertEqual(primary["201"]["split"], primary["202"]["split"])
            self.assertEqual(primary["102"]["lead"], "V5")
            self.assertEqual(primary["114"]["lead"], "MLII")
            self.assertEqual(sum(item["observations"] for item in read_json(training_run / "splits.json").values()),
                             eligible["mitdb"])

            protocol = read_json(validation_run / "protocol.json")
            self.assertEqual(protocol["transform_sha256"], sha256_file(training_run / "transform.json"))
            comparison = read_csv(validation_run / "comparison.csv")
            self.assertEqual({(row["dataset"], row["method"]) for row in comparison},
                             {(dataset, method) for dataset in eligible for method in METHODS})
            for dataset, channel in (("svdb", "ECG1"), ("incartdb", "II")):
                cohort = validation_run / dataset
                manifest = read_json(cohort / "dataset.json")
                self.assertEqual(manifest["scored_records"], 78 if dataset == "svdb" else 75)
                self.assertEqual(manifest["record_list_source"], "RECORDS" if dataset == "svdb" else "header filenames")
                expected_ids = None
                for method in METHODS:
                    folder = cohort / method
                    metrics = read_json(folder / "metrics.json")
                    self.assertEqual(metrics["external"]["observations"], eligible[dataset])
                    self.assertEqual(metrics["mitdb_best_step"], read_json(training_run / method / "metrics.json")["best_step"])
                    rows = read_csv(folder / "predictions.csv")
                    ids = [row["observation_id"] for row in rows]
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertTrue(all(row["lead"] == channel and row["group_id"] == ""
                                        and row["split"] == "external" and row["dataset"] == dataset for row in rows))
                    self.assertEqual("epistemic_variance" in rows[0], method == "feduab")
                    if expected_ids is None:
                        expected_ids = ids
                    self.assertEqual(ids, expected_ids)

            with patch("sys.argv", [
                "feduab_ecg", "--validate-run", str(training_run), "--data-root", str(data), "--external", "svdb",
            ]), patch("feduab_ecg.__main__.run", side_effect=AssertionError("Unexpected retraining")), patch(
                "feduab_ecg.data.fit_feature_transform", side_effect=AssertionError("Unexpected refitting"),
            ):
                main()
            repeated_run, = set((training_run / "external").iterdir()) - {validation_run}
            self.assertEqual(read_json(repeated_run / "protocol.json"), protocol | {
                "cohorts": {"svdb": str(folders["svdb"].resolve())},
            })
            self.assertEqual(read_csv(repeated_run / "svdb" / "feduab" / "predictions.csv"),
                             read_csv(validation_run / "svdb" / "feduab" / "predictions.csv"))

            (folders["svdb"] / "800.atr").unlink()
            with self.assertRaisesRegex(ValueError, "Missing WFDB file .*800[.]atr"):
                cohort_paths(data, ("svdb",))
