import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.signal import resample_poly
import wfdb

from feduab_ecg.config import Config
from feduab_ecg.data import FEATURE_NAMES, beat_positions, load_records, prepare, resolve_dataset_folder, synthetic_records


class DataTests(unittest.TestCase):
    def test_r_sample_ablation_keeps_the_other_features_and_groups(self):
        baseline = prepare(Config())
        ablation = prepare(Config(drop_r_sample=True))
        self.assertEqual(ablation.rows, baseline.rows)
        for name, indices in baseline.splits.items():
            np.testing.assert_array_equal(indices, ablation.splits[name])
        for reference, reduced in zip(baseline.clients, ablation.clients, strict=True):
            np.testing.assert_array_equal(reference, reduced)
        self.assertNotIn("r_sample_mv", ablation.transform["feature_names"])
        np.testing.assert_allclose(
            ablation.features, np.delete(baseline.features, FEATURE_NAMES.index("r_sample_mv"), axis=1), atol=1e-7,
        )

    def test_synthetic_splits_and_clients(self):
        observations = prepare(Config())
        group_sets = {
            name: {observations.rows[index]["group_id"] for index in indices}
            for name, indices in observations.splits.items()
        }
        self.assertEqual(sum(map(len, group_sets.values())), len(set.union(*group_sets.values())))
        self.assertEqual(len(observations.rows), len({row["observation_id"] for row in observations.rows}))
        np.testing.assert_array_equal(
            np.sort(np.concatenate(observations.clients)), observations.splits["train"],
        )
        for group in group_sets["train"]:
            owners = [
                client for client in observations.clients
                if any(observations.rows[index]["group_id"] == group for index in client)
            ]
            self.assertEqual(len(owners), 1)
        train = observations.splits["train"]
        np.testing.assert_allclose(observations.features[train].mean(axis=0), 0, atol=2e-6)
        self.assertEqual(observations.transform["fitted_observations"], len(train))

    def test_wfdb_ingestion_resampling_and_grouping(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            groups = root / "groups.csv"
            records = synthetic_records()[:6]
            (root / "RECORDS").write_text("\n".join(record.id for record in records))
            with groups.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("record_id", "group_id"))
                for index, record in enumerate(records):
                    writer.writerow((record.id, "shared" if index in (0, 1) else record.group))
            for record in records:
                signal = resample_poly(record.signal, 45, 32)
                samples = np.rint(record.samples * 360 / 256).astype(int)
                wfdb.wrsamp(record.id, fs=360, units=["mV"], sig_name=["MLII"],
                            p_signal=signal.reshape(-1, 1), fmt=["16"], write_dir=directory)
                wfdb.wrann(record.id, "atr", sample=np.r_[1, 10, samples], symbol=["Q", "N", *record.symbols],
                           write_dir=directory)
            config = replace(Config(), dataset="wfdb", data_dir=directory, groups_csv=str(groups))
            loaded, _ = load_records(config)
            positions, inside = beat_positions(loaded[0], config)
            np.testing.assert_array_equal(positions[2:], records[0].samples)
            self.assertFalse(inside[:2].any())
            observations = prepare(config)
            self.assertEqual(len(observations.rows), sum(len(record.samples) for record in records))
            shared = {row["split"] for row in observations.rows if row["group_id"] == "shared"}
            self.assertEqual(len(shared), 1)
            for entry in observations.manifest["inventory"].values():
                self.assertEqual(entry["lead"], "MLII")
                self.assertEqual(entry["excluded_events"], {"excluded_annotation": 1, "window_boundary": 1})
                self.assertEqual(len(entry["files_sha256"]), 3)
            (root / f"{records[0].id}.dat").unlink()
            with self.assertRaisesRegex(ValueError, "Missing or nonlocal WFDB signal file"):
                load_records(config)

    def test_missing_real_data_never_falls_back_to_synthetic(self):
        with TemporaryDirectory() as directory:
            config = replace(Config(), dataset="mitdb", data_dir=directory)
            with self.assertRaisesRegex(ValueError, "Missing .*RECORDS"):
                prepare(config)

    def test_dataset_folder_diagnostics_and_explicit_override(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaisesRegex(ValueError, "Data root is missing or inaccessible"):
                resolve_dataset_folder(root / "missing", "svdb")
            (root / "unzipped-data").mkdir()
            with self.assertRaisesRegex(ValueError, "Could not find svdb.*unzipped-data.*--svdb-dir"):
                resolve_dataset_folder(root, "svdb")

            first, second = root / "svdb", root / "svdb-1.0.0"
            for folder in (first, second):
                folder.mkdir()
                for record in range(800, 878):
                    for suffix in ("hea", "atr", "dat"):
                        (folder / f"{record}.{suffix}").touch()
            with self.assertRaisesRegex(ValueError, "multiple complete svdb folders.*--svdb-dir"):
                resolve_dataset_folder(root, "svdb")
            self.assertEqual(resolve_dataset_folder(root, "svdb", explicit=second), second)
