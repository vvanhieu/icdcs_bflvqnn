from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from feduab_ecg.experiment import write_json
from feduab_ecg.vqnn_batch_confirmation import SUMMARY_METRICS, completed_child, summarize
from feduab_ecg.vqnn_weighted_bce import DEFAULT_METHODS


class BatchConfirmationTests(unittest.TestCase):
    def test_summary_uses_paired_seed_deltas_and_counts_fp_only_at_equal_recall(self):
        rows = []
        for index, seed in enumerate(range(42, 47)):
            for method in DEFAULT_METHODS:
                rows.append({**dict.fromkeys(SUMMARY_METRICS, "0"), "method": method, "seed": seed,
                             "delta_average_precision": str(index / 100), "delta_fp_at_baseline_recall": "-1",
                             "baseline_matched_recall": "0.7", "stratified_matched_recall": "0.8" if seed == 42 else "0.7"})
        summary = {(row["method"], row["metric"]): row for row in summarize(rows)}
        for method in DEFAULT_METHODS:
            ap = summary[method, "delta_average_precision"]
            self.assertEqual(ap["n_seeds"], 5)
            self.assertAlmostEqual(ap["mean"], 0.02)
            self.assertAlmostEqual(ap["sample_sd"], 0.0158113883)
            fp = summary[method, "delta_fp_at_baseline_recall"]
            self.assertEqual((fp["n_seeds"], fp["mean"], fp["sample_sd"]), (4, -1.0, 0.0))

    def test_resume_finds_a_completed_run_after_an_interruption(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            interrupted = root / "earlier"
            interrupted.mkdir()
            (interrupted / "status.json").write_text('{"state": ', encoding="utf-8")
            self.assertIsNone(completed_child(root))
            complete = root / "later"
            complete.mkdir()
            write_json(complete / "status.json", {"state": "completed"})
            self.assertEqual(completed_child(root), complete)
