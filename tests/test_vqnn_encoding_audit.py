from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from feduab_ecg.config import ANGLE_MAPPINGS, VQNN_METHODS
from feduab_ecg.experiment import write_csv, write_json
from feduab_ecg.vqnn_encoding_audit import inspect_pilot, review_runs


class EncodingAuditTests(unittest.TestCase):
    def test_audit_identifies_missing_cases_before_summarizing(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            write_json(run / "protocol.json", {
                "seeds": [45, 46], "stage": "bounded_encoding_pilot", "dataset": "mitdb",
                "evaluation_split": "validation", "profile": "q6-l4", "circuit": {"backend": "qiskit_aer"},
                "methods": VQNN_METHODS, "mappings": ANGLE_MAPPINGS,
                "pilot_settings": {"central_epochs": 1, "rounds": 2, "local_epochs": 1},
            })
            write_json(run / "status.json", {"state": "running"})
            case = {"seed": 45, "method": "vqnn", "mapping": "pi_times_tanh"}
            write_csv(run / "inventory.csv", [{**case, "status": "completed"}])
            write_csv(run / "per_seed.csv", [case])
            with self.assertRaisesRegex(ValueError, "1/24 completed cases.*46/feduab_vqnn/half_pi_times_tanh"):
                inspect_pilot(run)

    def test_audit_rejects_different_splits_and_repeated_seeds(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            runs = (root / "first", root / "second")
            output = root / "report"
            info = {"seeds": [42], "cases": 12}
            signature = {"split and client assignments": "first", "input transforms": {}}
            first = ([], signature, info)
            different = ([], {**signature, "split and client assignments": "second"}, {**info, "seeds": [43]})
            with patch("feduab_ecg.vqnn_encoding_audit.inspect_pilot", side_effect=(first, different)):
                with self.assertRaisesRegex(ValueError, "differs.*split and client assignments"):
                    review_runs(runs, output)
            with patch("feduab_ecg.vqnn_encoding_audit.inspect_pilot", side_effect=(first, first)):
                with self.assertRaisesRegex(ValueError, "Repeated pilot seeds"):
                    review_runs(runs, output)
            self.assertFalse(output.exists())
