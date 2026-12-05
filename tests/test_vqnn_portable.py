from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from feduab_ecg.config import Config
from feduab_ecg.experiment import write_json
from feduab_ecg.reference import file_reference
from feduab_ecg.study import read_json
from feduab_ecg.vqnn_encoding import run_study
from feduab_ecg.vqnn_portable import MANIFEST, load_bundle, write_folder
from feduab_ecg.vqnn_reference import verify_files


class PortableReferenceTests(unittest.TestCase):
    def test_folder_export_is_readable_and_preserves_an_existing_destination(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "clients.json"
            contents = b'{"schedule": [[0, 1, 2, 3, 4]]}\n'
            source.write_bytes(contents)
            files = {"schedules/45.json": file_reference(source)}
            manifest = {"schema_version": 1, "files": {name: entry["sha256"] for name, entry in files.items()}}
            output = root / "FedUAB-PC-reference"
            saved_manifest = json.dumps(manifest).encode("utf-8")

            write_folder(output, files, saved_manifest)
            loaded, references = load_bundle(output)
            verify_files(list(references.values()))
            self.assertEqual(loaded, manifest)
            with self.assertRaises(FileExistsError):
                write_folder(output, files, b"replacement")
            self.assertEqual((output / MANIFEST).read_bytes(), saved_manifest)
            self.assertEqual((output / "schedules/45.json").read_bytes(), contents)
            self.assertEqual(source.read_bytes(), contents)

    def test_folder_export_cleans_up_after_a_checksum_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "clients.json"
            source.write_bytes(b"archived")
            reference = file_reference(source)
            source.write_bytes(b"changed")
            output = root / "FedUAB-PC-reference"

            with self.assertRaisesRegex(ValueError, "differs from its archived checksum"):
                write_folder(output, {"schedules/46.json": reference}, b"{}")
            self.assertFalse(output.exists())
            self.assertEqual(source.read_bytes(), b"changed")

    def test_relocated_paths_use_pinned_schedules_and_preserve_source_metadata(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            folder = Path(directory).resolve()
            transferred = folder / "copied MIT-BIH reference"
            source = transferred / "source"
            source.mkdir(parents=True)
            config = Config(dataset="mitdb", data_dir="/original/mac/mitdb", vqnn_profile="q6-l4", methods=("vqnn",),
                            clients=10, clients_per_round=5)
            write_json(source / "config.json", asdict(config))
            schedules = transferred / "schedules"
            schedules.mkdir()
            rounds = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
            archive = {"clients": [{"client": client} for client in range(10)], "schedule": rounds}
            write_json(schedules / "45.json", archive)
            write_json(source / "clients.json", archive)
            before = file_reference(source / "config.json")
            write_json(transferred / MANIFEST, {
                "schema_version": 1,
                "classical_reference": {"canonical_reference": {"training_seeds": [45]}},
                "quantum_reference": {"run_dir": "/original/mac/results"},
                "original_files_verified": 1419,
                "files": {path.relative_to(transferred).as_posix(): file_reference(path)["sha256"]
                          for path in (source / "config.json", source / "clients.json", schedules / "45.json")},
            })
            with patch("feduab_ecg.vqnn_encoding.execute") as execute:
                output = run_study(transferred, None, (), (), folder / "results", (45,), False, portable=True)
            _, _, _, settings, chosen_schedules, cases, mappings = execute.call_args.args
            self.assertEqual(Path(settings.data_dir), transferred / "mitdb")
            self.assertEqual(chosen_schedules, {45: rounds})
            self.assertEqual((settings.central_epochs, settings.rounds, settings.local_epochs), (1, 2, 1))
            self.assertEqual(len(cases), 12)
            self.assertEqual(len(mappings), 3)
            client_refs = read_json(output / "quantum_reference.json")["archived_clients"]
            self.assertEqual(client_refs["45"], file_reference(schedules / "45.json"))
            self.assertEqual(before, file_reference(source / "config.json"))
            audit = read_json(output / "reference_audit.json")
            self.assertEqual(audit["state"], "verified_after_training")
            self.assertEqual(audit["classical_scope"], "transferred_reference")
            self.assertEqual(audit["original_files_verified_at_export"], 1419)

            with patch("feduab_ecg.vqnn_encoding.execute") as execute:
                with self.assertRaisesRegex(ValueError, "seed 45 has 2 rounds, but 15 were requested"):
                    run_study(transferred, None, (), (), folder / "long", (45,), False, portable=True,
                              central_epochs=15, federated_rounds=15, mappings=("half_pi_times_tanh",))
                execute.assert_not_called()
            self.assertFalse((folder / "long").exists())
            with self.assertRaisesRegex(ValueError, "outside the extracted portable reference"):
                run_study(transferred, None, (), (), source, (45,), True, portable=True)
            write_json(schedules / "45.json", {"clients": [], "schedule": [[5, 6, 7, 8, 9]]})
            with self.assertRaisesRegex(ValueError, "frozen reference file changed"):
                run_study(transferred, None, (), (), folder / "results", (45,), True, portable=True)
