"""Export the audited MIT-BIH encoding reference for another computer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import rmtree
from zipfile import ZIP_DEFLATED, ZipFile

from .config import Config
from .data import record_names
from .reference import file_reference, pinned_json
from .study import read_json
from .vqnn_reference import RUN_FILES, archived_schedules, audit_classical, audit_quantum, classical_files, verify_files


MANIFEST = "portable_reference.json"
SOURCE_FILES = (*RUN_FILES, "circuit.json")


def checked_contents(entry: dict[str, str]) -> bytes:
    contents = Path(entry["path"]).read_bytes()
    if sha256(contents).hexdigest() != entry["sha256"]:
        raise ValueError(f"A reference file differs from its archived checksum at {entry['path']}.")
    return contents


def write_folder(output: Path, files: dict, manifest: bytes) -> None:
    output.mkdir()
    try:
        for name, entry in files.items():
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(checked_contents(entry))
        (output / MANIFEST).write_bytes(manifest)
    except (Exception, KeyboardInterrupt):
        rmtree(output)
        raise


def write_zip(output: Path, files: dict, manifest: bytes) -> None:
    stream = output.open("xb")
    try:
        with stream, ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for name, entry in files.items():
                archive.writestr(name, checked_contents(entry))
            archive.writestr(MANIFEST, manifest)
    except (Exception, KeyboardInterrupt):
        output.unlink(missing_ok=True)
        raise


def export_reference(study_dir: Path, source: Path, output: Path, *, folder: bool = False) -> None:
    quantum = audit_quantum(source)
    classic = audit_classical(source, study_dir, (), ())
    config = Config.load(source / "config.json")
    seeds = tuple(classic["canonical_reference"]["training_seeds"])
    schedules = archived_schedules(source, classic, config, seeds)
    checked = classical_files(classic) + quantum["files"] + list(schedules.values())
    verify_files(checked)

    source_files = {entry["path"]: entry for entry in quantum["files"]}
    files = {f"source/{name}": source_files[str((source / name).resolve())] for name in SOURCE_FILES}
    files.update({f"schedules/{seed}.json": artifact for seed, artifact in schedules.items()})
    dataset = pinned_json(files["source/dataset.json"])
    data_dir = Path(config.data_dir).resolve()
    record_ids = record_names(data_dir, "mitdb")
    if set(record_ids) != dataset["inventory"].keys():
        raise ValueError("The MIT-BIH records differ from the archived inventory.")
    fingerprints = {name: digest for record in record_ids
                    for name, digest in dataset["inventory"][record]["files_sha256"].items()}
    if dataset["record_list_sha256"] is not None:
        fingerprints["RECORDS"] = dataset["record_list_sha256"]
    for name, digest in fingerprints.items():
        if Path(name).name != name or name in (".", "..") or "\\" in name:
            raise ValueError(f"Expected a flat MIT-BIH filename, found {name}.")
        files[f"mitdb/{name}"] = {"path": str(data_dir / name), "sha256": digest}

    metadata = {
        "schema_version": 1,
        "classical_reference": classic,
        "quantum_reference": {**quantum, "archived_clients": schedules},
        "original_files_verified": len({entry["path"] for entry in checked}),
        "files": {name: entry["sha256"] for name, entry in files.items()},
    }
    protected = (study_dir, data_dir, *(Path(path) for path in classic["protected_directories"]))
    if any(output.is_relative_to(path) for path in protected):
        raise ValueError("Choose a new export path outside the original study, datasets and archived runs.")
    manifest = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if folder:
        write_folder(output, files, manifest)
    else:
        write_zip(output, files, manifest)
    print(f"Verified {metadata['original_files_verified']} original reference files for seeds {', '.join(map(str, seeds))}.")


def load_bundle(root: Path) -> tuple[dict, dict[str, dict[str, str]]]:
    manifest = file_reference(root / MANIFEST)
    metadata = pinned_json(manifest)
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported portable encoding reference version.")
    files = {MANIFEST: manifest}
    for relative, digest in metadata["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or relative == MANIFEST:
            raise ValueError(f"Invalid portable reference path {relative}.")
        files[relative] = {"path": str(path), "sha256": digest}
    return metadata, files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--quantum-reference", type=Path, required=True)
    destinations = parser.add_mutually_exclusive_group(required=True)
    destinations.add_argument("--output", type=Path, help="New ZIP file to transfer.")
    destinations.add_argument("--output-dir", type=Path, help="New reference folder to transfer.")
    args = parser.parse_args()
    output = (args.output_dir or args.output).expanduser().resolve()
    try:
        export_reference(args.study_dir.resolve(), args.quantum_reference.resolve(), output,
                         folder=args.output_dir is not None)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Portable reference export failed. {error}\n")
    print(f"Portable reference saved to {output}")


if __name__ == "__main__":
    main()
