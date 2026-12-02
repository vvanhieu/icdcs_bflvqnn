"""Freeze the saved classical benchmark and check matched comparison runs."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import sha256_file
from .experiment import write_json
from .operating_point import study_runs
from .study import (
    COHORTS, SavedRun, completed, external_runs, inventory, load_reference, matching_training,
    read_json, same_external_inventories,
)


REFERENCE_FILE = "classical_reference.json"


def file_reference(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def capture(study_dir: Path) -> dict:
    study = read_json(study_dir / "protocol.json")
    reference = load_reference(Path(study["reference_run"]), Path(study["reference_external"]))
    baseline = study_runs(study_dir, "baseline")
    seeds = sorted(baseline)
    if seeds != sorted(study["seeds"]):
        raise ValueError("The baseline results must cover the study's configured seeds.")
    origin = reference.config.seed
    if origin in baseline and baseline[origin] != SavedRun(reference.run_dir, reference.external_dir):
        raise ValueError(f"The baseline seed {origin} must refer to the original study run.")

    client_membership = read_json(reference.run_dir / "clients.json")["clients"]
    runs = {}
    for seed, saved in sorted(baseline.items()):
        config = replace(reference.config, data_dir=str(reference.paths["mitdb"]), seed=seed)
        if not completed(saved.run_dir) or not matching_training(saved.run_dir, config, reference):
            raise ValueError(f"The saved training run for seed {seed} differs from the original study.")
        if (saved.external_dir not in external_runs(saved.run_dir)
                or not same_external_inventories(saved.external_dir, reference)):
            raise ValueError(f"The saved external evaluation for seed {seed} differs from the original study.")
        clients_path = saved.run_dir / "clients.json"
        clients = read_json(clients_path)
        if clients["clients"] != client_membership or len(clients["schedule"]) != config.rounds:
            raise ValueError(f"The client membership or schedule length differs for seed {seed}.")

        protocol_path = saved.external_dir / "protocol.json"
        checkpoint = file_reference(saved.run_dir / "feduab/model.pt")
        if checkpoint["sha256"] != read_json(protocol_path)["model_checkpoints"]["feduab"]["sha256"]:
            raise ValueError(f"The FedUAB checkpoint for seed {seed} differs from the external evaluation.")
        runs[str(seed)] = {
            "config": file_reference(saved.run_dir / "config.json"),
            "environment": file_reference(saved.run_dir / "environment.json"),
            "clients": file_reference(clients_path),
            "feduab_checkpoint": checkpoint,
            "feduab_metrics": file_reference(saved.run_dir / "feduab/metrics.json"),
            "external_protocol": file_reference(protocol_path),
        }

    return {
        "model": "feduab", "training_seeds": seeds, "split_seed": reference.config.split_seed,
        "feature_names": reference.transform["feature_names"],
        "checkpoint_selection": {
            "split": "mitdb_validation", "metric": "average_precision", "tie_break": "first_step",
        },
        "observation_splits": file_reference(reference.run_dir / "observation_splits.csv"),
        "split_summary": file_reference(reference.run_dir / "splits.json"),
        "transform": file_reference(reference.run_dir / "transform.json"),
        "datasets": {
            cohort: {
                "data_dir": str(reference.paths[cohort]),
                "manifest": file_reference(
                    (reference.run_dir if cohort == "mitdb" else reference.external_dir / cohort) / "dataset.json"
                ),
            }
            for cohort in COHORTS
        },
        "baseline_results": {
            name: file_reference(study_dir / "baseline" / f"{name}.csv") for name in ("per_seed", "summary")
        },
        "runs": runs,
    }


def freeze(study_dir: Path, output: Path) -> dict:
    manifest = capture(study_dir)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        write_json(staged, manifest)
        try:
            output.hardlink_to(staged)
        except FileExistsError:
            if read_json(output) != manifest:
                raise ValueError(f"The saved reference differs at {output}. Choose a new path with --output.") from None
    return manifest


def pinned_json(artifact: dict) -> dict:
    path = Path(artifact["path"])
    if sha256_file(path) != artifact["sha256"]:
        raise ValueError(f"A reference file changed at {path}.")
    return read_json(path)


def check_run(manifest: dict, training: Path, external: Path) -> int:
    if not completed(training) or external not in external_runs(training):
        raise ValueError("Supply a completed training run and its completed two-cohort evaluation.")
    seed = read_json(training / "config.json")["seed"]
    if str(seed) not in manifest["runs"]:
        raise ValueError(f"Seed {seed} is outside the frozen reference.")
    if sha256_file(training / "observation_splits.csv") != manifest["observation_splits"]["sha256"]:
        raise ValueError("The beat-level split or client assignments differ from the reference.")
    if read_json(training / "clients.json") != pinned_json(manifest["runs"][str(seed)]["clients"]):
        raise ValueError(f"The client membership or round schedule differs for seed {seed}.")
    reference_transform = pinned_json(manifest["transform"])
    transform = read_json(training / "transform.json")
    if any(transform.get(key) != value for key, value in reference_transform.items()):
        raise ValueError("The 14-feature training transform differs from the reference.")
    for cohort in COHORTS:
        folder = training if cohort == "mitdb" else external / cohort
        if inventory(folder) != pinned_json(manifest["datasets"][cohort]["manifest"])["inventory"]:
            raise ValueError(f"The {cohort} recording inventory differs from the reference.")
    return seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path, help="Completed baseline study directory.")
    parser.add_argument("--output", type=Path, help=f"Reference file path. Defaults to {REFERENCE_FILE} in the study.")
    parser.add_argument("--check-run", type=Path, nargs=2, metavar=("TRAINING", "EXTERNAL"),
                        help="Check a completed comparison run against the saved reference.")
    args = parser.parse_args()
    study_dir = args.study_dir.resolve()
    output = (args.output or study_dir / REFERENCE_FILE).resolve()
    try:
        if args.check_run:
            training, external = (path.resolve() for path in args.check_run)
            seed = check_run(read_json(output), training, external)
            print(f"Seed {seed} matches the reference splits, clients, schedule, transform and cohorts.")
        else:
            manifest = freeze(study_dir, output)
            seeds = ", ".join(map(str, manifest["training_seeds"]))
            print(f"Verified {len(manifest['feature_names'])} features, seeds {seeds}, and MIT-BIH, SVDB and INCART.")
            print(f"Classical reference saved to {output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Classical reference failed. {error}\n")


if __name__ == "__main__":
    main()
