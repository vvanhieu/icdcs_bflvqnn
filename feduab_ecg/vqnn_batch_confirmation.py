"""Confirm the three-round quantum minibatch comparison across MIT-BIH seeds 42–46."""

import argparse
from dataclasses import asdict, replace
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, stdev

from .config import Config
from .data import sha256_file
from .experiment import create_run_directory, write_csv, write_json
from .reference import file_reference
from .study import read_json
from .vqnn_encoding import encoding_config, run_study as run_control, training_schedules
from .vqnn_encoding_audit import STUDY_SEEDS, TRAINING_FILES, TRAINING_PACKAGES
from .vqnn_portable import MANIFEST, load_bundle
from .vqnn_reference import verify_files
from .vqnn_verify import read_rows
from .vqnn_weighted_bce import DEFAULT_METHODS, MAPPING, RESOURCE_FIELDS, case_score, run_study as run_stratified


PILOT_SEED = 45
SUMMARY_METRICS = (
    "baseline_ap", "stratified_ap", "delta_average_precision", "delta_negative_log_likelihood", "delta_brier",
    "delta_ece", "baseline_zero_abnormal_batches", "stratified_zero_abnormal_batches", "delta_fp_at_baseline_recall",
)


def completed_child(root: Path) -> Path | None:
    for status in sorted(root.glob("*/status.json")):
        try:
            if read_json(status)["state"] == "completed":
                return status.parent
        except json.JSONDecodeError:
            continue  # A process may have stopped while writing its status.
    return None


def read_pair(run: Path, seed: int, config: Config, schedule: list[list[int]],
              files: dict, sources: dict, packages: dict) -> list[dict]:
    protocol = read_json(run / "protocol.json")
    settings = {**protocol["configuration"], "data_dir": config.data_dir}
    expected = json.loads(json.dumps(asdict(config)))
    if (protocol["seed"], protocol["dataset"], protocol["evaluation_split"], protocol["mapping"],
        protocol["positive_weights"], protocol["negative_weight"], protocol["trial_batch_order"],
        protocol["methods"], protocol["seed_schedule"]) != (
        seed, "mitdb", "validation", MAPPING, [1.0], 1.0, "stratified", list(DEFAULT_METHODS), schedule,
    ) or settings != expected or protocol["portable_reference"]["sha256"] != files[MANIFEST]["sha256"]:
        raise ValueError(f"The batch comparison budget, settings or archive differs at {run}.")
    if (read_json(run / "status.json")["state"] != "completed"
            or read_json(run / "reference_audit.json")["state"] != "verified_after_training"
            or sha256_file(run / "observation_splits.csv") != files["source/observation_splits.csv"]["sha256"]):
        raise ValueError(f"The batch comparison is incomplete or its validation split differs at {run}.")
    env = read_json(run / "environment.json")
    saved_sources = {name.replace("\\", "/"): digest for name, digest in env["source_sha256"].items()}
    if any(saved_sources.get(name) != digest for name, digest in sources.items()) or any(
        env["packages"].get(name) != value for name, value in packages.items()
    ):
        raise ValueError(f"The batch comparison used different training code or dependencies at {run}.")
    verify_files(protocol["control_files"])

    rows = read_rows(run / "paired_differences.csv")
    if sorted(row["method"] for row in rows) != sorted(DEFAULT_METHODS) or any(int(row["seed"]) != seed for row in rows):
        raise ValueError(f"Expected one completed pair per federated quantum method at {run}.")
    for row in rows:
        method = row["method"]
        case_config = replace(config, seed=seed, methods=(method,), vqnn_angle_mapping=MAPPING)
        control = Path(protocol["control"]) / f"seed-{seed}" / MAPPING / method
        baseline = case_score(control, case_config, 1.0, "saved_control")
        trial = case_score(run / "stratified" / method, case_config, 1.0, "stratified_batches")
        if (float(row["baseline_ap"]), float(row["stratified_ap"]), float(row["delta_average_precision"])) != (
            baseline["average_precision"], trial["average_precision"], trial["average_precision"] - baseline["average_precision"],
        ) or any(baseline[field] != trial[field] for field in RESOURCE_FIELDS if field != "training_seconds"):
            raise ValueError(f"Saved metric or training exposure differs for {method} at {run}.")
    return [{**row, "role": "pilot" if seed == PILOT_SEED else "confirmation", "pair_run": str(run)} for row in rows]


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for method in DEFAULT_METHODS:
        cases = [row for row in rows if row["method"] == method]
        for metric in SUMMARY_METRICS:
            values = [float(row[metric]) for row in cases if metric != "delta_fp_at_baseline_recall"
                      or row["baseline_matched_recall"] == row["stratified_matched_recall"]]
            summary.append({"method": method, "metric": metric, "n_seeds": len(values),
                            "mean": mean(values) if values else None, "sample_sd": stdev(values) if len(values) > 1 else None})
    return summary


def run_confirmation(archive: Path, pilot: Path, output_root: Path) -> Path:
    pilot_control = Path(read_json(pilot / "protocol.json")["control"]).resolve()
    if any(output_root.is_relative_to(path) for path in (archive, pilot, pilot_control)):
        raise ValueError("Choose an output directory outside the portable archive and the seed-45 pair.")
    _, files = load_bundle(archive)
    seeds = sorted(STUDY_SEEDS)
    missing = [str(seed) for seed in seeds if f"schedules/{seed}.json" not in files]
    if missing:
        raise ValueError(f"The portable reference lacks archived schedules for seeds {', '.join(missing)}.")
    references = {str(seed): files[f"schedules/{seed}.json"] for seed in seeds}
    verify_files(list(files.values()))
    source = archive / "source"
    original = replace(Config.load(source / "config.json"), data_dir=str(archive / "mitdb"))
    config = encoding_config(original, central_epochs=3, federated_rounds=3, local_epochs=1)
    schedules, budget = training_schedules(source, config, references)
    training_files = (*TRAINING_FILES, "vqnn_encoding_trial.py", "vqnn_weighted_update.py", "vqnn_weighted_bce.py")
    sources = {f"feduab_ecg/{name}": sha256_file(Path(__file__).with_name(name)) for name in training_files}
    packages = {name: version(name) for name in TRAINING_PACKAGES}
    rows = read_pair(pilot, PILOT_SEED, config, schedules[PILOT_SEED], files, sources, packages)
    pilot_files = [file_reference(pilot / name) for name in ("protocol.json", "paired_differences.csv", "status.json")]

    output = create_run_directory(output_root / "reports")
    print(f"Batch confirmation report directory {output}", flush=True)
    write_json(output / "status.json", {"state": "running"})
    write_json(output / "protocol.json", {"dataset": "mitdb", "evaluation_split": "validation", "mapping": MAPPING,
               "methods": list(DEFAULT_METHODS), "seeds": sorted(schedules), "pilot_seed": PILOT_SEED,
               "pilot_files": pilot_files, "portable_reference": files[MANIFEST], "schedule_rounds": budget,
               "training_source_sha256": sources, "training_packages": packages})
    write_csv(output / "per_seed.csv", rows)
    try:
        for seed, schedule in schedules.items():
            if seed == PILOT_SEED:
                continue
            folder = output_root / f"seed-{seed}"
            paired = completed_child(folder / "pair")
            if paired is None:
                control = completed_child(folder / "control")
                if control is None:
                    print(f"Seed {seed} | shuffled standard-BCE control", flush=True)
                    control = run_control(archive, None, (), (), folder / "control", (seed,), False, portable=True,
                                          central_epochs=config.central_epochs, federated_rounds=config.rounds,
                                          local_epochs=config.local_epochs, mappings=(MAPPING,), methods=DEFAULT_METHODS)
                paired = run_stratified(control, archive, folder / "pair", (), DEFAULT_METHODS, stratify_batches=True)
            rows.extend(read_pair(paired, seed, config, schedule, files, sources, packages))
            rows.sort(key=lambda row: (int(row["seed"]), row["method"]))
            write_csv(output / "per_seed.csv", rows)
        verify_files([*files.values(), *pilot_files])
        write_csv(output / "summary.csv", summarize(rows))
    except (Exception, KeyboardInterrupt) as error:
        write_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
    write_json(output / "status.json", {"state": "completed"})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable-reference", type=Path, required=True)
    parser.add_argument("--pilot-run", type=Path, required=True, help="Completed seed-45 stratified batch comparison.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Results root. Reuse it to continue after interruption.")
    args = parser.parse_args()
    try:
        output = run_confirmation(args.portable_reference.resolve(), args.pilot_run.resolve(), args.output_dir.resolve())
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Batch confirmation failed. {error}\n")
    print(f"Five-seed summary saved to {output / 'summary.csv'}.")


if __name__ == "__main__":
    main()
