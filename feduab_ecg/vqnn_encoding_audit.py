"""Verify and combine completed, comparable quantum encoding pilots."""

import argparse
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

from .config import ANGLE_MAPPINGS, FEDERATED, VQNN_METHODS
from .data import sha256_file
from .experiment import write_csv, write_json
from .reference import pinned_json
from .study import read_json
from .vqnn_encoding import CENTRAL_EPOCHS, FEDERATED_ROUNDS, LOCAL_EPOCHS, PROFILE, REPORT_METRICS, comparison_reports
from .vqnn_encoding_trial import METRICS
from .vqnn_portable import load_bundle
from .vqnn_reference import verify_files
from .vqnn_verify import read_rows


STUDY_SEEDS = frozenset(range(42, 47))
TRAINING_FILES = ("data.py", "metrics.py", "models.py", "training.py", "vqnn.py", "vqnn_inputs.py", "vqnn_qiskit.py")
TRAINING_PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "wfdb", "qiskit", "qiskit-aer")


def case_key(row: dict) -> tuple[int, str, str]:
    return int(row["seed"]), row["method"], row["mapping"]


def indexed_rows(path: Path) -> dict:
    rows = read_rows(path) if path.is_file() else []
    indexed = {case_key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate seed, method and mapping in {path}.")
    return indexed


def matching_transform(left, right) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(matching_transform(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(matching_transform(a, b) for a, b in zip(left, right))
    if type(left) is float and type(right) is float:
        return isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)
    return left == right


def inspect_pilot(run: Path, portable_files: dict | None = None) -> tuple[list[dict], dict, dict]:
    protocol = read_json(run / "protocol.json")
    seeds = protocol["seeds"]
    settings = protocol["pilot_settings"]
    if (protocol["stage"], protocol["dataset"], protocol["evaluation_split"], protocol["profile"],
        protocol["circuit"]["backend"], protocol.get("training_loss", "binary_cross_entropy")) != (
        "bounded_encoding_pilot", "mitdb", "validation", PROFILE, "qiskit_aer", "binary_cross_entropy",
    ) or tuple(protocol["methods"]) != VQNN_METHODS or tuple(protocol["mappings"]) != ANGLE_MAPPINGS or (
        settings["central_epochs"], settings["rounds"], settings["local_epochs"]
    ) != (CENTRAL_EPOCHS, FEDERATED_ROUNDS, LOCAL_EPOCHS):
        raise ValueError(f"{run} does not use the three-mapping Q6–L4 short-pilot protocol.")
    if not seeds or len(seeds) != len(set(seeds)) or set(seeds) - STUDY_SEEDS:
        raise ValueError(f"Unexpected pilot seeds in {run}.")

    expected = set(product(seeds, VQNN_METHODS, ANGLE_MAPPINGS))
    inventory = indexed_rows(run / "inventory.csv")
    comparison = indexed_rows(run / "per_seed.csv")
    completed = {key for key, row in inventory.items() if row["status"] == "completed"} & comparison.keys()
    state = read_json(run / "status.json")["state"]
    if state != "completed" or completed != expected or (inventory.keys() | comparison.keys()) - expected:
        missing = ", ".join(f"{seed}/{method}/{mapping}" for seed, method, mapping in sorted(expected - completed))
        raise ValueError(f"{run} has state {state!r} and {len(completed & expected)}/{len(expected)} completed cases. "
                         f"Missing or incomplete cases: {missing or 'none'}. Check the inventory for unexpected cases.")
    audit = read_json(run / "reference_audit.json")
    if audit["state"] != "verified_after_training":
        raise ValueError(f"No completed reference verification for {run}.")

    members = read_json(run / "clients.json")["clients"]
    archived = read_json(run / "quantum_reference.json")["archived_clients"]
    pinned_schedules = {}
    for seed in seeds:
        ref = archived[str(seed)] if portable_files is None else portable_files[f"schedules/{seed}.json"]
        if Path(ref["path"]).is_file():
            recorded = pinned_json(ref)
            if recorded["clients"] != members or len(recorded["schedule"]) < FEDERATED_ROUNDS:
                raise ValueError(f"Archived membership or schedule for seed {seed} differs from {run}.")
            pinned_schedules[seed] = recorded["schedule"][:FEDERATED_ROUNDS]

    curves = defaultdict(list)
    for row in read_rows(run / "learning_curves.csv"):
        curves[case_key(row)].append({key: value for key, value in row.items() if key not in ("seed", "method", "mapping")})
    if curves.keys() != expected:
        raise ValueError(f"Learning curves do not cover the planned cases in {run}.")
    environment = read_json(run / "environment.json")
    provenance = {
        "source_run": str(run), "source_platform": environment["platform"], "source_git_commit": environment["git_commit"],
        "protocol_sha256": sha256_file(run / "protocol.json"), "audit_sha256": sha256_file(run / "reference_audit.json"),
        "classical_reference_sha256": sha256_file(run / "classical_reference.json"),
        "environment_sha256": sha256_file(run / "environment.json"),
    }
    data_transform = read_json(run / "transform.json")
    angle_transforms = read_json(run / "angle_transforms.json")
    split_sha256 = sha256_file(run / "observation_splits.csv")
    recording_inventory = read_json(run / "dataset.json")["inventory"]
    if portable_files is not None:
        reference_transform = pinned_json(portable_files["source/transform.json"])
        if split_sha256 != portable_files["source/observation_splits.csv"]["sha256"] or (
            recording_inventory != pinned_json(portable_files["source/dataset.json"])["inventory"]
        ) or not matching_transform({**data_transform, "dense_angle": angle_transforms[ANGLE_MAPPINGS[0]]},
                                     reference_transform):
            raise ValueError(f"The pilot data, split or fitted transform differs from the portable archive at {run}.")
    schedule_by_seed, rows = {}, []
    for (seed, method, mapping), row in comparison.items():
        federated = method in FEDERATED
        relative = f"seed-{seed}/{mapping}/{method}"
        case = run / relative
        if row["checkpoint_directory"] != relative or read_json(case / "config.json") != {
            **settings, "seed": seed, "methods": [method], "vqnn_angle_mapping": mapping,
        } or read_json(case / "transform.json") != {**data_transform, "dense_angle": angle_transforms[mapping]}:
            raise ValueError(f"Case configuration or transform differs from its protocol at {case}.")
        schedule = read_json(case / "schedule.json")
        if not federated and schedule:
            raise ValueError(f"Centralized case has a client schedule at {case}.")
        if federated:
            if len(schedule) != FEDERATED_ROUNDS or any(
                len(round_) != settings["clients_per_round"] or len(round_) != len(set(round_))
                or any(type(client) is not int or not 0 <= client < settings["clients"] for client in round_)
                for round_ in schedule
            ) or schedule != pinned_schedules.get(seed, schedule) or schedule != schedule_by_seed.setdefault(seed, schedule):
                raise ValueError(f"Client participation differs within the archived pilot at {case}.")

        history = read_rows(case / "history.csv")
        final_step = FEDERATED_ROUNDS if federated else CENTRAL_EPOCHS
        if history != curves[seed, method, mapping] or [int(step["step"]) for step in history] != list(range(1, final_step + 1)):
            raise ValueError(f"Validation history does not cover the training budget at {case}.")
        best = max(history, key=lambda step: float(step["validation_average_precision"]))
        metrics = read_json(case / "metrics.json")
        numbers = {metric: float(row[metric]) if row[metric] else None for metric in REPORT_METRICS}
        identity = seed, method, "validation", final_step, int(best["step"])
        if (metrics["seed"], metrics["method"], metrics["evaluation_split"], metrics["final_step"], metrics["best_step"]) != identity or (
            int(row["final_step"]), int(row["best_step"])
        ) != identity[-2:] or numbers["validation_average_precision"] != float(best["validation_average_precision"]) or (
            numbers["final_validation_average_precision"] != float(history[-1]["validation_average_precision"])
        ) or any(numbers[f"validation_{metric}"] != metrics["validation"][metric] for metric in METRICS) or any(
            float(row[field]) != metrics["resources"][field] for field in ("training_seconds", "optimizer_steps", "training_beat_visits")
        ):
            raise ValueError(f"Saved metrics differ from the selected or final step at {case}.")
        if any(not (case / name).is_file() for name in ("model.pt", "final_model.pt")):
            raise ValueError(f"Missing selected or final checkpoint at {case}.")
        rows.append({**row, **numbers, "seed": seed, **provenance,
                     "config_sha256": sha256_file(case / "config.json"),
                     "archived_schedule_verified": seed in pinned_schedules})

    source_hashes = {name.replace("\\", "/"): digest for name, digest in environment["source_sha256"].items()}
    comparable = {
        "pilot_settings": {key: value for key, value in settings.items() if key not in ("data_dir", "seed")},
        "evaluation protocol": {key: protocol[key] for key in ("checkpoint_selection", "threshold_selection", "circuit", "rng")},
        "split and client assignments": split_sha256,
        "client membership": members,
        "MIT-BIH recordings": recording_inventory,
        "training code": {name: source_hashes[f"feduab_ecg/{name}"] for name in TRAINING_FILES},
        "training package versions": {name: environment["packages"][name].split("+", 1)[0] for name in TRAINING_PACKAGES},
    }
    transforms = {"ecg": data_transform, "angles": angle_transforms}
    info = {**provenance, "seeds": seeds, "cases": len(rows), "archived_schedules_verified": sorted(pinned_schedules),
            "observation_splits_sha256": split_sha256, "packages": environment["packages"],
            "pilot_settings": comparable["pilot_settings"], "evaluation_protocol": comparable["evaluation protocol"],
            "training_source_sha256": comparable["training code"], "validation_split": read_json(run / "splits.json")["validation"]}
    return rows, {**comparable, "input transforms": transforms}, info


def review_runs(runs: tuple[Path, ...], output: Path, portable_reference: Path | None = None) -> dict:
    inputs = runs if portable_reference is None else (*runs, portable_reference)
    if any(output.is_relative_to(source) for source in inputs):
        raise ValueError("Write the audit outside the original run and reference folders.")
    portable_files = None
    if portable_reference is not None:
        _, portable_files = load_bundle(portable_reference)
        verify_files(list(portable_files.values()))
    rows, information, observed, anchor = [], [], set(), None
    for run in runs:
        cases, signature, info = inspect_pilot(run, portable_files)
        if anchor is None:
            anchor = signature
        else:
            differences = [key for key in signature if key != "input transforms" and signature[key] != anchor[key]]
            if not matching_transform(signature["input transforms"], anchor["input transforms"]):
                differences.append("input transforms")
            if differences:
                raise ValueError(f"{run} differs from {runs[0]} in {', '.join(differences)}.")
        if observed.intersection(info["seeds"]):
            raise ValueError(f"Repeated pilot seeds across the supplied runs: {sorted(observed.intersection(info['seeds']))}.")
        observed.update(info["seeds"])
        rows.extend(cases)
        information.append(info)
        print(f"Verified {info['cases']} completed cases for seeds {info['seeds']} at {run}.", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    report = {"runs": information, "verified_seeds": sorted(observed), "missing_seeds": sorted(STUDY_SEEDS - observed),
              "cases": len(rows), "complete_five_seed_comparison": observed == STUDY_SEEDS}
    write_json(output / "audit.json", report)
    write_csv(output / "per_seed.csv", rows)
    comparison_reports(output, rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the audit and summary CSVs.")
    parser.add_argument("--portable-reference", type=Path, help="Verify used schedules against a preserved portable reference.")
    args = parser.parse_args()
    try:
        report = review_runs(tuple(path.resolve() for path in args.runs), args.output_dir.resolve(),
                             args.portable_reference.resolve() if args.portable_reference else None)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Encoding audit failed. {error}\n")
    print(f"Audit saved to {args.output_dir.resolve()}.")
    print(f"Verified seeds {report['verified_seeds']}. Missing study seeds {report['missing_seeds']}.")


if __name__ == "__main__":
    main()
