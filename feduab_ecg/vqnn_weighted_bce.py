"""Compare quantum positive-class weights against a saved standard-BCE run."""

import argparse
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from .config import FEDERATED, VQNN_METHODS, Config
from .data import Observations, prepare, sha256_file
from .experiment import create_run_directory, environment, save_data_manifests, setup_device, write_csv, write_json
from .reference import file_reference, pinned_json
from .study import read_json
from .vqnn_encoding import PROFILE, encoding_config, training_schedules
from .vqnn_encoding_audit import TRAINING_FILES, TRAINING_PACKAGES
from .vqnn_encoding_trial import METRICS, train_case
from .vqnn_inputs import apply_angles, fit_angle_mapping
from .vqnn_portable import MANIFEST, load_bundle
from .vqnn_reference import verify_files
from .vqnn_verify import read_rows
from .vqnn_weighted_update import validate_positive_weight


MAPPING = "half_pi_times_tanh"
DEFAULT_METHODS = ("fedavg_vqnn", "feduab_vqnn")
VALIDATION_METRICS = (*METRICS, "threshold", "mean_aleatoric_variance", "mean_epistemic_variance",
                      "mean_predictive_entropy", "mean_mutual_information")
RESOURCE_FIELDS = ("training_seconds", "optimizer_steps", "training_beat_visits", "global_aggregations")


def case_score(case: Path, config: Config, weight: float, condition: str) -> dict:
    method, = config.methods
    federated = method in FEDERATED
    steps = config.rounds if federated else config.central_epochs
    metrics = read_json(case / "metrics.json")
    history = read_rows(case / "history.csv")
    if [int(row["step"]) for row in history] != list(range(1, steps + 1)):
        raise ValueError(f"Incomplete validation history at {case}.")
    best = max(history, key=lambda row: float(row["validation_average_precision"]))
    if (metrics["seed"], metrics["method"], metrics["evaluation_split"], metrics["best_step"], metrics["final_step"]) != (
        config.seed, method, "validation", int(best["step"]), steps,
    ) or metrics["validation"]["average_precision"] != float(best["validation_average_precision"]) or (
        metrics["final_validation"]["average_precision"] != float(history[-1]["validation_average_precision"])
    ):
        raise ValueError(f"Validation metrics disagree with the saved history at {case}.")
    for name in ("model.pt", "final_model.pt"):
        if not (case / name).is_file():
            raise ValueError(f"Missing checkpoint at {case / name}.")
    return {"seed": config.seed, "method": method, "mapping": MAPPING, "positive_weight": weight,
            "condition": condition, "run_directory": str(case), "best_step": metrics["best_step"], "final_step": steps,
            "step_unit": "round" if federated else "epoch",
            "final_validation_ap": metrics["final_validation"]["average_precision"],
            **{metric: metrics["validation"].get(metric) for metric in VALIDATION_METRICS},
            **{field: metrics["resources"][field] for field in RESOURCE_FIELDS}}


def audit_imbalance(output: Path, beats: Observations, schedule: list[list[int]], config: Config) -> None:
    train = beats.labels[beats.splits["train"]]
    abnormal = int(train.sum())
    normal = len(train) - abnormal
    if not normal or not abnormal:
        raise ValueError("The pooled MIT-BIH training split requires both beat classes.")
    clients = []
    for client, indices in enumerate(beats.clients):
        abnormal_beats = int(beats.labels[indices].sum())
        prevalence = abnormal_beats / len(indices)
        clients.append({"client": client, "normal_beats": len(indices) - abnormal_beats,
                        "abnormal_beats": abnormal_beats, "abnormal_prevalence": prevalence,
                        "expected_abnormal_per_full_batch": config.batch_size * prevalence})
    write_csv(output / "imbalance_audit.csv", [{
        "split": "train", "normal_beats": normal, "abnormal_beats": abnormal, "abnormal_prevalence": abnormal / len(train),
        "negative_to_positive_ratio": normal / abnormal,
        "expected_abnormal_per_full_batch": config.batch_size * abnormal / len(train),
        "single_class_clients": sum(row["normal_beats"] == 0 or row["abnormal_beats"] == 0 for row in clients),
    }])
    write_csv(output / "client_class_distribution.csv", clients)
    write_csv(output / "round_class_exposure.csv", ({
        "round": step, "clients": ",".join(map(str, selected)),
        "normal_beat_visits": config.local_epochs * sum(clients[c]["normal_beats"] for c in selected),
        "abnormal_beat_visits": config.local_epochs * sum(clients[c]["abnormal_beats"] for c in selected),
    } for step, selected in enumerate(schedule, 1)))


def run_study(control: Path, archive: Path, output_root: Path,
              weights: tuple[float, ...], methods: tuple[str, ...]) -> Path:
    if any(output_root.is_relative_to(path) for path in (control, archive)):
        raise ValueError("Choose an output folder outside the saved control and portable archive.")
    for weight in weights:
        validate_positive_weight(weight)
    if not weights or 1.0 in weights or len(weights) != len(set(weights)):
        raise ValueError("Supply distinct positive trial weights. Weight 1 is the saved control.")
    if not methods or len(methods) != len(set(methods)) or set(methods) - set(VQNN_METHODS):
        raise ValueError("Choose distinct quantum methods.")

    bundle, files = load_bundle(archive)
    control_files = [file_reference(path) for path in sorted(control.rglob("*")) if path.is_file()]
    frozen = [*files.values(), *control_files]
    verify_files(frozen)
    audit = read_json(control / "reference_audit.json")
    if read_json(control / "status.json")["state"] != "completed" or audit["state"] != "verified_after_training":
        raise ValueError("Supply a completed and verified standard-BCE control.")
    if audit["portable_reference"]["sha256"] != files[MANIFEST]["sha256"]:
        raise ValueError("The portable archive differs from the saved control's archive.")
    protocol = read_json(control / "protocol.json")
    if (protocol["dataset"], protocol["profile"], protocol["evaluation_split"], protocol["mappings"],
        protocol["training_loss"], protocol["checkpoint_selection"]) != (
        "mitdb", PROFILE, "validation", [MAPPING], "binary_cross_entropy", "highest validation AP, first step on ties",
    ) or len(protocol["seeds"]) != 1:
        raise ValueError("Use a single-seed, half-angle Q6–L4 standard-BCE validation control.")
    seed, = protocol["seeds"]
    saved = protocol["pilot_settings"]
    source = archive / "source"
    original = replace(Config.load(source / "config.json"), data_dir=str(archive / "mitdb"))
    config = encoding_config(original, saved["central_epochs"], saved["rounds"], saved["local_epochs"])
    client_file = files[f"schedules/{seed}.json"]
    archived = read_json(control / "quantum_reference.json")["archived_clients"][str(seed)]
    if client_file["sha256"] != archived["sha256"]:
        raise ValueError(f"The original client schedule for seed {seed} differs from the control.")
    schedules, budget = training_schedules(source, config, {str(seed): client_file})
    schedule = schedules[seed]
    if read_json(control / "clients.json") != pinned_json(files["source/clients.json"]) or (
        sha256_file(control / "observation_splits.csv") != files["source/observation_splits.csv"]["sha256"]
    ):
        raise ValueError("The control's split or client membership differs from the archive.")

    device = setup_device(config)
    packages = environment(device)
    packages["packages"].update({name: version(name) for name in ("qiskit", "qiskit-aer")})
    code = Path(__file__).resolve().parent.parent
    packages["lockfile"] = file_reference(code / "uv.lock")
    old_env = read_json(control / "environment.json")
    old_sources = {name.replace("\\", "/"): digest for name, digest in old_env["source_sha256"].items()}
    if any(old_sources.get(f"feduab_ecg/{name}") != sha256_file(code / "feduab_ecg" / name) for name in TRAINING_FILES) or any(
        old_env["packages"][name] != packages["packages"][name] for name in TRAINING_PACKAGES
    ):
        raise ValueError("Use the same training code and dependency versions as the standard-BCE control.")

    saved_transform = pinned_json(files["source/transform.json"])
    data_transform = {key: value for key, value in saved_transform.items() if key != "dense_angle"}
    raw = prepare(replace(original, vqnn_profile=None), data_transform)
    recordings = pinned_json(files["source/dataset.json"])["inventory"]
    if raw.manifest["inventory"] != recordings or read_json(control / "dataset.json")["inventory"] != recordings:
        raise ValueError("The MIT-BIH recording fingerprints differ from the archived control.")
    angles = fit_angle_mapping(saved_transform["dense_angle"], raw.features[raw.splits["train"]], MAPPING)
    transform = {**data_transform, "dense_angle": angles}
    features = apply_angles(raw.features, data_transform["feature_names"], angles, PROFILE)
    beats = replace(raw, features=features, transform=transform)

    baselines, configurations, curves = {}, {}, []
    for method in methods:
        trial = replace(config, seed=seed, methods=(method,), vqnn_angle_mapping=MAPPING)
        case = control / f"seed-{seed}" / MAPPING / method
        if replace(Config.load(case / "config.json"), data_dir=trial.data_dir) != trial or (
            read_json(case / "transform.json") != transform or (case / "training_objective.json").exists()
        ) or read_json(case / "schedule.json") != (schedule if method in FEDERATED else []):
            raise ValueError(f"The saved settings, input transform or schedule differ for {method}.")
        baselines[method] = case_score(case, trial, 1.0, "saved_control")
        configurations[method] = trial
        curves.extend({"method": method, "positive_weight": 1.0, **row} for row in read_rows(case / "history.csv"))

    output = create_run_directory(output_root)
    print(f"Weighted BCE study directory {output}", flush=True)
    write_json(output / "status.json", {"state": "running"})
    write_json(output / "environment.json", packages)
    write_json(output / "protocol.json", {
        "seed": seed, "dataset": "mitdb", "evaluation_split": "validation", "mapping": MAPPING,
        "configuration": asdict(config), "methods": list(methods), "control": str(control),
        "control_files": control_files, "portable_reference": files[MANIFEST], "schedule_rounds": budget,
        "positive_weights": [1.0, *weights], "negative_weight": 1.0, "loss_reduction": "mean over minibatch",
        "checkpoint_selection": protocol["checkpoint_selection"], "threshold_selection": protocol["threshold_selection"],
        "seed_schedule": schedule, "source_study": bundle["classical_reference"]["canonical_study"],
    })
    rows, differences = list(baselines.values()), []
    try:
        save_data_manifests(output, raw, read_json(source / "clients.json")["schedule"])
        if sha256_file(output / "observation_splits.csv") != files["source/observation_splits.csv"]["sha256"]:
            raise ValueError("The reconstructed MIT-BIH split or client assignments differ from the archive.")
        audit_imbalance(output, beats, schedule, config)
        write_csv(output / "comparison.csv", rows)
        for weight in weights:
            for method, trial in configurations.items():
                case = output / f"weight-{weight}" / method
                print(f"{method} | seed {seed} | positive weight {weight:g}", flush=True)
                _, history = train_case(case, trial, beats, schedule if method in FEDERATED else [], device,
                                        positive_weight=weight)
                result = case_score(case, trial, weight, "weighted_bce")
                baseline = baselines[method]
                if any(result[field] != baseline[field] for field in RESOURCE_FIELDS if field != "training_seconds"):
                    raise ValueError(f"The training exposure differs from the saved control at {case}.")
                rows.append(result)
                curves.extend({"method": method, "positive_weight": weight, **row} for row in history)
                differences.append({"seed": seed, "method": method, "positive_weight": weight,
                                    "baseline_ap": baseline["average_precision"], "weighted_ap": result["average_precision"],
                                    **{f"delta_{name}": result[name] - baseline[name]
                                       if result[name] is not None and baseline[name] is not None else None
                                       for name in VALIDATION_METRICS}})
                write_csv(output / "comparison.csv", rows)
                write_csv(output / "paired_differences.csv", differences)
                print(f"  Δ validation AP {differences[-1]['delta_average_precision']:+.4f}", flush=True)
        fields = list(dict.fromkeys(key for row in curves for key in row))
        write_csv(output / "learning_curves.csv", ({key: row.get(key) for key in fields} for row in curves))
        verify_files(frozen)
    except (Exception, KeyboardInterrupt) as error:
        write_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
    write_json(output / "reference_audit.json", {"state": "verified_after_training", "files_checked": len(frozen)})
    write_json(output / "status.json", {"state": "completed"})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True, help="Completed half-angle standard-BCE study.")
    parser.add_argument("--portable-reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--positive-weights", type=float, nargs="+", default=(2.0, 4.0))
    parser.add_argument("--methods", choices=VQNN_METHODS, nargs="+", default=DEFAULT_METHODS)
    args = parser.parse_args()
    try:
        output = run_study(args.reference_run.resolve(), args.portable_reference.resolve(), args.output_dir.resolve(),
                           tuple(args.positive_weights), tuple(args.methods))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Weighted BCE study failed. {error}\n")
    print(f"Weighted BCE comparison saved to {output / 'comparison.csv'}.")


if __name__ == "__main__":
    main()
