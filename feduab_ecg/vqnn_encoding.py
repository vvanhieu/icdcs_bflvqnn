"""Compare quantum angle mappings and training budgets on MIT-BIH validation."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

from .config import ANGLE_MAPPINGS, FEDERATED, VQNN_METHODS, Config
from .data import prepare, sha256_file
from .experiment import create_run_directory, environment, save_data_manifests, setup_device, write_csv, write_json
from .reference import file_reference, pinned_json
from .study import read_json
from .vqnn_diagnostics import prepared_angles
from .vqnn_encoding_trial import METRICS, train_case
from .vqnn_portable import MANIFEST, load_bundle
from .vqnn_reference import archived_schedules, audit_classical, audit_quantum, classical_files, verify_files


PROFILE = "q6-l4"
CENTRAL_EPOCHS = 1
FEDERATED_ROUNDS = 2
LOCAL_EPOCHS = 1
EVALUATION_DRAWS = 4
REPORT_METRICS = ("training_average_precision", "final_validation_average_precision", *(
    f"validation_{metric}" for metric in METRICS
))


def comparison_reports(output: Path, rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["mapping"]].append(row)
    summary, differences = [], []
    for (method, mapping), group in groups.items():
        baseline = {row["seed"]: row for row in groups.get((method, ANGLE_MAPPINGS[0]), [])}
        for metric in REPORT_METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            deltas = []
            if mapping != ANGLE_MAPPINGS[0]:
                for row in group:
                    reference = baseline.get(row["seed"], {}).get(metric)
                    if reference is not None and row[metric] is not None:
                        delta = row[metric] - reference
                        deltas.append(delta)
                        differences.append({"seed": row["seed"], "method": method, "mapping": mapping,
                                            "metric": metric, "full_angle": reference, "trial": row[metric],
                                            "trial_minus_full_angle": delta})
            summary.append({"method": method, "mapping": mapping, "metric": metric, "n_seeds": len(values),
                            "mean": mean(values) if values else None, "sample_sd": stdev(values) if len(values) > 1 else None,
                            "paired_mean_change": mean(deltas) if deltas else None,
                            "paired_sample_sd": stdev(deltas) if len(deltas) > 1 else None})
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_differences.csv", differences)


def encoding_config(original: Config, central_epochs: int, federated_rounds: int, local_epochs: int) -> Config:
    if (original.dataset, original.vqnn_profile, original.clients, original.clients_per_round, original.vqnn_reupload) != (
        "mitdb", PROFILE, 10, 5, True,
    ):
        raise ValueError("Use the MIT-BIH Q6–L4 re-uploading reference with ten clients and five per round.")
    config = replace(
        original, methods=VQNN_METHODS, device="cpu", vqnn_backend="qiskit_aer", vqnn_reupload=True,
        rounds=federated_rounds, local_epochs=local_epochs, central_epochs=central_epochs, batch_size=32,
        optimizer="adamw", learning_rate=0.001, weight_decay=0.0001, gradient_clip_norm=1.0,
        train_mc_samples=1, eval_mc_samples=EVALUATION_DRAWS, kl_weight=0.0001, initial_variance=0.01,
        threshold_selection="balanced_accuracy", persist_central_optimizer=False,
    )
    config.validate()
    return config


def training_schedules(source: Path, config: Config, references: dict) -> tuple[dict, dict]:
    membership = read_json(source / "clients.json")["clients"]
    schedules, budget = {}, {}
    for seed, reference in references.items():
        archive = pinned_json(reference)
        available = len(archive["schedule"])
        if available < config.rounds:
            raise ValueError(f"Archived client schedule for seed {seed} has {available} rounds, "
                             f"but {config.rounds} were requested.")
        rounds = archive["schedule"][:config.rounds]
        if archive["clients"] != membership or any(
            len(round_) != config.clients_per_round or len(set(round_)) != config.clients_per_round
            or any(type(client) is not int or not 0 <= client < config.clients for client in round_)
            for round_ in rounds
        ):
            raise ValueError(f"Archived client schedule for seed {seed} has invalid membership or participation.")
        schedules[int(seed)] = rounds
        budget[seed] = {"archived_rounds": available, "requested_rounds": config.rounds}
    return schedules, budget


def historical_inventory(source: Path, study_dir: Path | None, extras: tuple[Path, ...]) -> list[dict]:
    roots = [source, *extras]
    if study_dir is not None:
        roots.append(study_dir / "vqnn")
    paths = {path.parent for root in roots for path in root.rglob("config.json")}
    entries = []
    for folder in sorted(paths):
        if not (folder / "status.json").is_file() or not (folder / "circuit.json").is_file():
            continue
        config = Config.load(folder / "config.json")
        status = read_json(folder / "status.json")
        for method in config.methods:
            if method in VQNN_METHODS:
                entries.append({
                    "training_run": str(folder), "method": method, "seed": config.seed, "status": status["state"],
                    "evaluation_split": status.get("evaluation_split", "test"), "profile": config.vqnn_profile,
                    "backend": config.vqnn_backend, "mapping": config.vqnn_angle_mapping, "rounds": config.rounds,
                    "central_epochs": config.central_epochs, "local_epochs": config.local_epochs,
                    "training_draws": config.train_mc_samples, "evaluation_draws": config.eval_mc_samples,
                    "checkpoint_available": (folder / method / "model.pt").is_file(),
                })
    return entries


def run_study(
    source: Path, study_dir: Path | None, reports: tuple[Path, ...], extra_runs: tuple[Path, ...],
    output_root: Path, seeds: tuple[int, ...] | None, audit_only: bool, *, portable: bool = False,
    central_epochs: int = CENTRAL_EPOCHS, federated_rounds: int = FEDERATED_ROUNDS, local_epochs: int = LOCAL_EPOCHS,
    mappings: tuple[str, ...] = ANGLE_MAPPINGS, methods: tuple[str, ...] = VQNN_METHODS,
) -> Path:
    if not mappings or len(set(mappings)) != len(mappings) or set(mappings) - set(ANGLE_MAPPINGS):
        raise ValueError("Choose distinct supported angle mappings.")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(VQNN_METHODS):
        raise ValueError("Choose distinct quantum methods.")
    if portable:
        if study_dir is not None or reports or extra_runs:
            raise ValueError("Use the extracted portable reference as the sole archive input.")
        if output_root.is_relative_to(source):
            raise ValueError("Choose an output directory outside the extracted portable reference.")
        bundle, files = load_bundle(source)
        classic, quantum = bundle["classical_reference"], bundle["quantum_reference"]
        data_dir = source / "mitdb"
        source = source / "source"
        original = replace(Config.load(source / "config.json"), data_dir=str(data_dir))
        seeds = seeds if seeds is not None else (original.seed,)
        available = classic["canonical_reference"]["training_seeds"]
        if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(available):
            raise ValueError(f"Choose distinct training seeds from the copied archive {available}.")
        schedule_refs = {str(seed): files[f"schedules/{seed}.json"] for seed in seeds}
        frozen = list(files.values())
        audit = {"classical_scope": "transferred_reference", "portable_reference": files[MANIFEST],
                 "original_files_verified_at_export": bundle["original_files_verified"]}
    else:
        if study_dir is None and not reports:
            raise ValueError("Supply --study-dir or an available saved classical benchmark via --classical-report.")
        quantum = audit_quantum(source)
        classic = audit_classical(source, study_dir, reports, extra_runs)
        if any(output_root.is_relative_to(Path(path)) for path in classic["protected_directories"]):
            raise ValueError("Choose a quantum output directory outside archived training and evaluation runs.")
        if study_dir is not None and output_root.is_relative_to(study_dir) and not output_root.is_relative_to(study_dir / "vqnn"):
            raise ValueError("Place quantum outputs under the study's vqnn directory or outside the study.")

        original = Config.load(source / "config.json")
        seeds = seeds if seeds is not None else (original.seed,)
        schedule_refs = archived_schedules(source, classic, original, seeds)
        frozen = classical_files(classic) + quantum["files"] + list(schedule_refs.values())
        audit = {"classical_scope": classic["scope"]}

    verify_files(frozen)
    config = replace(encoding_config(original, central_epochs, federated_rounds, local_epochs), methods=methods)
    schedules, budget = training_schedules(source, config, schedule_refs)
    audit["files_checked"] = len({entry["path"] for entry in frozen})
    audit["schedule_rounds"] = budget
    output = create_run_directory(output_root)
    print(f"Quantum encoding study directory {output}", flush=True)
    write_json(output / "classical_reference.json", classic)
    write_json(output / "quantum_reference.json", {**quantum, "archived_clients": schedule_refs})
    write_csv(output / "historical_quantum_runs.csv", historical_inventory(source, study_dir, extra_runs))
    write_json(output / "reference_audit.json", {"state": "verified", **audit})
    print(f"Read-only reference audit saved to {output / 'classical_reference.json'}", flush=True)
    for seed, entry in budget.items():
        print(f"Seed {seed} archived schedule covers {entry['requested_rounds']} of {entry['archived_rounds']} rounds.",
              flush=True)
    if audit_only:
        return output

    cases = [{"seed": seed, "method": method, "mapping": mapping,
              "checkpoint_directory": f"seed-{seed}/{mapping}/{method}", "status": "pending"}
             for seed in seeds for mapping in mappings for method in methods]
    write_csv(output / "inventory.csv", cases)
    write_json(output / "status.json", {"state": "running"})
    try:
        execute(output, source, original, config, schedules, cases, mappings)
        verify_files(frozen)
    except (Exception, KeyboardInterrupt) as error:
        write_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
    write_json(output / "reference_audit.json", {"state": "verified_after_training", **audit})
    write_json(output / "status.json", {"state": "completed"})
    return output


def execute(output: Path, source: Path, original: Config, config: Config, schedules: dict, cases: list[dict],
            mappings: tuple[str, ...]) -> None:
    from .vqnn_qiskit import build_circuit

    extended = (config.central_epochs, config.rounds, config.local_epochs) != (
        CENTRAL_EPOCHS, FEDERATED_ROUNDS, LOCAL_EPOCHS,
    )
    device = setup_device(config)
    packages = environment(device)
    packages["packages"].update({name: version(name) for name in ("qiskit", "qiskit-aer", "matplotlib")})
    packages["lockfile"] = file_reference(Path(__file__).resolve().parents[1] / "uv.lock")
    write_json(output / "environment.json", packages)
    quantum_circuit = build_circuit(6, 4)
    write_json(output / "protocol.json", {
        "stage": "extended_encoding_study" if extended else "bounded_encoding_pilot",
        "dataset": "mitdb", "evaluation_split": "validation", "training_loss": "binary_cross_entropy",
        "profile": PROFILE, "methods": list(config.methods), "mappings": list(mappings), "seeds": list(schedules),
        "checkpoint_selection": "highest validation AP, first step on ties",
        "threshold_selection": "balanced accuracy on MIT-BIH validation",
        "rng": {"initialization": "torch.manual_seed(training_seed)",
                "minibatches": "derive_seed(training_seed, step[, client])",
                "posterior_training": "derive_seed(minibatch_seed, 1)",
                "posterior_evaluation": "derive_seed(training_seed, 32)"},
        "circuit": {"backend": "qiskit_aer", "gradients": "torch_autograd", "qubits": 6, "layers": 4,
                    "reupload": True, "trainable_angles": 68, "readouts": 21, "shots": None,
                    "gate_counts": dict(quantum_circuit.circuit.count_ops())},
        "pilot_settings": asdict(config),
    })

    saved = read_json(source / "transform.json")
    dense_angle = saved["dense_angle"]
    transform = {name: value for name, value in saved.items() if name != "dense_angle"}
    raw = prepare(replace(original, vqnn_profile=None), transform)
    if raw.manifest["inventory"] != read_json(source / "dataset.json")["inventory"]:
        raise ValueError("The MIT-BIH recording fingerprints differ from the archived quantum reference.")
    if dense_angle["fitted_observations"] != len(raw.splits["train"]):
        raise ValueError("The fitted angles refer to a different training split.")
    saved_clients = read_json(source / "clients.json")
    save_data_manifests(output, raw, saved_clients["schedule"])
    if (sha256_file(output / "observation_splits.csv") != sha256_file(source / "observation_splits.csv")
            or read_json(output / "clients.json") != saved_clients):
        raise ValueError("The reconstructed MIT-BIH split or client membership differs from the archive.")

    variants = prepared_angles(raw, PROFILE, output, selected_features=dense_angle)
    if variants[ANGLE_MAPPINGS[0]].transform != saved:
        raise ValueError("The full-angle control does not preserve the archived input transform.")

    rows, curves, budget_changes = [], [], []
    for case in cases:
        seed, method, mapping = (case[key] for key in ("seed", "method", "mapping"))
        trial = replace(config, seed=seed, methods=(method,), vqnn_angle_mapping=mapping)
        schedule = schedules[seed] if method in FEDERATED else []
        case["status"] = "running"
        write_csv(output / "inventory.csv", cases)
        print(f"{mapping} | {method} | seed {seed}", flush=True)
        try:
            result, history = train_case(output / case["checkpoint_directory"], trial, variants[mapping], schedule, device)
        except (Exception, KeyboardInterrupt):
            case["status"] = "failed"
            write_csv(output / "inventory.csv", cases)
            raise
        rows.append({**result, "checkpoint_directory": case["checkpoint_directory"]})
        curves.extend({"seed": seed, "method": method, "mapping": mapping, **row} for row in history)
        if extended and (method not in FEDERATED or config.local_epochs == LOCAL_EPOCHS):
            prefix = history[:FEDERATED_ROUNDS if method in FEDERATED else CENTRAL_EPOCHS]
            prefix_ap = max(row["validation_average_precision"] for row in prefix)
            budget_changes.append({"seed": seed, "method": method, "mapping": mapping,
                                   "step_unit": result["step_unit"], "prefix_steps": len(prefix),
                                   "prefix_best_validation_ap": prefix_ap, "best_step": result["best_step"],
                                   "best_validation_ap": result["validation_average_precision"],
                                   "final_step": result["final_step"],
                                   "final_validation_ap": result["final_validation_average_precision"],
                                   "best_ap_change_vs_prefix": result["validation_average_precision"] - prefix_ap,
                                   "final_ap_change_vs_prefix": result["final_validation_average_precision"] - prefix_ap})
        write_csv(output / "per_seed.csv", rows)
        write_csv(output / "learning_curves.csv", curves)
        write_csv(output / "budget_comparison.csv", budget_changes)
        case["status"] = "completed"
        write_csv(output / "inventory.csv", cases)
    comparison_reports(output, rows)
    if config.methods == VQNN_METHODS:
        from .vqnn_encoding_figures import plot_results

        plot_results(output, rows, curves)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    references = parser.add_mutually_exclusive_group(required=True)
    references.add_argument("--quantum-reference", type=Path, help="Saved full-angle Q6–L4 MIT-BIH run directory.")
    references.add_argument("--portable-reference", type=Path, help="Folder exported by vqnn_portable.")
    parser.add_argument("--study-dir", type=Path, help="Canonical classical study with the archived schedules and checkpoints.")
    parser.add_argument("--classical-report", type=Path, action="append", default=[], help="Existing read-only benchmark report.")
    parser.add_argument("--classical-run", type=Path, action="append", default=[], help="Additional saved run to audit.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Root for a new timestamped quantum study.")
    parser.add_argument("--seeds", type=int, nargs="+", help="The default uses only the quantum reference seed.")
    parser.add_argument("--angle-mapping", choices=ANGLE_MAPPINGS, help="Train one mapping. The default runs all three.")
    parser.add_argument("--central-epochs", type=int, default=CENTRAL_EPOCHS)
    parser.add_argument("--federated-rounds", type=int, default=FEDERATED_ROUNDS)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--audit-only", action="store_true", help="Verify and record sources without training.")
    args = parser.parse_args()
    try:
        output = run_study(
            (args.portable_reference or args.quantum_reference).resolve(), args.study_dir.resolve() if args.study_dir else None,
            tuple(path.resolve() for path in args.classical_report), tuple(path.resolve() for path in args.classical_run),
            args.output_dir.resolve(), tuple(args.seeds) if args.seeds else None, args.audit_only,
            portable=args.portable_reference is not None,
            central_epochs=args.central_epochs, federated_rounds=args.federated_rounds, local_epochs=args.local_epochs,
            mappings=(args.angle_mapping,) if args.angle_mapping else ANGLE_MAPPINGS,
        )
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Quantum encoding study failed. {error}\n")
    print(f"Saved quantum study to {output}")
    if not args.audit_only:
        print(f"Validation comparison saved to {output / 'per_seed.csv'}")


if __name__ == "__main__":
    main()
