"""Audit the saved references and compare three angle maps on MIT-BIH validation."""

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
        baseline = {row["seed"]: row for row in groups[method, ANGLE_MAPPINGS[0]]}
        for metric in REPORT_METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            deltas = []
            if mapping != ANGLE_MAPPINGS[0]:
                for row in group:
                    reference = baseline[row["seed"]][metric]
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
) -> Path:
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
    audit["files_checked"] = len({entry["path"] for entry in frozen})
    output = create_run_directory(output_root)
    print(f"Quantum encoding study directory {output}", flush=True)
    write_json(output / "classical_reference.json", classic)
    write_json(output / "quantum_reference.json", {**quantum, "archived_clients": schedule_refs})
    write_csv(output / "historical_quantum_runs.csv", historical_inventory(source, study_dir, extra_runs))
    write_json(output / "reference_audit.json", {"state": "verified", **audit})
    print(f"Read-only reference audit saved to {output / 'classical_reference.json'}", flush=True)
    if audit_only:
        return output

    cases = [{"seed": seed, "method": method, "mapping": mapping,
              "checkpoint_directory": f"seed-{seed}/{mapping}/{method}", "status": "pending"}
             for seed in seeds for mapping in ANGLE_MAPPINGS for method in VQNN_METHODS]
    write_csv(output / "inventory.csv", cases)
    write_json(output / "status.json", {"state": "running"})
    try:
        execute(output, source, original, seeds, schedule_refs, cases)
        verify_files(frozen)
    except (Exception, KeyboardInterrupt) as error:
        write_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
    write_json(output / "reference_audit.json", {"state": "verified_after_training", **audit})
    write_json(output / "status.json", {"state": "completed"})
    return output


def execute(output: Path, source: Path, original: Config, seeds: tuple[int, ...], schedule_refs: dict, cases: list[dict]) -> None:
    from .vqnn_qiskit import build_circuit

    config = replace(
        original, methods=VQNN_METHODS, device="cpu", vqnn_backend="qiskit_aer", vqnn_reupload=True,
        rounds=FEDERATED_ROUNDS, local_epochs=LOCAL_EPOCHS, central_epochs=CENTRAL_EPOCHS, batch_size=32,
        optimizer="adamw", learning_rate=0.001, weight_decay=0.0001, gradient_clip_norm=1.0,
        train_mc_samples=1, eval_mc_samples=EVALUATION_DRAWS, kl_weight=0.0001, initial_variance=0.01,
        threshold_selection="balanced_accuracy", persist_central_optimizer=False,
    )
    if (original.clients, original.clients_per_round, original.vqnn_reupload) != (10, 5, True):
        raise ValueError("Use the Q6–L4 re-uploading reference with ten clients and five per round.")
    config.validate()
    device = setup_device(config)
    packages = environment(device)
    packages["packages"].update({name: version(name) for name in ("qiskit", "qiskit-aer", "matplotlib")})
    packages["lockfile"] = file_reference(Path(__file__).resolve().parents[1] / "uv.lock")
    write_json(output / "environment.json", packages)
    quantum_circuit = build_circuit(6, 4)
    write_json(output / "protocol.json", {
        "stage": "bounded_encoding_pilot", "dataset": "mitdb", "evaluation_split": "validation",
        "profile": PROFILE, "methods": list(VQNN_METHODS), "mappings": list(ANGLE_MAPPINGS), "seeds": list(seeds),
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

    schedules = {}
    for seed, artifact in schedule_refs.items():
        clients = pinned_json(artifact)
        rounds = clients["schedule"][:FEDERATED_ROUNDS]
        if clients["clients"] != saved_clients["clients"] or len(rounds) != FEDERATED_ROUNDS or any(
            len(round_) != 5 or len(set(round_)) != 5 or not set(round_) <= set(range(10)) for round_ in rounds
        ):
            raise ValueError(f"The archived client schedule for seed {seed} does not cover the pilot.")
        schedules[int(seed)] = rounds
    variants = prepared_angles(raw, PROFILE, output, selected_features=dense_angle)
    if variants[ANGLE_MAPPINGS[0]].transform != saved:
        raise ValueError("The full-angle control does not preserve the archived input transform.")

    rows, curves = [], []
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
        write_csv(output / "per_seed.csv", rows)
        write_csv(output / "learning_curves.csv", curves)
        case["status"] = "completed"
        write_csv(output / "inventory.csv", cases)
    comparison_reports(output, rows)
    from .vqnn_encoding_figures import plot_results

    plot_results(output, rows, curves)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    references = parser.add_mutually_exclusive_group(required=True)
    references.add_argument("--quantum-reference", type=Path, help="Saved full-angle Q6–L4 MIT-BIH run directory.")
    references.add_argument("--portable-reference", type=Path, help="Folder extracted from a vqnn_portable ZIP.")
    parser.add_argument("--study-dir", type=Path, help="Canonical classical study with the archived schedules and checkpoints.")
    parser.add_argument("--classical-report", type=Path, action="append", default=[], help="Existing read-only benchmark report.")
    parser.add_argument("--classical-run", type=Path, action="append", default=[], help="Additional saved run to audit.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Root for a new timestamped quantum study.")
    parser.add_argument("--seeds", type=int, nargs="+", help="The default uses only the quantum reference seed.")
    parser.add_argument("--audit-only", action="store_true", help="Verify and record sources without training.")
    args = parser.parse_args()
    try:
        output = run_study(
            (args.portable_reference or args.quantum_reference).resolve(), args.study_dir.resolve() if args.study_dir else None,
            tuple(path.resolve() for path in args.classical_report), tuple(path.resolve() for path in args.classical_run),
            args.output_dir.resolve(), tuple(args.seeds) if args.seeds else None, args.audit_only,
            portable=args.portable_reference is not None,
        )
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Quantum encoding study failed. {error}\n")
    print(f"Saved quantum study to {output}")
    if not args.audit_only:
        print(f"Validation comparison saved to {output / 'per_seed.csv'}")


if __name__ == "__main__":
    main()
