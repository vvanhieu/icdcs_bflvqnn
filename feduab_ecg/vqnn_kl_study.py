"""Compare local KL weights under a saved Gaussian FedUAB-VQNN protocol."""

import argparse
from dataclasses import replace
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

from .config import Config
from .data import sha256_file
from .experiment import COMPARISON_METRICS, create_run_directory, run, write_csv, write_json
from .reference import capture, file_reference, pinned_json
from .study import read_json
from .vqnn_verify import read_rows


METHOD = "feduab_vqnn"


def scores(run_dir: Path, kl_weight: float, rounds: int, condition: str) -> tuple[dict, list[dict]]:
    found = read_json(run_dir / METHOD / "metrics.json")
    history = read_rows(run_dir / METHOD / "history.csv")[:rounds]
    if [int(row["step"]) for row in history] != list(range(1, rounds + 1)):
        raise ValueError(f"The validation history does not cover all {rounds} rounds in {run_dir}.")
    selected = max(history, key=lambda row: float(row["validation_average_precision"]))
    best_step = int(selected["step"])
    if found["best_step"] <= rounds and (
        best_step != found["best_step"] or not isclose(
            float(selected["validation_average_precision"]), found["validation"]["average_precision"],
            rel_tol=0, abs_tol=1e-12,
        )
    ):
        raise ValueError(f"The checkpoint metrics and the validation history disagree in {run_dir}.")
    validation = found["validation"] if best_step == found["best_step"] else {}
    result = {
        "condition": condition, "kl_weight": kl_weight, "rounds": rounds,
        "best_step": best_step, "checkpoint_scored": bool(validation),
        "training_run": str(run_dir), "last_round_ap": float(history[-1]["validation_average_precision"]),
        **{key: validation.get(key) for key in (*COMPARISON_METRICS, "accuracy")},
    }
    result.update({
        "average_precision": float(selected["validation_average_precision"]),
        "auroc": float(selected["validation_auroc"]),
        "negative_log_likelihood": float(selected["validation_nll"]),
    })
    curve = []
    for row in history:
        nll, regularizer = float(row["train_nll"]), float(row["train_regularizer"])
        total = nll + regularizer
        curve.append({
            "condition": condition, "kl_weight": kl_weight, "step": row["step"],
            "training_observations": row["training_observations"], "optimizer_steps": row["optimizer_steps"],
            "train_nll": nll, "train_regularizer": regularizer,
            "regularizer_fraction_of_loss": regularizer / total if total > 0 else None,
            "validation_average_precision": row["validation_average_precision"],
            "validation_auroc": row["validation_auroc"], "validation_nll": row["validation_nll"],
        })
    return result, curve


def compare_kl(reference_run: Path, rounds: int, kl_weights: tuple[float, ...]) -> Path:
    status = read_json(reference_run / "status.json")
    if status.get("state") != "completed" or status.get("evaluation_split") != "validation":
        raise ValueError("Use the training directory of a completed validation-only VQNN run.")
    original = Config.load(reference_run / "config.json")
    if original.vqnn_profile is None or METHOD not in original.methods:
        raise ValueError("The reference run must contain Gaussian FedUAB-VQNN.")
    if not 1 <= rounds <= original.rounds:
        raise ValueError(f"Choose a round budget from 1 to {original.rounds} for this reference.")
    if not kl_weights or len(set(kl_weights)) != len(kl_weights) or any(
        not isfinite(weight) or weight < 0 for weight in kl_weights
    ):
        raise ValueError("Choose distinct finite nonnegative KL weights.")
    baseline, curve = scores(reference_run, original.kl_weight, rounds, "reference")
    files = {name: file_reference(reference_run / name) for name in (
        "config.json", "transform.json", "clients.json", "dataset.json", "observation_splits.csv",
        f"{METHOD}/history.csv", f"{METHOD}/metrics.json",
    )}
    reference = {
        "transform": files["transform.json"], "observation_splits": files["observation_splits.csv"],
        "runs": {str(original.seed): {"clients": files["clients.json"]}},
        "datasets": {"mitdb": {"manifest": files["dataset.json"]}},
    }
    output = create_run_directory(reference_run / "kl-study")
    write_json(output / "protocol.json", {
        "reference_run": str(reference_run), "reference_files": files,
        "evaluation_split": "validation", "seed": original.seed, "rounds": rounds,
        "angle_mapping": original.vqnn_angle_mapping, "local_epochs": original.local_epochs,
        "training_draws": original.train_mc_samples, "evaluation_draws": original.eval_mc_samples,
        "reference_kl_weight": original.kl_weight, "trial_kl_weights": list(kl_weights),
    })
    budget = f"{rounds} {'round' if rounds == 1 else 'rounds'}"
    print(f"KL comparison directory {output}", flush=True)
    print(f"Saved reference weight {original.kl_weight:g}, best AP {baseline['average_precision']:.4f} "
          f"over {budget}", flush=True)
    baseline["ap_change"] = 0.0
    rows = [baseline]
    write_csv(output / "comparison.csv", rows)
    write_csv(output / "validation_curve.csv", curve)
    for weight in kl_weights:
        print(f"Training {budget} with KL weight {weight:g}", flush=True)
        config = replace(original, methods=(METHOD,), rounds=rounds, kl_weight=weight)
        trained = run(config, output / f"kl-{weight}", reference=reference, evaluation_split="validation")
        result, history = scores(trained, weight, rounds, "trial")
        result["ap_change"] = result["average_precision"] - baseline["average_precision"]
        rows.append(result)
        curve.extend(history)
        write_csv(output / "comparison.csv", rows)
        write_csv(output / "validation_curve.csv", curve)
        print(f"KL {weight:g} | best round {result['best_step']} | AP {result['average_precision']:.4f} "
              f"| change {result['ap_change']:+.4f} | NLL {result['negative_log_likelihood']:.4f} "
              f"| Brier {result['brier']:.4f}", flush=True)
    return output


def load_selection(selection: Path) -> tuple[dict, Config, list[dict], list[dict]]:
    protocol = read_json(selection / "protocol.json")
    rounds = protocol["rounds"]
    files = protocol["reference_files"]
    for artifact in files.values():
        if sha256_file(Path(artifact["path"])) != artifact["sha256"]:
            raise ValueError(f"A selection reference file changed at {artifact['path']}.")
    reference_run = Path(protocol["reference_run"])
    original = Config.load(Path(files["config.json"]["path"]))
    previous_reference, reference_curve = scores(reference_run, original.kl_weight, rounds, "reference")

    candidates = [row for row in read_rows(selection / "comparison.csv") if row["condition"] == "trial"]
    if sorted(float(row["kl_weight"]) for row in candidates) != sorted(protocol["trial_kl_weights"]):
        raise ValueError("Complete the source KL trials before confirming the selected setting.")
    selected = max(candidates, key=lambda row: float(row["average_precision"]))
    weight = float(selected["kl_weight"])
    selected_run = Path(selected["training_run"])
    base = replace(original, methods=(METHOD,), rounds=rounds)
    if read_json(selected_run / "status.json") != {"state": "completed", "evaluation_split": "validation"}:
        raise ValueError("The selected KL trial must be a completed validation run.")
    if Config.load(selected_run / "config.json") != replace(base, kl_weight=weight):
        raise ValueError("The selected trial configuration differs from the saved comparison.")
    reference_clients = pinned_json(files["clients.json"])
    selected_clients = {**reference_clients, "schedule": reference_clients["schedule"][:rounds]}
    if read_json(selected_run / "clients.json") != selected_clients:
        raise ValueError("The selected trial client schedule differs from the saved reference.")
    for filename in ("observation_splits.csv", "transform.json"):
        if sha256_file(selected_run / filename) != files[filename]["sha256"]:
            raise ValueError(f"The selected trial {filename} differs from the saved reference.")
    previous_trial, trial_curve = scores(selected_run, weight, rounds, "trial")
    if not isclose(previous_trial["average_precision"], float(selected["average_precision"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError("The selected trial AP differs from the saved comparison.")
    return protocol, original, [previous_reference, previous_trial], reference_curve + trial_curve


def confirm_kl(selection: Path, study_dir: Path, seed: int) -> Path:
    protocol, original, pair, history = load_selection(selection)
    rounds, selection_seed = protocol["rounds"], protocol["seed"]
    if seed == selection_seed:
        raise ValueError("Choose a different training seed for confirmation.")
    previous_reference, previous_trial = pair
    weight = previous_trial["kl_weight"]
    files = protocol["reference_files"]
    reference_clients = pinned_json(files["clients.json"])
    base = replace(original, methods=(METHOD,), rounds=rounds)
    archived = capture(study_dir)
    if archived["observation_splits"]["sha256"] != files["observation_splits.csv"]["sha256"]:
        raise ValueError("The archived split and client membership differ from the KL comparison.")
    if str(seed) not in archived["runs"]:
        raise ValueError(f"Training seed {seed} is outside the archived study.")
    clients = archived["runs"][str(seed)]["clients"]
    schedule = pinned_json(clients)
    if schedule["clients"] != reference_clients["clients"] or len(schedule["schedule"]) < rounds:
        raise ValueError("The archived confirmation schedule differs in client membership or available rounds.")
    reference = {
        "transform": files["transform.json"], "observation_splits": files["observation_splits.csv"],
        "runs": {str(seed): {"clients": clients}},
        "datasets": {"mitdb": {"manifest": files["dataset.json"]}},
    }
    output = create_run_directory(selection / "confirmation")
    write_json(output / "protocol.json", {
        "selection": file_reference(selection / "protocol.json"),
        "selection_comparison": file_reference(selection / "comparison.csv"),
        "study_dir": str(study_dir), "confirmation_clients": clients,
        "selection_seed": selection_seed, "confirmation_seed": seed, "rounds": rounds,
        "reference_kl_weight": original.kl_weight, "trial_kl_weight": weight, "evaluation_split": "validation",
    })
    rows = [{"seed": selection_seed, **row} for row in pair]
    curve = [{"seed": selection_seed, **row} for row in history]
    budget = f"{rounds} {'round' if rounds == 1 else 'rounds'}"
    print(f"KL confirmation directory {output}", flush=True)
    for condition, kl_weight in (("reference", original.kl_weight), ("trial", weight)):
        print(f"Training seed {seed} with KL weight {kl_weight:g} for {budget}", flush=True)
        config = replace(base, seed=seed, kl_weight=kl_weight)
        trained = run(config, output / condition, reference=reference, evaluation_split="validation")
        result, history = scores(trained, kl_weight, rounds, condition)
        rows.append({"seed": seed, **result})
        curve.extend({"seed": seed, **row} for row in history)
        write_csv(output / "comparison.csv", rows)
        write_csv(output / "validation_curve.csv", curve)

    current_reference, current_trial = rows[-2:]
    paired = []
    for metric in ("average_precision", "auroc", "negative_log_likelihood", "brier", "ece", "balanced_accuracy"):
        if any(row[metric] is None for row in rows):
            continue
        selection_delta = previous_trial[metric] - previous_reference[metric]
        confirmation_delta = current_trial[metric] - current_reference[metric]
        paired.append({
            "metric": metric, "selection_seed": selection_seed, "confirmation_seed": seed,
            "selection_delta": selection_delta, "confirmation_delta": confirmation_delta,
            "mean_paired_delta": mean((selection_delta, confirmation_delta)),
            "sample_sd": stdev((selection_delta, confirmation_delta)),
        })
    write_csv(output / "paired_seed_differences.csv", paired)
    for row in paired:
        if row["metric"] == "average_precision":
            print(f"AP change | seed {selection_seed} {row['selection_delta']:+.4f} "
                  f"| seed {seed} {row['confirmation_delta']:+.4f}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-run", type=Path, help="Train KL trials against this saved VQNN run.")
    source.add_argument("--confirm-study", type=Path, help="Confirm the best trial from a completed KL study.")
    parser.add_argument("--rounds", type=int, help="Compare this prefix of the saved schedule.")
    parser.add_argument("--kl-weights", nargs="+", type=float)
    parser.add_argument("--study-dir", type=Path, help="Classical study containing the archived confirmation schedule.")
    parser.add_argument("--seed", type=int, help="Training seed for both confirmation arms.")
    args = parser.parse_args()
    if args.confirm_study:
        if args.study_dir is None or args.seed is None:
            parser.error("--confirm-study requires --study-dir and --seed.")
        if args.rounds is not None or args.kl_weights is not None:
            parser.error("--confirm-study takes the round budget and KL weights from the completed comparison.")
    elif args.rounds is None or args.kl_weights is None:
        parser.error("--reference-run requires --rounds and --kl-weights.")
    elif args.study_dir is not None or args.seed is not None:
        parser.error("Use --study-dir and --seed with --confirm-study.")
    try:
        if args.confirm_study:
            output = confirm_kl(args.confirm_study.resolve(), args.study_dir.resolve(), args.seed)
        else:
            output = compare_kl(args.reference_run.resolve(), args.rounds, tuple(args.kl_weights))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"VQNN KL study failed. {error}\n")
    print(f"KL comparison saved to {output / 'comparison.csv'}")
    if args.confirm_study:
        print(f"Paired seed report saved to {output / 'paired_seed_differences.csv'}")


if __name__ == "__main__":
    main()
