"""Compare local KL weights under a saved Gaussian FedUAB-VQNN protocol."""

import argparse
from dataclasses import replace
from math import isclose, isfinite
from pathlib import Path

from .config import Config
from .experiment import COMPARISON_METRICS, create_run_directory, run, write_csv, write_json
from .reference import file_reference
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True, help="Compare this prefix of the saved schedule.")
    parser.add_argument("--kl-weights", nargs="+", type=float, required=True)
    args = parser.parse_args()
    try:
        output = compare_kl(args.reference_run.resolve(), args.rounds, tuple(args.kl_weights))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"VQNN KL study failed. {error}\n")
    print(f"KL comparison saved to {output / 'comparison.csv'}")


if __name__ == "__main__":
    main()
