"""Write the diagnostic summary and export the completed figures."""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .study import read_json
from .vqnn_verify import read_rows


def read_if_present(path: Path) -> list[dict]:
    return read_rows(path) if path.is_file() else []


def groups(rows: list[dict], *keys: str) -> dict:
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def series(rows: list[dict], column: str) -> list[float]:
    return [float(row[column]) if row.get(column) else np.nan for row in rows]


def figures(output: Path, scores: list[dict], resources: list[dict]) -> None:
    folder = output / "figures"
    profile = read_json(output / "config.json")["profile"].upper()

    def export(fig, filename):
        folder.mkdir(exist_ok=True)
        for extension in ("png", "pdf"):
            fig.savefig(folder / f"{filename}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    for filename, title, unit in (
        ("centralized_learning_curve", "Centralized MIT-BIH validation", "Epoch"),
        ("centralized_bayesian_curve", f"Centralized Gaussian {profile}", "Epoch"),
        ("federated_validation_curve", "Federated MIT-BIH validation", "Round"),
        ("matched_federated_learning_curve", "Full-participation FedAvg", "Pass through training data"),
    ):
        rows = read_if_present(output / f"{filename}.csv")
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
        for (condition, method), data in groups(rows, "condition", "method").items():
            ax.plot(series(data, "step"), series(data, "validation_average_precision"), marker="o",
                    label=f"{method} · {condition}")
        prevalence = read_json(output / "splits.json")["validation"]
        ax.axhline(prevalence["positives"] / prevalence["observations"], color="0.45", ls="--", label="Constant score")
        ax.set(title=title, xlabel=unit, ylabel="Validation AP")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=7, frameon=False, loc="best")
        export(fig, filename)

    central = read_if_present(output / "centralized_learning_curve.csv")
    if central:
        config = read_json(output / "selected_central_config.json")
        selected = config["condition"]
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5), sharey=True, layout="constrained")
        for ax, method in zip(axes, ("mlp", "vqnn"), strict=True):
            for (condition, _), data in groups([row for row in central if row["method"] == method], "condition", "method").items():
                if condition in ("reference", "selected", selected):
                    ax.plot(series(data, "step"), series(data, "training_average_precision"),
                            ls="--", marker="o", label=f"{condition} train")
                    ax.plot(series(data, "step"), series(data, "validation_average_precision"),
                            marker="o", label=f"{condition} validation")
            ax.set(title=method, xlabel="Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(frameon=False, fontsize=7)
        axes[0].set_ylabel("Average precision")
        export(fig, "training_and_validation_ap")

    angles = read_if_present(output / "feature_angle_distribution.csv")
    if angles:
        fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.6), sharex=True, sharey=True, layout="constrained")
        names = {"pi_times_tanh": "π tanh(x)", "half_pi_times_tanh": "(π/2) tanh(x)", "clipped_linear": "Clipped linear"}
        for ax, ((mapping,), data) in zip(axes, groups(angles, "mapping").items(), strict=True):
            for (split,), rows in groups(data, "split").items():
                median = np.array(series(rows, "median"))
                bounds = [median - series(rows, "q25"), series(rows, "q75") - median]
                offset = -0.11 if split == "train" else 0.11
                ax.errorbar(median, np.arange(len(rows)) + offset, xerr=bounds, fmt="o", ms=3, capsize=2, label=split)
            ax.set_yticks(np.arange(len(rows)), [row["feature"] for row in rows])
            ax.set(title=names[mapping], xlabel="Angle (radians)", xlim=(-np.pi, np.pi))
        axes[0].invert_yaxis()
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2, title="Median and interquartile range", frameon=False)
        export(fig, "feature_angle_distributions")

    quantum = [row for row in scores if row["method"] == "vqnn"]
    if quantum:
        chosen = max(quantum, key=lambda row: float(row["validation_average_precision"]))
        trace = read_rows(output / chosen["checkpoint"] / "batch_trace.csv")
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), layout="constrained")
        for ax, statistic in zip(axes, ("gradient", "update"), strict=True):
            for group in ("rotation", "coupling", "readout"):
                ax.plot(series(trace, f"{group}_{statistic}_norm"), label=group)
            ax.set(xlabel="Sampled optimizer update", ylabel=f"{statistic.capitalize()} L2 norm", yscale="log")
        axes[1].legend(frameon=False)
        export(fig, "gradient_and_parameter_update_norms")
        fig, ax = plt.subplots(figsize=(6.1, 3.6), layout="constrained")
        predictions = read_rows(output / chosen["checkpoint"] / "predictions.csv")
        for label, name in (("0", "Normal"), ("1", "Abnormal")):
            probabilities = [float(row["positive_probability"]) for row in predictions if row["label"] == label]
            if probabilities:
                ax.hist(probabilities, bins=np.linspace(0, 1, 41), density=True, histtype="step", lw=1.5, label=name)
        ax.set(xlabel="Predicted abnormal-beat probability", ylabel="Density", title="Selected VQNN on MIT-BIH validation")
        ax.legend(frameon=False)
        export(fig, "validation_probability_distributions")

    gaussian = [row for row in scores if row["method"] == "gaussian_vqnn"]
    if gaussian:
        chosen = max(gaussian, key=lambda row: float(row["validation_average_precision"]))
        trace = read_rows(output / chosen["checkpoint"] / "batch_trace.csv")
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
        axes[0].plot(series(trace, "posterior_mean_norm"))
        axes[0].set(xlabel="Sampled optimizer update", ylabel="Posterior mean L2 norm")
        for stat in ("mean", "median", "max"):
            axes[1].plot(series(trace, f"posterior_scale_{stat}"), label=stat)
        axes[1].set(xlabel="Sampled optimizer update", ylabel="Posterior standard deviation")
        axes[1].legend(frameon=False)
        export(fig, "gaussian_posterior_training")

    sweep = read_if_present(output / "centralized_bayesian_posterior_sweep.csv")
    if sweep:
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
        for key in ("aleatoric_variance", "epistemic_variance"):
            axes[0].plot(series(sweep, "draws"), series(sweep, f"mean_{key}"), marker="o", label=key.replace("_", " "))
        axes[0].set(xlabel="Posterior draws", ylabel="Mean predictive variance")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].plot(series(sweep, "draws"), series(sweep, "mean_mutual_information"), marker="o")
        axes[1].set(xlabel="Posterior draws", ylabel="Mean mutual information (nats)")
        export(fig, "centralized_bayesian_uncertainty")

    equivalence = output / "one_client_equivalence.json"
    if equivalence.exists():
        cases = read_json(equivalence)
        fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
        x = np.arange(len(cases))
        for key, offset, label in (("local_validation_ap", -0.17, "Local"), ("global_validation_ap", 0.17, "After aggregation")):
            ax.bar(x + offset, [item[key] if item[key] is not None else np.nan for item in cases.values()],
                   width=0.3, label=label)
        ax.set_xticks(x, list(cases))
        ax.set(ylabel="Validation AP on the common probe")
        ax.legend(frameon=False)
        export(fig, "one_client_equivalence")

    two = read_if_present(output / "two_client_comparison.csv")
    if two:
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True, layout="constrained")
        for ax, ((method,), rows) in zip(axes, groups(two, "method").items(), strict=True):
            for (client,), local in groups(rows, "client").items():
                ax.scatter(series(local, "round"), series(local, "validation_average_precision"), label=f"Client {client}")
            rounds = [local[0] for local in groups(rows, "round").values()]
            ax.plot(series(rounds, "round"), series(rounds, "global_validation_probe_ap_after"),
                    color="0.2", marker="x", label="After aggregation")
            ax.set(title=method, xlabel="Round")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(frameon=False, fontsize=7)
        axes[0].set_ylabel("Validation AP on the common probe")
        export(fig, "two_client_learning")

    if resources:
        fig, axes = plt.subplots(1, 2, figsize=(8.3, max(3.5, len(resources) * 0.20)), sharey=True, layout="constrained")
        labels = [f"{row['method']} · {row['condition']}" for row in resources]
        for ax, key, xlabel in ((axes[0], "wall_seconds", "Wall time (seconds)"),
                                (axes[1], "optimizer_steps", "Optimizer steps")):
            ax.barh(np.arange(len(labels)), series(resources, key))
            ax.set_yticks(np.arange(len(labels)), labels, fontsize=7)
            ax.set_xlabel(xlabel)
        axes[0].invert_yaxis()
        export(fig, "training_resources")


def report(output: Path) -> None:
    scores = read_if_present(output / "scores.csv")
    resources = read_if_present(output / "resource_usage.csv")
    lines = [
        "# Gaussian FedUAB-VQNN diagnostics", "",
        "All model selection in this run uses the training and validation partitions. Quantum circuit checks use ideal statevectors.",
        "",
    ]
    checks = read_json(output / "circuit_verification.json")
    lines.extend(f"- {row['profile']} maximum statevector error {row['maximum_statevector_error']:.3g}."
                 for row in checks)
    if scores:
        lines.extend(("", "| Condition | Method | Best step | Train AP | Validation AP | Validation NLL | Validation Brier |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"))
        for row in scores:
            values = [float(row[key]) for key in ("training_average_precision", "validation_average_precision",
                                                 "validation_negative_log_likelihood", "validation_brier")]
            lines.append(f"| {row['condition']} | {row['method']} | {row['best_step']} | "
                         + " | ".join(f"{value:.4f}" for value in values) + " |")
    lines.extend(("", "The scores describe the recorded seed and split. See scores.csv for calibration and AUROC, "
                  "and resource_usage.csv for computation and simulated payload. "
                  "Hardware measurements, shot noise and external validation are outside this diagnostic.", ""))
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    figures(output, scores, resources)
