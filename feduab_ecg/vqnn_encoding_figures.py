"""Plot the quantum encoding comparison on the archived MIT-BIH validation split."""

from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .config import ANGLE_MAPPINGS, VQNN_METHODS
from .study import read_json
from .vqnn_verify import read_rows


METHOD_NAMES = ("Central VQNN", "Central Gaussian VQNN", "FedAvg-VQNN", "FedUAB-VQNN")
MAP_NAMES = ("Full-angle tanh", "Half-angle tanh", "Clipped linear")
COLORS = ("#245c91", "#bd4233", "#157665")
MARKERS = ("o", "s", "D")


def plot_results(output: Path, rows: list[dict], curves: list[dict]) -> None:
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    validation = read_json(output / "splits.json")["validation"]
    prevalence = validation["positives"] / validation["observations"]
    seed = min(row["seed"] for row in rows)
    trained_mappings = {row["mapping"] for row in rows}
    encodings = [style for style in zip(ANGLE_MAPPINGS, MAP_NAMES, COLORS, MARKERS, strict=True)
                 if style[0] in trained_mappings]

    def save(figure, name):
        for extension in ("pdf", "png"):
            figure.savefig(folder / f"{name}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, method, title in zip(axes.flat, VQNN_METHODS, METHOD_NAMES, strict=True):
        for mapping, label, color, marker in encodings:
            selected = [row for row in curves if row["method"] == method and row["mapping"] == mapping]
            steps = sorted({row["step"] for row in selected})
            step_rows = [[row for row in selected if row["step"] == step] for step in steps]
            ax.plot([mean(row["cumulative_training_beat_visits"] for row in group) / 1000 for group in step_rows],
                    [mean(row["validation_average_precision"] for row in group) for group in step_rows],
                    color=color, label=label, marker=marker, lw=1.8,
                    ms=6 if marker == "o" else 4, markerfacecolor="none" if marker == "o" else color,
                    ls="--" if marker == "D" else "-")
        ax.axhline(prevalence, color="0.45", ls="--", lw=1, label="Constant score")
        ax.set_title(title, loc="left", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        ax.grid(axis="y", color="0.91")
    for ax in axes[-1]:
        ax.set_xlabel("Training beat visits (thousands)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    figure.supylabel("Validation average precision")
    figure.suptitle("Q6–L4 encoding comparison on MIT-BIH validation", fontsize=13)
    save(figure, "validation_ap_vs_training_exposure")

    figure, axes = plt.subplots(2, 2, figsize=(7.6, 6.5), sharex=True, sharey=True, layout="constrained")
    for ax, method, title in zip(axes.flat, VQNN_METHODS, METHOD_NAMES, strict=True):
        ax.plot([0, 1], [0, 1], color="0.5", ls="--", lw=1, label="Perfect calibration")
        for mapping, label, color, marker in encodings:
            row = next(row for row in rows if (row["seed"], row["method"], row["mapping"]) == (seed, method, mapping))
            bins = [b for b in read_rows(output / row["checkpoint_directory"] / "calibration_bins.csv") if int(b["count"])]
            ax.plot([float(b["mean_probability"]) for b in bins], [float(b["positive_rate"]) for b in bins],
                    marker=marker, ms=4, color=color, label=label)
        ax.set(title=title, xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.grid(color="0.91")
    for ax in axes[-1]:
        ax.set_xlabel("Mean predicted probability")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    figure.supylabel("Observed abnormal-beat fraction")
    figure.suptitle(f"Reliability at the validation-selected checkpoints, seed {seed}", fontsize=13)
    save(figure, "validation_reliability")

    data = [row for row in read_rows(output / "feature_angle_distribution.csv") if row["split"] == "validation"]
    names = [row["feature"] for row in data if row["mapping"] == encodings[0][0]]
    fractions = np.array([[float(row["near_mapping_limit_fraction"]) for row in data if row["mapping"] == mapping]
                          for mapping, _, _, _ in encodings])
    figure, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    grid = ax.imshow(fractions * 100, vmin=0, cmap="Blues", aspect="auto")
    ax.set_yticks(range(len(encodings)), [label for _, label, _, _ in encodings])
    ax.set_xticks(range(len(names)), names, rotation=38, ha="right", fontsize=8)
    ax.set_title("Validation angles within 1% of the mapping limit", loc="left", fontsize=12)
    figure.colorbar(grid, ax=ax, label="Share of validation angles (%)")
    save(figure, "angle_boundary_fraction")
