"""Measure calibration, uncertainty decomposition and selective classification on saved runs."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .experiment import write_csv
from .operating_point import study_runs
from .study import COHORTS, read_json


UNCERTAINTY_COLUMNS = ("aleatoric_variance", "epistemic_variance", "predictive_entropy", "mutual_information")
COVERAGES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)


def selective_scores(labels: np.ndarray, predictions: np.ndarray, uncertainty: np.ndarray) -> tuple[dict, list[dict]]:
    """Retain the least-uncertain beats, retaining equal scores together."""
    if (not labels.size or predictions.shape != labels.shape or uncertainty.shape != labels.shape
            or not np.isfinite(uncertainty).all()):
        raise ValueError("Selective inference needs a finite uncertainty score and prediction per beat.")
    order = np.argsort(uncertainty, kind="stable")
    ordered_u = uncertainty[order]
    counts = np.r_[np.flatnonzero(ordered_u[:-1] != ordered_u[1:]) + 1, len(order)]
    coverage = counts / len(order)
    is_error = labels != predictions
    risk = np.cumsum(is_error[order])[counts - 1] / counts
    positives = np.cumsum(labels[order])[counts - 1]
    tp = np.cumsum((predictions & (labels == 1))[order])[counts - 1]
    tn = np.cumsum((~predictions & (labels == 0))[order])[counts - 1]
    both = is_error.any() and not is_error.all()
    metrics = {
        "error_prevalence": float(is_error.mean()),
        "error_auroc": float(roc_auc_score(is_error, uncertainty)) if both else None,
        "error_average_precision": float(average_precision_score(is_error, uncertainty)) if both else None,
        "aurc": float(np.dot(risk, np.diff(coverage, prepend=0))),
    }
    rows = []
    for target in COVERAGES:
        index = int(np.searchsorted(coverage, target))
        negatives = counts[index] - positives[index]
        rows.append({
            "target_coverage": target, "coverage": float(coverage[index]), "retained": int(counts[index]),
            "risk": float(risk[index]), "accuracy": float(1 - risk[index]),
            "sensitivity": float(tp[index] / positives[index]) if positives[index] else None,
            "specificity": float(tn[index] / negatives) if negatives else None,
        })
    return metrics, rows


def analyze_predictions(method_dir: Path, split: str) -> tuple[dict, list[dict], list[dict]]:
    metrics = read_json(method_dir / "metrics.json")[split]
    columns = ("label", "positive_probability", *UNCERTAINTY_COLUMNS)
    with (method_dir / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        values = np.array([tuple(float(row[key]) for key in columns) for row in csv.DictReader(stream)])
    if (not len(values) or len(values) != metrics["observations"] or not np.isfinite(values).all()
            or not np.isin(values[:, 0], (0, 1)).all() or int(values[:, 0].sum()) != metrics["positives"]
            or not ((0 <= values[:, 1]) & (values[:, 1] <= 1)).all()):
        raise ValueError(f"The prediction rows disagree with the saved metrics at {method_dir}.")
    labels, probability, aleatoric, epistemic, _, _ = values.T
    decomposition_error = float(np.max(np.abs(aleatoric + epistemic - probability * (1 - probability))))
    if decomposition_error > 1e-10:
        raise ValueError(f"The binary variance decomposition failed at {method_dir}.")
    summary = {key: metrics[key] for key in ("observations", "positives", "threshold", "negative_log_likelihood", "brier", "ece", "mce")}
    summary.update({f"mean_{key}": float(values[:, number].mean()) for number, key in enumerate(columns[2:], 2)})
    summary["max_variance_identity_error"] = decomposition_error
    ranking, coverage = [], []
    predictions = probability >= metrics["threshold"]
    for name, scores in [("predictive_variance", aleatoric + epistemic), *zip(UNCERTAINTY_COLUMNS, values[:, 2:].T)]:
        details, points = selective_scores(labels.astype(int), predictions, scores)
        ranking.append({"uncertainty": name, **details})
        coverage.extend({"uncertainty": name, **point} for point in points)
    return summary, ranking, coverage


def evaluate(study_dir: Path) -> Path:
    calibration, ranking, coverage = [], [], []
    for seed, saved in sorted(study_runs(study_dir, "baseline").items()):
        for cohort in COHORTS:
            folder, split = (saved.run_dir, "test") if cohort == "mitdb" else (saved.external_dir / cohort, "external")
            summary, scores, curve = analyze_predictions(folder / "feduab", split)
            context = {"seed": seed, "dataset": cohort}
            calibration.append({**context, **summary})
            ranking.extend({**context, **row} for row in scores)
            coverage.extend({**context, **row} for row in curve)
    output = study_dir / "uncertainty"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        for name, rows in (("calibration.csv", calibration), ("error_detection.csv", ranking), ("risk_coverage.csv", coverage)):
            write_csv(staging / name, rows)
        for path in staging.iterdir():
            path.replace(output / path.name)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        output = evaluate(args.study_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Uncertainty evaluation failed. {error}\n")
    print(f"Uncertainty reports saved to {output}")


if __name__ == "__main__":
    main()
