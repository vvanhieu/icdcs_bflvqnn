"""Shared binary classification, calibration, and posterior predictive metrics."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class Prediction:
    probability: np.ndarray
    uncertainty: dict[str, np.ndarray] | None = None


def entropy(probability: np.ndarray) -> np.ndarray:
    return -xlogy(probability, probability) - xlogy(1 - probability, 1 - probability)


def balanced_accuracy_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Select a validation cutoff on the QBNN paper's 201-point grid."""
    n_positive = int(labels.sum())
    n_negative = len(labels) - n_positive
    if not n_positive or not n_negative:
        return 0.5
    grid = np.linspace(0, 1, 201)
    order = np.argsort(probabilities)
    below = np.searchsorted(probabilities[order], grid, side="left")
    false_negative = np.r_[0, np.cumsum(labels[order])][below]
    true_negative = below - false_negative
    scores = (1 - false_negative / n_positive + true_negative / n_negative) / 2
    best = np.flatnonzero(scores == scores.max())
    # Prefer the cutoff nearest 0.5 when multiple grid points give the same score.
    return float(grid[best[np.argmin(np.abs(best - 100))]])


def posterior_prediction(draws: Iterable[np.ndarray]) -> Prediction:
    # Welford's online variance keeps memory proportional to observations, independent of draw count.
    count = 0
    for count, draw in enumerate(draws, start=1):
        probabilities = np.asarray(draw, dtype=np.float64)
        if count == 1:
            if probabilities.ndim != 1 or not probabilities.size:
                raise ValueError("Each posterior draw must provide a probability per observation.")
            mean = np.zeros_like(probabilities)
            squared_deviation = np.zeros_like(probabilities)
            aleatoric = np.zeros_like(probabilities)
            conditional_entropy = np.zeros_like(probabilities)
        if probabilities.shape != mean.shape:
            raise ValueError("Posterior draws must cover the same observations.")
        delta = probabilities - mean
        mean += delta / count
        squared_deviation += delta * (probabilities - mean)
        aleatoric += probabilities * (1 - probabilities)
        conditional_entropy += entropy(probabilities)
    if count < 2:
        raise ValueError("Posterior predictions require at least two draws per observation.")
    predictive_entropy = entropy(mean)
    return Prediction(mean, {
        "aleatoric_variance": aleatoric / count,
        "epistemic_variance": squared_deviation / count,
        "predictive_entropy": predictive_entropy,
        "mutual_information": np.maximum(0, predictive_entropy - conditional_entropy / count),
    })


def score(
    labels: np.ndarray, prediction: Prediction, bins: int, threshold: float = 0.5,
) -> tuple[dict, list[dict]]:
    probability = np.asarray(prediction.probability, dtype=np.float64)
    if (not labels.size or probability.shape != labels.shape
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError("Evaluation needs finite probabilities between zero and one for every label.")
    positive = labels == 1
    predicted = probability >= threshold
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    tn = int(np.count_nonzero(~predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    both_classes = recall is not None and specificity is not None
    true_probability = np.where(positive, probability, 1 - probability)

    bin_index = np.minimum((probability * bins).astype(int), bins - 1)
    reliability = []
    for index in range(bins):
        mask = bin_index == index
        count = int(mask.sum())
        mean_probability = float(probability[mask].mean()) if count else None
        positive_rate = float(positive[mask].mean()) if count else None
        reliability.append({
            "lower": index / bins, "upper": (index + 1) / bins, "count": count,
            "mean_probability": mean_probability, "positive_rate": positive_rate,
            "gap": abs(mean_probability - positive_rate) if count else None,
        })
    expected_error = sum(entry["count"] * entry["gap"] for entry in reliability if entry["count"]) / labels.size
    result = {
        "observations": labels.size,
        "positives": tp + fn,
        "threshold": threshold,
        "accuracy": (tp + tn) / labels.size,
        "balanced_accuracy": (recall + specificity) / 2 if both_classes else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "sensitivity": recall,
        "specificity": specificity,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "average_precision": float(average_precision_score(labels, probability)) if both_classes else None,
        "auroc": float(roc_auc_score(labels, probability)) if both_classes else None,
        "negative_log_likelihood": float(-np.log(np.maximum(true_probability, np.finfo(float).eps)).mean()),
        "brier": float(np.square(probability - labels).mean()),
        "ece": expected_error,
        "mce": max(entry["gap"] for entry in reliability if entry["count"]),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    if prediction.uncertainty is not None:
        result.update({f"mean_{name}": float(values.mean()) for name, values in prediction.uncertainty.items()})
    return result, reliability
