"""Fit and apply a shared QBNN-inspired compact ECG input representation."""

import numpy as np
from sklearn.metrics import mutual_info_score

from .config import VQNN_PROFILES


def fit_angles(training: np.ndarray, labels: np.ndarray, names: list[str], profile: str) -> dict:
    """Rank a frozen feature pool using only training beats and labels."""
    qubits, _ = VQNN_PROFILES[profile]
    dimensions = 2 * qubits
    usable = np.flatnonzero(training.astype(np.float64).var(axis=0) > 1e-12)
    if len(usable) < dimensions:
        raise ValueError(f"{profile} needs {dimensions} varying input features, found {len(usable)}.")
    data = np.asarray(training[:, usable], dtype=np.float64)
    low, center, high = np.quantile(data, (0.25, 0.5, 0.75), axis=0)
    scale = np.where(high > low, high - low, 1.0)
    scaled = (data - center) / scale
    negative, positive = scaled[labels == 0], scaled[labels == 1]
    if not len(negative) or not len(positive) or len(data) <= 2:
        raise ValueError("Training feature ranking needs both ECG labels and at least three beats.")
    # Two-class ANOVA F-statistic with a finite denominator for perfectly separated features.
    difference = positive.mean(axis=0) - negative.mean(axis=0)
    within = len(negative) * negative.var(axis=0) + len(positive) * positive.var(axis=0)
    between = (len(negative) * len(positive) / len(data)) * difference ** 2
    anova = between * (len(data) - 2) / np.maximum(within, 1e-12)
    mi = np.array([
        mutual_info_score(labels, np.searchsorted(np.unique(np.quantile(col, np.arange(1, 8) / 8)), col))
        for col in scaled.T
    ])
    criteria = np.stack((mi, anova, scaled.var(axis=0)))
    span = np.ptp(criteria, axis=1, keepdims=True)
    normalized = np.divide(criteria - criteria.min(axis=1, keepdims=True), span,
                           out=np.zeros_like(criteria), where=span > 0)
    relevance = np.array((0.5, 0.3, 0.2)) @ normalized
    chosen = sorted(range(len(usable)), key=lambda j: (-relevance[j], -mi[j], names[usable[j]]))[:dimensions]
    positions = usable[chosen].tolist()
    return {
        "profile": profile, "fitted_on_split": "train", "fitted_observations": len(training),
        "source_feature_names": list(names), "selected_columns": positions,
        "feature_names": [names[column] for column in positions],
        "center": center[chosen].tolist(), "scale": scale[chosen].tolist(),
        "ranking_criteria": ["binned_mutual_information", "anova_f", "robust_scaled_variance"],
        "ranking_weights": [0.5, 0.3, 0.2], "ranking_scores": relevance[chosen].tolist(),
        "angle_mapping": "pi_times_tanh",
    }


def apply_angles(features: np.ndarray, names: list[str], settings: dict, profile: str) -> np.ndarray:
    qubits, _ = VQNN_PROFILES[profile]
    columns = settings["selected_columns"]
    scale = np.asarray(settings["scale"], dtype=np.float64)
    center = np.asarray(settings["center"], dtype=np.float64)
    if (settings["profile"] != profile or settings["fitted_on_split"] != "train"
            or settings["source_feature_names"] != list(names) or len(columns) != 2 * qubits
            or len(set(columns)) != len(columns) or any(not 0 <= col < len(names) for col in columns)
            or center.shape != (len(columns),) or scale.shape != center.shape
            or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("The saved Dense-Angle input transform does not match the feature schema and circuit.")
    values = (np.pi * np.tanh((features[:, columns] - center) / scale)).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite values in the Dense-Angle representation.")
    return values
