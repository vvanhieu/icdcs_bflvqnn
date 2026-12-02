"""Adaptive window scoring and train-fitted ECG feature engineering."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert, savgol_filter
from scipy.stats import rankdata
from sklearn.metrics import mutual_info_score

from .data import FEATURE_NAMES, TIMING_SYMBOLS, beat_positions, filtered_signal, feature_names


CANDIDATES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0)
CRITERIA = ("morphology_similarity", "normalized_mutual_information", "entropy", "snr_proxy", "sequence_stability")
STATISTICS = ("mean", "sd", "min", "max")
FAMILIES = {
    "morphology": ("minimum", "maximum", "rms", "range", "abs_slope", "absolute_area"),
    "frequency": ("power_0_5_to_5_hz", "power_5_to_15_hz", "power_15_to_40_hz", "spectral_centroid_hz", "peak_frequency_hz"),
    "wavelet": ("haar_detail_1_energy", "haar_detail_2_energy", "haar_detail_3_energy", "haar_approximation_energy"),
    "quality": ("smooth_residual_log_ratio", "residual_rms", "zero_crossing_rate"),
    "dependency": ("pearson_signal_envelope", "spearman_signal_envelope", "mi_signal_envelope",
                   "max_abs_lag_correlation", "graph_density", "graph_mean_strength", "graph_max_strength"),
}


def windows(signal: np.ndarray, centers: np.ndarray, seconds: float, rate: int) -> tuple[np.ndarray, np.ndarray]:
    size = round(seconds * rate)
    left = size // 2
    starts = centers - left
    keep = (starts >= 0) & (starts + size <= len(signal))
    segments = signal[starts[keep, None] + np.arange(size)]
    segments -= np.median(segments[:, :left], axis=1, keepdims=True)
    return segments, keep


def row_correlation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    numerator = (x * y).sum(axis=-1)
    denominator = np.sqrt(np.square(x).sum(axis=-1) * np.square(y).sum(axis=-1))
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def amplitude_bins(values: np.ndarray) -> np.ndarray:
    minimum = values.min(axis=-1, keepdims=True)
    span = values.max(axis=-1, keepdims=True) - minimum
    normalized = np.divide(values - minimum, span, out=np.zeros_like(values), where=span > 0)
    return np.minimum((8 * normalized).astype(np.int64), 7)


def discrete_entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(axis=-1)


def row_information(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = amplitude_bins(x), amplitude_bins(y)
    offsets = 64 * np.arange(len(x))[:, None]
    histogram = np.bincount((offsets + 8 * a + b).ravel(), minlength=64 * len(x)).reshape(-1, 8, 8) / x.shape[1]
    hx = discrete_entropy(histogram.sum(axis=2))
    hy = discrete_entropy(histogram.sum(axis=1))
    joint = discrete_entropy(histogram.reshape(-1, 64))
    info = np.maximum(0, hx + hy - joint)
    norm = np.sqrt(hx * hy)
    return info, np.divide(info, norm, out=np.zeros_like(info), where=norm > 0)


def residuals(segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = min(11, segments.shape[1] - (segments.shape[1] % 2 == 0))
    smooth = savgol_filter(segments, length, 2, axis=1)
    residual = segments - smooth
    ratio = np.log1p(np.square(smooth).mean(axis=1) / np.maximum(np.square(residual).mean(axis=1), 1e-12))
    return residual, ratio


def score_windows(signal: np.ndarray, centers: np.ndarray, rate: int) -> np.ndarray:
    scores = np.zeros((len(CANDIDATES), len(CRITERIA)))
    for i, duration in enumerate(CANDIDATES):
        segments, keep = windows(signal, centers, duration, rate)
        if not len(segments):
            continue
        template = np.median(segments, axis=0, keepdims=True)
        scores[i, 0] = np.median(row_correlation(segments, template))
        if len(segments) > 1:
            _, dependence = row_information(segments[:-1], segments[1:])
            scores[i, 1] = np.median(dependence)
            rms = np.sqrt(np.square(segments).mean(axis=1))
            change = np.median(np.abs(np.diff(rms))) / max(float(np.median(rms)), 1e-12)
            rr = np.diff(centers[keep]) / rate
            rr_change = np.median(np.abs(np.diff(rr))) / duration if len(rr) > 1 else 0
            scores[i, 4] = 1 / (1 + change + rr_change)
        counts = np.bincount(amplitude_bins(segments.ravel()), minlength=8) / segments.size
        scores[i, 2] = discrete_entropy(counts) / np.log(8)
        scores[i, 3] = np.median(residuals(segments)[1])
    return scores


def choose_windows(scores: np.ndarray, count: int, weights: tuple[float, ...]) -> tuple[list[float], list[dict]]:
    span = scores.max(axis=0) - scores.min(axis=0)
    normalized = np.divide(scores - scores.min(axis=0), span, out=np.zeros_like(scores), where=span > 0)
    composite = normalized @ (np.asarray(weights) / sum(weights))
    chosen = np.argsort(-composite, kind="stable")[:count]
    return [CANDIDATES[index] for index in chosen], [
        {"seconds": duration, "raw": dict(zip(CRITERIA, raw.tolist(), strict=True)),
         "normalized": dict(zip(CRITERIA, values.tolist(), strict=True)), "score": float(score)}
        for duration, raw, values, score in zip(CANDIDATES, scores, normalized, composite, strict=True)
    ]


def frequency_features(x: np.ndarray, rate: int) -> tuple[np.ndarray, ...]:
    frequencies = np.fft.rfftfreq(x.shape[1], 1 / rate)
    power = np.abs(np.fft.rfft((x - x.mean(axis=1, keepdims=True)) * np.hanning(x.shape[1]), axis=1)) ** 2
    total = np.maximum(power.sum(axis=1), 1e-12)
    bands = tuple(power[:, (frequencies >= low) & (frequencies < high)].sum(axis=1) / total
                  for low, high in ((0.5, 5), (5, 15), (15, 40)))
    return (*bands, power @ frequencies / total, frequencies[np.argmax(power, axis=1)])


def wavelet_features(x: np.ndarray) -> tuple[np.ndarray, ...]:
    energies = []
    approximation = x
    for _ in range(3):
        if approximation.shape[1] < 2:
            energies.append(np.zeros(len(x)))
            continue
        even = approximation[:, : 2 * (approximation.shape[1] // 2): 2]
        odd = approximation[:, 1::2]
        energies.append(np.square(even - odd).sum(axis=1) / 2)
        approximation = (even + odd) / np.sqrt(2)
    energies.append(np.square(approximation).sum(axis=1))
    denominator = np.maximum(np.sum(energies, axis=0), 1e-12)
    return tuple(energy / denominator for energy in energies)


def dependency_features(x: np.ndarray, rate: int) -> tuple[np.ndarray, ...]:
    slope = np.gradient(x, axis=1)
    envelope = np.abs(hilbert(x, axis=1))
    nodes = (x, slope, np.gradient(slope, axis=1), envelope, uniform_filter1d(x ** 2, size=5, axis=1))
    weights = np.zeros((len(x), len(nodes), len(nodes)))
    for first, second in combinations(range(len(nodes)), 2):
        weight = np.abs(row_correlation(nodes[first], nodes[second]))
        weights[:, first, second] = weights[:, second, first] = np.where(weight >= 0.5, weight, 0)
    strength = weights.sum(axis=2)
    lagged = [np.abs(row_correlation(x, envelope))]
    for lag in range(1, min(round(0.025 * rate), x.shape[1] - 2) + 1):
        lagged.extend((np.abs(row_correlation(x[:, lag:], envelope[:, :-lag])),
                       np.abs(row_correlation(x[:, :-lag], envelope[:, lag:]))))
    return (
        row_correlation(x, envelope), row_correlation(rankdata(x, axis=1), rankdata(envelope, axis=1)),
        row_information(x, envelope)[0], np.max(lagged, axis=0),
        np.count_nonzero(weights, axis=(1, 2)) / (len(nodes) * (len(nodes) - 1)),
        strength.mean(axis=1), strength.max(axis=1),
    )


def segment_features(x: np.ndarray, families: tuple[str, ...], rate: int) -> np.ndarray:
    columns = []
    for family in families:
        if family == "morphology":
            columns.extend((x.min(axis=1), x.max(axis=1), np.sqrt(np.square(x).mean(axis=1)), np.ptp(x, axis=1),
                            np.abs(np.diff(x, axis=1)).mean(axis=1) * rate, np.abs(x).sum(axis=1) / rate))
        elif family == "frequency":
            columns.extend(frequency_features(x, rate))
        elif family == "wavelet":
            columns.extend(wavelet_features(x))
        elif family == "quality":
            residual, snr = residuals(x)
            columns.extend((snr, np.sqrt(np.square(residual).mean(axis=1)), (x[:, 1:] * x[:, :-1] < 0).mean(axis=1)))
        else:
            columns.extend(dependency_features(x, rate))
    return np.column_stack(columns)


def expanded_features(records, beats, config, transform: dict | None = None) -> tuple[np.ndarray, dict, dict]:
    by_record = defaultdict(list)
    for index, row in enumerate(beats.rows):
        by_record[row["record_id"]].append(index)
    families = config.feature_families
    primitive_names = [f"{family}_{feature}" for family in families for feature in FAMILIES[family]]
    base_names = feature_names(config)
    settings = {"mode": config.window_mode, "weights": list(config.window_weights), "windows": list(config.fixed_windows)}
    audit = {}
    if transform is not None:
        settings = transform["window_selection"]
    elif config.window_mode == "training":
        scores = []
        for record in records:
            if by_record[record.id] and beats.rows[by_record[record.id][0]]["split"] == "train":
                timing = np.isin(record.symbols, list(TIMING_SYMBOLS))
                positions, _ = beat_positions(record, config)
                scores.append(score_windows(filtered_signal(record, config), positions[timing], config.sample_rate))
        selected, audit["training"] = choose_windows(np.mean(scores, axis=0), config.window_count, config.window_weights)
        settings["windows"] = selected

    extra = np.full((len(beats.labels), len(primitive_names) * len(STATISTICS)), np.nan)
    for record in records:
        indices = by_record[record.id]
        if not indices or not families:
            continue
        signal = filtered_signal(record, config)
        selected = settings["windows"]
        if settings["mode"] == "record":
            timing = np.isin(record.symbols, list(TIMING_SYMBOLS))
            positions, _ = beat_positions(record, config)
            scores = score_windows(signal, positions[timing], config.sample_rate)
            selected, candidate_scores = choose_windows(scores, config.window_count, tuple(settings["weights"]))
            audit[record.id] = {"selected": selected, "candidates": candidate_scores}
        centers = np.array([beats.rows[index]["resampled_sample"] for index in indices])
        cube = np.full((len(indices), len(selected), len(primitive_names)), np.nan)
        for number, duration in enumerate(selected):
            segments, keep = windows(signal, centers, duration, config.sample_rate)
            if len(segments):
                cube[keep, number] = segment_features(segments, families, config.sample_rate)
        valid = np.isfinite(cube[:, :, 0]).any(axis=1)
        data = cube[valid]
        extra[np.asarray(indices)[valid]] = np.concatenate([
            reduction(data, axis=1) for reduction in (np.nanmean, np.nanstd, np.nanmin, np.nanmax)
        ], axis=1)
    names = (*base_names, *(f"{name}_{statistic}" for statistic in STATISTICS for name in primitive_names))
    original = beats.features[:, [FEATURE_NAMES.index(name) for name in base_names]]
    return np.column_stack((original, extra)), {"pool_feature_names": list(names), "window_selection": settings}, audit


def fit_transform(x: np.ndarray, labels: np.ndarray, features: dict, config) -> dict:
    usable = np.flatnonzero(np.isfinite(x).any(axis=0))
    data = x[:, usable]
    median = np.nanmedian(np.where(np.isfinite(data), data, np.nan), axis=0)
    data = np.where(np.isfinite(data), data, median)
    variable = np.ptp(data, axis=0) > 1e-10 * np.maximum(1, np.abs(data).max(axis=0))
    if not variable.any():
        raise ValueError("No variable features remain in the training partition.")
    usable, data, median = usable[variable], data[:, variable], median[variable]
    corr = np.atleast_2d(np.corrcoef(data, rowvar=False)) if data.shape[1] > 1 else np.ones((1, 1))
    keep = []
    for i in range(data.shape[1]):
        if not any(abs(corr[i, j]) > config.correlation_limit for j in keep):
            keep.append(i)
    if config.feature_ranking == "pearson":
        relevance = np.abs(row_correlation(data.T, labels[None, :]))
    else:
        relevance = np.array([
            mutual_info_score(labels, np.searchsorted(np.unique(np.quantile(column, np.arange(1, 8) / 8)), column))
            for column in data.T
        ])
    selected = sorted(keep, key=lambda i: (-relevance[i], i))[:config.feature_budget or None]
    ranked = data[:, selected]
    if config.feature_scaling == "robust":
        low, center, high = np.quantile(ranked, (0.25, 0.5, 0.75), axis=0)
        scale = high - low
    else:
        center, scale = ranked.mean(axis=0), ranked.std(axis=0)
    return {
        **features, "profile": "multidomain", "fitted_on_split": "train", "fitted_observations": len(labels),
        "feature_names": [features["pool_feature_names"][usable[i]] for i in selected],
        "requested_feature_budget": config.feature_budget, "selected_columns": usable[selected].tolist(),
        "imputation_median": median[selected].tolist(), "scaling_center": center.tolist(),
        "scaling_scale": np.where(scale > 0, scale, 1).tolist(),
        "relevance": relevance[selected].tolist(), "ranking": config.feature_ranking,
        "correlation_limit": config.correlation_limit, "scaling": config.feature_scaling,
    }


def apply_transform(x: np.ndarray, schema: dict, transform: dict) -> np.ndarray:
    if transform["fitted_on_split"] != "train" or schema["pool_feature_names"] != transform["pool_feature_names"]:
        raise ValueError("The multidomain feature schema differs from the saved training transform.")
    selected = x[:, transform["selected_columns"]]
    imputed = np.where(np.isfinite(selected), selected, transform["imputation_median"])
    scaled = ((imputed - transform["scaling_center"]) / transform["scaling_scale"]).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Nonfinite multidomain features remain after transformation.")
    return scaled


def feature_dictionary(transform: dict):
    selected = set(transform["feature_names"])
    for name in transform["pool_feature_names"]:
        parts = name.split("_", 1)
        family = parts[0] if parts[0] in FAMILIES else ("rhythm" if "rr" in name else "fixed_morphology")
        yield {
            "feature": name, "family": family, "selected": name in selected,
            "input": "aligned ECG windows and annotation positions", "availability": "offline",
            "missing_values": "training median when selected",
            "computation": "linear in window length" if family in ("morphology", "quality", "wavelet", "rhythm", "fixed_morphology")
            else "FFT or rank sorting per window",
        }
