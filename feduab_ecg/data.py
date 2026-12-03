"""WFDB ingestion, record-group splits, and fixed ECG feature extraction."""

from collections import Counter
import csv
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import Config


DATASET_DIRECTORIES = {
    "mitdb": "mit-bih-arrhythmia-database-1.0.0",
    "svdb": "mit-bih-supraventricular-arrhythmia-database-1.0.0",
    "incartdb": "incartdb-1.0.0",
}
OFFICIAL_DATASETS = tuple(DATASET_DIRECTORIES)
EXTERNAL_DATASETS = ("svdb", "incartdb")
RELEASE_RECORD_COUNTS = {"mitdb": 48, "svdb": 78, "incartdb": 75}
MITDB_RECORDS = frozenset("""
100 101 102 103 104 105 106 107 108 109 111 112 113 114 115 116 117 118
119 121 122 123 124 200 201 202 203 205 207 208 209 210 212 213 214 215
217 219 220 221 222 223 228 230 231 232 233 234
""".split())
INCART_RECORDS = frozenset(f"I{number:02d}" for number in range(1, 76))
MITDB_NOTES = "https://physionet.org/physiobank/database/html/mitdbdir/intro.htm"
# AAMI-style grouping for this experiment. Q and unsupported symbols are excluded.
SYMBOL_GROUP = {
    symbol: group for group, symbols in {
        "N": "NLRej", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ",
    }.items() for symbol in symbols
}
TIMING_SYMBOLS = set(SYMBOL_GROUP) | {"B", "n", "r"}
FEATURE_NAMES = (
    "amplitude_min_mv", "amplitude_max_mv", "peak_to_peak_mv",
    "r_sample_mv", "window_rms_mv", "pre_qrs_rms_mv", "post_qrs_rms_mv",
    "qrs_peak_to_peak_mv", "qrs_rms_mv", "qrs_abs_slope_mv_per_s",
    "previous_rr_s", "next_rr_s", "recent_rr_median_s", "rr_to_recent_median",
)
WITHOUT_R_SAMPLE = tuple(name for name in FEATURE_NAMES if name != "r_sample_mv")


@dataclass(frozen=True)
class Record:
    id: str
    group: str | None
    frequency: float
    signal: np.ndarray
    samples: np.ndarray
    symbols: tuple[str, ...]
    lead: str | None = None
    cohort: str | None = None


@dataclass(frozen=True)
class BeatTable:
    features: np.ndarray
    labels: np.ndarray
    rows: list[dict]
    manifest: dict


@dataclass(frozen=True)
class Observations(BeatTable):
    splits: dict[str, np.ndarray]
    clients: tuple[np.ndarray, ...]
    transform: dict


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_group_map(path: Path, names: list[str]) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"record_id", "group_id"} <= set(reader.fieldnames):
            raise ValueError("The group CSV needs record_id and group_id columns.")
        groups = {}
        for row in reader:
            name = (row["record_id"] or "").strip()
            group = (row["group_id"] or "").strip()
            if not name or not group or name in groups:
                raise ValueError("The group CSV must map each record exactly once to a nonempty group.")
            groups[name] = group
    if set(groups) != set(names):
        raise ValueError("The group CSV must cover exactly the record IDs in RECORDS.")
    return groups


def record_names(root: Path, dataset: str) -> list[str]:
    if not root.is_dir():
        raise ValueError(f"{dataset} recording folder is missing or inaccessible at {root}.")
    records_file = root / "RECORDS"
    if records_file.is_file():
        names = [line.strip() for line in records_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    elif dataset in RELEASE_RECORD_COUNTS:
        names = [path.stem for path in root.glob("*.hea") if not path.name.startswith(".")]
        if not names:
            raise ValueError(f"Missing {records_file} and WFDB headers in {root}.")
    else:
        raise ValueError(f"Missing {records_file}. Extract the WFDB dataset and point to its recording folder.")
    if (not names or len(set(names)) != len(names)
            or any(name in (".", "..") or "/" in name or "\\" in name for name in names)):
        raise ValueError(f"{root} must contain distinct, flat WFDB record IDs.")
    expected_count = RELEASE_RECORD_COUNTS.get(dataset)
    if expected_count is not None and len(names) != expected_count:
        raise ValueError(f"Expected {expected_count} {dataset} records in {root}, found {len(names)}.")
    known_ids = {"mitdb": MITDB_RECORDS, "incartdb": INCART_RECORDS}.get(dataset)
    if known_ids is not None and set(names) != known_ids:
        raise ValueError(f"{root} does not contain the official {dataset} record IDs.")
    required_suffixes = ("hea", "atr", "dat") if expected_count is not None else ("hea", "atr")
    for name in names:
        for suffix in required_suffixes:
            path = root / f"{name}.{suffix}"
            if not path.is_file():
                raise ValueError(f"Missing WFDB file {path}.")
    return sorted(names)


def resolve_dataset_folder(data_root: Path, dataset: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        record_names(path, dataset)
        return path

    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Data root is missing or inaccessible at {root}. Set --data-root to the existing data folder.")
    aliases = {DATASET_DIRECTORIES[dataset], dataset, f"{dataset}-1.0.0"}
    candidates = set()
    for folder, children, files in root.walk():
        relative = folder.relative_to(root)
        is_named_folder = folder.name.casefold() in aliases
        # Inspect up to four levels for archive wrappers such as physionet.org/files/svdb/1.0.0.
        if len(relative.parts) < 4:
            children[:] = [name for name in children if not name.startswith(".") and name != "__MACOSX"]
            for name in files:
                if name.casefold() in aliases and (folder / name).is_dir():
                    candidates.add((folder / name).resolve())
        else:
            children.clear()
        under_alias = any(part.casefold() in aliases for part in (root.name, *relative.parts))
        has_record_files = "RECORDS" in files or any(name.endswith(".hea") for name in files)
        if is_named_folder or (under_alias and has_record_files):
            candidates.add(folder.resolve())

    usable, failures = [], []
    for candidate in sorted(candidates):
        try:
            record_names(candidate, dataset)
        except (OSError, ValueError) as error:
            failures.append(f"{candidate} ({error})")
        else:
            usable.append(candidate)
    if len(usable) == 1:
        return usable[0]
    if usable:
        choices = ", ".join(str(path) for path in usable)
        raise ValueError(f"Found multiple complete {dataset} folders under {root}. Use --{dataset}-dir to choose one. Found {choices}.")
    if failures:
        tried = "\n  ".join(failures)
        raise ValueError(f"No complete {dataset} folder under {root}. Checked\n  {tried}")
    found = ", ".join(sorted(path.name for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")))
    expected = ", ".join(sorted(aliases))
    raise ValueError(
        f"Could not find {dataset} under {root}. Folder names checked include {expected}. "
        f"Top-level folders found are {found or '(none)'}. "
        f"Extract the WFDB files there or supply their folder with --{dataset}-dir."
    )


def select_channel(dataset: str, record: str, leads: list[str]) -> int | None:
    preferred = ["MLII", "II"] if dataset != "incartdb" else ["II", "MLII"]
    if dataset == "mitdb" and record in ("102", "104"):
        preferred.append("V5")
    if dataset == "svdb":
        preferred.append("ECG1")
    channels = {"".join(lead.upper().split()).removeprefix("LEAD"): index for index, lead in enumerate(leads)}
    # SVDB's released channels are ECG signals even when the anatomical lead label is unavailable.
    fallback = 0 if dataset == "svdb" and leads else None
    return next((channels[lead] for lead in preferred if lead in channels), fallback)


def load_records(config: Config) -> tuple[list[Record], dict]:
    if config.dataset == "synthetic":
        records = synthetic_records()
        return records, {
            "name": "synthetic", "generator": "synthetic_ecg_v1", "generator_seed": 118,
            "group_source": "generated groups", "inventory": {
                record.id: {"group": record.group, "frequency_hz": record.frequency}
                for record in records
            },
        }

    import wfdb

    root = Path(config.data_dir).resolve()
    records_file = root / "RECORDS"
    names = record_names(root, config.dataset)
    if config.dataset == "mitdb":
        groups = {name: f"mitdb:{'201-202' if name in ('201', '202') else name}" for name in names}
        group_source = MITDB_NOTES
    elif config.dataset == "wfdb" or config.groups_csv is not None:
        group_file = Path(config.groups_csv).resolve()
        groups = read_group_map(group_file, names)
        group_source = {"file": str(group_file), "sha256": sha256_file(group_file)}
    elif config.record_groups:
        groups = {name: f"{config.dataset}:{name}" for name in names}
        group_source = "Exploratory record grouping. Patient and source-Holter links are unresolved."
    else:
        groups = {}
        group_source = "Patient or Holter links were not resolved. Evaluated as one external cohort by record."

    records = []
    inventory = {}
    for name in names:
        prefix = root / name
        header_path = root / f"{name}.hea"
        annotation_path = root / f"{name}.atr"
        header = wfdb.rdheader(str(prefix))
        if not isinstance(header, wfdb.Record):
            raise ValueError(f"{name} needs a single-segment WFDB record.")
        if not header.fs or not math.isfinite(header.fs) or header.fs <= 0:
            raise ValueError(f"{name} has an invalid sampling frequency.")
        signal_paths = sorted({root / filename for filename in header.file_name})
        for path in signal_paths:
            if path.parent != root or not path.is_file():
                raise ValueError(f"Missing or nonlocal WFDB signal file for {name}: {path}.")
        channel = select_channel(config.dataset, name, header.sig_name)
        annotations = wfdb.rdann(str(prefix), "atr")
        entry = {
            "group": groups.get(name), "frequency_hz": header.fs, "signal_samples": header.sig_len,
            "available_leads": header.sig_name, "annotation_symbols": dict(Counter(annotations.symbol)),
            "files_sha256": {
                path.name: sha256_file(path)
                for path in (header_path, annotation_path, *signal_paths)
            },
        }
        inventory[name] = entry
        if channel is None:
            entry["exclusion"] = "no supported lead for this dataset profile"
            continue
        unit = header.units[channel]
        entry["lead"] = header.sig_name[channel]
        entry["original_unit"] = unit
        normalized_unit = unit.strip().replace("µ", "u").replace("μ", "u").lower() if unit else ""
        scale = {"mv": 1.0, "uv": 0.001, "v": 1000.0}.get(normalized_unit)
        if scale is None:
            entry["exclusion"] = f"unsupported signal unit {unit}"
            continue
        signal = wfdb.rdrecord(str(prefix), channels=[channel]).p_signal[:, 0] * scale
        if not np.isfinite(signal).all():
            entry["exclusion"] = "nonfinite signal"
            continue
        records.append(Record(name, groups.get(name), header.fs, signal, annotations.sample,
                              tuple(annotations.symbol), header.sig_name[channel]))
    manifest = {
        "name": config.dataset, "path": str(root), "group_source": group_source,
        "listed_records": len(names),
        "record_list_source": "RECORDS" if records_file.is_file() else "header filenames",
        "record_list_sha256": sha256_file(records_file) if records_file.is_file() else None,
        "inventory": inventory,
    }
    if config.dataset in RELEASE_RECORD_COUNTS:
        manifest["expected_release"] = "1.0.0"
    return records, manifest


def load_training_records(config: Config) -> tuple[list[Record], dict]:
    if config.dataset != "combined":
        return load_records(config)
    sources = {}
    for cohort in config.cohorts:
        root = resolve_dataset_folder(Path(config.data_dir), cohort)
        sources[cohort] = load_records(replace(config, dataset=cohort, data_dir=str(root), groups_csv=None))
    external_ids = [f"{cohort}:{name}" for cohort, (_, manifest) in sources.items() if cohort != "mitdb"
                    for name in manifest["inventory"]]
    links = read_group_map(Path(config.groups_csv), external_ids) if config.groups_csv else {}
    records, inventory = [], {}
    for cohort, (items, manifest) in sources.items():
        for name, entry in manifest["inventory"].items():
            record_id = f"{cohort}:{name}"
            group = entry["group"] if cohort == "mitdb" else f"{cohort}:{links.get(record_id, name)}"
            inventory[record_id] = {**entry, "group": group, "cohort": cohort}
        for record in items:
            record_id = f"{cohort}:{record.id}"
            records.append(replace(record, id=record_id, group=inventory[record_id]["group"], cohort=cohort))
    return records, {
        "name": "combined", "cohorts": {key: manifest["path"] for key, (_, manifest) in sources.items()},
        "group_source": ({"file": str(Path(config.groups_csv).resolve()), "sha256": sha256_file(Path(config.groups_csv)),
                          "record_group_fallback": config.record_groups}
                         if config.groups_csv else "Exploratory record grouping for SVDB and INCART."),
        "listed_records": len(inventory), "inventory": inventory,
    }


def resampling_ratio(record: Record, config: Config) -> Fraction:
    return (Fraction(config.sample_rate) / Fraction(str(record.frequency))).limit_denominator(100_000)


def beat_positions(record: Record, config: Config) -> tuple[np.ndarray, np.ndarray]:
    ratio = resampling_ratio(record, config)
    # Round annotation positions to the nearest output sample, with ties rounded up.
    positions = (2 * record.samples * ratio.numerator + ratio.denominator) // (2 * ratio.denominator)
    before = round(config.pre_seconds * config.sample_rate)
    after = round(config.post_seconds * config.sample_rate)
    resampled_length = math.ceil(len(record.signal) * ratio)
    inside = (positions >= before) & (positions + after < resampled_length)
    return positions, inside


def eligible_counts(record: Record, config: Config) -> tuple[int, int]:
    _, inside = beat_positions(record, config)
    groups = [SYMBOL_GROUP.get(symbol) for symbol, keep in zip(record.symbols, inside, strict=True) if keep]
    return groups.count("N"), sum(group in ("S", "V", "F") for group in groups)


def split_groups(group_counts: dict[str, np.ndarray], config: Config) -> dict[str, str]:
    group_ids = sorted(group_counts)
    size = len(group_ids)
    if size < 3:
        raise ValueError("At least three eligible ECG groups are required for train, validation, and test.")
    validation = min(size - 2, max(1, round(size * config.validation_fraction)))
    test = min(size - validation - 1, max(1, round(size * config.test_fraction)))
    rng = np.random.default_rng(config.split_seed)
    for _ in range(512):
        ordered = rng.permutation(group_ids).tolist()
        splits = {
            "validation": ordered[:validation],
            "test": ordered[validation:validation + test],
            "train": ordered[validation + test:],
        }
        if all(np.stack([group_counts[group] for group in groups]).sum(axis=0).min() > 0
               for groups in splits.values()):
            return {group: name for name, groups in splits.items() for group in groups}
    raise ValueError("Could not form three group-disjoint splits with both classes. Check class coverage by group.")


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def filtered_signal(record: Record, config: Config) -> np.ndarray:
    ratio = resampling_ratio(record, config)
    signal = resample_poly(record.signal, ratio.numerator, ratio.denominator)
    sos = butter(4, (config.filter_low_hz, config.filter_high_hz), btype="bandpass",
                 fs=config.sample_rate, output="sos")
    return sosfiltfilt(sos, signal)


def extract_features(record: Record, config: Config) -> tuple[list[np.ndarray], list[dict], Counter]:
    signal = filtered_signal(record, config)
    positions, inside = beat_positions(record, config)
    before = round(config.pre_seconds * config.sample_rate)
    after = round(config.post_seconds * config.sample_rate)
    qrs_half = round(0.08 * config.sample_rate)
    left, right = before - qrs_half, before + qrs_half + 1
    beat_indices = [index for index, symbol in enumerate(record.symbols) if symbol in TIMING_SYMBOLS]
    event_samples = record.samples[beat_indices]
    rr = np.diff(event_samples) / record.frequency
    features, rows = [], []
    excluded = Counter()
    excluded["excluded_annotation"] = sum(SYMBOL_GROUP.get(symbol) not in ("N", "S", "V", "F")
                                          for symbol in record.symbols)
    for beat_number, index in enumerate(beat_indices):
        symbol = record.symbols[index]
        group = SYMBOL_GROUP.get(symbol)
        if group not in ("N", "S", "V", "F"):
            continue
        if not inside[index]:
            excluded["window_boundary"] += 1
            continue
        center = positions[index]
        segment = signal[center - before:center + after + 1].copy()
        segment -= np.median(segment[:left])
        qrs = segment[left:right]
        previous = rr[beat_number - 1] if beat_number else np.nan
        following = rr[beat_number] if beat_number < len(rr) else np.nan
        recent = np.median(rr[max(0, beat_number - 5):beat_number]) if beat_number else np.nan

        features.append(np.array([
            segment.min(), segment.max(), np.ptp(segment), segment[before],
            rms(segment), rms(segment[:left]), rms(segment[right:]), np.ptp(qrs),
            rms(qrs), np.abs(np.diff(qrs)).mean() * config.sample_rate,
            previous, following, recent, previous / recent if recent > 0 else np.nan,
        ]))
        sample = int(record.samples[index])
        rows.append({
            "observation_id": f"{config.dataset}:{record.id}:{sample}",
            "dataset": config.dataset, "record_id": record.id, "group_id": record.group,
            "lead": record.lead,
            "annotation": symbol, "annotation_group": group, "original_sample": sample,
            "resampled_sample": int(center), "label": int(group != "N"),
        })
        if record.cohort is not None:
            rows[-1]["source_dataset"] = record.cohort
    return features, rows, excluded


def allocate_clients(rows: list[dict], training: np.ndarray, max_clients: int, seed: int,
                     partition: str = "balanced") -> tuple[np.ndarray, ...]:
    by_group = {}
    for index in training:
        by_group.setdefault(rows[index]["group_id"], []).append(index)
    count = min(max_clients, len(by_group))
    members = [[] for _ in range(count)]
    rng = np.random.default_rng(seed)
    ordered_groups = sorted(rng.permutation(sorted(by_group)), key=lambda group: -len(by_group[group]))
    if partition == "quantity_imbalanced":
        weights = np.geomspace(1, 10, count)
        for index, group in enumerate(ordered_groups):
            target = count - 1 - index if index < count else min(
                range(count), key=lambda client: len(members[client]) / weights[client],
            )
            members[target].extend(by_group[group])
    else:
        for group in ordered_groups:
            smallest = min(members, key=len)
            smallest.extend(by_group[group])
    combined = np.concatenate(members)
    if not np.array_equal(np.sort(combined), np.sort(training)):
        raise RuntimeError("Client allocation must cover each training observation exactly once.")
    return tuple(np.array(sorted(indices), dtype=np.int64) for indices in members)


def assemble_beats(
    records: list[Record], manifest: dict, config: Config,
    counts: dict[str, tuple[int, int]], split_by_record: dict[str, str],
) -> BeatTable:
    features, rows = [], []
    for record in records:
        entry = manifest["inventory"][record.id]
        expected_beats = sum(counts[record.id])
        if not expected_beats:
            entry["eligible_beats"] = 0
            entry["exclusion"] = "no eligible beats with complete windows"
            continue
        vectors, observations, excluded = extract_features(record, config)
        if len(vectors) != expected_beats:
            raise RuntimeError(f"Beat counts changed during extraction for {record.id}.")
        split = split_by_record[record.id]
        entry.update({
            "eligible_beats": len(observations), "excluded_events": dict(excluded), "split": split,
            "eligible_by_annotation_group": dict(Counter(row["annotation_group"] for row in observations)),
        })
        for row in observations:
            row["split"] = split
        rows.extend(observations)
        features.extend(vectors)
    if not rows:
        exclusions = Counter(entry.get("exclusion", "record unavailable") for entry in manifest["inventory"].values())
        raise ValueError(f"No eligible beats in {config.dataset}. Record exclusions {dict(exclusions)}.")
    if len({row["observation_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate eligible ECG annotation locations were found.")
    labels = np.array([row["label"] for row in rows], dtype=np.int64)
    manifest["scored_records"] = sum(bool(entry.get("eligible_beats")) for entry in manifest["inventory"].values())
    return BeatTable(np.stack(features), labels, rows, manifest)


def feature_names(config: Config) -> tuple[str, ...]:
    return WITHOUT_R_SAMPLE if config.drop_r_sample else FEATURE_NAMES


def select_feature_columns(features: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Expected the full extracted ECG feature matrix.")
    if names == FEATURE_NAMES:
        return features
    if names == WITHOUT_R_SAMPLE:
        return np.delete(features, FEATURE_NAMES.index("r_sample_mv"), axis=1)
    raise ValueError("Unknown ECG feature schema.")


def fit_feature_transform(training_features: np.ndarray, names: tuple[str, ...] = FEATURE_NAMES) -> dict:
    training_features = select_feature_columns(training_features, names)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(training_features)
    scaler = StandardScaler().fit(imputer.transform(training_features))
    return {
        "feature_names": names, "fitted_on_split": "train", "fitted_observations": len(training_features),
        "imputation_median": imputer.statistics_.tolist(),
        "scaling_mean": scaler.mean_.tolist(), "scaling_std": scaler.scale_.tolist(),
    }


def apply_feature_transform(features: np.ndarray, transform: dict) -> np.ndarray:
    if transform.get("fitted_on_split") != "train":
        raise ValueError("The saved training transform does not match the current ECG feature schema.")
    names = tuple(transform.get("feature_names", ()))
    features = select_feature_columns(features, names)
    try:
        median, mean, scale = (np.asarray(transform[key], dtype=np.float64)
                               for key in ("imputation_median", "scaling_mean", "scaling_std"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("The saved training transform is missing valid imputation or scaling statistics.") from error
    if any(values.shape != (len(names),) or not np.isfinite(values).all() for values in (median, mean, scale)):
        raise ValueError("Invalid feature statistics in the saved training transform.")
    if np.any(scale <= 0):
        raise ValueError("The saved training transform must have positive scaling factors.")
    scaled = ((np.where(np.isnan(features), median, features) - mean) / scale).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Nonfinite ECG features remain after imputation and scaling.")
    return scaled


def prepare(config: Config, transform: dict | None = None) -> Observations:
    records, manifest = load_training_records(config)
    counts = {record.id: eligible_counts(record, config) for record in records}
    group_counts = {}
    for record in records:
        if sum(counts[record.id]):
            group_counts.setdefault(record.group, np.zeros(2, dtype=np.int64))
            group_counts[record.group] += counts[record.id]
    if config.dataset == "combined":
        membership = {}
        for cohort in config.cohorts:
            membership.update(split_groups({group: counts for group, counts in group_counts.items()
                                            if group.startswith(f"{cohort}:")}, config))
    else:
        membership = split_groups(group_counts, config)
    beat_table = assemble_beats(records, manifest, config, counts, {
        record.id: membership[record.group] for record in records if sum(counts[record.id])
    })
    splits = {
        name: np.flatnonzero([row["split"] == name for row in beat_table.rows])
        for name in ("train", "validation", "test")
    }
    training = splits["train"]
    if config.client_partition == "cohort":
        clients = tuple(client for index, cohort in enumerate(config.cohorts) for client in allocate_clients(
            beat_table.rows, np.array([row for row in training if beat_table.rows[row]["source_dataset"] == cohort]),
            config.clients // len(config.cohorts) + int(index < config.clients % len(config.cohorts)), config.split_seed,
        ))
    else:
        clients = allocate_clients(beat_table.rows, training, config.clients, config.split_seed, config.client_partition)
    if config.window_mode == "single":
        if transform is None:
            transform = fit_feature_transform(beat_table.features[training], feature_names(config))
        if tuple(transform["feature_names"]) != feature_names(config):
            raise ValueError("The saved transform differs from the configured ECG feature selection.")
        features = apply_feature_transform(beat_table.features, transform)
    else:
        from .multidomain import apply_transform, expanded_features, fit_transform

        raw, schema, window_scores = expanded_features(records, beat_table, config, transform)
        if transform is None:
            transform = fit_transform(raw[training], beat_table.labels[training], schema, config)
        beat_table.manifest["window_scores"] = window_scores
        features = apply_transform(raw, schema, transform)
    if config.vqnn_profile is not None:
        from .vqnn_inputs import apply_angles, fit_angles

        names = list(transform["feature_names"])
        angle_transform = transform.get("dense_angle")
        if angle_transform is None:
            angle_transform = fit_angles(
                features[training], beat_table.labels[training], names, config.vqnn_profile, config.vqnn_angle_mapping,
            )
            transform = {**transform, "dense_angle": angle_transform}
        if angle_transform.get("angle_mapping", "pi_times_tanh") != config.vqnn_angle_mapping:
            raise ValueError("The saved Dense-Angle mapping differs from the configured mapping.")
        features = apply_angles(features, names, angle_transform, config.vqnn_profile)
    return Observations(features, beat_table.labels, beat_table.rows,
                        beat_table.manifest, splits, clients, transform)


def prepare_external(config: Config, dataset: str, root: Path, transform: dict) -> BeatTable:
    if dataset not in EXTERNAL_DATASETS:
        raise ValueError(f"Unknown external ECG dataset {dataset}.")
    if config.window_mode == "single" and tuple(transform.get("feature_names", ())) != feature_names(config):
        raise ValueError("The saved training transform does not match the configured feature selection.")
    cohort_config = replace(config, dataset=dataset, data_dir=str(root), groups_csv=None, record_groups=False)
    records, manifest = load_records(cohort_config)
    counts = {record.id: eligible_counts(record, cohort_config) for record in records}
    beats = assemble_beats(records, manifest, cohort_config, counts, {record.id: "external" for record in records})
    if config.window_mode == "single":
        features = apply_feature_transform(beats.features, transform)
    else:
        from .multidomain import apply_transform, expanded_features

        raw, schema, window_scores = expanded_features(records, beats, cohort_config, transform)
        beats.manifest["window_scores"] = window_scores
        features = apply_transform(raw, schema, transform)
    if config.vqnn_profile is not None:
        from .vqnn_inputs import apply_angles

        features = apply_angles(features, list(transform["feature_names"]), transform["dense_angle"], config.vqnn_profile)
    return replace(beats, features=features)


def synthetic_records() -> list[Record]:
    """Generate offline, ECG-like signals with group effects and noisy labels of morphology."""
    rng = np.random.default_rng(118)
    records = []
    frequency = 256
    time = np.arange(-56, 76) / frequency
    for number in range(14):
        group = number if number < 13 else 5
        count = int(rng.integers(25, 48))
        abnormal = rng.random(count) < (0.15 + 0.025 * (group % 7))
        intervals = np.clip(rng.normal(0.82 - 0.08 * abnormal, 0.10), 0.55, 1.2)
        samples = np.rint((1.0 + np.cumsum(intervals)) * frequency).astype(np.int64)
        signal = rng.normal(0, 0.035, int(samples[-1] + frequency))
        signal += 0.15 * np.sin(2 * np.pi * 0.23 * np.arange(len(signal)) / frequency)
        amplitude = rng.uniform(0.75, 1.35)
        for index, center in enumerate(samples):
            width = max(0.011, rng.normal(0.019 + 0.009 * abnormal[index], 0.007))
            height = amplitude * rng.normal(1.03 - 0.12 * abnormal[index], 0.12)
            beat = (height * np.exp(-0.5 * (time / width) ** 2)
                    - 0.22 * np.exp(-0.5 * ((time + 0.042) / 0.010) ** 2)
                    + 0.23 * np.exp(-0.5 * ((time - 0.22) / 0.050) ** 2))
            signal[center - 56:center + 76] += beat
        symbols = tuple("V" if value else "N" for value in abnormal)
        records.append(Record(f"demo-{number:02d}", f"demo-group-{group:02d}", frequency, signal, samples, symbols))
    return records
