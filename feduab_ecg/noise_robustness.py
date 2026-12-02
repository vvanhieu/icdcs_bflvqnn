"""Evaluate fixed baseline checkpoints on clean and NSTDB-corrupted ECGs."""

import argparse
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .config import Config, TABULAR
from .data import apply_feature_transform, assemble_beats, eligible_counts, load_records, sha256_file
from .experiment import setup_device, write_csv, write_json
from .external import load_saved_model
from .metrics import score
from .reference import capture
from .study import COHORTS, read_json
from .training import derive_seed, predict_model


NOISE_TYPES = ("bw", "ma", "em")
SNR_LEVELS = (24, 18, 12, 6, 0)
METRICS = ("average_precision", "auroc", "negative_log_likelihood", "brier", "ece", "sensitivity", "specificity")


def noise_trace(root: Path, name: str) -> tuple[np.ndarray, float, dict]:
    import wfdb

    prefix = root / name
    header = wfdb.rdheader(str(prefix))
    trace = wfdb.rdrecord(str(prefix), channels=[0]).p_signal[:, 0]
    if not len(trace) or not np.isfinite(trace).all() or np.var(trace) == 0:
        raise ValueError(f"Invalid NSTDB noise trace at {prefix}.")
    files = [root / f"{name}.hea", *(root / raw for raw in sorted(set(header.file_name)))]
    return trace, header.fs, {path.name: sha256_file(path) for path in files}


def add_noise(signal: np.ndarray, noise: np.ndarray, snr_db: float, offset: int) -> np.ndarray:
    sample = noise.take(np.arange(offset, offset + len(signal)), mode="wrap")
    sample -= sample.mean()
    power = np.square(sample).mean()
    if power <= 0:
        raise ValueError("The selected NSTDB noise segment has zero centered power.")
    scale = np.sqrt(np.var(signal) / power / (10 ** (snr_db / 10)))
    return signal + scale * sample


def evaluate(study_dir: Path, noise_root: Path, seeds: tuple[int, ...], cohorts: tuple[str, ...],
             methods: tuple[str, ...], kinds: tuple[str, ...], snrs: tuple[int, ...]) -> Path:
    reference = capture(study_dir)
    selected = seeds or tuple(reference["training_seeds"])
    if len(set(selected)) != len(selected) or set(selected) - set(reference["training_seeds"]):
        raise ValueError("Choose distinct training seeds from the frozen baseline.")
    transform = read_json(Path(reference["transform"]["path"]))
    model_sets = {}
    for seed in selected:
        config_path = Path(reference["runs"][str(seed)]["config"]["path"])
        config = Config.load(config_path)
        if set(methods) - set(config.methods):
            raise ValueError(f"Some requested methods are absent from seed {seed}.")
        device = setup_device(config)
        models = {}
        for method in methods:
            folder = config_path.parent / method
            path = folder / ("model.joblib" if method in TABULAR else "model.pt")
            recorded = read_json(Path(reference["runs"][str(seed)]["external_protocol"]["path"]))
            if sha256_file(path) != recorded["model_checkpoints"][method]["sha256"]:
                raise ValueError(f"Checkpoint {path} differs from the original external evaluation.")
            models[method] = (load_saved_model(method, path, config, len(transform["feature_names"]), device),
                              read_json(folder / "metrics.json")["validation"]["threshold"])
        model_sets[seed] = config, device, models
    traces = {kind: noise_trace(noise_root, kind) for kind in kinds}
    resampled = {}
    rows = []
    base = model_sets[selected[0]][0]
    for cohort in cohorts:
        entry = reference["datasets"][cohort]
        options = replace(base, dataset=cohort, data_dir=entry["data_dir"])
        records, manifest = load_records(options)
        expected = read_json(Path(entry["manifest"]["path"]))["inventory"]
        if any(item["files_sha256"] != expected[name]["files_sha256"] for name, item in manifest["inventory"].items()):
            raise ValueError(f"The {cohort} recordings differ from the saved baseline.")
        split = "test" if cohort == "mitdb" else "external"
        if cohort == "mitdb":
            chosen = set(read_json(Path(reference["split_summary"]["path"]))["test"]["record_ids"])
            records = [record for record in records if record.id in chosen]
        counts = {record.id: eligible_counts(record, options) for record in records}
        membership = dict.fromkeys(counts, split)
        clean_ids = None
        for kind, db in [("clean", None), *((kind, db) for kind in kinds for db in snrs)]:
            print(f"Scoring {cohort}, {kind}, SNR {db}", flush=True)
            noisy = []
            if kind == "clean":
                noisy = records
            else:
                samples, fs, _ = traces[kind]
                for number, record in enumerate(records):
                    key = kind, record.frequency
                    if key not in resampled:
                        ratio = (Fraction(str(record.frequency)) / Fraction(str(fs))).limit_denominator(100_000)
                        resampled[key] = resample_poly(samples, ratio.numerator, ratio.denominator)
                    trace = resampled[key]
                    offset = derive_seed(42, COHORTS.index(cohort), NOISE_TYPES.index(kind), number) % len(trace)
                    noisy.append(replace(record, signal=add_noise(record.signal, trace, db, offset)))
            beats = assemble_beats(noisy, manifest, options, counts, membership)
            ids = [row["observation_id"] for row in beats.rows]
            if clean_ids is None:
                clean_ids = ids
            elif ids != clean_ids:
                raise ValueError("ECG noise changed the eligible observation identities.")
            features = apply_feature_transform(beats.features, transform)
            groups = np.array([row["annotation_group"] for row in beats.rows])
            for seed, (config, device, models) in model_sets.items():
                for method, (model, threshold) in models.items():
                    prediction = predict_model(model, features, config, device, derive_seed(seed, 64))
                    metrics, _ = score(beats.labels, prediction, config.calibration_bins, threshold)
                    pred = prediction.probability >= threshold
                    rows.append({
                        "seed": seed, "dataset": cohort, "method": method, "noise": kind, "snr_db": db,
                        "observations": len(ids), **{key: metrics[key] for key in METRICS},
                        **{f"sensitivity_{group}": float(pred[groups == group].mean()) if (groups == group).any() else None
                           for group in ("S", "V", "F")},
                    })
    output = study_dir / "noise-robustness"
    output.mkdir(exist_ok=True)
    write_csv(output / "per_seed.csv", rows)
    write_json(output / "protocol.json", {
        "noise_files": {key: files for key, (_, _, files) in traces.items()},
        "signal_power": "mean squared amplitude after mean subtraction at native sampling rate",
        "noise_offset_seed": 42, "injection_stage": "before ECG resampling and filtering",
        "training_seeds": list(selected), "methods": list(methods), "snr_db": list(snrs), "cohorts": list(cohorts),
    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--noise-root", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=COHORTS)
    parser.add_argument("--methods", nargs="+", choices=Config().methods, default=("feduab", "fedavg"))
    parser.add_argument("--noise", nargs="+", choices=NOISE_TYPES, default=NOISE_TYPES)
    parser.add_argument("--snr", nargs="+", type=int, choices=SNR_LEVELS, default=SNR_LEVELS)
    args = parser.parse_args()
    try:
        output = evaluate(args.study_dir.resolve(), args.noise_root.resolve(), args.seeds, args.cohorts,
                          args.methods, args.noise, args.snr)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Noise evaluation failed. {error}\n")
    print(f"Noise-robustness reports saved to {output}")


if __name__ == "__main__":
    main()
