"""Compare saved FedUAB variants at a common MIT-BIH validation sensitivity."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .config import Config
from .data import (
    apply_feature_transform, assemble_beats, eligible_counts, feature_names, load_records, sha256_file,
)
from .experiment import setup_device, write_csv
from .study import COHORTS, SavedRun, completed, inventory, read_json
from .training import derive_seed, make_neural_model, predict_model


DECISION_METRICS = ("precision", "sensitivity", "specificity", "tp", "fp")


def study_runs(study_dir: Path, variant: str) -> dict[int, SavedRun]:
    by_seed = {}
    coverage = set()
    path = study_dir / variant / "per_seed.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != "feduab":
                continue
            seed, cohort = int(row["seed"]), row["dataset"]
            saved = SavedRun(Path(row["training_run"]), Path(row["external_run"]))
            if (seed, cohort) in coverage or by_seed.setdefault(seed, saved) != saved:
                raise ValueError(f"Ambiguous FedUAB runs in {path}.")
            coverage.add((seed, cohort))
    if not by_seed or coverage != {(seed, cohort) for seed in by_seed for cohort in COHORTS}:
        raise ValueError(f"Missing a FedUAB run or evaluation cohort in {path}.")
    return by_seed


def validation_features(saved: SavedRun, config: Config) -> tuple[np.ndarray, np.ndarray]:
    with (saved.run_dir / "observation_splits.csv").open(encoding="utf-8", newline="") as stream:
        expected = [row for row in csv.DictReader(stream) if row["split"] == "validation"]
    record_ids = {row["record_id"] for row in expected}
    records, manifest = load_records(config)
    original_inventory = inventory(saved.run_dir)
    for name in record_ids:
        if manifest["inventory"][name]["files_sha256"] != original_inventory[name]["files_sha256"]:
            raise ValueError(f"Validation recording {name} differs from the original study.")
    validation = [record for record in records if record.id in record_ids]
    counts = {record.id: eligible_counts(record, config) for record in validation}
    beats = assemble_beats(validation, manifest, config, counts, dict.fromkeys(record_ids, "validation"))
    if [(row["observation_id"], row["label"]) for row in beats.rows] != [
        (row["observation_id"], int(row["label"])) for row in expected
    ]:
        raise ValueError("The reconstructed validation beats differ from the saved split.")
    return beats.features, beats.labels


def decision_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    if (not labels.size or labels.shape != probabilities.shape
            or not np.all((labels == 0) | (labels == 1))
            or not np.all((probabilities >= 0) & (probabilities <= 1))):
        raise ValueError("Evaluation needs binary labels and finite probabilities between zero and one.")
    positive = labels == 1
    predicted = probabilities >= threshold
    tp = int(np.count_nonzero(positive & predicted))
    fp = int(np.count_nonzero(~positive & predicted))
    positives = int(positive.sum())
    negatives = len(labels) - positives
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "sensitivity": tp / positives if positives else None,
        "specificity": (negatives - fp) / negatives if negatives else None,
        "tp": tp, "fp": fp,
    }


def validation_probabilities(
    saved: SavedRun, config: Config, raw_features: np.ndarray, labels: np.ndarray,
) -> tuple[np.ndarray, dict]:
    transform = read_json(saved.run_dir / "transform.json")
    if tuple(transform["feature_names"]) != feature_names(config):
        raise ValueError(f"The transform and configuration disagree at {saved.run_dir}.")
    features = apply_feature_transform(raw_features, transform)
    device = setup_device(config)
    model = make_neural_model("feduab", features.shape[1], config, device)
    checkpoint = saved.run_dir / "feduab/model.pt"
    protocol = read_json(saved.external_dir / "protocol.json")
    if (protocol["model_checkpoints"]["feduab"]["sha256"] != sha256_file(checkpoint)
            or protocol["transform_sha256"] != sha256_file(saved.run_dir / "transform.json")
            or protocol["training_config_sha256"] != sha256_file(saved.run_dir / "config.json")):
        raise ValueError(f"Saved predictions and model provenance disagree at {saved.run_dir}.")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    probabilities = predict_model(model, features, config, device, derive_seed(config.seed, 32)).probability
    previous = read_json(saved.run_dir / "feduab/metrics.json")["validation"]
    actual = decision_metrics(labels, probabilities, previous["threshold"])
    if (previous["observations"] != len(labels) or previous["positives"] != int(labels.sum())
            or any(actual[key] != previous[key] for key in ("tp", "fp"))):
        raise ValueError(f"Validation decisions at the original cutoff differ at {saved.run_dir}.")
    return probabilities, previous


def threshold_for_target(positive_scores: np.ndarray, target_tp: int) -> float:
    """Highest cutoff with at least target_tp validation positives, using score >= cutoff."""
    if not positive_scores.size or not np.isfinite(positive_scores).all() or not 0 <= target_tp <= len(positive_scores):
        raise ValueError("Invalid validation scores or sensitivity target.")
    if target_tp == 0:
        return 1.0
    index = len(positive_scores) - target_tp
    return float(np.partition(positive_scores, index)[index])


def saved_predictions(saved: SavedRun, cohort: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    folder = saved.run_dir if cohort == "mitdb" else saved.external_dir / cohort
    method_dir = folder / "feduab"
    ids, labels, probabilities = [], [], []
    with (method_dir / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            ids.append(row["observation_id"])
            labels.append(int(row["label"]))
            probabilities.append(float(row["positive_probability"]))
    split = "test" if cohort == "mitdb" else "external"
    recorded = read_json(method_dir / "metrics.json")[split]
    if len(ids) != recorded["observations"] or sum(labels) != recorded["positives"]:
        raise ValueError(f"The prediction counts differ from the saved metrics at {method_dir}.")
    return ids, np.array(labels), np.array(probabilities)


def summarize_pairs(results: list[dict]) -> list[dict]:
    summary = []
    for cohort in COHORTS:
        rows = [row for row in results if row["dataset"] == cohort]
        for metric in DECISION_METRICS:
            paired = [
                (row[f"baseline_{metric}"], row[f"ablation_{metric}"]) for row in rows
                if row[f"baseline_{metric}"] is not None and row[f"ablation_{metric}"] is not None
            ]
            changes = [after - before for before, after in paired]
            summary.append({
                "dataset": cohort, "metric": metric, "n_seeds": len(changes),
                "baseline_mean": mean(before for before, _ in paired) if paired else None,
                "ablation_mean": mean(after for _, after in paired) if paired else None,
                "paired_mean_change": mean(changes) if changes else None,
                "paired_sample_sd": stdev(changes) if len(changes) > 1 else None,
            })
    return summary


def compare(study_dir: Path) -> Path:
    baseline = study_runs(study_dir, "baseline")
    ablation = study_runs(study_dir, "ablation")
    if baseline.keys() != ablation.keys():
        raise ValueError("The baseline and ablation need the same completed seed set.")
    reference = baseline[min(baseline)]
    template = Config.load(reference.run_dir / "config.json")
    raw_features, labels = validation_features(reference, template)
    split_hash = sha256_file(reference.run_dir / "observation_splits.csv")
    thresholds, results = [], []

    for seed in sorted(baseline):
        print(f"Analyzing saved FedUAB checkpoints for seed {seed}", flush=True)
        saved_pair = (baseline[seed], ablation[seed])
        for saved in saved_pair:
            if not completed(saved.run_dir) or not completed(saved.external_dir):
                raise ValueError(f"The run and external evaluation must be complete at {saved.run_dir}.")
        configs = [Config.load(saved.run_dir / "config.json") for saved in saved_pair]
        for saved, config, dropped in zip(saved_pair, configs, (False, True), strict=True):
            if config != replace(template, seed=seed, drop_r_sample=dropped, data_dir=config.data_dir):
                raise ValueError(f"The study configuration differs at {saved.run_dir}.")
            if sha256_file(saved.run_dir / "observation_splits.csv") != split_hash:
                raise ValueError(f"The saved split differs at {saved.run_dir}.")

        original_p, original_metrics = validation_probabilities(saved_pair[0], configs[0], raw_features, labels)
        ablated_p, _ = validation_probabilities(saved_pair[1], configs[1], raw_features, labels)
        target = original_metrics["tp"]
        baseline_cutoff = threshold_for_target(original_p[labels == 1], target)
        ablation_cutoff = threshold_for_target(ablated_p[labels == 1], target)
        baseline_validation = decision_metrics(labels, original_p, baseline_cutoff)
        ablation_validation = decision_metrics(labels, ablated_p, ablation_cutoff)
        thresholds.append({
            "seed": seed, "target_validation_sensitivity": original_metrics["sensitivity"],
            "baseline_original_cutoff": original_metrics["threshold"],
            "baseline_cutoff": baseline_cutoff, "ablation_cutoff": ablation_cutoff,
            "baseline_validation_sensitivity": baseline_validation["sensitivity"],
            "ablation_validation_sensitivity": ablation_validation["sensitivity"],
        })

        for cohort in COHORTS:
            old_ids, old_labels, old_p = saved_predictions(saved_pair[0], cohort)
            new_ids, new_labels, new_p = saved_predictions(saved_pair[1], cohort)
            if old_ids != new_ids or not np.array_equal(old_labels, new_labels):
                raise ValueError(f"Predictions cover different beats for {cohort}, seed {seed}.")
            original = decision_metrics(old_labels, old_p, baseline_cutoff)
            selected = decision_metrics(new_labels, new_p, ablation_cutoff)
            results.append({
                "seed": seed, "dataset": cohort,
                "observations": len(old_ids), "positives": int(old_labels.sum()),
                **{f"baseline_{key}": original[key] for key in DECISION_METRICS},
                **{f"ablation_{key}": selected[key] for key in DECISION_METRICS},
            })

    output = study_dir / "matched-sensitivity"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        for name, rows in (
            ("thresholds.csv", thresholds),
            ("per_seed.csv", results),
            ("summary.csv", summarize_pairs(results)),
        ):
            write_csv(staging / name, rows)
            (staging / name).replace(output / name)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path, help="Completed r-sample-study directory.")
    args = parser.parse_args()
    try:
        output = compare(args.study_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Matched-sensitivity check failed. {error}\n")
    print(f"Summary saved to {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
