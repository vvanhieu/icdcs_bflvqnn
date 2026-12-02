"""Break down matched-sensitivity SVDB decisions by beat group and recording."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import SYMBOL_GROUP
from .experiment import write_csv
from .operating_point import study_runs


GROUPS = ("N", "S", "V", "F")
VARIANTS = ("baseline", "ablation")
beat_identity = itemgetter("observation_id", "record_id", "annotation", "annotation_group", "label")


def seed_rows(path: Path, dataset: str | None = None) -> dict[int, dict]:
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if dataset is not None and row["dataset"] != dataset:
                continue
            seed = int(row["seed"])
            if seed in rows:
                raise ValueError(f"Duplicate seed {seed} in {path}.")
            rows[seed] = row
    return rows


def count_paired_decisions(
    baseline: Path, ablation: Path, baseline_cutoff: float, ablation_cutoff: float,
) -> tuple[dict[tuple[str, str], Counter[str]], str]:
    counts = defaultdict(Counter)
    seen = set()
    identity_hash = sha256()
    with (baseline.open(encoding="utf-8", newline="") as old_stream,
          ablation.open(encoding="utf-8", newline="") as new_stream):
        for old, new in zip(csv.DictReader(old_stream), csv.DictReader(new_stream), strict=True):
            identity = beat_identity(old)
            beat, record, annotation, group, label = identity
            if identity != beat_identity(new) or beat in seen:
                raise ValueError(f"SVDB predictions do not uniquely match at {beat}.")
            if (group not in GROUPS or group != SYMBOL_GROUP.get(annotation)
                    or label != str(int(group != "N"))):
                raise ValueError(f"Unexpected annotation group or label at {beat}.")
            old_score = float(old["positive_probability"])
            new_score = float(new["positive_probability"])
            if not (0 <= old_score <= 1 and 0 <= new_score <= 1):
                raise ValueError(f"Invalid probability at {beat}.")
            seen.add(beat)
            identity_hash.update(("\0".join(identity) + "\n").encode("utf-8"))
            tally = counts[record, group]
            tally["beats"] += 1
            tally["baseline_flagged"] += int(old_score >= baseline_cutoff)
            tally["ablation_flagged"] += int(new_score >= ablation_cutoff)
    if not counts:
        raise ValueError(f"No saved SVDB predictions in {baseline}.")
    return counts, identity_hash.hexdigest()


def verify_totals(groups: defaultdict[str, Counter[str]], expected: dict, seed: int) -> None:
    normal = groups["N"]
    abnormal = groups["S"] + groups["V"] + groups["F"]
    totals = {"observations": normal["beats"] + abnormal["beats"], "positives": abnormal["beats"]}
    for variant in VARIANTS:
        totals[f"{variant}_fp"] = normal[f"{variant}_flagged"]
        totals[f"{variant}_tp"] = abnormal[f"{variant}_flagged"]
    if any(total != int(expected[name]) for name, total in totals.items()):
        raise ValueError(f"SVDB decisions differ from the saved matched-sensitivity totals for seed {seed}.")


def summarize_groups(groups: defaultdict[str, Counter[str]], n_seeds: int) -> list[dict]:
    summary = []
    for group in GROUPS:
        counts = groups[group]
        beats = counts["beats"]
        baseline = counts["baseline_flagged"]
        ablation = counts["ablation_flagged"]
        baseline_errors = baseline if group == "N" else beats - baseline
        ablation_errors = ablation if group == "N" else beats - ablation
        summary.append({
            "annotation_group": group, "beats": beats // n_seeds, "n_seeds": n_seeds,
            "metric": "false_positive_rate" if group == "N" else "sensitivity",
            "baseline_rate": baseline / beats if beats else None,
            "ablation_rate": ablation / beats if beats else None,
            "change_pp": 100 * (ablation - baseline) / beats if beats else None,
            "baseline_mean_errors": baseline_errors / n_seeds,
            "ablation_mean_errors": ablation_errors / n_seeds,
            "mean_error_change": (ablation_errors - baseline_errors) / n_seeds,
        })
    return summary


def summarize_records(counts: defaultdict[tuple[str, str], Counter[str]], n_seeds: int) -> list[dict]:
    summary = []
    for record in sorted({record for record, _ in counts}):
        normal = counts[record, "N"]
        abnormal = counts[record, "S"] + counts[record, "V"] + counts[record, "F"]
        row = {
            "record_id": record, "normal_beats": normal["beats"] // n_seeds,
            "abnormal_beats": abnormal["beats"] // n_seeds, "n_seeds": n_seeds,
        }
        for error, group_counts in (("fn", abnormal), ("fp", normal)):
            baseline = group_counts["baseline_flagged"]
            ablation = group_counts["ablation_flagged"]
            if error == "fn":
                baseline, ablation = group_counts["beats"] - baseline, group_counts["beats"] - ablation
            row[f"baseline_mean_{error}"] = baseline / n_seeds
            row[f"ablation_mean_{error}"] = ablation / n_seeds
            row[f"mean_{error}_change"] = (ablation - baseline) / n_seeds
        summary.append(row)
    return sorted(summary, key=lambda row: -row["mean_fn_change"])


def audit(study_dir: Path) -> Path:
    baseline = study_runs(study_dir, "baseline")
    ablation = study_runs(study_dir, "ablation")
    matched = study_dir / "matched-sensitivity"
    thresholds = seed_rows(matched / "thresholds.csv")
    reference = seed_rows(matched / "per_seed.csv", "svdb")
    if not (baseline.keys() == ablation.keys() == thresholds.keys() == reference.keys()):
        raise ValueError("The study and matched-sensitivity reports must cover the same seeds.")

    expected_identity = None
    per_seed = []
    records = defaultdict(Counter)
    groups = defaultdict(Counter)
    for seed in sorted(baseline):
        print(f"Reading saved SVDB predictions for seed {seed}", flush=True)
        baseline_cutoff, ablation_cutoff = (float(thresholds[seed][f"{variant}_cutoff"]) for variant in VARIANTS)
        if not (0 <= baseline_cutoff <= 1 and 0 <= ablation_cutoff <= 1):
            raise ValueError(f"Invalid matched-sensitivity cutoff for seed {seed}.")
        counts, identity = count_paired_decisions(
            baseline[seed].external_dir / "svdb/feduab/predictions.csv",
            ablation[seed].external_dir / "svdb/feduab/predictions.csv",
            baseline_cutoff, ablation_cutoff,
        )
        if expected_identity is None:
            expected_identity = identity
        elif identity != expected_identity:
            raise ValueError(f"SVDB observation identities or labels differ for seed {seed}.")

        seed_groups = defaultdict(Counter)
        for (record, group), tally in sorted(counts.items()):
            seed_groups[group].update(tally)
            records[record, group].update(tally)
            groups[group].update(tally)
            per_seed.append({"seed": seed, "record_id": record, "annotation_group": group, **tally})
        verify_totals(seed_groups, reference[seed], seed)

    output = matched / "svdb-errors"
    output.mkdir(exist_ok=True)
    reports = (
        ("by_beat_group.csv", summarize_groups(groups, len(baseline))),
        ("by_record.csv", summarize_records(records, len(baseline))),
        ("per_seed.csv", per_seed),
    )
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        for name, rows in reports:
            write_csv(staging / name, rows)
        for name, _ in reports:
            (staging / name).replace(output / name)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path, help="Study directory with matched-sensitivity results.")
    args = parser.parse_args()
    try:
        output = audit(args.study_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"SVDB error analysis failed. {error}\n")
    print(f"Reports saved to {output}")


if __name__ == "__main__":
    main()
