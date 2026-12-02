"""Estimate paired SVDB rate differences by resampling whole recordings."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .experiment import write_csv
from .svdb_errors import GROUPS


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42
COUNT_COLUMNS = ("beats", "baseline_flagged", "ablation_flagged")


def load_counts(path: Path) -> tuple[np.ndarray, int]:
    """Return counts summed over the fixed training seeds, indexed by recording and beat group."""
    by_seed = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            record, group = row["record_id"], row["annotation_group"]
            beats, baseline, ablation = (int(row[name]) for name in COUNT_COLUMNS)
            key = record, group
            if (not record or group not in GROUPS or key in by_seed[seed] or beats <= 0
                    or not (0 <= baseline <= beats and 0 <= ablation <= beats)):
                raise ValueError(f"Invalid SVDB counts for seed {seed}, recording {record}, group {group}.")
            by_seed[seed][key] = beats, baseline, ablation
    if not by_seed:
        raise ValueError(f"No matched SVDB counts in {path}.")

    first = next(iter(by_seed.values()))
    support = {key: counts[0] for key, counts in first.items()}
    recordings = sorted({record for record, _ in first})
    record_indices = {record: index for index, record in enumerate(recordings)}
    group_indices = {group: index for index, group in enumerate(GROUPS)}
    pooled = np.zeros((len(recordings), len(GROUPS), len(COUNT_COLUMNS)), dtype=np.int64)
    for seed, rows in by_seed.items():
        if {key: counts[0] for key, counts in rows.items()} != support:
            raise ValueError(f"Matched SVDB beat counts differ across training seeds at seed {seed}.")
        for (record, group), counts in rows.items():
            pooled[record_indices[record], group_indices[group]] += counts
    return pooled, len(by_seed)


def summarize(pooled: np.ndarray, n_training_seeds: int) -> list[dict]:
    n_records = len(pooled)
    groups = {group: pooled[:, index] for index, group in enumerate(GROUPS)}
    groups = {"all_abnormal": groups["S"] + groups["V"] + groups["F"], **groups}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Each row contains the multiplicities for one shared draw of n_records recordings.
    weights = rng.multinomial(n_records, np.full(n_records, 1 / n_records), size=BOOTSTRAP_DRAWS)

    summary = []
    for group, counts in groups.items():
        beats, baseline, ablation = counts.sum(axis=0).tolist()
        contributing_records = int(np.count_nonzero(counts[:, 0]))
        drawn_beats, drawn_baseline, drawn_ablation = (weights @ counts).T
        valid = drawn_beats > 0
        lower, upper = None, None
        if contributing_records >= 2 and valid.any():
            changes = 100 * (drawn_ablation[valid] - drawn_baseline[valid]) / drawn_beats[valid]
            lower, upper = np.quantile(changes, (0.025, 0.975)).tolist()
        summary.append({
            "annotation_group": group,
            "metric": "false_positive_rate" if group == "N" else "sensitivity",
            "beats": beats // n_training_seeds, "n_records": n_records,
            "records_with_group": contributing_records, "n_training_seeds": n_training_seeds,
            "baseline_rate": baseline / beats if beats else None,
            "ablation_rate": ablation / beats if beats else None,
            "change_pp": 100 * (ablation - baseline) / beats if beats else None,
            "lower_95_pp": lower, "upper_95_pp": upper,
            "draws": BOOTSTRAP_DRAWS, "valid_draws": int(valid.sum()), "bootstrap_seed": BOOTSTRAP_SEED,
        })
    return summary


def bootstrap(study_dir: Path) -> Path:
    directory = study_dir / "matched-sensitivity/svdb-errors"
    pooled, n_training_seeds = load_counts(directory / "per_seed.csv")
    rows = summarize(pooled, n_training_seeds)
    output = directory / "record_bootstrap.csv"
    with TemporaryDirectory(dir=directory) as staging:
        staged = Path(staging) / output.name
        write_csv(staged, rows)
        staged.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path, help="Study directory with the saved SVDB error report.")
    args = parser.parse_args()
    try:
        output = bootstrap(args.study_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"SVDB recording bootstrap failed. {error}\n")
    print(f"Recording bootstrap saved to {output}")


if __name__ == "__main__":
    main()
