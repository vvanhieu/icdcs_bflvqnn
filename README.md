# FedUAB ECG baselines

Run centralized logistic regression, random forest and an MLP alongside FedAvg, FedProx and FedUAB for offline ECG beat classification. Train and select models on MIT-BIH, and measure how they transfer to SVDB and INCART. All methods use the same ECG features and observations. The federated methods also share the training clients and their participation schedule.

## Downloads

- [FedUAB ECG Windows source with the Qiskit encoding runner](https://github.com/vvanhieu/icdcs_bflvqnn/raw/refs/heads/main/downloads/FedUAB-main-ECG-Windows-ac55777.zip)
- [FedUAB ECG v0.4 full source and smoke-test results](https://github.com/vvanhieu/icdcs_bflvqnn/raw/refs/heads/main/downloads/FedUAB-main-ECG-v0.4.zip)
- [Original FedUAB source archive](https://github.com/vvanhieu/icdcs_bflvqnn/raw/refs/heads/main/reference/FedUAB-main.zip)

## Setup and CPU smoke test

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository or extracted source archive, run

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m feduab_ecg --config configs/smoke.json
```

The smoke config generates ECG-like signals locally and runs two federated rounds. Look for `status.json` with state `completed` and `comparison.csv` under the printed run directory. The locked install uses a CPU PyTorch wheel on Linux and Windows. The cloud validation used Linux x86-64.

## Train on MIT-BIH and validate on SVDB and INCART

Keep the three PhysioNet 1.0.0 folders together. Each folder should contain the extracted `.hea`, `.dat` and `.atr` files directly. Set `DATA_ROOT` to the actual parent if these folders are outside the current project.

```text
data/
├── mit-bih-arrhythmia-database-1.0.0/
├── mit-bih-supraventricular-arrhythmia-database-1.0.0/
└── incartdb-1.0.0/
```

Check the paths and required files before launching training. The check prints the resolved record folder for each dataset. The loader accepts the short names `mitdb`, `svdb` and `incartdb`, versioned names such as `svdb-1.0.0`, and nested PhysioNet download folders. If a dataset is stored elsewhere or there are two complete copies, pass its exact WFDB file directory using `--mitdb-dir`, `--svdb-dir` or `--incartdb-dir`. Use the same folder options when running training or external validation.

```sh
DATA_ROOT="data"
uv run --locked python -m feduab_ecg --check-data --data-root "$DATA_ROOT"
```

Run the two-round config first as a quick workflow check. The full comparison uses all six methods and 100 federated rounds. Both commands process every eligible observation in the three releases.

```sh
uv run --locked python -m feduab_ecg --config configs/mitdb-smoke.json --data-root "$DATA_ROOT" --external svdb incartdb
uv run --locked python -m feduab_ecg --config configs/mitdb.json --data-root "$DATA_ROOT" --external svdb incartdb
```

To train MIT-BIH by itself, omit `--external`. You can then run external validation from the printed MIT-BIH run directory. Use a run produced by this project. Pass `--external svdb` or `--external incartdb` to evaluate only one cohort.

```sh
uv run --locked python -m feduab_ecg --validate-run "results/mitdb/<run-id>" --data-root "$DATA_ROOT"
```

The external `comparison.csv` includes MIT-BIH held-out results alongside SVDB and INCART results, with the checkpoint selected on MIT-BIH. The external stages reuse that checkpoint, the MIT-BIH training medians and scaling statistics, and the original threshold. Each external directory contains a dataset inventory, calibration bins, metrics and per-beat predictions. Its `protocol.json` records the used checkpoint and transform hashes. Results appear in `results/mitdb/<run-id>/external/<validation-id>/`.

| Dataset | Expected records | Channel selection |
| --- | ---: | --- |
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/) | 48 | MLII or II, with V5 for records 102 and 104 when needed |
| [MIT-BIH Supraventricular Arrhythmia](https://physionet.org/content/svdb/1.0.0/) | 78 | MLII or II if named, otherwise ECG1 or the first recorded channel |
| [St Petersburg INCART](https://physionet.org/content/incartdb/1.0.0/) | 75 | Lead II, with MLII accepted if identified |

The loader uses the release's `RECORDS` list when present and checks the complete record count and required files. The manifest shows the actual selected channel, source sampling rate, beat counts, exclusion reasons and file fingerprints. MIT-BIH records 201 and 202 share a group. The external scores are beat-level, with record coverage reported and patient or source-Holter links unresolved. SVDB's generic channel label and MIT-BIH's V5 fallback represent lead differences. [MIT-BIH directory introduction](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm)

For another compatible local dataset or a subset, set `"dataset": "wfdb"`, `"data_dir"` and `"groups_csv"`. Supply flat, single-segment WFDB records with `.atr` annotations and a `RECORDS` file. The CSV must contain `record_id,group_id` and map every listed record exactly once. Use a verified patient or recording group and reuse its ID across all matching records. This profile treats grouping as user-supplied provenance. The loader requires lead II or MLII and a supported physical unit.

## Five-seed baseline and signed R-sample ablation

Start from the completed seed-42 MIT-BIH baseline with both external cohorts evaluated. Earlier v0.3 and v0.3.1 runs are supported. Use the original run's absolute path when the results are in another project folder.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.study \
  --reference-run "/path/to/results/mitdb/<completed-seed-42-run>"
```

The study reads the recorded WFDB paths and checks their file hashes. It searches the reference project's `results` tree for completed, compatible baseline runs and fills in missing seeds 42–46. It uses one run per seed, starting with the supplied seed-42 reference. Run the same command again to continue from saved runs. Add `--baseline-only` to finish and review the baseline first. Add `--reference-external` to choose a particular completed two-cohort evaluation if there are several. The default uses the earliest complete match.

The ablation drops only the signed amplitude at the annotated R position, `r_sample_mv`, from all three cohorts. It refits the 13-feature imputation and scaling on MIT-BIH training data, then trains the same methods with the same seed, splits, and client schedule as the matching baseline. The SVDB ablation is exploratory because its feature audit motivated the change. To apply this feature selection in an ordinary config file, set `"drop_r_sample": true`.

Reports appear under `results/r-sample-study/` by default. Each phase has `per_seed.csv` with the run locations and metrics, `summary.csv` with the mean and sample standard deviation, and `paired_differences.csv` with paired means and sample standard deviations by dataset. The baseline pairs FedUAB with FedAvg and random forest. The ablation reports the 13-feature score minus the 14-feature baseline score for each method and seed. Higher AP and lower NLL and Brier are favorable. Precision, sensitivity, and specificity use the same fixed 0.5 threshold. `n_seeds` counts available values and precision can be undefined when the model flags zero positives. The standard deviations measure seed variability on the fixed split.

### Decision thresholds at matched validation sensitivity

After both phases finish, use the saved checkpoints, MIT-BIH recordings and prediction files to compare the two FedUAB variants at the same MIT-BIH validation sensitivity target.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.operating_point \
  --study-dir "/path/to/results/r-sample-study"
```

For each seed, the baseline's validation sensitivity at 0.5 sets the target. The command selects the highest cutoff for each variant that reaches at least that sensitivity on MIT-BIH validation. Tied scores can produce a sensitivity above the target. It applies each cutoff directly to saved predictions for MIT-BIH held-out, SVDB and INCART. `matched-sensitivity/thresholds.csv` shows the selected cutoffs and achieved validation sensitivities. `per_seed.csv` and `summary.csv` in the same directory show precision, sensitivity, specificity, and true and false positive counts. Paired changes use ablation minus baseline.

### SVDB errors by beat group and recording

Use the saved matched-sensitivity cutoffs to locate changes in SVDB misses and false positives.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.svdb_errors \
  --study-dir "/path/to/results/r-sample-study"
```

Reports go to `matched-sensitivity/svdb-errors/`. `by_beat_group.csv` shows the false-positive rate for N and sensitivity for S, V and F, with the beat count in each group. `mean_error_change` counts additional false positives for N and additional missed beats for S, V and F, averaged over the seeds. `by_record.csv` shows mean changes in missed beats and false positives and orders recordings by the increase in misses. `per_seed.csv` provides the flagged counts for each seed, record and beat group.

### SVDB recording bootstrap

After the error breakdown, estimate recording-level variability from its saved counts.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.svdb_bootstrap \
  --study-dir "/path/to/results/r-sample-study"
```

Each of 10,000 draws resamples whole SVDB recordings with replacement. A draw uses the same recordings for all beat groups, both variants, and all saved training seeds. Rates weight beats equally within each draw. `record_bootstrap.csv` in the error report directory gives the ablation-minus-baseline change in percentage points, with the 2.5th and 97.5th percentiles. Interval bounds use draws containing the relevant beats and require that at least two recordings contain the group. These exploratory intervals describe recording-level variation conditional on the trained models and their MIT-BIH cutoffs.

### Save the classical reference for a matched comparison

Create the reference after the baseline phase finishes. The command reads the saved 14-feature runs and records paths and hashes for their split, base feature transform, per-seed client schedules, data inventories, and FedUAB checkpoints and scores.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.reference \
  --study-dir "/path/to/results/r-sample-study"
```

The reference is `classical_reference.json` in the study directory. Use its files to carry the same seeds, observations, client membership, round schedules and external cohorts into a later matched run. Keep the linked files with the study. For a comparison on four compact inputs, fit one projection on the MIT-BIH training split and use it for both the compact classical and quantum models. Record the projection separately or as extra metadata alongside the original feature transform.

Once a comparison run has saved the usual training and two-cohort evaluation manifests, check it against the reference.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.reference \
  --study-dir "/path/to/results/r-sample-study" \
  --check-run "/path/to/comparison/training-run" "/path/to/comparison/external-run"
```

The stage guide covers selective inference, adaptive ECG preprocessing, independent and combined federation, NSTDB robustness, and posterior and resource sweeps. It includes smoke and full-data commands and the files needed to reproduce the classical benchmark. [Classical stages 1.5–1.10](docs/CLASSICAL_STAGES.md)

## Gaussian FedUAB-VQNN

The S5 baseline uses Dense-Angle circuits with data re-uploading and Z/ZZ expectations. It compares FedAvg and Gaussian FedUAB in circuit and classical models that share the same compact input transform. The guide includes a synthetic Q4–L2 check and a Q6–L4 run using the saved MIT-BIH split and client schedule. [Gaussian FedUAB-VQNN](docs/GAUSSIAN_FEDUAB_VQNN.md)

## Comparison protocol

- ECG features use a fixed annotated beat window with 250 ms before and 400 ms after the reference annotation by default. The pipeline converts the selected lead to mV, resamples to 256 Hz with anti-aliasing and applies a 0.5–40 Hz zero-phase Butterworth bandpass. The order-four prototype gives an order-eight bandpass before forward–backward application. It drops incomplete windows and extracts morphology, QRS and RR features.
- The negative label is the selected AAMI-style N group `N L R e j`. The positive label combines the S, V and F groups `A a J S V E F`. Paced, unclassifiable and unsupported annotation symbols are excluded. RR features use recognized beat timing, including beats outside the classification target. The use of reference annotations, next RR interval and zero-phase filtering makes this an offline benchmark.
- The data split targets 70/15/15 **by group** and requires both labels in all three splits. Whole training groups are assigned to clients to balance sample counts while retaining their observed label proportions. All eligible training rows are assigned exactly once. The simulation fits median imputation and standardization on pooled training features, then applies those same statistics to every split and model.
- The neural models share layer widths and initial point weights or posterior means. FedAvg averages client states by sample count. FedProx uses the squared proximal penalty. FedUAB broadcasts the global posterior as both the local initialization and the frozen KL prior, optimizes Gaussian means and dispersions, and combines client posteriors by sample-size-weighted Gaussian precision. `train_mc_samples` selects the FedUAB training draw count. Predictive probabilities average `eval_mc_samples` posterior draws.
- Selection uses validation average precision, with the first step winning ties. Each selected model predicts the held-out test set once. Classification uses a fixed 0.5 threshold. The calibration CSV contains equal-width positive-class probability bins, including empty bins. Parameter payload counts represent broadcast plus upload tensor bytes for the simulated communication rounds.

For each run, `results/<dataset>/<run-id>/` contains the resolved configuration, provenance, exact split and client manifests, settings used to transform the data, a comparison table, and per-method metrics, predictions, histories and saved model weights. FedUAB predictions also include aleatoric and epistemic variance, predictive entropy and mutual information. Use `--output-dir` to choose a different result root.

The original FedUAB archive is in `reference/`. See the [source audit](docs/ORIGINAL_CODE_AUDIT.md) for the adaptation choices and the [test report](docs/TEST_REPORT.md) for validation evidence.
