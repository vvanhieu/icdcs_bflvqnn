# FedUAB ECG baselines

Run centralized logistic regression, random forest and an MLP alongside FedAvg, FedProx and FedUAB for offline ECG beat classification. All methods in a run share ECG features, observation IDs and group-disjoint train, validation and test splits. The federated methods also share the training clients and their round-by-round participation schedule.

## Downloads

- [FedUAB ECG v0.2 source and smoke-test results](downloads/FedUAB-main-ECG-v0.2.zip)
- [Original FedUAB source archive](reference/FedUAB-main.zip)

## Setup and CPU smoke test

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository or extracted source archive, run

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m feduab_ecg --config configs/smoke.json
```

The smoke config generates ECG-like signals locally and runs two federated rounds. Look for `status.json` with state `completed` and `comparison.csv` under the printed run directory. The locked install uses a CPU PyTorch wheel on Linux and Windows. The cloud validation used Linux x86-64.

## Run on local PhysioNet data

1. Download the official MIT-BIH Arrhythmia Database 1.0.0 and extract it so `data/mitdb/RECORDS` and files such as `data/mitdb/100.hea`, `100.dat` and `100.atr` are present. Use `data_dir` in the config for a different location. Paths in configs are relative to the working directory. [PhysioNet MIT-BIH dataset](https://physionet.org/content/mitdb/1.0.0/)
2. Run the two-round check on the full local dataset, then use the longer comparison config when ready.

```sh
uv run --locked python -m feduab_ecg --config configs/mitdb-smoke.json
uv run --locked python -m feduab_ecg --config configs/mitdb.json
```

The `mitdb` profile checks the complete record list and groups the documented repeat-subject records 201 and 202 together. The loader records lead availability, annotation counts, exclusion reasons and SHA-256 fingerprints of the local files. The release field identifies the expected dataset release. [MIT-BIH directory introduction](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm)

For another compatible local dataset or a subset, set `"dataset": "wfdb"`, `"data_dir"` and `"groups_csv"`. Supply flat, single-segment WFDB records with `.atr` annotations and a `RECORDS` file. The CSV must contain `record_id,group_id` and map every listed record exactly once. Use a verified patient or recording group and reuse its ID across all matching records. This profile treats grouping as user-supplied provenance. The loader requires lead II or MLII and a supported physical unit.

## Comparison protocol

- ECG features use a fixed annotated beat window with 250 ms before and 400 ms after the reference annotation by default. The pipeline converts the selected lead to mV, resamples to 256 Hz with anti-aliasing and applies a 0.5–40 Hz zero-phase Butterworth bandpass. The order-four prototype gives an order-eight bandpass before forward–backward application. It drops incomplete windows and extracts morphology, QRS and RR features.
- The negative label is the selected AAMI-style N group `N L R e j`. The positive label combines the S, V and F groups `A a J S V E F`. Paced, unclassifiable and unsupported annotation symbols are excluded. RR features use recognized beat timing, including beats outside the classification target. The use of reference annotations, next RR interval and zero-phase filtering makes this an offline benchmark.
- The data split targets 70/15/15 **by group** and requires both labels in all three splits. Whole training groups are assigned to clients to balance sample counts while retaining their observed label proportions. All eligible training rows are assigned exactly once. The simulation fits median imputation and standardization on pooled training features, then applies those same statistics to every split and model.
- The neural models share layer widths and initial point weights or posterior means. FedAvg averages client states by sample count. FedProx uses the squared proximal penalty. FedUAB broadcasts the global posterior as both the local initialization and the frozen KL prior, optimizes Gaussian means and dispersions, and combines client posteriors by sample-size-weighted Gaussian precision. `train_mc_samples` selects the FedUAB training draw count. Predictive probabilities average `eval_mc_samples` posterior draws.
- Selection uses validation average precision, with the first step winning ties. Each selected model predicts the held-out test set once. Classification uses a fixed 0.5 threshold. The calibration CSV contains equal-width positive-class probability bins, including empty bins. Parameter payload counts represent broadcast plus upload tensor bytes for the simulated communication rounds.

For each run, `results/<dataset>/<run-id>/` contains the resolved configuration, provenance, exact split and client manifests, settings used to transform the data, a comparison table, and per-method metrics, predictions, histories and saved model weights. FedUAB predictions also include aleatoric and epistemic variance, predictive entropy and mutual information. Use `--output-dir` to choose a different result root.

The original FedUAB archive is in `reference/`. See the [source audit](docs/ORIGINAL_CODE_AUDIT.md) for the adaptation choices and the [test report](docs/TEST_REPORT.md) for validation evidence.
