# Classical FedUAB-ECG stages 1.5–1.10

The five-seed 14-feature study already covers MIT-BIH training and held-out evaluation, with whole-cohort external evaluation on SVDB and INCART. Use its `baseline/` results as the reference and its `ablation/` results for the exploratory signed R-sample analysis. The extension commands below use the saved study directory and write their own reports.

| Stage | What the code covers | Evidence for a full classical release |
| --- | --- | --- |
| 1.5 Bayesian uncertainty | NLL, Brier score, reliability bins, variance decomposition, error-detection AUROC and AP, and risk–coverage analysis | Run the uncertainty reports on the saved five-seed baseline |
| 1.6 ECG preprocessing | Nine candidate windows, train-selected and record-adaptive modes, frequency, Haar wavelet, signal-quality and dependency features, and train-fitted filtering and ranking | Select on MIT-BIH validation, then evaluate the selected configuration on the fixed held-out and external cohorts |
| 1.7 Federated heterogeneity | Independent MIT-BIH, SVDB and INCART training and combined training with cohort-specific clients | Use verified record-to-subject or source-Holter group maps for primary SVDB and INCART training results |
| 1.8 Robustness | NSTDB trace injection on frozen models and a grouped client-size and participation comparison | Run the real NSTDB traces and the five-seed client comparisons |
| 1.9 Resource and convergence evaluation | Fixed-checkpoint posterior sampling sweep, training timings, round histories and simulated parameter payloads | Run the sweep on the saved checkpoints for all three cohorts |
| 1.10 Classical reference freeze | Original 14-feature model and scores, split and client manifests, feature transform, source environments and recording inventories pinned by checksum | Archive the reference and the full stage results after reviewing the observed outcomes |

The stage commands have generated-WFDB verification. The full-data extension results and the formal v1.0 release are pending.

## Use the saved completed study

In the code checkout, point `STUDY` to the results on your Mac. The paths in the study link to the original run directories and extracted WFDB datasets.

```sh
STUDY="$HOME/Documents/ICDCS2027/BFL-VQNN/FedUAB-main-ECG-v0.3/results/r-sample-study"
DATA_ROOT="$HOME/Documents/ICDCS2027/BFL-VQNN/FedUAB-main-ECG-v0.3/data"

uv run --locked --python 3.12 python -m feduab_ecg.reference --study-dir "$STUDY"
```

## 1.5 Bayesian uncertainty evaluation

```sh
uv run --locked --python 3.12 python -m feduab_ecg.uncertainty --study-dir "$STUDY"
```

`uncertainty/calibration.csv` reports probability scores and the maximum residual in the binary variance identity `aleatoric + epistemic = p̄(1 − p̄)`. The existing per-model `calibration_bins.csv` files contain the equal-width reliability bins. The variance decomposition uses the population variance of the sampled probabilities.

`error_detection.csv` measures how each uncertainty score ranks classification errors. `risk_coverage.csv` shows accuracy, sensitivity and specificity among the retained beats alongside achieved coverage. The decisions use the saved source cutoff. Each coverage point retains tied uncertainty scores together. AURC uses the right-endpoint risk across successive attainable coverage levels.

## 1.6 Adaptive multi-window preprocessing

```sh
uv run --locked --python 3.12 python -m feduab_ecg.classical_study \
  --study-dir "$STUDY" --stage preprocessing --smoke
uv run --locked --python 3.12 python -m feduab_ecg.classical_study \
  --study-dir "$STUDY" --stage selected-features --smoke
```

The first command compares configurations with logistic regression on MIT-BIH validation. The second trains the chosen configuration and evaluates its held-out and external cohorts. Omit `--smoke` from both to search all budgets and run the saved training seeds. The full search includes the fixed single-window baseline, fixed multi-window, training-selected multi-window with budgets of 4, 8, 16, 32, 64 and full, and a separately reported record-adaptive configuration. `validation.csv` records the requested and actual dimensions when correlation filtering leaves fewer columns than a requested budget.

Window lengths are 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5 and 2.0 seconds around an annotation on the harmonised signal. The pipeline subtracts the pre-centre median in each segment. The five window criteria are median correlation to a waveform template, median binned normalized mutual information of successive segments, amplitude entropy, a Savitzky–Golay signal-to-residual power proxy, and stability of segment RMS and successive RR differences. The score uses min–max normalisation and weights of 0.25, 0.20, 0.15, 0.20 and 0.20. Equal scores prefer shorter windows. The default adaptive selection retains three windows. `window_scores.json` records the criteria and `transform.json` records the selected protocol. Record adaptation uses the recording signal and annotation positions at evaluation time and is an offline comparison.

Each selected window supplies morphology, relative FFT band powers and spectral frequencies, three-level Haar energies, signal-quality proxies, and dependency features. The dependencies use waveform, first and second differences, Hilbert envelope and local energy. Graph edges use absolute Pearson correlation at or above 0.5. The graph features report density and node strength. Mean, standard deviation, minimum and maximum fuse corresponding window features. Existing RR features are included in the pool. Edge beats remain eligible and missing features use training medians. Training-only filtering removes constant and redundant columns, ranks the remaining columns using binned mutual information or Pearson relevance, and fits robust or standard scaling. The run saves the feature names, selected columns and all fitted statistics.

The JSON fields `window_mode`, `window_count`, `fixed_windows`, `window_weights`, `feature_families`, `feature_budget`, `correlation_limit`, `feature_ranking` and `feature_scaling` control sensitivity analyses. Zero weight removes a window criterion. Adjust the feature-family list for component ablations. The default `single` mode uses the original 14-feature pipeline.

## 1.7 Independent and combined federation

```sh
uv run --locked --python 3.12 python -m feduab_ecg.classical_study \
  --study-dir "$STUDY" --stage federation --data-root "$DATA_ROOT" --record-groups --smoke
```

This checks the four training paths with generated or local recordings. `--record-groups` treats each unresolved SVDB and INCART recording as a group, so use this mode for exploratory runs. For the primary full experiments, supply `--svdb-groups` and `--incartdb-groups` and omit `--record-groups` and `--smoke`. Each CSV maps the cohort’s complete record list through `record_id,group_id`. Use verified links for excerpts from the same recording or subject. MIT-BIH uses the stored 201/202 shared group rule. [INCART release information](https://physionet.org/content/incartdb/1.0.0/)

Combined training splits groups within each cohort, fits one shared transform on the pooled training split, and assigns clients within cohorts. `client_profile.csv` gives per-client dataset and annotation-group counts. Combined runs add `cohort_comparison.csv` for the held-out part of each cohort. Whole-cohort SVDB and INCART scores from the original MIT-BIH baseline remain the transfer comparison.

## 1.8 ECG noise and client robustness

Set `NSTDB` to the directory containing the official NSTDB `bw`, `ma` and `em` WFDB headers and signal files. These are baseline wander, muscle artifact and electrode motion traces. [NSTDB release](https://physionet.org/content/nstdb/1.0.0/)

```sh
NSTDB="$DATA_ROOT/nstdb-1.0.0"

# Fetch the three traces if they are absent.
uv run --locked --python 3.12 python - "$NSTDB" <<'PY'
import sys

import wfdb

wfdb.dl_database("nstdb", sys.argv[1], records=["bw", "ma", "em"], annotators=[])
PY

uv run --locked --python 3.12 python -m feduab_ecg.noise_robustness \
  --study-dir "$STUDY" --noise-root "$NSTDB" --seeds 42 --cohorts mitdb --snr 24 0

uv run --locked --python 3.12 python -m feduab_ecg.classical_study \
  --study-dir "$STUDY" --stage clients --smoke
```

The full noise command omits `--seeds`, `--cohorts` and `--snr`. It uses the clean setting and 24, 18, 12, 6 and 0 dB for each noise type. It resamples the noise trace to each ECG’s native rate and scales centered powers before ECG harmonisation. A seeded offset per recording and noise type defines the same trace segment across SNR levels and model seeds. The trained models, imputation, scaling, annotations and classification cutoffs stay fixed across conditions. The default methods are FedUAB and FedAvg. `--methods` selects other saved models. The report includes overall and S, V and F sensitivity.

The client study crosses balanced and quantity-imbalanced group allocations with reference and reduced participation. It keeps each training group entirely within one client and each held-out group in its original split. Remove `--smoke` for the five-seed round budget. `runs.csv` links to each configuration, client counts and validation and test metrics.

## 1.9 Posterior sampling and resources

```sh
uv run --locked --python 3.12 python -m feduab_ecg.posterior_sweep --study-dir "$STUDY"
```

The default sampling budgets are 1, 2, 5, 10, 20, 30, 50 and 100. Each budget uses a prefix of the same seeded posterior draws for a fixed checkpoint and cohort. `posterior_samples.csv` records average probability differences from the largest budget, uncertainty, AP, calibration and inference time. The one-draw case leaves posterior variance components blank. This measures Monte Carlo convergence for the saved models.

`training_resources.csv` collects saved preprocessing and training time, inference time, trainable parameters and parameter payload bytes. `round_history.csv` records validation AP, loss, timing, aggregation, client participation and the selected checkpoint. The payload is the tensor size of simulated broadcast and upload.

## 1.10 Classical v1.0 release evidence

Keep `classical_reference.json`, its linked files, the original reports and the full extension outputs together. Archive the code revision and `uv.lock` with the experiment. Review five-seed results, coverage and held-out identities for every condition before assigning the v1.0 release. Use the 14-feature FedUAB as the initial classical reference and document the selected preprocessing comparison and exploratory signed R-sample ablation alongside it.
