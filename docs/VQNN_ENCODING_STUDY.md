# Quantum-only MIT-BIH encoding study

The Stage A audit reads the original run directories and writes SHA-256 references for configurations, split and client manifests, checkpoints, predictions, and scores. Use the study archive on the Mac to verify the five-seed classical benchmark. The cloud pilot can audit the saved real MIT-BIH quantum run and the classical artifacts available beside it. The audit records its coverage in `classical_reference.json`.

The encoding runner accepts the four quantum method identifiers. Fitting calls the existing minibatch update and server aggregation functions. The checked source files for classical training and preprocessing are recorded in the audit. After the pilot, `reference_audit.json` records the second checksum check.

## Run on the Mac archive

This block uses the completed 100-round full-angle Q6–L4 run as the source of the ranked features, split, and archived schedule. It writes a timestamped experiment under `vqnn/quantum-only/encoding`. Add `--audit-only` to the last command to collect the archive checksums without training.

```zsh
(
  set -e
  PROJECT="$HOME/Documents/ICDCS2027/BFL-VQNN/FedUAB-main-ECG-v0.3"
  STUDY="$PROJECT/results/r-sample-study"
  CODE="$(dirname "$PROJECT")/FedUAB-study-v0.4"
  QREF="$STUDY/vqnn/q6-l4/full-angle-100-rounds/20261203T043153Z-f6925864/mitdb/20261203T043153Z-88d9232e"
  REV=9a3f5c5c7340eb246d84cc95c4a114a3559096aa

  git -C "$CODE" fetch origin main
  WORK="$(mktemp -d "$(dirname "$PROJECT")/FedUAB-encoding.XXXXXX")"
  git -C "$CODE" worktree add --detach "$WORK" "$REV"
  cd "$WORK"
  unset VIRTUAL_ENV

  caffeinate -i uv run --locked --extra qiskit --python 3.12 python -u \
    -m feduab_ecg.vqnn_encoding \
    --study-dir "$STUDY" --quantum-reference "$QREF" \
    --output-dir "$STUDY/vqnn/quantum-only/encoding" --seeds 42
)
```

## Continue the same pilot on a Windows PC

Use a local VS Code window and a PowerShell terminal on 64-bit Windows. GitHub supplies the code and dependency lock. The portable reference folder carries the MIT-BIH recordings and archived experiment inputs from the Mac.

In the Mac terminal, export the reference from the same study and full-angle run. The exporter verifies the original archives and packages the MIT-BIH recording files, split, feature transform and client schedules. It saves the classical audit metadata for provenance.

```zsh
(
  set -e
  PROJECT="$HOME/Documents/ICDCS2027/BFL-VQNN/FedUAB-main-ECG-v0.3"
  STUDY="$PROJECT/results/r-sample-study"
  CODE="$(dirname "$PROJECT")/FedUAB-study-v0.4"
  QREF="$STUDY/vqnn/q6-l4/full-angle-100-rounds/20261203T043153Z-f6925864/mitdb/20261203T043153Z-88d9232e"
  git -C "$CODE" fetch origin main
  WORK="$(mktemp -d "$(dirname "$PROJECT")/FedUAB-export.XXXXXX")"
  git -C "$CODE" worktree add --detach "$WORK" origin/main
  cd "$WORK"
  unset VIRTUAL_ENV
  uv run --locked --python 3.12 python -m feduab_ecg.vqnn_portable \
    --study-dir "$STUDY" --quantum-reference "$QREF" \
    --output-dir "$HOME/Desktop/FedUAB-PC-reference"
)
```

Copy the whole `FedUAB-PC-reference` folder from the Mac desktop to the Windows project, beside `pyproject.toml`. The folder contains `portable_reference.json`, `mitdb`, `schedules`, and `source`.

In the Windows project's PowerShell terminal, run the seed-45 and seed-46 pilots. The output includes a timestamped run directory with `status.json`, `per_seed.csv`, `paired_differences.csv` and `figures/`.

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$HOME\FedUAB-envs\ac55777"
$Ref = Join-Path $PWD.Path "FedUAB-PC-reference"
$Out = Join-Path $PWD.Path "results\encoding"
uv run --locked --extra qiskit --python 3.12 python -u -m feduab_ecg.vqnn_encoding --portable-reference "$Ref" --output-dir "$Out" --seeds 45 46
```

For an existing `FedUAB-PC-reference.zip`, extract its contents into the `FedUAB-PC-reference` folder in the Windows project.

`reference_audit.json` reports the number of transferred files verified on the PC and the count of original reference files verified during export. The experiment rechecks the archived MIT-BIH split and client membership before training. Training reports record the platform so the seed comparisons can account for numerical differences across machines.

## Audit saved short pilots

Run the audit from a checkout of the new code. Point `$Project` at the existing Windows project containing the saved results. The audit verifies the run status, the expected case inventory, per-case settings, the saved schedules, validation histories, metrics, and both checkpoints. It records source paths, platform and code provenance in the new report. The portable reference supplies the split, recording fingerprints and original schedule for each seed.

```powershell
$Project = "$HOME\OneDrive\Documents\hieu\FedUAB-main-ECG-Windows-ac55777"
$Ref = Join-Path $Project 'FedUAB-PC-reference'
$WinPilot = Join-Path $Project 'results\encoding\20261205T121219Z-0908f9b6'
$Audit = Join-Path $Project ('reports\encoding_audit_' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
uv run --locked --extra qiskit --python 3.12 python -m feduab_ecg.vqnn_encoding_audit --runs "$WinPilot" --portable-reference "$Ref" --output-dir "$Audit"
```

To audit all five seeds, add the three earlier run folders to `--runs`. The seed-42 archive extracts to `vqnn-encoding-seed42`. The Mac run IDs for seeds 43 and 44 are `20261205T081735Z-23746f11` and `20261205T083021Z-2e97c0b7` under `results/r-sample-study/vqnn/quantum-only/encoding`. The audit requires unique seeds and compares protocol settings, code hashes, split and client membership, recording fingerprints and fitted transforms. Floating transform statistics can differ by relative tolerance `1e-6` and absolute tolerance `1e-8` to account for platform roundoff. Inspect `audit.json` for the verified seeds and `summary.csv` and `paired_differences.csv` for mean, sample standard deviation and per-seed changes.

## Three-step half-angle run for seed 45

The short pilot defaults are `--central-epochs 1 --federated-rounds 2 --local-epochs 1` and all three angle mappings. For the seed-45 follow-up, select `half_pi_times_tanh` and train for three centralized epochs or three federated rounds. The run uses standard BCE, the same AdamW settings, Gaussian parameters, KL coefficient and posterior draws. Each federated round takes one local epoch on each of the five selected clients. The runner checks every requested schedule against the archive before feature preparation or training.

```powershell
$Long = Join-Path $Project 'results\encoding-long\seed45-3-epochs-3-rounds'
$TrialArgs = @('run', '--locked', '--extra', 'qiskit', '--python', '3.12', 'python', '-u',
    '-m', 'feduab_ecg.vqnn_encoding', '--portable-reference', $Ref, '--seeds', '45',
    '--angle-mapping', 'half_pi_times_tanh', '--central-epochs', '3',
    '--federated-rounds', '3', '--local-epochs', '1')
uv @TrialArgs --output-dir (Join-Path $Long 'preflight') --audit-only
if ($LASTEXITCODE -ne 0) { throw 'The archived schedule check failed' }
uv @TrialArgs --output-dir $Long
```

Each case writes `history.csv` after every step. `model.pt` is selected by validation AP and `final_model.pt` holds the last step. `per_seed.csv` reports AP, precision, recall (`validation_sensitivity`), balanced accuracy, NLL, Brier, ECE, training seconds, optimizer steps and training beat visits. `budget_comparison.csv` reports the best and final AP changes against the same run's short-budget prefix. Each invocation uses a new timestamped directory.

## Matched positive-class weighting for seed 45

The first screen reuses the completed half-angle standard-BCE control and runs positive weights 2 and 4 for FedAvg-VQNN and Gaussian FedUAB-VQNN. The runner takes its seed, training budget, fitted transform and client schedule from the paired control and portable archive. The seed-45 control has three communication rounds and one local epoch per selected client.

From the updated source folder, point `$Project` at the original Windows experiment folder and run the comparison.

```powershell
$Project = "$HOME\OneDrive\Documents\hieu\FedUAB-main-ECG-Windows-ac55777"
$Ref = Join-Path $Project 'FedUAB-PC-reference'
$Control = Join-Path $Project 'results\encoding-long\3afcf8d6ebc87c955e018403b40ea7d44e37cce4\seed45-3-epochs-3-rounds\20261205T183055Z-4936a896'
$Out = Join-Path $Project 'results\weighted-bce'
$env:UV_PROJECT_ENVIRONMENT = "$HOME\FedUAB-envs\ac55777"
uv run --locked --extra qiskit --python 3.12 python -u -m feduab_ecg.vqnn_weighted_bce --reference-run "$Control" --portable-reference "$Ref" --output-dir "$Out" --positive-weights 2 4 --methods fedavg_vqnn feduab_vqnn
```

The weighted loss multiplies the abnormal-beat term by the selected global weight and takes the mean over the minibatch. The Gaussian update averages weighted BCE across posterior draws and adds the existing KL penalty. Validation uses the original beat distribution, unweighted metrics and validation-selected checkpoints and cutoffs.

`comparison.csv` includes the saved controls and new trials. `paired_differences.csv` gives the change in validation AP, recall, precision and probability scores for each trial. The training-only `imbalance_audit.csv`, `client_class_distribution.csv` and `round_class_exposure.csv` record the class counts. Each new case saves `training_objective.json`, `batch_class_distribution.csv`, `history.csv` and both checkpoints. The batch report includes class counts, weighted and unweighted BCE and the KL contribution.

## Within-client stratified minibatches

The seed-45 audit found 586 batches without abnormal beats among 3,455 local updates. Client 5 has 203 abnormal beats for 223 batches each time it participates. With the original schedule and one visit per training beat, 60 batches across its three local epochs must contain only normal beats.

Use the saved three-round half-angle control and portable reference from the preceding commands. `--stratified-batches` runs standard BCE for FedAvg-VQNN and Gaussian FedUAB-VQNN. Each local epoch shuffles class members and spreads the abnormal beats across as many existing batches as possible. Each local training row appears once. The archived client schedule, batch sizes, optimizer and Gaussian KL settings come from the control.

```powershell
$Out = Join-Path $Project 'results\stratified-bce'
uv run --locked --extra qiskit --python 3.12 python -u -m feduab_ecg.vqnn_weighted_bce --reference-run "$Control" --portable-reference "$Ref" --output-dir "$Out" --stratified-batches --methods fedavg_vqnn feduab_vqnn
```

Read `paired_differences.csv` for AP and calibration changes, zero-abnormal batch counts, and false positives at the control's validation recall. The runner replays the original batch ordering to count control batches and checks every observed trial client epoch against its archived class totals and batch sizes. Compare both achieved recalls when scores tie. `comparison.csv` includes the checkpoint metrics and total training visits. `learning_curves.csv` records validation AP each round for both conditions. All reported model scores are on MIT-BIH validation.

## Five-seed minibatch confirmation

The seed-45 comparison reduced all-normal batches from 586 to 60 and improved validation AP by 0.0065 for FedAvg-VQNN and 0.0027 for Gaussian FedUAB-VQNN. At each model's control recall, false positives changed by −24 and +5, respectively. Use the same three-round half-angle standard-BCE comparison on seeds 42, 43, 44 and 46 to check consistency.

```powershell
$Pilot = Join-Path $Project 'results\stratified-bce\1e05895f60cd82a821f0bd34d50a7002d15fc9f9\20261206-105502944\20261205T235521Z-a8833d59'
$Out = Join-Path $Project 'results\batch-confirmation-3r'
uv run --locked --extra qiskit --python 3.12 python -u -m feduab_ecg.vqnn_batch_confirmation --portable-reference "$Ref" --pilot-run "$Pilot" --output-dir "$Out"
```

The runner validates all five archived schedules and reuses the seed-45 pair. For each missing seed it trains shuffled and stratified runs for both federated VQNNs. Repeat the command with the same output directory to continue from completed controls and pairs. The timestamped report under `reports/` contains per-seed AP and paired changes, the associated run paths, and means and sample standard deviations. The false-positive summary counts seeds whose achieved recalls match exactly. The `role` column identifies seed 45 as the pilot.

## Pilot comparison

| Condition | Mapping |
| --- | --- |
| ENC-01 | `pi_times_tanh` |
| ENC-02 | `half_pi_times_tanh` |
| ENC-03 | `clipped_linear` |

The three conditions use the same 12 saved Q6–L4 inputs, feature ordering, training medians and interquartile ranges. The clipped linear mapping fits its per-feature limits on the training beats. The circuit, re-uploading, optimizer, client identities, and candidate checkpoint rule are shared within each model family. All scores in the comparison come from MIT-BIH training or validation.

The development budget uses one pooled epoch or two federated rounds with one local epoch and five scheduled clients per round. The Bayesian models use one training draw, four predictive draws, KL weight `0.0001`, and initial variance `0.01`. The run uses AdamW at learning rate `0.001`, batch size 32, weight decay `0.0001`, and gradient clipping at 1.0. The historical main federated reference uses 30 rounds, five local epochs, five training draws, and 30 evaluation draws, with both KL weights.

Exposure is reported in actual beat visits and optimizer steps. Repeated client participation can revisit some training beats and leave others unseen within this two-round budget. The AP curves use the observed exposure on the horizontal axis. The selected checkpoint maximizes validation AP, with the earliest step winning a tie. The final checkpoint is also saved, and its threshold-dependent metrics use the selected checkpoint's cutoff.

## Completed seed-42 pilot

The Qiskit Aer run used the saved real MIT-BIH split and the first two archived participation rounds. Each pooled model processed 73,537 training-beat visits in 2,299 updates. Each federated model processed 73,076 visits in 2,286 local updates. Every case scored the same 17,722 validation beats. Constant-score AP was 0.0830.

| Quantum model | Full-angle AP | Half-angle AP | Clipped linear AP | Brier, full-angle → half-angle |
| --- | ---: | ---: | ---: | ---: |
| Centralized deterministic VQNN | 0.3802 | 0.3809 | 0.1841 | 0.0723 → 0.0744 |
| Centralized Gaussian VQNN | 0.1543 | 0.3540 | 0.0929 | 0.0856 → 0.0715 |
| FedAvg-VQNN | 0.0499 | 0.2150 | 0.0508 | 0.1724 → 0.0871 |
| FedUAB-VQNN | 0.0504 | 0.1952 | 0.0503 | 0.1736 → 0.0943 |

Half-angle substantially improved early validation ranking for the pooled Gaussian and both federated models. For the pooled deterministic model, training AP rose from 0.5411 to 0.8261, with validation AP near 0.38 for both maps. The intervention isolates the angle mapping within each model. A comparison between pooled and federated updates still reflects the different sequences of samples and aggregation schedules.

The paired recording bootstrap resampled the seven validation groups 2,000 times. Half-angle FedUAB-VQNN improved AP by 0.1448, with a percentile interval of [0.0137, 0.3610]. The resampling conditions on the saved seed-42 checkpoints and their validation-based selection. The results leave training-seed variation to the confirmation study.

The cloud audit verified 57 available source files before and after the experiment. It covered the classical MLP, FedAvg, and FedUAB files from the real saved pilot runs and the classical benchmark reports. The canonical five-seed archive and additional real client schedules are on the Mac. The command above audits that archive when it is available.

The training code was `75ed09bf94e24fe738a4ae401bf0f429274f5958`. The execution workspace saved results at `/workspace/shared/downloads/vqnn-encoding-mitbih/20261205T070618Z-9bd425c8`. The exact cloud command used these local paths.

```sh
cd /workspace/icdcs_bflvqnn
MPLCONFIGDIR=/workspace/scratch/feduab-matplotlib UV_CACHE_DIR=/workspace/scratch/feduab-uv-cache \
uv run --locked --extra qiskit --python 3.12 python -u -m feduab_ecg.vqnn_encoding \
  --quantum-reference /workspace/scratch/vqnn-mitdb-five-rounds.9Tnl88/mitdb/20261203T031442Z-2fba843d \
  --classical-run /workspace/scratch/vqnn-mitdb-reference.LoDoVN/mitdb/20261203T031132Z-5abc759b \
  --classical-report /workspace/shared/downloads/feduab-baseline-ap-by-seed.csv \
  --classical-report /workspace/shared/downloads/classical-ecg-benchmark.md \
  --output-dir /workspace/shared/downloads/vqnn-encoding-mitbih --seeds 42
```

## Files in each experiment

| File | Contents |
| --- | --- |
| `classical_reference.json`, `quantum_reference.json`, `reference_audit.json` | Source paths, checksums, Git revisions, archived schedules, and audit coverage |
| `historical_quantum_runs.csv`, `inventory.csv` | Saved runs and the status of each planned pilot case |
| `environment.json`, `protocol.json` | Git and dependency provenance, lockfile checksum, circuit, optimization, and sampling settings |
| `feature_angle_distribution.csv`, `angle_transforms.json` | Train and validation angle distributions, boundary fractions, and fitted mapping parameters |
| `per_seed.csv`, `summary.csv`, `paired_differences.csv` | Best and final validation AP, full training AP, validation probability and classification scores, resources, and within-seed deltas |
| `learning_curves.csv` and case `batch_trace.csv` | Round or epoch losses and scores, cumulative exposure, and sampled gradient and parameter-update norms |
| Case `model.pt`, `final_model.pt`, `metrics.json`, `predictions.csv`, `calibration_bins.csv` | Best and final quantum checkpoints, metrics, and validation predictions and reliability data for the selected checkpoint |
| `figures/` | Vector PDF and PNG plots for AP versus exposure, reliability, and angle boundaries |

A one-seed comparison gives paired effects for that seed. `sample_sd` and `paired_sample_sd` populate after multiple seeds contribute. Confirm the encoding comparison on archived schedules for seeds 43–46 before choosing a configuration for the next study.

## Targeted verification

All 23 targeted tests passed. They cover the existing quantum updates and aggregation, the frozen-file check, encoding formulas, Qiskit circuit gradients, Gaussian prediction, and selected and final checkpoint replay. The `--audit-only` command also verified the canonical archive workflow on an existing software fixture. On real MIT-BIH, the selected full-angle deterministic VQNN and FedUAB-VQNN checkpoints reproduced the saved validation probabilities exactly. The round-2 FedUAB-VQNN checkpoint also reproduced its final metrics exactly.

```sh
PYTHONPATH="tests:." uv run --locked --extra qiskit --python 3.12 python -m unittest -v \
  test_data test_vqnn_encoding test_vqnn_diagnostics test_vqnn_qiskit \
  test_vqnn.VQNNTests.test_dense_angle_readout_matches_explicit_gate_matrices \
  test_vqnn.VQNNTests.test_gaussian_circuit_and_readout_learn_and_fuse \
  test_vqnn.VQNNTests.test_input_ranking_is_independent_of_held_out_signal \
  test_methods.MethodTests.test_weighted_gaussian_conflation \
  test_methods.MethodTests.test_extreme_dispersion_is_finite \
  test_methods.MethodTests.test_single_client_round_preserves_raw_posterior_parameters \
  test_methods.MethodTests.test_posterior_uncertainty_and_single_class \
  test_methods.OriginalArchiveTests.test_archive_integrity_and_original_aggregation_agree
```

## Remaining stages

| Stage | Evidence to collect |
| --- | --- |
| B confirmation | Paired multi-seed validation scores for the angle maps and calibration at the selected checkpoints |
| C architecture and stability | Compare Q4–L2, Q4–L4, Q6–L2, and Q6–L4 under controlled inputs. Compare 1, 2, 5, and 10 local epochs for both federated models at equal communication and approximately equal training exposure. |
| D posterior and federation | Original and reduced KL, posterior uncertainty, and changes before local training, after local training, and after aggregation |
| E freeze | Five-seed confirmation of the selected models, external evaluation on SVDB and INCART, and comparison with the saved classical reference |

Label later scores on the previously examined MIT-BIH held-out split as exploratory. Carry the frozen MIT-BIH input transforms, checkpoints, and thresholds to the external cohorts.
