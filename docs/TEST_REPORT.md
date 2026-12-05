# Classical and FedUAB validation

The locked environment was installed on Linux x86-64 with Python 3.12.14 and PyTorch 2.9.1 CPU. The following commands completed successfully from the repository root.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m feduab_ecg --config configs/smoke.json
uv run --locked python -m compileall -q feduab_ecg tests
```

## Automated checks

All 32 tests passed. They cover:

- Group-disjoint splits, exactly-once assignment to clients and train-only scaling.
- Actual WFDB file reads on generated 360 Hz records, including shared group IDs, expected resampled positions, boundary and label exclusions, file hashing, and missing input errors.
- The full three-cohort entry point uses generated WFDB files with the 48/78/75-record layouts and 360/128/257 Hz rates. The CLI resolves a short MIT-BIH folder and nested SVDB and INCART folders, then trains all six models, reloads their selected checkpoints, evaluates every eligible external beat, and checks the comparison. A separate validation invocation repeats SVDB predictions from the saved checkpoints and transform. The test also checks the MIT-BIH shared group, lead selection, and rejection of a missing annotation file.
- The dataset path check reports a missing root, lists available folders when a named dataset is absent, and requires an explicit path to choose between complete copies.
- The 13-feature ablation preserves observation IDs, splits and client membership and drops the signed R-sample column before fitting the training transform. The study accepts an earlier saved configuration, completes a missing seed, verifies matched client schedules, writes the paired reports and reuses completed runs on restart.
- The matched-sensitivity comparison recovers the original validation decisions from saved checkpoints, selects cutoffs on MIT-BIH validation and checks the resulting SVDB false positives against saved predictions. It also checks how tied validation scores affect the selected cutoff.
- The SVDB error report reconciles group and recording totals with the matched-sensitivity comparison and leaves sensitivity blank when a beat group is absent.
- The paired recording bootstrap reproduces the overall SVDB error report rates, checks interval bounds on two recordings with unequal beat counts, and handles groups with zero or one contributing recording.
- The classical reference saves the original 14 features and per-seed run artifacts, reproduces the same manifest on repeat, and detects a different base feature transform.
- Selective inference preserves tied scores, training-only window and feature fitting is independent of the validation signal, and centered-power noise injection reaches the requested SNR.
- Dense-Angle statevectors agree with explicit gate matrices both with and without re-uploading. Gaussian circuit and readout parameters receive finite gradients and pass the existing FedUAB fusion. Tests also verify train-only input fitting, checkpoint prediction replay, and the MIT-BIH validation cutoff rule.
- Validation-only VQNN runs save validation predictions and per-round histories for the selected model.
- Centralized pilots train both models on the pooled training split, save training AP for each selected checkpoint, and report zero federated payload bytes.
- Both implemented circuit sizes agree with independent gate matrices, including with re-uploading enabled. Double-precision finite differences verify every circuit and readout parameter, and gradient checks compare batched and individual execution.
- Alternate angle maps preserve the fitted training feature ordering and replay exactly. The saved-prediction audit recomputes metrics and rejects a permuted validation prediction file.
- Centralized Gaussian VQNN training updates the posterior means and dispersions. Optional tracing reproduces the same selected model state and validation metrics exactly.
- One-client deterministic and Gaussian rounds reproduce a matched direct local update. The regression at the standard-deviation floor verifies exact preservation of the raw posterior parameters.
- The KL study reads the control from the saved run and verifies matched features, split, client participation and optimizer step counts for the new trial.
- Analytic Gaussian conflation, agreement with the archived FedUAB server on unequal sample counts, and stability at extreme dispersion values.
- Gradient flow through posterior means and dispersions, probability averaging, variance decomposition and single-class metric handling.
- Two end-to-end CPU experiments with identical splits, client schedules, test probabilities and metrics for a fixed seed. The tests also verify validation-only checkpoint selection, posterior parameter updates and payload calculations.
- One local-training, aggregation and global-evaluation round for the archived FedAvg and FedUAB servers using generated MNIST-shaped tensors. The paper's image data, original partitioner and Excel export were outside that check.

The original server logged pandas chained-assignment warnings. With pandas 3 the archived metric table stayed empty, so the lockfile constrains pandas to 2.x for the reference-code check. The ECG experiment writes its own CSV and JSON directly.

The v0.4 study used a saved v0.3 baseline and completed the 100-round seed-42 ablation on generated WFDB fixtures. It trained all six methods and scored 2,671 SVDB-layout beats and 2,572 INCART-layout beats. The archive's `smoke-evidence/` directory contains the logs and generated-data reports. The fixtures reuse generated waveform patterns to exercise file handling, training, checkpoint restoration and scoring.

The matched-sensitivity command also completed on that saved 100-round pair. Both variants reached the same validation sensitivity target, and the report covered all three generated cohorts.

The classical-stage checks used the same generated WFDB inputs and saved models. They completed selective inference, all eight posterior budgets across the three cohorts, all requested preprocessing budgets in the validation search, and two rounds of external evaluation with the selected preprocessing. They also exercised the three independent training cohorts, combined training, the four client-size and participation conditions, and all three generated NSTDB-format traces at 24 and 0 dB on the held-out and external sets. The generated reports verify the workflow. The full-data classical release still requires the real-data extensions described in the [stage guide](CLASSICAL_STAGES.md).

The Q4–L2 synthetic check and the Q6–L4 one-round comparison passed. Q6–L4 used the saved split, training feature transform and first client schedule from the generated WFDB reference. It reloaded all four models for MIT-BIH held-out, SVDB and INCART reporting, including calibration and risk–coverage outputs. These are software validation runs. [Gaussian FedUAB-VQNN](GAUSSIAN_FEDUAB_VQNN.md)

The five-round validation-only pilot reproduced the first-round AP for all four methods on the generated WFDB reference. It followed the first five saved client rounds and exported 20 learning-curve rows and validation predictions. [Validation pilot command](GAUSSIAN_FEDUAB_VQNN.md#run-the-first-comparison)

The three-epoch pooled pilot completed on the generated WFDB reference. It reproduced the five-round pilot’s observation split and Dense-Angle transform and saved both models’ training and validation scores with six learning-curve rows. [Pooled pilot command](GAUSSIAN_FEDUAB_VQNN.md#run-the-first-comparison)

The matched-pass Q6–L4 pilot processed 1,201 generated training beats per method per pass and verified optimizer step counts for pooled and client batches. The pooled predictions matched the prior pilot, and the original five-round test reproduced its saved schedule and scores. [Matched-pass command](GAUSSIAN_FEDUAB_VQNN.md#compare-equal-passes-through-the-training-data)

The complete diagnostic command ran on the frozen generated WFDB reference. The original and half-angle variants ran through the regular matched-pass entry point. On real MIT-BIH recordings from a pinned mirror, the validation audit reproduced the supplied scores, the diagnostic saved 22 checkpoints and 13 figures in both PNG and PDF, and a second training seed completed the paired confirmation. [MIT-BIH findings](VQNN_DIAGNOSTIC_FINDINGS.md)

A one-round workflow check on generated WFDB records used the original angle range, five local epochs and the archived five training and 30 evaluation draws for the Bayesian models. All four models produced a validation comparison with their selected step, accuracy, balanced accuracy and AP. [Full-training command](GAUSSIAN_FEDUAB_VQNN.md#full-training-with-the-original-angle-range)

The saved-run KL comparison executed on the generated full-angle fixture and on the five-round MIT-BIH full-angle pilot. In the five-round pilot the lower weight gave AP 0.0684 versus the saved 0.0665. Both runs used that pilot's one-local-epoch budget. [KL comparison command](GAUSSIAN_FEDUAB_VQNN.md#compare-local-kl-weights)

The KL confirmation workflow ran both settings on seed 43 using the generated full-angle Q6–L4 fixture. It replayed the archived client schedule with five local epochs, five training draws, and 30 evaluation draws in each arm and exported the paired two-seed comparison. [Confirmation command](GAUSSIAN_FEDUAB_VQNN.md#compare-local-kl-weights)

The held-out workflow reused the saved seed-42 and seed-43 pairs and trained the missing seed-44 pair on the generated Q6–L4 fixture. It scored all six checkpoints on the same held-out beats, with the saved validation cutoffs and 30 posterior draws per checkpoint. Tests checked the completion marker and the held-out observation IDs and decisions. [Held-out command](GAUSSIAN_FEDUAB_VQNN.md#evaluate-the-saved-kl-pairs-on-held-out-mit-bih)

Qiskit Aer passed the Q4–L2 synthetic run and the Q6–L4 matched pilot on generated WFDB. Both Qiskit profiles agreed with the PyTorch expectations to within `1e-12` on double-precision probes. Finite differences of the Aer output agreed with the PyTorch gradients. A Q6–L4 checkpoint replay on 17,722 real MIT-BIH validation beats differed by at most `1.87e-7` in predictive probability with four posterior draws. Both simulators gave validation AP 0.0665 at four decimals. [Qiskit commands and diagrams](GAUSSIAN_FEDUAB_VQNN.md#qiskit-aer-execution-and-circuit-diagrams)

## Synthetic ECG run

The run processed 478 eligible beats from 14 generated recordings in 13 groups. The train, validation and test splits contained 341, 62 and 75 beats. Four training clients shared the same schedule across two federated rounds.

| Method | Validation average precision | Test average precision |
| --- | ---: | ---: |
| Logistic regression | 0.6043 | 0.7650 |
| Random forest | 0.4394 | 0.7787 |
| Central MLP | 0.2274 | 0.4203 |
| FedAvg | 0.1555 | 0.2840 |
| FedProx | 0.1555 | 0.2840 |
| FedUAB | 0.3069 | 0.3210 |

These values describe a short software check on generated signals. The 48/78/75-record integration test and the 100-round ablation also use generated signals. To measure the ablation on the actual PhysioNet releases, run the study with the local recordings and the saved baseline.
