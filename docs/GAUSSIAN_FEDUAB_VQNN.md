# Gaussian FedUAB-VQNN

Nguyen, Rajasegarar and Pokhrel’s *Quantum Bayesian Neural Network for Uncertainty-Aware ECG Anomaly Detection* motivates the architecture. Dense-Angle Q6–L4 with data re-uploading gave the strongest probabilistic results among the QBNNs in Table 7, with AUROC 0.91, AUPRC 0.90 and Brier score 0.13 on the paper’s experimental subset. Re-uploading raised this configuration’s reported AUPRC from 0.82 to 0.90 and lowered its Brier score from 0.18 to 0.13. The shorter Q4–L2 configuration is useful for a quick workflow test. These are source-paper scores.

## Circuit and matched inputs

The circuit takes two ranked ECG features per qubit through `RY` and `RZ`, with re-uploading at every layer. Each layer includes trainable local `RZ` rotations, a linear chain of `CZ` and trainable `RZZ` gates, and final trainable `RY` rotations. The final rotations allow the diagonal entanglement block to affect the measured populations. The affine logit uses all single-qubit `Z` and pairwise `ZZ` expectations together. They share the same computational-basis measurement setting.

| Profile | Inputs | Variational layers | Trainable circuit angles | Z/ZZ readouts | Gaussian parameters including the head |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q4-l2` | 8 | 2 | 22 | 10 | 66 |
| `q6-l4` | 12 | 4 | 68 | 21 | 180 |

The paper’s Table 1 reports 98 circuit parameters for Q6–L4. This implementation assigns two local angles per wire and one `RZZ` angle per adjacent pair per layer, for 68 circuit angles in Q6–L4. The original benchmark evaluates ideal statevectors and exact expectations with batched PyTorch operations.

The matched study starts from the saved 14-feature transform and ranked feature pool. The ranking adapts the paper’s 0.50 mutual information, 0.30 ANOVA F and 0.20 variance weighting to those features. It uses binned mutual information, training medians and interquartile ranges, and the bounded mapping `π × tanh(scaled feature)`. Training beats supply all fitted values. `transform.json` records the selected names, ordering, scales and ranking details. Each circuit and its classical control receives the same transformed inputs.

## Federated comparison

| Saved method name | Model and aggregation |
| --- | --- |
| `fedavg` | Compact MLP with FedAvg |
| `fedavg_vqnn` | Dense-Angle circuit with FedAvg |
| `feduab` | Compact Bayesian MLP with Gaussian FedUAB |
| `feduab_vqnn` | Gaussian FedUAB-VQNN |

Gaussian FedUAB-VQNN learns means and softplus scales for circuit angles, readout weights and bias. The broadcast posterior initializes each client and supplies its fixed KL prior for the round. The local objective uses Monte Carlo logistic loss plus the weighted Gaussian KL. The server uses the existing sample-count-weighted Gaussian conflation. A predictive draw samples one model for all evaluation beats. Saved probabilities average the sampled sigmoid probabilities and supply aleatoric and epistemic variances, predictive entropy and mutual information.

The matched study applies AdamW at learning rate `0.001`, weight decay `0.0001` and gradient clipping at norm `1.0` to all four methods. It selects checkpoints by MIT-BIH validation AP and then selects a cutoff by balanced accuracy on the 201-point MIT-BIH validation grid from the paper. The cutoff and preprocessing apply to held-out and external predictions. Existing classical configurations retain their own optimizer and cutoff settings.

## Qiskit Aer execution and circuit diagrams

With `qiskit_aer` selected, Aer evaluates the parameterized circuit for every minibatch and posterior draw on CPU. The readout uses exact statevector probabilities to compute the same Z and ZZ expectations. PyTorch differentiates the equivalent gates and trains the classical and Gaussian parameters. The backend is saved in `config.json`, and `circuit.json` records the simulator and gradient backends and the Qiskit package versions. Saved runs without a backend field replay with the original PyTorch simulator.

From the repository root, generate both profiles and run a synthetic check.

```sh
uv run --locked --extra qiskit --python 3.12 python -m feduab_ecg.vqnn_circuits \
  --output-dir circuit-diagrams

uv run --locked --extra qiskit --python 3.12 python -m feduab_ecg \
  --config configs/vqnn-smoke.json --vqnn-backend qiskit_aer --output-dir results/qiskit-smoke
```

The export uses the executable gate builder to draw each layer and save PNG, PDF and QPY files. `circuits.json` records gate counts, parameter indexing and the order of the readout expectations. [Q4–L2 diagram](circuits/q4-l2.pdf) · [Q6–L4 diagram](circuits/q6-l4.pdf)

To run the main Q6–L4 profile on the archived MIT-BIH split, select the Qiskit backend in the study command.

```sh
uv run --locked --extra qiskit --python 3.12 python -m feduab_ecg.vqnn_study \
  --study-dir "$STUDY" --profile q6-l4 --backend qiskit_aer --seeds 42 --smoke --validation-only
```

## Run the first comparison

Use the installed locked environment for a one-round synthetic check of Q4–L2.

```sh
uv run --locked --python 3.12 python -m feduab_ecg --config configs/vqnn-smoke.json
```

From the code checkout, set `STUDY` to the saved `results/r-sample-study` directory on your Mac. Run one round of Q6–L4 with one local epoch, one training draw and four evaluation draws. The smoke profile uses the first saved seed and the first round of its recorded client schedule. It preserves the original MIT-BIH observation split and all beats of each participating client.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_study \
  --study-dir "$STUDY" --profile q6-l4 --smoke
```

Use five rounds with evaluation on MIT-BIH validation to check learning after the one-round pilot.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_study \
  --study-dir "$STUDY" --profile q6-l4 --seeds 42 --smoke --rounds 5 --validation-only
```

This run uses the first five rounds of the saved schedule and the smoke profile’s local epoch and posterior draw counts. The output under `vqnn/q6-l4/validation/` includes each method’s per-round AP, AUROC, NLL, and the constant-score AP given by validation abnormal-beat prevalence in `validation_curve.csv`. Check round-one AP against the prior pilot and follow its trajectory over the remaining rounds.

If both federated VQNNs finish below the constant-score AP, run a pooled-training diagnostic using the same split, 12 Dense-Angle inputs and seed.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_study \
  --study-dir "$STUDY" --profile q6-l4 --seeds 42 --central-epochs 3 --validation-only
```

The deterministic Q6–L4 circuit and the compact MLP each train for three epochs on all MIT-BIH training beats. The study writes to `vqnn/q6-l4/centralized-validation/`. Each `step` in `validation_curve.csv` represents one epoch. The training AP and AUROC in `per_seed.csv` use the checkpoint selected by validation AP, so they can be compared to validation performance for the same checkpoint.

Use `--external` with the first study command to score the saved SVDB and INCART cohorts. Omit `--smoke` from that command to use the original round, epoch and posterior sample budgets across the study’s five seeds. `--seeds 42` limits the run to the chosen reference seed. Use the short-run timings to estimate the full run cost.

Each run saves `comparison.csv`, `circuit.json`, the input transform, client and split manifests, per-method checkpoints, and prediction, uncertainty and calibration files. The study adds `runs.csv`, `per_seed.csv`, `summary.csv`, `error_detection.csv` and `risk_coverage.csv`. Timing, parameter counts and simulated payload bytes use the same reporting code as the classical benchmark. Statevector evolution counts describe batched simulation work per input and draw.

## Full training with the original angle range

The following command uses `π × tanh(x_scaled)` and replays the archived MIT-BIH training budget for seed 42. With the original configuration, this gives 100 communication rounds, five local epochs, five posterior draws per Bayesian training update and 30 draws for Bayesian evaluation. FedAvg-MLP, FedAvg-VQNN, FedUAB-MLP and Gaussian FedUAB-VQNN share the saved split, client schedule, 12 inputs and AdamW settings.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_study \
  --study-dir "$STUDY" --profile q6-l4 --angle-mapping pi_times_tanh \
  --seeds 42 --validation-only
```

The terminal prints progress by round and a comparison of the validation-selected checkpoints. Read the selected round, accuracy, balanced accuracy, AP, sensitivity and specificity in `per_seed.csv`. The cutoff for accuracy is selected by balanced accuracy on MIT-BIH validation. Use `validation_curve.csv` to see whether AP improves with additional training. The selected checkpoint maximizes validation AP over the completed schedule.

To diagnose a gap between FedAvg-VQNN and Gaussian FedUAB-VQNN, set `RUN` to the saved training directory that contains `feduab_vqnn/model.pt`. This command reloads the selected Gaussian checkpoint and replays its saved validation predictions. It compares the circuit at the posterior mean parameters with predictive averages over nested sets of posterior draws. The saved validation threshold applies to every setting.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.posterior_sweep \
  --vqnn-run "$RUN" --draws 10 30 50 100
```

The report in `posterior-sweep/<run-id>/posterior_samples.csv` includes AP, AUROC, NLL, Brier score and expected calibration error. Comparing the original draw count with a larger count measures sensitivity to the inference budget for this checkpoint. Comparing the posterior mean parameter prediction with the predictive average shows how averaging over sampled parameters changes the ranking. Either comparison uses fixed trained weights and MIT-BIH validation.

### Compare local KL weights

Li, Hu and Wang use the broadcast Gaussian as the local prior and balance mean batch negative log likelihood against Gaussian KL in Eq. 10. The original experiments use a KL weight of `0.0001`. Duffield, Benedetti and Rosenkranz explain how the weight of the data term relative to the prior shapes a circuit posterior in §2. Their Laplace-prior MAP estimates and SGLD samples form separate posterior learning methods. The discussion of angular variational families and correlated von Mises priors in §6 motivates future comparisons with the current Gaussian family. [FedUAB paper](https://doi.org/10.1016/j.neunet.2025.107135) · [Bayesian learning of parameterised quantum circuits](https://doi.org/10.1088/2632-2153/acc8b7)

When higher evaluation draw counts give similar AP, test the strength of the local KL penalty. The run begins from the saved configuration's initial distribution and replays the same prefix of the client schedule. It uses the saved split, feature transform, optimizer and posterior draw counts. The reference scores come from the corresponding prefix of the completed run.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_kl_study \
  --reference-run "$RUN" --rounds 30 --kl-weights 0.00003
```

Read `kl-study/<run-id>/comparison.csv` for AP, NLL and calibration at the validation-selected checkpoints. The reference calibration metrics are available when its saved checkpoint falls within the round budget. `validation_curve.csv` includes the weighted KL contribution to the local objective and the per-round training and validation metrics. A lower KL weight gives the client data term more influence. The outcome depends on how that change affects local adaptation and client drift.

To confirm the improvement, set `KL_STUDY` to the completed KL comparison directory. The command takes the AP-selected KL weight and the round budget from that comparison. It trains the original and selected settings from the same initialization on seed 43 and replays that seed's archived client schedule for both runs. Both use the original validation split and fitted encoding.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_kl_study \
  --confirm-study "$KL_STUDY" --study-dir "$STUDY" --seed 43
```

The new `confirmation/<run-id>/comparison.csv` contains the results for both seeds. `paired_seed_differences.csv` gives the trial-minus-reference changes within each seed for AP, AUROC, NLL, Brier score, ECE, and balanced accuracy when the saved scores are available.

### Evaluate the saved KL pairs on held-out MIT-BIH

While seed 45 is running, set `CONFIRM45` to its `KL confirmation directory` and run this command in a second terminal. It waits for both seed-45 runs to finish, reuses the completed pairs, and trains seed 46 with both KL weights if that pair is missing.

```sh
uv run --locked --python 3.12 python -u -m feduab_ecg.vqnn_kl_finalize \
  --kl-study "$KL_STUDY" --study-dir "$STUDY" --wait-for "$CONFIRM45" --train-seed 46
```

The evaluation covers both KL weights across the study's archived training seeds. It applies each validation-selected checkpoint and its saved threshold to the frozen MIT-BIH test split using the saved posterior draw count. The seed-42 reference checkpoint must fall within the matched round budget.

Each `heldout-test/<run-id>/` contains per-checkpoint test metrics in `comparison.csv`, means and sample standard deviations in `summary.csv`, and trial-minus-reference changes in `paired_seed_differences.csv`. Beat predictions and calibration bins are saved for each seed and KL setting.

## Compare equal passes through the training data

The validation-only pilot compares the deterministic pooled circuit with the same circuit trained by FedAvg using all saved training clients. One pooled epoch and one full-participation round each process every training beat once. The inputs, initial weights, batch size and AdamW settings match. Each client trains for one local epoch before the server averages parameters.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_study \
  --study-dir "$STUDY" --profile q6-l4 --seeds 42 --matched-passes 3
```

Open `validation_curve.csv` under `vqnn/q6-l4/matched-validation/` and compare AP at the same cumulative number of training beats. The optimizer step totals reflect the final partial minibatches on individual clients. The FedAvg steps start from the round's shared model on each client, while the pooled optimizer updates one model sequentially. The `per_seed.csv` file gives both training and validation AP for each selected checkpoint.

## Diagnose and tune on MIT-BIH validation

The diagnostic runner verifies the circuit and gradients, tests learning on two fixed 64-example subsets, and compares a small set of centralized learning rates at equal epoch budgets. It then compares the original angle map with half-range tanh and a linear map clipped at the 95th percentile of absolute training-scaled values. All maps reuse the same ranked feature columns. A multi-epoch run also tests whether retaining AdamW state improves the selected centralized setting. The original study creates a fresh AdamW optimizer at each epoch.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_diagnostics \
  --study-dir "$STUDY" --seed 42 --epochs 1 --rounds 3 \
  --training-draws 1 2 --evaluation-draws 10
```

The Gaussian centralized control keeps an initial Gaussian prior fixed for the run. In FedUAB each local update uses the broadcast posterior as that round's prior. The optimizer and minibatch order are matched in the one-client identity check. The two-client diagnostic scores both local and aggregated checkpoints on the same validation probe. The ten-client pilot replays the saved participation schedule and fits both quantum models and their classical controls.

Use `--prediction-run` once per saved validation-only training directory to recompute AP, AUROC, NLL, Brier and ECE without retraining. Add `--replay-predictions` to replay saved checkpoints. Use `--stage verify` for the audit and circuit checks or `--stage central` for the pooled experiments. A standalone run accepts `--config configs/mitdb.json --data-dir "$MITDB"`.

The timestamped diagnostic directory contains `summary.md`, scores, optimizer traces, recorded split and client assignments, checkpoints, and PNG and PDF figures. Per-epoch Bayesian training plots use up to 2,048 fixed training beats. The selected checkpoint metrics score the full training split. The posterior sampling report varies evaluation draws on the selected centralized Gaussian checkpoint and records AP, calibration and uncertainty on MIT-BIH validation.

After selecting a setting, set `DIAGNOSTIC` to the completed run directory and confirm the fixed federated settings with a different training seed.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_diagnostics \
  --study-dir "$STUDY" --seed 43 --stage confirm --selection "$DIAGNOSTIC"
```

`paired_seed_differences.csv` gives the selection-seed and confirmation-seed changes along with their paired mean and sample standard deviation.
