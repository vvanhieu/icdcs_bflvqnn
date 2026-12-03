# Gaussian FedUAB-VQNN diagnostic findings

The experiments use 48 MIT-BIH recordings, 73,537 training beats, 17,722 validation beats, and ten simulated clients. Validation includes 1,471 abnormal beats and a constant-score AP of 0.0830. The selected checkpoints use validation AP. The recording split and client assignments match across the comparisons.

The WFDB inputs came from the public mirror pinned at `30263871b1fe84a7f198c39078043db4f42b46fb`. Both archive shards matched their manifest SHA-256 checksums. The reassembled ZIP SHA-256 was `47b26926927c11bd9174154d367c811afc1b186f650f8a205931ca8c520f0a87`. [MIT-BIH source](https://physionet.org/content/mitdb/1.0.0/) · [Pinned mirror](https://github.com/biometric-community/MIT-BIH-Arrhythmia-Database/tree/30263871b1fe84a7f198c39078043db4f42b46fb)

## Prediction audit and one-client fix

The original seed-42 pooled and five-round pilots reproduced all reported validation AP values to four decimals. All six method checkpoints replayed their validation probabilities with maximum absolute error below `3e-17`. Beat IDs, annotation groups, labels, threshold decisions, AP, AUROC, NLL, Brier score, ECE, and the selected checkpoints agreed with the saved run artifacts.

| Reference method | Validation AP | Reversed AP | AUROC | Probability SD |
| --- | ---: | ---: | ---: | ---: |
| Pooled MLP | 0.5837 | 0.0450 | 0.8853 | 0.3604 |
| Pooled deterministic Q6–L4 | 0.3802 | 0.0488 | 0.7901 | 0.1491 |
| Five-round FedAvg-Q6–L4 | 0.0705 | 0.1004 | 0.4361 | 0.1114 |
| Five-round Gaussian FedUAB-Q6–L4 | 0.0665 | 0.1114 | 0.4112 | 0.0976 |

The federated circuits ranked abnormal beats weakly in the opposite direction on this validation split. Reversed AP is a diagnostic. The recorded probability dispersion and checkpoint replay support investigating how the models learned their rankings.

The regression test in `tests/test_methods.py` reproduced a single-client identity failure in `models.aggregate`. At the standard-deviation floor, fusion converted a stored `rho=-1000` to about `-18.42` while preserving the effective standard deviation. Weight-one aggregation now copies that client's state. The regression passes with exact raw-parameter equality. The multi-client Gaussian precision-weighted fusion formula is preserved. The historical pilots selected five clients per round.

## Circuit and representation

Explicit RY, RZ, CZ and RZZ matrices agreed with the Q4–L2 and Q6–L4 statevectors across layer prefixes, including re-uploaded inputs. The maximum Q6–L4 statevector error was `6.6e-16` and the maximum finite-difference error was `2.9e-10`. All 90 deterministic parameters had measurable gradients on the double-precision probe. Removing the final Y rotations cancels the last diagonal RZZ block's effect on Z/ZZ expectations. Restoring those rotations makes the effect measurable on the probe. This establishes parameter influence for the tested states.

The current circuit has `4 × (2 × 6 + 5) = 68` trainable angles and 21 observables. The 22 affine readout parameters give 90 deterministic parameters or 180 learnable means and dispersions. In the source QBNN paper, Section 4 describes RY/RZ encoding, re-uploading and linear CZ plus RZZ entanglement. Table 1 reports 98 circuit parameters for Q6–L4 and 16 for Q4–L2. Figure 4 shows numerical gate angles and leaves the complete trainable-parameter sharing and gate-to-parameter mapping unspecified. Section 5 uses a fixed circuit posterior scale of 0.1, a standard Gaussian prior and an affine deterministic readout. The federated circuit shares the encoding and measurement design and uses a separate parameterization with learnable scales and a Gaussian readout. The available paper leaves the exact 98-parameter implementation unresolved. [Gaussian VQNN implementation](GAUSSIAN_FEDUAB_VQNN.md#circuit-and-matched-inputs)

Under the original angle map, 11.3% of validation values for `rr_to_recent_median` and 10.8% for `r_sample_mv` fell within one percent of the ±π boundaries. For the RR-ratio feature, the number of distinct encoded float32 values fell by 14.6% relative to the scaled input. The half-angle map halves the physical rotation range while retaining the fitted feature columns and quantile-based robust scaling.

## Centralized training

The synthetic learning check reduced BCE from 0.6293 to 0.0060. On 64 fixed MIT-BIH training beats, the circuit reached AP 1.0000 and BCE 0.1022 after 240 optimizer steps. The two checks establish that the parameterization and optimizer can fit small training problems.

| One-epoch seed-42 setting | Train AP | Validation AP | Validation NLL | Validation Brier |
| --- | ---: | ---: | ---: | ---: |
| Compact MLP | 0.9598 | 0.5837 | 0.5374 | 0.1497 |
| Q6–L4 reference, AdamW 0.001 | 0.5411 | 0.3802 | 0.2638 | 0.0723 |
| Q6–L4, AdamW 0.0001 | 0.0680 | 0.0499 | 0.5200 | 0.1622 |
| Q6–L4, AdamW 0.0003 | 0.1089 | 0.0620 | 0.3928 | 0.1098 |
| Q6–L4, AdamW 0.003 | 0.8018 | 0.3381 | 0.3572 | 0.1183 |
| Q6–L4, half-angle tanh | 0.8261 | 0.3809 | 0.2675 | 0.0744 |
| Q6–L4, clipped linear | 0.5279 | 0.1841 | 0.3455 | 0.0954 |

Every setting processed the same 73,537 beats in 2,299 optimizer steps. The half-angle setting greatly improved in-sample fitting at that budget. Its one-epoch validation AP gain was 0.0007.

With three epochs, reference validation AP followed 0.3802, 0.3663 and 0.2990, while half-angle AP followed 0.3809, 0.4433 and 0.4693. Both processed 220,611 training beats in 6,897 updates. Compared at the selected checkpoints, half-angle train AP rose from 0.5411 to 0.9067. Its validation NLL rose from 0.2638 to 0.3298 and Brier from 0.0723 to 0.1043. The representation improved ranking at this budget, with worse probability accuracy. At one epoch, increasing the half-angle learning rate to 0.003 raised train AP to 0.8974 and validation AP to 0.3869, with validation NLL 0.3663 and Brier 0.1184.

The half-angle three-pass deterministic comparison is available through the regular study entry point.

```sh
uv run --locked --python 3.12 python -m feduab_ecg.vqnn_study \
  --study-dir "$STUDY" --profile q6-l4 --seeds 42 \
  --angle-mapping half_pi_times_tanh --matched-passes 3
```

## Gaussian training and posterior evaluation

The pooled Gaussian control uses the initial joint diagonal Gaussian as a fixed KL prior. Both circuit and readout means and scales update. FedUAB uses the broadcast posterior as each round's local prior.

| One-epoch Gaussian training draws | Train AP | Validation AP | Validation NLL | Validation Brier |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.7270 | 0.3445 | 0.2662 | 0.0722 |
| 2 | 0.7309 | 0.3472 | 0.2661 | 0.0725 |

For the two-draw training checkpoint, validation AP at inference draw budgets 10, 30, 50 and 100 was 0.3472, 0.3507, 0.3501 and 0.3493. The 100-draw estimate had NLL 0.2651 and Brier 0.0720. Mean aleatoric and epistemic variances were 0.10147 and 0.00087, respectively. These checks establish numerical stability of the posterior predictive calculation at this checkpoint.

With the same half-angle configuration over three pooled epochs, the two-draw Gaussian control reached 0.3472, 0.3641 and 0.3855 validation AP. At the selected checkpoint, train AP was 0.7923, validation NLL 0.2610 and validation Brier 0.0714.

## Federation checks

The one-client FedAvg and FedUAB runs each covered 256 training beats and eight identical optimizer steps. The maximum differences in model parameters and predictions were zero. For the trained Bayesian parameters, the softplus-scale to rho round-trip error was at most `2.4e-7`.

In the two-client check, local training AP varied substantially across clients. On the common 512-beat validation probe in round 2, deterministic local AP was 0.1496 and 0.0922, and the aggregate reached 0.0980. Gaussian local AP was 0.1553 and 0.0859, and the aggregate reached 0.1004. In both cases the shared model's ranking was between the two local rankings on that probe. Full validation AP rose across the two rounds to 0.1305 for FedAvg and 0.1323 for FedUAB. [Diagnostic command](GAUSSIAN_FEDUAB_VQNN.md#diagnose-and-tune-on-mit-bih-validation)

### Ten clients and matched training exposure

The seed-42 three-round comparisons used five of ten clients per round, the same saved selection schedule, one local epoch and AdamW at 0.001. Bayesian AP used ten evaluation draws. The four models in each comparison received the same encoded inputs.

| Model and angle map | Train AP | Validation AP | Validation NLL | Validation Brier |
| --- | ---: | ---: | ---: | ---: |
| FedAvg-MLP, original | 0.8642 | 0.5570 | 0.4016 | 0.1140 |
| FedAvg-MLP, half-angle | 0.8675 | 0.5902 | 0.3927 | 0.1171 |
| FedUAB-MLP, original | 0.8476 | 0.5395 | 0.3736 | 0.1127 |
| FedUAB-MLP, half-angle | 0.8519 | 0.5713 | 0.3382 | 0.1034 |
| FedAvg-Q6–L4, original | 0.0798 | 0.0502 | 0.4307 | 0.1168 |
| FedAvg-Q6–L4, half-angle | 0.4259 | 0.2668 | 0.2786 | 0.0760 |
| Gaussian FedUAB-Q6–L4, original | 0.0648 | 0.0499 | 0.5431 | 0.1747 |
| Gaussian FedUAB-Q6–L4, half-angle | 0.3846 | 0.2907 | 0.2843 | 0.0771 |
| Gaussian FedUAB-Q6–L4, half-angle and two training draws | 0.3922 | 0.2910 | 0.2832 | 0.0769 |

The half-angle Gaussian run improved from 0.0978 to 0.2199 to 0.2907 validation AP. Two posterior training draws approximately doubled the training statevector work for a 0.00023 validation AP gain. The separate two-local-epoch Gaussian diagnostic reached its best validation AP of 0.2935 at round 2, with train AP 0.4433, validation NLL 0.2760, and Brier 0.0755. It processed twice as many training beat visits over its three rounds.

At three full training passes, half-angle pooled Q6–L4 scored 0.4693 and ten-client half-angle FedAvg scored 0.3251. Both processed 220,611 training beat visits. The pooled model made 6,897 serial optimizer steps, and FedAvg made 6,903 local optimizer steps. FedAvg had validation NLL 0.2798 and Brier 0.0732. The gap persists at matched exposure.

A separate diagnostic randomly assigned training beats to clients using partition seed 217 and retained the ten original client sizes, full participation, and group-disjoint outer split. That run scored 0.3530 validation AP and 0.6518 training AP at the same exposure and optimizer step count as the recording-group FedAvg run. This reshuffle indicates that the grouping contributes to the performance difference. A gap to pooled training remained after the reshuffle, and one reshuffle provides a limited estimate.

### Computation

| Seed-42 case | Beat visits | Optimizer steps | Training statevectors | Selected validation statevectors | Simulated parameter payload | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled deterministic half-angle, one epoch | 73,537 | 2,299 | 73,537 | 17,722 | 0 B | 32.8 s |
| Pooled Gaussian half-angle, two training draws, one epoch | 73,537 | 2,299 | 147,074 | 177,220 | 0 B | 94.7 s |
| FedAvg-Q6–L4 half-angle, three rounds | 109,282 | 3,419 | 109,282 | 17,722 | 10,800 B | 50.3 s |
| Gaussian FedUAB-Q6–L4 half-angle, one training draw, three rounds | 109,282 | 3,419 | 109,282 | 177,220 | 21,600 B | 106.8 s |
| Gaussian FedUAB-Q6–L4 half-angle, two training draws, three rounds | 109,282 | 3,419 | 218,564 | 177,220 | 21,600 B | 135.9 s |

These times include the individual run's training, validation monitoring, checkpoint scoring and exports on Linux CPU. Payload is the size of the tensors sent and received by the simulated clients. A statevector count records ideal software evaluations. Hardware execution, finite shots and channel noise are outside this measurement.

## Fixed-setting confirmation

The seed-43 run used its own saved-style participation schedule and replayed the same schedule across methods. Both seed runs used the same recording split and training-client assignments. The SHA-256 for the split and membership manifest was `2b09f25613ea83441f16fe394f4551054ed19de67cf1218c176fa41a2357da94` in both runs.

| Method | Seed 42 original → half-angle AP | Seed 43 original → half-angle AP | Mean paired AP change | Sample SD of change |
| --- | ---: | ---: | ---: | ---: |
| FedAvg-Q6–L4 | 0.0502 → 0.2668 | 0.0602 → 0.2547 | +0.2056 | 0.0157 |
| Gaussian FedUAB-Q6–L4 | 0.0499 → 0.2907 | 0.0553 → 0.2515 | +0.2185 | 0.0315 |

Seed-43 half-angle Gaussian FedUAB reached training AP 0.4702, validation NLL 0.2675 and Brier 0.0721. The paired file includes differences in AP, AUROC, NLL, Brier and ECE for each method. These five metrics share a single validation partition. The sample SD describes training-seed variation and provides no estimate of recording-level sampling variability.

## Baseline decision

Use the half-angle map with AdamW 0.001, batch size 32, one local epoch, one training draw and ten evaluation draws as the Gaussian FedUAB-VQNN pilot. The independently verified circuit, exact weight-one identity, and repeated validation improvement support using it as a pilot control. A five-seed evaluation of fixed settings, including calibration, is the next step before freezing the comparative RQ1 benchmark. The classical controls still lead on MIT-BIH validation, the pooled-to-federated gap remains, and the selected pooled model trades some probability accuracy for better ranking. Hardware and external-cohort performance remain open evaluation questions.
