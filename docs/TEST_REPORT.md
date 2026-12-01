# Classical and FedUAB validation

The locked environment was installed on Linux x86-64 with Python 3.12.14 and PyTorch 2.9.1 CPU. The following commands completed successfully from the repository root.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m feduab_ecg --config configs/smoke.json
uv run --locked python -m compileall -q feduab_ecg tests
```

## Automated checks

All 10 tests passed. They cover:

- Group-disjoint splits, exactly-once assignment to clients and train-only scaling.
- Actual WFDB file reads on generated 360 Hz records, including shared group IDs, expected resampled positions, boundary and label exclusions, file hashing, and missing input errors.
- Analytic Gaussian conflation, agreement with the archived FedUAB server on unequal sample counts, and stability at extreme dispersion values.
- Gradient flow through posterior means and dispersions, probability averaging, variance decomposition and single-class metric handling.
- Two end-to-end CPU experiments with identical splits, client schedules, test probabilities and metrics for a fixed seed. The tests also verify validation-only checkpoint selection, posterior parameter updates and payload calculations.
- One local-training, aggregation and global-evaluation round for the archived FedAvg and FedUAB servers using generated MNIST-shaped tensors. The paper's image data, original partitioner and Excel export were outside that check.

The original server logged pandas chained-assignment warnings. With pandas 3 the archived metric table stayed empty, so the lockfile constrains pandas to 2.x for the reference-code check. The ECG experiment writes its own CSV and JSON directly.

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

These values describe a short software check on generated signals. Real MIT-BIH validation remains pending because the cloud egress proxy returned HTTP 403 for PhysioNet and the supplied files did not contain WFDB recordings. The release contains a two-round MIT-BIH config for use with the local official dataset.
