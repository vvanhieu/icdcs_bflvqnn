# Original FedUAB source audit

The supplied source ZIP is preserved byte-for-byte at `reference/FedUAB-main.zip`. Its archive comment identifies commit `cf56c4a75df09ba4acd2d5948deb4f5484c59119` and its SHA-256 is `c8804f1345883328c7c2b5a0695320f8f433552f2c939d304fa98e449a7c8ed6`. The supplied ZIP and paper were available for review. The preliminary ECG extension and reviewer reports mentioned in the pasted brief were absent from the supplied files.

| Original files | Observed behavior |
| --- | --- |
| `main.py`, `conf.json` | JSON-driven runs. The default dispatch trains FedUAB with 1, 2 and 5 draws and runs the archive's pFedBayes variant. FedAvg and FedProx entry lines are commented out. The original default config is for MNIST and 2,001 global epochs. |
| `model_frequentist.py`, `model_BayebyBackprop.py` | MNIST MLP with two width-50 hidden layers, CIFAR CNN and text CNN definitions. The BNN has trainable Gaussian mean and softplus standard-deviation parameters for each weight and bias. Training defaults to local reparameterization. Layer initial variance decreases by a factor of two in the FedUAB model. |
| `FL_FedUAB.py` | Each client begins at the broadcast global weights, uses the same distribution as its fixed prior, and trains with mean sampled cross-entropy plus a scaled KL sum. The implementation clips each sampled cross-entropy at 100. The server uses sample-count-weighted Gaussian conflation. |
| `client_base.py`, `server_base.py` | Selects clients deterministically by round. Global and personalized evaluation average softmax probabilities over draws, then report accuracy and NLL. Personalized evaluation fine-tunes at each client. The original driver periodically evaluates on the supplied test set and saves Excel records. |
| `dataset_division.py` | Exposes MNIST and CIFAR-10. It fills each client by requested label proportions for IID, two-label or Dirichlet partitions. It replenishes a depleted class pool from the original indices, which can reassign the same observation, and assigns rounding residuals to a random class. The model and client code reference CNews, while this loader has no CNews branch. Cifar-10 also lacks a corresponding branch in the base client's label-printing helper. |
| `FL_FedAvg.py`, `FL_FedProx.py`, `FL_pFedBayes.py` | The reference has deterministic comparators and a pFedBayes variant. The archive's FedProx sums per-tensor unsquared distances. Its pFedBayes server shares the FedUAB client objective and uses arithmetic server aggregation inherited from the base class. |
| `requirments.txt` | Lists original package pins and omits torchvision, which the image loader imports. The legacy result table relies on pandas chained assignment, which fails to update the table under pandas 3. |

## Adaptation used in the ECG runner

Equations (8)–(10) and Algorithm 1 were checked against `FL_FedUAB.py`. For participating clients with sample counts `n_k`, the runner uses `a_k = n_k / sum(n)`, then computes

```text
prec_k   = a_k / sigma_k^2
mu_g     = sum(prec_k * mu_k) / sum(prec_k)
var_g    = 1 / sum(prec_k)
sigma_g  = sqrt(var_g)
```

The implementation uses log-space precision with a stable softplus inverse and floors standard deviations at `1e-8`. The test suite compares against both a closed-form example and the actual original server function with unequal client counts. The local model starts at the global means and dispersions, and its prior is a detached copy of those weights for that round. [FedUAB paper](https://doi.org/10.1016/j.neunet.2025.107135)

The ECG adaptation uses a one-logit MLP. It matches Bayesian initial means to the deterministic model, preserves local reparameterization and decreasing initial variance, and uses stable binary cross-entropy without the archive's hard loss cap. At evaluation it samples one set of weights per posterior draw and reuses it for all batches in the split. The variational objective and precision weighting remain the FedUAB algorithmic reference. The ECG comparator uses the standard squared FedProx penalty. Paper benchmark scores and personalized evaluation are outside the reported smoke checks.

Group-aware splitting and training-only transformation replace the image-specific partitioner for ECG. The shared experiment reports held-out classification, calibration and optional posterior uncertainty along with selection and client histories. No changes were made inside the original ZIP.
