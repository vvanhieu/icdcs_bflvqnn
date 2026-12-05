"""JSON settings shared by every method in an experiment."""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


METHODS = ("logistic", "random_forest", "mlp", "fedavg", "fedprox", "feduab")
VQNN_METHODS = ("vqnn", "gaussian_vqnn", "fedavg_vqnn", "feduab_vqnn")
VQNN_PROFILES = {"q4-l2": (4, 2), "q6-l4": (6, 4)}
VQNN_BACKENDS = ("torch_statevector", "qiskit_aer")
ANGLE_MAPPINGS = ("pi_times_tanh", "half_pi_times_tanh", "clipped_linear")
FEDERATED = frozenset(("fedavg", "fedprox", "feduab", "fedavg_vqnn", "feduab_vqnn"))
BAYESIAN = frozenset(("feduab", "gaussian_vqnn", "feduab_vqnn"))
TABULAR = frozenset(("logistic", "random_forest"))


@dataclass(frozen=True)
class Config:
    dataset: str = "synthetic"
    data_dir: str | None = None
    groups_csv: str | None = None
    methods: tuple[str, ...] = METHODS
    split_seed: int = 42
    seed: int = 42
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    sample_rate: int = 256
    filter_low_hz: float = 0.5
    filter_high_hz: float = 40.0
    pre_seconds: float = 0.25
    post_seconds: float = 0.40
    drop_r_sample: bool = False
    clients: int = 4
    clients_per_round: int = 3
    hidden_sizes: tuple[int, ...] = (32, 16)
    rounds: int = 2
    local_epochs: int = 1
    central_epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 0.05
    prox_mu: float = 0.01
    kl_weight: float = 0.0001
    initial_variance: float = 0.01
    variance_reduction: float = 2.0
    train_mc_samples: int = 2
    eval_mc_samples: int = 8
    calibration_bins: int = 10
    device: str = "cpu"
    cpu_threads: int = 1
    window_mode: str = "single"
    window_count: int = 3
    fixed_windows: tuple[float, ...] = (0.3, 0.5, 0.8)
    window_weights: tuple[float, ...] = (0.25, 0.20, 0.15, 0.20, 0.20)
    feature_families: tuple[str, ...] = ("morphology", "frequency", "wavelet", "quality", "dependency")
    feature_budget: int = 0
    correlation_limit: float = 0.95
    feature_ranking: str = "mutual_information"
    feature_scaling: str = "robust"
    client_partition: str = "balanced"
    record_groups: bool = False
    cohorts: tuple[str, ...] = ("mitdb", "svdb", "incartdb")
    vqnn_profile: str | None = None
    vqnn_reupload: bool = True
    vqnn_angle_mapping: str = "pi_times_tanh"
    vqnn_backend: str = "torch_statevector"
    optimizer: str = "sgd"
    persist_central_optimizer: bool = False
    weight_decay: float = 0.0
    gradient_clip_norm: float | None = None
    threshold_selection: str = "fixed"

    @classmethod
    def load(cls, path: Path) -> "Config":
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object.")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}.")
        for name in ("methods", "hidden_sizes", "fixed_windows", "window_weights", "feature_families", "cohorts"):
            if name in values:
                if not isinstance(values[name], list):
                    raise ValueError(f"{name} must be a JSON array.")
                values[name] = tuple(values[name])
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if self.dataset not in ("synthetic", "mitdb", "svdb", "incartdb", "combined", "wfdb"):
            raise ValueError("Choose synthetic, mitdb, svdb, incartdb, combined or wfdb.")
        if self.dataset != "synthetic" and not isinstance(self.data_dir, str):
            raise ValueError("Set data_dir to the local WFDB directory.")
        if self.dataset == "wfdb" and not isinstance(self.groups_csv, str):
            raise ValueError("Set groups_csv to your verified WFDB record-to-group mapping.")
        if self.groups_csv is not None and (not isinstance(self.groups_csv, str)
                or self.dataset not in ("wfdb", "svdb", "incartdb", "combined")):
            raise ValueError("groups_csv is supported for wfdb, svdb, incartdb and combined.")
        if self.dataset in ("svdb", "incartdb", "combined") and self.groups_csv is None and not self.record_groups:
            raise ValueError("Set groups_csv for verified grouping or record_groups=true for exploratory record grouping.")
        if (len(self.cohorts) != len(set(self.cohorts)) or len(self.cohorts) < 2
                or set(self.cohorts) - {"mitdb", "svdb", "incartdb"}):
            raise ValueError("cohorts must contain two or three distinct PhysioNet cohorts.")
        if type(self.record_groups) is not bool:
            raise ValueError("record_groups must be true or false.")
        if self.client_partition not in ("balanced", "quantity_imbalanced", "cohort"):
            raise ValueError("client_partition must be balanced, quantity_imbalanced, or cohort.")
        if self.client_partition == "cohort" and (self.dataset != "combined" or self.clients < len(self.cohorts)):
            raise ValueError("Cohort client partitioning needs a combined run with at least one client per cohort.")
        if self.window_mode not in ("single", "fixed", "training", "record"):
            raise ValueError("window_mode must be single, fixed, training, or record.")
        self.require_int("window_count", 1, 9)
        if (not self.fixed_windows or len(set(self.fixed_windows)) != len(self.fixed_windows)
                or any(not isinstance(value, (int, float)) or not 0.2 <= value <= 2 for value in self.fixed_windows)):
            raise ValueError("Choose distinct fixed window durations from 0.2 to 2 seconds.")
        if (len(self.window_weights) != 5 or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < 0 for value in self.window_weights) or sum(self.window_weights) <= 0):
            raise ValueError("Use five nonnegative window weights with positive total weight.")
        allowed_families = {"morphology", "frequency", "wavelet", "quality", "dependency"}
        if len(set(self.feature_families)) != len(self.feature_families) or set(self.feature_families) - allowed_families:
            raise ValueError("Select distinct waveform feature families.")
        if type(self.feature_budget) is not int or self.feature_budget not in (0, 4, 8, 16, 32, 64):
            raise ValueError("feature_budget must be 4, 8, 16, 32, 64, or 0 for the full filtered pool.")
        if self.window_mode == "single" and self.feature_budget:
            raise ValueError("Compact feature selection uses fixed, training or record window mode.")
        if not isinstance(self.correlation_limit, (int, float)) or not 0 < self.correlation_limit <= 1:
            raise ValueError("correlation_limit must be greater than zero and at most one.")
        if self.feature_ranking not in ("mutual_information", "pearson") or self.feature_scaling not in ("robust", "standard"):
            raise ValueError("Choose mutual_information or pearson ranking and robust or standard scaling.")
        allowed_methods = (*METHODS, *VQNN_METHODS)
        if not self.methods or any(method not in allowed_methods for method in self.methods):
            raise ValueError(f"methods must select from {', '.join(allowed_methods)}.")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("List each experiment method only once.")
        if self.vqnn_profile is not None and self.vqnn_profile not in VQNN_PROFILES:
            raise ValueError("vqnn_profile must be q4-l2 or q6-l4.")
        if set(self.methods) & set(VQNN_METHODS) and self.vqnn_profile is None:
            raise ValueError("Choose a vqnn_profile for quantum methods.")
        if type(self.vqnn_reupload) is not bool:
            raise ValueError("vqnn_reupload must be true or false.")
        if self.vqnn_angle_mapping not in ANGLE_MAPPINGS:
            raise ValueError(f"vqnn_angle_mapping must be one of {', '.join(ANGLE_MAPPINGS)}.")
        if self.vqnn_backend not in VQNN_BACKENDS:
            raise ValueError(f"vqnn_backend must be one of {', '.join(VQNN_BACKENDS)}.")
        if self.vqnn_backend == "qiskit_aer" and self.device != "cpu":
            raise ValueError("Set device to cpu for Qiskit Aer execution.")
        if self.optimizer not in ("sgd", "adamw"):
            raise ValueError("optimizer must be sgd or adamw.")
        if type(self.persist_central_optimizer) is not bool:
            raise ValueError("persist_central_optimizer must be true or false.")
        if (self.gradient_clip_norm is not None and (type(self.gradient_clip_norm) not in (int, float)
                or not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0)):
            raise ValueError("gradient_clip_norm must be a positive finite norm.")
        if self.threshold_selection not in ("fixed", "balanced_accuracy"):
            raise ValueError("threshold_selection must be fixed or balanced_accuracy.")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda.")
        if type(self.drop_r_sample) is not bool:
            raise ValueError("drop_r_sample must be true or false.")
        for name in ("seed", "split_seed"):
            self.require_int(name, 0, 2**32 - 1)
        for name in (
            "sample_rate", "clients", "clients_per_round", "rounds", "local_epochs",
            "central_epochs", "batch_size", "train_mc_samples", "eval_mc_samples",
            "calibration_bins", "cpu_threads",
        ):
            self.require_int(name, 1)
        if self.clients_per_round > self.clients:
            raise ValueError("clients_per_round must be no greater than clients.")
        if not self.hidden_sizes or any(type(size) is not int or size < 1 for size in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers.")
        for name in (
            "validation_fraction", "test_fraction", "pre_seconds", "post_seconds",
            "filter_low_hz", "filter_high_hz", "learning_rate", "prox_mu", "kl_weight",
            "initial_variance", "variance_reduction", "weight_decay",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number.")
        if not (self.validation_fraction > 0 and self.test_fraction > 0
                and self.validation_fraction + self.test_fraction < 1):
            raise ValueError("Validation and test fractions must be positive and sum to less than one.")
        if not 0 < self.filter_low_hz < self.filter_high_hz < self.sample_rate / 2:
            raise ValueError("Filter cutoffs must be ordered and below the resampled Nyquist frequency.")
        if self.pre_seconds < 0.12 or self.post_seconds < 0.12 or self.sample_rate < 25:
            raise ValueError("Use a beat window of at least 120 ms on each side and sample_rate >= 25.")
        window_length = round(self.pre_seconds * self.sample_rate) + round(self.post_seconds * self.sample_rate) + 1
        if window_length <= 27:
            raise ValueError("The resampled beat window must exceed the bandpass filter's 27-sample padding.")
        if self.learning_rate <= 0 or self.initial_variance <= 0 or self.variance_reduction < 1:
            raise ValueError("Use positive learning_rate and initial_variance, and variance_reduction >= 1.")
        if BAYESIAN.intersection(self.methods) and self.eval_mc_samples < 2:
            raise ValueError("FedUAB requires at least two evaluation draws to estimate epistemic variance.")

    def require_int(self, name: str, minimum: int, maximum: int | None = None) -> None:
        value = getattr(self, name)
        if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
            bounds = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
            raise ValueError(f"{name} must be an integer {bounds}.")
