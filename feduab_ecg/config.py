"""JSON settings shared by every method in an experiment."""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


METHODS = ("logistic", "random_forest", "mlp", "fedavg", "fedprox", "feduab")
FEDERATED = frozenset(("fedavg", "fedprox", "feduab"))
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

    @classmethod
    def load(cls, path: Path) -> "Config":
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object.")
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}.")
        for name in ("methods", "hidden_sizes"):
            if name in values:
                if not isinstance(values[name], list):
                    raise ValueError(f"{name} must be a JSON array.")
                values[name] = tuple(values[name])
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if self.dataset not in ("synthetic", "mitdb", "wfdb"):
            raise ValueError("dataset must be synthetic, mitdb, or wfdb.")
        if self.dataset != "synthetic" and not isinstance(self.data_dir, str):
            raise ValueError("Set data_dir to the local WFDB directory.")
        if self.dataset == "wfdb" and not isinstance(self.groups_csv, str):
            raise ValueError("Set groups_csv to your verified WFDB record-to-group mapping.")
        if self.groups_csv is not None and self.dataset != "wfdb":
            raise ValueError("groups_csv is supported with dataset=wfdb.")
        if not self.methods or any(method not in METHODS for method in self.methods):
            raise ValueError(f"methods must select from {', '.join(METHODS)}.")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("List each experiment method only once.")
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
            "initial_variance", "variance_reduction",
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
        if "feduab" in self.methods and self.eval_mc_samples < 2:
            raise ValueError("FedUAB requires at least two evaluation draws to estimate epistemic variance.")

    def require_int(self, name: str, minimum: int, maximum: int | None = None) -> None:
        value = getattr(self, name)
        if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
            bounds = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
            raise ValueError(f"{name} must be an integer {bounds}.")
