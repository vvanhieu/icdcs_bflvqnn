"""Audit and improve the Gaussian FedUAB-VQNN on MIT-BIH validation."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import mutual_info_score

from .config import ANGLE_MAPPINGS, BAYESIAN, FEDERATED, Config, VQNN_METHODS, VQNN_PROFILES
from .data import Observations, prepare, sha256_file
from .experiment import create_run_directory, environment, save_data_manifests, save_evaluation, setup_device, write_csv, write_json
from .metrics import posterior_prediction, score
from .models import inverse_softplus, standard_deviation
from .reference import REFERENCE_FILE, capture, pinned_json
from .study import read_json
from .training import derive_seed, fit_neural, make_neural_model, make_optimizer, predict_torch, probability_draws, update_model
from .vqnn_inputs import apply_angles, fit_angle_mapping, fit_angles
from .vqnn_verify import audit_predictions, read_rows, verify_circuit


SCORE_FIELDS = ("average_precision", "auroc", "negative_log_likelihood", "brier", "ece")


def save_rows(path: Path, rows: list[dict]) -> None:
    columns = dict.fromkeys(key for row in rows for key in row)
    write_csv(path, ({key: row.get(key) for key in columns} for row in rows))


def select_rows(rows: np.ndarray, budget: int, seed: int) -> np.ndarray:
    if len(rows) <= budget:
        return rows
    return np.sort(np.random.default_rng(seed).choice(rows, budget, replace=False))


def fit_reference(args) -> tuple[Config, dict | None, dict | None]:
    if args.study_dir:
        reference = capture(args.study_dir)
        manifest = args.study_dir / REFERENCE_FILE
        if manifest.exists() and read_json(manifest) != reference:
            raise ValueError("The saved classical reference differs from the study artifacts.")
        base = Config.load(Path(reference["runs"][str(args.seed)]["config"]["path"]))
        base = replace(base, data_dir=reference["datasets"]["mitdb"]["data_dir"])
        transform = pinned_json(reference["transform"])
    else:
        base = Config.load(args.config) if args.config else Config()
        transform, reference = None, None
        if args.data_dir:
            base = replace(base, data_dir=str(args.data_dir.resolve()))
    if base.dataset not in ("mitdb", "synthetic"):
        raise ValueError("VQNN development uses MIT-BIH validation or the synthetic check.")
    return replace(
        base, seed=args.seed, vqnn_profile=None, vqnn_angle_mapping="pi_times_tanh", vqnn_reupload=True,
        methods=("mlp",), optimizer="adamw", learning_rate=0.001, weight_decay=0.0001,
        gradient_clip_norm=1.0, threshold_selection="balanced_accuracy", persist_central_optimizer=False,
        central_epochs=args.epochs, rounds=args.rounds, local_epochs=1, train_mc_samples=1,
        eval_mc_samples=args.evaluation_draws,
    ), reference, transform


def schedule_for(config: Config, observations: Observations, reference: dict | None) -> list[list[int]]:
    count = len(observations.clients)
    active = min(count, config.clients_per_round)
    if reference is None:
        rng = np.random.default_rng(derive_seed(config.seed, 96))
        return [rng.choice(count, size=active, replace=False).tolist() for _ in range(config.rounds)]
    schedule = pinned_json(reference["runs"][str(config.seed)]["clients"])["schedule"][:config.rounds]
    if len(schedule) != config.rounds or any(
        len(r) != active or len(set(r)) != active or not set(r) <= set(range(count)) for r in schedule
    ):
        raise ValueError("The saved client schedule does not cover the requested budget.")
    return schedule


def prepared_angles(
    raw: Observations, profile: str, output: Path, *, selected_features: dict | None = None,
) -> dict[str, Observations]:
    train = raw.splits["train"]
    names = list(raw.transform["feature_names"])
    settings = selected_features if selected_features is not None else fit_angles(
        raw.features[train], raw.labels[train], names, profile,
    )
    variants, distribution = {}, []
    for mapping in ANGLE_MAPPINGS:
        fitted = fit_angle_mapping(settings, raw.features[train], mapping)
        features = apply_angles(raw.features, names, fitted, profile)
        variants[mapping] = replace(raw, features=features, transform={**raw.transform, "dense_angle": fitted})
        for split in ("train", "validation"):
            indices = raw.splits[split]
            labels = raw.labels[indices]
            for position, name in enumerate(fitted["feature_names"]):
                angles = features[indices, position]
                original = raw.features[indices, fitted["selected_columns"][position]]
                q = np.quantile(angles, (0, 0.25, 0.5, 0.75, 1))
                unique_angles = len(np.unique(angles))
                unique_source = len(np.unique(original))
                limit = np.pi / 2 if mapping == "half_pi_times_tanh" else np.pi
                distribution.append({
                    "mapping": mapping, "split": split, "feature": name, "position": position,
                    "gate": "RY" if position % 2 == 0 else "RZ", "wire": position // 2,
                    "training_center": fitted["center"][position], "training_iqr_scale": fitted["scale"][position],
                    "min": q[0], "q25": q[1], "median": q[2], "q75": q[3], "max": q[4],
                    "near_pi_fraction": float(np.mean(np.abs(angles) >= np.pi * 0.99)),
                    "near_mapping_limit_fraction": float(np.mean(np.abs(angles) >= limit * 0.99)),
                    "normal_angle_sd": float(angles[labels == 0].std()) if (labels == 0).any() else None,
                    "abnormal_angle_sd": float(angles[labels == 1].std()) if (labels == 1).any() else None,
                    "unique_source_scores": unique_source, "unique_angles": unique_angles,
                    "merged_unique_fraction": 1 - unique_angles / unique_source,
                    "binned_mutual_information": float(mutual_info_score(
                        labels, np.searchsorted(np.unique(np.quantile(angles, np.arange(1, 8) / 8)), angles),
                    )),
                })
    write_csv(output / "feature_angle_distribution.csv", distribution)
    write_json(output / "angle_transforms.json", {name: value.transform["dense_angle"] for name, value in variants.items()})
    return variants


def tiny_learning(config: Config, observations: Observations, device, output: Path) -> None:
    rng = np.random.default_rng(derive_seed(config.seed, 411))
    training = observations.splits["train"]
    chosen = np.concatenate([rng.choice(
        training[observations.labels[training] == label], min(32, int((observations.labels[training] == label).sum())),
        replace=False,
    ) for label in (0, 1)])
    if len(np.unique(observations.labels[chosen])) != 2:
        raise ValueError("The tiny set requires both training labels.")
    write_csv(output / "tiny_subset_ids.csv", (observations.rows[i] for i in chosen))
    synthetic_y = np.arange(64) % 2
    synthetic_x = rng.normal(0, 0.1, (64, observations.features.shape[1])).astype(np.float32)
    synthetic_x[:, 0] += np.where(synthetic_y == 1, 1.2, 0.0).astype(np.float32)
    history, trace = [], []
    tiny = replace(config, learning_rate=0.01, batch_size=16, persist_central_optimizer=True)
    write_json(output / "tiny_subset_config.json", {"config": asdict(tiny), "epochs": 60, "selection_seed": config.seed})
    for dataset, values, target in (("simple_target", synthetic_x, synthetic_y),
                                    ("ecg_training_subset", observations.features[chosen], observations.labels[chosen])):
        started = perf_counter()
        torch.manual_seed(config.seed)
        features = torch.from_numpy(values).to(device)
        labels = torch.as_tensor(target, dtype=torch.float32, device=device)
        model = make_neural_model("vqnn", features.shape[1], tiny, device)
        optimizer = make_optimizer(model, tiny)
        ids = np.arange(len(labels))
        steps = 0
        for epoch in range(61):
            if epoch:
                loss = update_model(
                    model, features, labels, ids, tiny, 1, derive_seed(config.seed, 412, epoch),
                    optimizer=optimizer, trace=lambda row: trace.append({"dataset": dataset, "epoch": epoch, **row}),
                    trace_interval=4,
                )
                steps += loss["optimizer_steps"]
            if epoch % 5 == 0:
                metrics, _ = score(target, predict_torch(model, features, tiny, config.seed), tiny.calibration_bins)
                history.append({"dataset": dataset, "epoch": epoch, "optimizer_steps": steps, "seconds": perf_counter() - started,
                                **{name: metrics[name] for name in (*SCORE_FIELDS, "accuracy")}})
        print(f"  Tiny {dataset} training AP {history[-1]['average_precision']:.4f}", flush=True)
    save_rows(output / "tiny_subset_history.csv", history)
    save_rows(output / "tiny_subset_gradients.csv", trace)


class DiagnosticStudy:
    def __init__(self, output: Path, variants: dict[str, Observations], device, trace_interval: int):
        self.output, self.variants, self.device, self.trace_interval = output, variants, device, trace_interval
        self.scores, self.resources = [], []

    def train(self, condition: str, method: str, config: Config, schedule=(), *, monitor_clients: bool = False):
        config = replace(config, methods=(method,))
        config.validate()
        observations = self.variants[config.vqnn_angle_mapping]
        train, valid = (observations.splits[name] for name in ("train", "validation"))
        features = torch.from_numpy(observations.features).to(self.device)
        labels = torch.as_tensor(observations.labels, dtype=torch.float32, device=self.device)
        bayesian = method in BAYESIAN
        quantum = method in VQNN_METHODS
        federated = method in FEDERATED
        monitor = select_rows(train, 2048, derive_seed(config.seed, 91)) if bayesian else train
        case = self.output / "checkpoints" / f"{condition}-{method}-seed{config.seed}"
        case.mkdir(parents=True)
        write_json(case / "config.json", asdict(config))
        write_json(case / "transform.json", observations.transform)
        write_json(case / "schedule.json", list(schedule))
        print(f"{condition} · {method} · seed {config.seed}", flush=True)
        traces = []
        start = perf_counter()
        fitted = fit_neural(
            method, observations, config, features, labels, schedule, trace=traces.append if quantum else None,
            trace_interval=self.trace_interval, train_monitor=monitor, client_monitor=monitor_clients,
        )
        fit_seconds = perf_counter() - start
        prediction_start = perf_counter()
        selection_seed = derive_seed(config.seed, 32)
        predictive = predict_torch(fitted.model, features[valid], config, selection_seed)
        validation = save_evaluation(
            case, observations.labels[valid], predictive,
            (observations.rows[i] for i in valid), config, fitted.validation["threshold"],
        )
        inference_seconds = perf_counter() - prediction_start
        training, _ = score(observations.labels[train], predict_torch(fitted.model, features[train], config, selection_seed),
                            config.calibration_bins, fitted.validation["threshold"])
        factor = {"condition": condition, "method": method, "seed": config.seed}
        write_json(case / "metrics.json", {
            **factor, "best_step": fitted.best_step, "train": training, "validation": validation,
            "evaluation_seed": selection_seed, "training_score_rows_in_curve": len(monitor),
            "validation_probability_quantiles": np.quantile(predictive.probability, (0.05, 0.5, 0.95)).tolist(),
            "validation_predicted_positive_rate": float(np.mean(predictive.probability >= fitted.validation["threshold"])),
        })
        torch.save({key: value.cpu() for key, value in fitted.model.state_dict().items()}, case / "model.pt")
        write_csv(case / "history.csv", fitted.history)
        write_csv(case / "client_history.csv", fitted.client_history)
        save_rows(case / "batch_trace.csv", traces)
        if quantum:
            model = fitted.model
            rotations = model.rotations_mu if bayesian else model.rotations
            couplings = model.couplings_mu if bayesian else model.couplings
            with torch.no_grad():
                state = model.circuit.statevector(features[valid[:32]], rotations, couplings)
                readout = model.circuit(features[valid[:32]], rotations, couplings)
                write_json(case / "circuit_snapshot.json", {
                    "validation_beats": min(32, len(valid)), "quantum_output_mean": readout.mean().item(),
                    "quantum_output_sd": readout.std(unbiased=False).item(),
                    "state_norm_max_error": (state.abs().square().sum(dim=1) - 1).abs().max().item(),
                })
        total_seen = sum(row["training_observations"] for row in fitted.history) * (config.local_epochs if federated else 1)
        self.resources.append({
            **factor, "fit_seconds": fit_seconds, "validation_inference_and_export_seconds": inference_seconds,
            "wall_seconds": perf_counter() - start, "processed_training_beats": total_seen,
            "optimizer_steps": sum(row["optimizer_steps"] for row in fitted.history),
            "trainable_parameters": fitted.trainable_parameters,
            "training_statevector_evaluations": total_seen * (config.train_mc_samples if bayesian else 1) if quantum else None,
            "checkpoint_validation_statevector_evaluations": len(valid) * (config.eval_mc_samples if bayesian else 1)
            if quantum else None,
            "parameter_payload_bytes": sum(row.get("parameter_payload_bytes", 0) for row in fitted.history),
        })
        result = {**factor, "checkpoint": str(case.relative_to(self.output)), "best_step": fitted.best_step,
                  "learning_rate": config.learning_rate, "angle_mapping": config.vqnn_angle_mapping,
                  "persist_optimizer": config.persist_central_optimizer, "local_epochs": config.local_epochs,
                  "train_mc_samples": config.train_mc_samples, "evaluation_mc_samples": config.eval_mc_samples,
                  **{f"{split}_{name}": metrics[name] for split, metrics in (("training", training), ("validation", validation))
                     for name in SCORE_FIELDS}}
        self.scores.append(result)
        save_rows(self.output / "scores.csv", self.scores)
        save_rows(self.output / "resource_usage.csv", self.resources)
        print(f"  selected {fitted.best_step} | AP {validation['average_precision']:.4f} validation, "
              f"{training['average_precision']:.4f} training", flush=True)
        return result, fitted

    def central(self, base: Config) -> Config:
        _, mlp = self.train("reference", "mlp", base)
        curves = [{"condition": "reference", "method": "mlp", **row} for row in mlp.history]
        candidates = []

        def candidate(label: str, config: Config):
            result, fitted = self.train(label, "vqnn", config)
            candidates.append((label, config, result["validation_average_precision"]))
            curves.extend({"condition": label, "method": "vqnn", **row} for row in fitted.history)
            save_rows(self.output / "centralized_learning_curve.csv", curves)

        candidate("reference", base)
        for rate in (0.0001, 0.0003, 0.003):
            candidate(f"lr-{rate:g}", replace(base, learning_rate=rate))
        _, rate_winner, _ = max(candidates, key=lambda trial: trial[2])
        for mapping in ANGLE_MAPPINGS[1:]:
            candidate(mapping, replace(rate_winner, vqnn_angle_mapping=mapping))
        _, winner, _ = max(candidates, key=lambda trial: trial[2])
        if base.central_epochs > 1:
            candidate("persistent-adamw", replace(winner, persist_central_optimizer=True))
        label, selected, _ = max(candidates, key=lambda trial: trial[2])
        if selected != base:
            _, mlp = self.train("selected", "mlp", selected)
            curves.extend({"condition": "selected", "method": "mlp", **row} for row in mlp.history)
            save_rows(self.output / "centralized_learning_curve.csv", curves)
        write_json(self.output / "selected_central_config.json", {"condition": label, "config": asdict(selected)})
        return selected

    def bayesian(self, selected: Config, draws: tuple[int, ...]) -> int:
        trials, curves = [], []
        for count in draws:
            condition = f"central-mc{count}"
            config = replace(selected, train_mc_samples=count)
            result, fitted = self.train(condition, "gaussian_vqnn", config)
            trials.append((result, fitted, config))
            curves.extend({"condition": condition, "method": "gaussian_vqnn", **row} for row in fitted.history)
            save_rows(self.output / "centralized_bayesian_curve.csv", curves)
        result, fitted, config = max(trials, key=lambda trial: trial[0]["validation_average_precision"])
        observations = self.variants[config.vqnn_angle_mapping]
        valid = observations.splits["validation"]
        features = torch.from_numpy(observations.features[valid]).to(self.device)
        start = perf_counter()
        samples = list(probability_draws(
            fitted.model, features, replace(config, eval_mc_samples=100), derive_seed(config.seed, 32),
        ))
        seconds = perf_counter() - start
        estimates = []
        for count in (10, 30, 50, 100):
            prediction = posterior_prediction(samples[:count])
            metrics, _ = score(observations.labels[valid], prediction, config.calibration_bins)
            estimates.append({"condition": result["condition"], "draws": count, "validation_observations": len(valid),
                              "statevector_evaluations": count * len(valid),
                              **{key: value for key, value in metrics.items() if key in SCORE_FIELDS or key.startswith("mean_")}})
        write_csv(self.output / "centralized_bayesian_posterior_sweep.csv", estimates)
        write_json(self.output / "posterior_sweep_timing.json", {"draws": 100, "inference_seconds": seconds})
        return config.train_mc_samples

    def one_client(self, config: Config) -> None:
        observations = self.variants[config.vqnn_angle_mapping]
        indices = select_rows(observations.clients[0], 256, derive_seed(config.seed, 93))
        valid = select_rows(observations.splits["validation"], 512, derive_seed(config.seed, 94))
        scoped = replace(observations, splits={**observations.splits, "train": indices, "validation": valid}, clients=(indices,))
        features = torch.from_numpy(observations.features).to(self.device)
        labels = torch.as_tensor(observations.labels, dtype=torch.float32, device=self.device)
        config = replace(config, rounds=1, local_epochs=1, central_epochs=1, clients_per_round=1)
        reports = {}
        for method in ("fedavg_vqnn", "feduab_vqnn"):
            torch.manual_seed(config.seed)
            direct = make_neural_model(method, features.shape[1], config, self.device)
            prior = {name: value.detach().clone() for name, value in direct.state_dict().items()}
            loss = update_model(direct, features, labels, indices, config, 1, derive_seed(config.seed, 1, 0), prior=prior)
            fitted = fit_neural(method, scoped, config, features, labels, [[0]])
            maximum = max((value - fitted.model.state_dict()[name]).abs().max().item()
                          for name, value in direct.state_dict().items())
            seed = derive_seed(config.seed, 32)
            p = predict_torch(direct, features[valid], config, seed).probability
            q = predict_torch(fitted.model, features[valid], config, seed).probability
            local_scores, _ = score(observations.labels[valid], predict_torch(direct, features[valid], config, seed),
                                    config.calibration_bins)
            scale_error = max(
                (value - inverse_softplus(standard_deviation(value))).abs().max().item()
                for name, value in direct.state_dict().items() if name.endswith("_rho")
            ) if method in BAYESIAN else None
            reports[method] = {"training_observations": len(indices), "validation_observations": len(valid),
                               "optimizer_steps": loss["optimizer_steps"], "maximum_parameter_difference": maximum,
                               "local_validation_ap": local_scores["average_precision"],
                               "global_validation_ap": fitted.validation["average_precision"],
                               "local_training_bce": loss["train_nll"],
                               "maximum_probability_difference": float(np.max(np.abs(p - q))),
                               "maximum_rho_roundtrip_error": scale_error}
            if maximum > 1e-7 or reports[method]["maximum_probability_difference"] > 1e-7:
                raise AssertionError(f"The one-client {method} update differs from the matched local update.")
        write_json(self.output / "one_client_equivalence.json", reports)

    def federation(self, base: Config, selected: Config, schedule: list[list[int]], monte_carlo: int) -> None:
        self.one_client(selected)
        two = [selected_clients[:2] for selected_clients in schedule[:2]]
        if not two or len(two[0]) != 2:
            raise ValueError("The two-client comparison needs two available participants.")
        comparisons = []
        for method in ("fedavg_vqnn", "feduab_vqnn"):
            _, fitted = self.train("two-clients", method, replace(selected, rounds=len(two), clients_per_round=2),
                                   two, monitor_clients=True)
            comparisons.extend({"method": method, **row} for row in fitted.client_history)
        save_rows(self.output / "two_client_comparison.csv", comparisons)
        curves, local = [], []
        methods = ("fedavg", "fedavg_vqnn", "feduab", "feduab_vqnn")
        selected = replace(selected, persist_central_optimizer=False)
        cases = [("reference-federated", base)]
        if selected != base:
            cases.append(("selected-federated", selected))
        for condition, config in cases:
            for method in methods:
                _, fitted = self.train(condition, method, config, schedule, monitor_clients=True)
                curves.extend({"condition": condition, "method": method, **row} for row in fitted.history)
                local.extend({"condition": condition, "method": method, **row} for row in fitted.client_history)
                save_rows(self.output / "federated_validation_curve.csv", curves)
                save_rows(self.output / "federated_client_updates.csv", local)
        if monte_carlo > 1:
            config = replace(selected, train_mc_samples=monte_carlo)
            _, fitted = self.train(f"selected-mc{monte_carlo}-federated", "feduab_vqnn", config, schedule,
                                   monitor_clients=True)
            curves.extend({"condition": f"selected-mc{monte_carlo}-federated", "method": "feduab_vqnn", **row}
                          for row in fitted.history)
            save_rows(self.output / "federated_validation_curve.csv", curves)
        matched = [list(range(len(self.variants[base.vqnn_angle_mapping].clients)))] * base.central_epochs
        result, fitted = self.train("full-participation", "fedavg_vqnn", replace(
            base, rounds=len(matched), clients_per_round=base.clients,
        ), matched)
        save_rows(self.output / "matched_federated_learning_curve.csv",
                  [{"condition": result["condition"], "method": result["method"], **row} for row in fitted.history])


def confirm_federation(study: DiagnosticStudy, source: Path, base: Config, schedule: list[list[int]]) -> None:
    original = read_rows(source / "scores.csv")
    case_names = ("reference-federated", "selected-federated")
    selected = {(row["condition"], row["method"]): row for row in original if row["condition"] in case_names}
    expected = {(condition, method) for condition in case_names
                for method in ("fedavg", "fedavg_vqnn", "feduab", "feduab_vqnn")}
    if set(selected) != expected:
        raise ValueError("Complete both source federated settings and their matched controls before confirmation.")
    previous_seed, = {int(row["seed"]) for row in selected.values()}
    if previous_seed == base.seed:
        raise ValueError("Use a different training seed for confirmation.")
    curves = []
    for (condition, method), row in selected.items():
        settings = Config.load(source / row["checkpoint"] / "config.json")
        config = replace(settings, seed=base.seed, data_dir=base.data_dir, device=base.device, cpu_threads=base.cpu_threads)
        _, fitted = study.train(condition, method, config, schedule, monitor_clients=True)
        curves.extend({"condition": condition, "method": method, **step} for step in fitted.history)
    save_rows(study.output / "federated_validation_curve.csv", curves)
    paired = []
    for candidate in study.scores:
        method = candidate["method"]
        if candidate["condition"] != case_names[1]:
            continue
        baseline = next(row for row in study.scores if row["method"] == method and row["condition"] == case_names[0])
        for metric in SCORE_FIELDS:
            key = f"validation_{metric}"
            first = float(selected[case_names[1], method][key]) - float(selected[case_names[0], method][key])
            second = candidate[key] - baseline[key]
            paired.append({"method": method, "metric": metric, "original_seed": previous_seed, "confirmation_seed": base.seed,
                           "original_delta": first, "confirmation_delta": second,
                           "mean_paired_delta": mean((first, second)), "sample_sd": stdev((first, second))})
    write_csv(study.output / "paired_seed_differences.csv", paired)


def run_diagnostic(args) -> Path:
    base, reference, transform = fit_reference(args)
    if args.stage == "confirm":
        source = read_json(args.selection / "config.json")
        base = replace(base, rounds=source["base"]["rounds"], eval_mc_samples=source["base"]["eval_mc_samples"])
        if source["profile"] != args.profile:
            raise ValueError("Use the circuit profile recorded in the source diagnostic.")
    device = setup_device(base)
    out = args.output_dir or (args.study_dir or Path("results")) / "vqnn" / args.profile / "diagnostics"
    output = create_run_directory(out.resolve())
    print(f"VQNN diagnostic directory {output}", flush=True)
    write_json(output / "config.json", {
        "profile": args.profile, "stage": args.stage, "base": asdict(base), "prediction_runs": [str(p) for p in args.prediction_run],
        "training_draw_budgets": args.training_draws, "trace_interval": args.trace_interval,
        "selection_source": str(args.selection.resolve()) if args.selection else None,
    })
    write_json(output / "environment.json", environment(device))
    write_json(output / "status.json", {"state": "running", "evaluation_split": "validation"})
    try:
        if args.prediction_run:
            audit = [row for path in args.prediction_run for row in audit_predictions(path, args.replay_predictions)]
            write_csv(output / "prediction_audit.csv", audit)
            table = [
                "| Run | Method | Prevalence | AP | Reversed AP | AUROC | Probability SD |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for row in audit:
                table.append(f"| {Path(row['run']).name} | {row['method']} | {row['positive_prevalence']:.4f} | "
                             f"{row['average_precision']:.4f} | {row['reversed_average_precision']:.4f} | "
                             f"{row['auroc']:.4f} | {row['probability_sd']:.4f} |")
            (output / "audit_report.md").write_text(
                "# Validation prediction audit\n\n"
                f"Checked {len(audit)} method records against beat identities, labels, metrics and selected steps. "
                f"{sum(row['checkpoint_probability_max_error'] is not None for row in audit)} checkpoints were replayed. "
                "Reversed AP describes ranking direction for diagnosis. Training and model selection use anomaly probabilities.\n\n"
                + "\n".join(table) + "\n",
                encoding="utf-8",
            )
        torch.set_num_threads(base.cpu_threads)
        gate_reports, gradient_checks = [], []
        for profile in VQNN_PROFILES:
            gate_result, gradients = verify_circuit(profile, args.seed)
            gate_reports.append(gate_result)
            gradient_checks.extend(gradients)
        write_json(output / "circuit_verification.json", gate_reports)
        write_csv(output / "gradient_checks.csv", gradient_checks)
        if args.stage != "verify":
            raw = prepare(base, transform)
            schedule = schedule_for(base, raw, reference)
            save_data_manifests(output, raw, schedule)
            if reference is not None:
                if raw.manifest["inventory"] != pinned_json(reference["datasets"]["mitdb"]["manifest"])["inventory"]:
                    raise ValueError("The prepared recordings differ from the saved MIT-BIH reference.")
                if sha256_file(output / "observation_splits.csv") != reference["observation_splits"]["sha256"]:
                    raise ValueError("The beat split or client membership differs from the MIT-BIH reference.")
            print(f"Prepared {len(raw.splits['train'])} training and {len(raw.splits['validation'])} validation beats.", flush=True)
            variants = prepared_angles(raw, args.profile, output)
            base = replace(base, vqnn_profile=args.profile)
            study = DiagnosticStudy(output, variants, device, args.trace_interval)
            if args.stage == "confirm":
                if sha256_file(output / "observation_splits.csv") != sha256_file(args.selection / "observation_splits.csv"):
                    raise ValueError("The confirmation beat identities or client assignments differ from the source.")
                if raw.manifest["inventory"] != read_json(args.selection / "dataset.json")["inventory"]:
                    raise ValueError("The confirmation recording fingerprints differ from the source.")
                if read_json(output / "angle_transforms.json") != read_json(args.selection / "angle_transforms.json"):
                    raise ValueError("The confirmation angle transforms differ from the source.")
                confirm_federation(study, args.selection, base, schedule)
            else:
                tiny_learning(base, variants[base.vqnn_angle_mapping], device, output)
                selected = study.central(base)
                if args.stage == "all":
                    draws = study.bayesian(selected, tuple(args.training_draws))
                    study.federation(base, selected, schedule, draws)
        from .vqnn_report import report

        report(output)
    except (Exception, KeyboardInterrupt) as error:
        write_json(output / "status.json", {"state": "failed", "evaluation_split": "validation", "error": str(error)})
        raise
    write_json(output / "status.json", {"state": "completed", "evaluation_split": "validation"})
    return output


def positive(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Choose a positive integer.")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--study-dir", type=Path, help="Read the frozen MIT-BIH split and client schedule.")
    data.add_argument("--config", type=Path, help="Use a standalone configuration, such as configs/mitdb.json.")
    parser.add_argument("--data-dir", type=Path, help="Override the standalone WFDB path.")
    parser.add_argument("--profile", choices=VQNN_PROFILES, default="q6-l4")
    parser.add_argument("--stage", choices=("verify", "central", "all", "confirm"), default="all")
    parser.add_argument("--selection", type=Path, help="Completed diagnostic directory for a paired-seed confirmation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=positive, default=1)
    parser.add_argument("--rounds", type=positive, default=3)
    parser.add_argument("--training-draws", nargs="+", type=int, choices=(1, 2, 5), default=(1, 2))
    parser.add_argument("--evaluation-draws", type=positive, default=10)
    parser.add_argument("--trace-interval", type=positive, default=100)
    parser.add_argument("--prediction-run", type=Path, action="append", default=[])
    parser.add_argument("--replay-predictions", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.study_dir and args.data_dir:
        parser.error("A frozen study supplies its own data path. Use --data-dir with --config.")
    if (args.stage == "confirm") != (args.selection is not None):
        parser.error("Use --selection with --stage confirm.")
    if args.evaluation_draws < 2:
        parser.error("Bayesian predictive uncertainty requires at least two draws.")
    if len(set(args.training_draws)) != len(args.training_draws):
        parser.error("Provide distinct posterior training draw counts.")
    try:
        output = run_diagnostic(args)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        parser.exit(2, f"VQNN diagnostic failed. {error}\n")
    print(f"Diagnostic results saved to {output / 'summary.md'}")


if __name__ == "__main__":
    main()
