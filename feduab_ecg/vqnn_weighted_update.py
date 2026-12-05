"""Apply positive-class BCE weighting in quantum updates."""

from collections.abc import Callable
from math import isfinite

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import VQNN_METHODS, Config
from .models import GaussianModel
from .training import derive_seed, gradient_diagnostics, make_optimizer, parameter_diagnostics


def validate_positive_weight(weight: float) -> None:
    if type(weight) not in (int, float) or not isfinite(weight) or weight <= 0:
        raise ValueError("The positive class weight must be finite and greater than zero.")


def update_weighted_quantum(
    model: nn.Module, features: torch.Tensor, labels: torch.Tensor, indices: np.ndarray,
    config: Config, epochs: int, seed: int, prior: dict[str, torch.Tensor] | None = None, *,
    positive_weight: float, optimizer: torch.optim.Optimizer | None = None,
    trace: Callable[[dict], None] | None = None, trace_interval: int = 1,
    batch_trace: Callable[[dict], None] | None = None,
) -> dict:
    if len(config.methods) != 1 or config.methods[0] not in VQNN_METHODS:
        raise ValueError("Positive class weighting requires exactly one quantum method.")
    validate_positive_weight(positive_weight)
    pos_weight = labels.new_tensor(positive_weight) if positive_weight != 1.0 else None
    if pos_weight is not None and (not pos_weight.isfinite() or pos_weight <= 0):
        raise ValueError("The positive class weight is outside the training tensor's numerical range.")

    optimizer = optimizer if optimizer is not None else make_optimizer(model, config)
    shuffle = torch.Generator().manual_seed(seed)
    noise = torch.Generator(device=features.device).manual_seed(derive_seed(seed, 1))
    rows = torch.as_tensor(indices, device=features.device)
    bayesian = isinstance(model, GaussianModel)
    if bayesian and prior is None:
        raise ValueError("Gaussian training needs a fixed prior for the local or centralized update.")

    model.train()
    total = torch.zeros(3, dtype=torch.float64, device=features.device)
    steps, processed = 0, 0
    for epoch in range(1, epochs + 1):
        order = rows[torch.randperm(len(rows), generator=shuffle).to(features.device)]
        for batch in order.split(config.batch_size):
            x, y = features[batch], labels[batch]
            optimizer.zero_grad()
            record = trace is not None and steps % trace_interval == 0
            logits = [model(x, noise).squeeze(-1) for _ in range(config.train_mc_samples)] if bayesian else [model(x).squeeze(-1)]
            losses = [F.binary_cross_entropy_with_logits(value, y, pos_weight=pos_weight) for value in logits]
            weighted = torch.stack(losses).mean() if bayesian else losses[0]
            with torch.no_grad():
                unweighted = (torch.stack([F.binary_cross_entropy_with_logits(value, y) for value in logits]).mean()
                              if pos_weight is not None else weighted.detach())
            regularizer = y.new_zeros(())
            if bayesian:
                if record:
                    kl = model.kl_components(prior)
                    regularizer = config.kl_weight * torch.stack(tuple(kl.values())).sum()
                else:
                    regularizer = config.kl_weight * model.kl_divergence(prior)
            objective = weighted + regularizer
            objective.backward()
            if record:
                gradients = gradient_diagnostics(model)
                before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            if config.gradient_clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            processed += len(batch)
            total += torch.stack((weighted.detach(), regularizer.detach(), unweighted)).double() * len(batch)
            details = {"local_epoch": epoch, "optimizer_step": steps, "training_observations": processed,
                       "batch_size": len(batch), "weighted_bce": weighted.item(), "unweighted_bce": unweighted.item(),
                       "regularizer": regularizer.item(), "objective": objective.item()}
            if batch_trace is not None:
                batch_trace({**details, "abnormal_beats": int(y.sum().item())})
            if record:
                trace({**details, "learning_rate": optimizer.param_groups[0]["lr"],
                       "gradient_clipped": config.gradient_clip_norm is not None
                       and gradients["gradient_norm"] > config.gradient_clip_norm,
                       **({"circuit_kl": sum(value.item() for name, value in kl.items() if not name.startswith("readout")),
                           "readout_kl": sum(value.item() for name, value in kl.items() if name.startswith("readout"))}
                          if bayesian else {}), **gradients, **parameter_diagnostics(model, before)})

    loss = (total / (epochs * len(rows))).tolist()
    if not np.isfinite(loss).all() or any(not parameter.isfinite().all() for parameter in model.parameters()):
        raise ValueError("The quantum update produced a nonfinite loss or parameter.")
    return {"train_nll": loss[0], "train_regularizer": loss[1], "train_unweighted_bce": loss[2], "optimizer_steps": steps}
