"""Matched deterministic and variational MLPs, with FedUAB Gaussian conflation."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MIN_STD = 1e-8


def standard_deviation(rho: torch.Tensor) -> torch.Tensor:
    return F.softplus(rho).clamp_min(MIN_STD)


def inverse_softplus(sigma: torch.Tensor) -> torch.Tensor:
    return sigma + torch.log(-torch.expm1(-sigma))


def gaussian_draw(mu: torch.Tensor, rho: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    noise = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
    return mu + standard_deviation(rho) * noise


def deterministic_mlp(inputs: int, hidden_sizes: tuple[int, ...]) -> nn.Sequential:
    modules = []
    for source, target in zip((inputs, *hidden_sizes), hidden_sizes):
        modules.extend((nn.Linear(source, target), nn.ReLU()))
    modules.append(nn.Linear(hidden_sizes[-1], 1))
    return nn.Sequential(*modules)


class BayesianLinear(nn.Module):
    def __init__(self, template: nn.Linear, variance: float):
        super().__init__()
        self.weight_mu = nn.Parameter(template.weight.detach().clone())
        self.bias_mu = nn.Parameter(template.bias.detach().clone())
        rho = inverse_softplus(torch.tensor(max(MIN_STD, math.sqrt(variance)))).item()
        self.weight_rho = nn.Parameter(torch.full_like(self.weight_mu, rho))
        self.bias_rho = nn.Parameter(torch.full_like(self.bias_mu, rho))

    def forward(self, features: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        mean = F.linear(features, self.weight_mu, self.bias_mu)
        variance = F.linear(
            features.square(), standard_deviation(self.weight_rho).square(),
            standard_deviation(self.bias_rho).square(),
        )
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        return mean + variance.sqrt() * noise

    def draw(self, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return (gaussian_draw(self.weight_mu, self.weight_rho, generator),
                gaussian_draw(self.bias_mu, self.bias_rho, generator))


class GaussianModel(nn.Module):
    """Shared KL for diagonal Gaussian models stored as mean and softplus-scale pairs."""

    def kl_components(self, prior: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        terms = {}
        parameters = dict(self.named_parameters())
        for name, rho in parameters.items():
            if not name.endswith("_rho"):
                continue
            mu_name = name.removesuffix("_rho") + "_mu"
            sigma, prior_sigma = standard_deviation(rho), standard_deviation(prior[name])
            log_ratio = sigma.log() - prior_sigma.log()
            mean_difference = (parameters[mu_name] - prior[mu_name]) / prior_sigma
            terms[name] = (0.5 * (torch.expm1(2 * log_ratio) + mean_difference.square()) - log_ratio).sum()
        return terms

    def kl_divergence(self, prior: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack(tuple(self.kl_components(prior).values())).sum()


class BayesianMLP(GaussianModel):
    def __init__(self, template: nn.Sequential, initial_variance: float, variance_reduction: float):
        super().__init__()
        layers = [layer for layer in template if isinstance(layer, nn.Linear)]
        self.layers = nn.ModuleList([
            BayesianLinear(layer, initial_variance / variance_reduction ** depth)
            for depth, layer in enumerate(layers)
        ])

    def forward(self, features: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        for layer in self.layers[:-1]:
            features = F.relu(layer(features, generator))
        return self.layers[-1](features, generator)

    def draw(self, generator: torch.Generator) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [layer.draw(generator) for layer in self.layers]

    @staticmethod
    def logits_for_draw(features: torch.Tensor, draw: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        for weight, bias in draw[:-1]:
            features = F.relu(F.linear(features, weight, bias))
        return F.linear(features, *draw[-1])


def gaussian_conflation(
    means: torch.Tensor, rhos: torch.Tensor, weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse diagonal Gaussians with normalized client sample weights (FedUAB Eq. 8)."""
    weight_shape = (len(weights),) + (1,) * (means.ndim - 1)
    log_precision = weights.double().log().reshape(weight_shape) - 2 * standard_deviation(rhos.double()).log()
    fused_mu = (log_precision.softmax(dim=0) * means.double()).sum(dim=0)
    fused_sigma = (-0.5 * log_precision.logsumexp(dim=0)).exp()
    return fused_mu.to(means.dtype), inverse_softplus(fused_sigma).to(rhos.dtype)


@torch.no_grad()
def aggregate(states: list[dict[str, torch.Tensor]], counts: list[int], bayesian: bool) -> dict[str, torch.Tensor]:
    if not states or len(states) != len(counts) or any(count <= 0 for count in counts):
        raise ValueError("Aggregation requires one positive sample count per client model.")
    first = states[0]
    if len(states) == 1:
        # Conflation at weight one is the identity, including the raw rho parameter.
        return {name: value.clone() for name, value in first.items()}
    weights = torch.tensor(counts, dtype=torch.float64, device=next(iter(first.values())).device)
    weights /= weights.sum()
    if not bayesian:
        return {
            name: sum(weight * state[name] for weight, state in zip(weights, states, strict=True))
            for name in first
        }

    result = {}
    for name in first:
        if not name.endswith("_rho"):
            continue
        mu_name = name.removesuffix("_rho") + "_mu"
        means = torch.stack([state[mu_name] for state in states])
        rhos = torch.stack([state[name] for state in states])
        result[mu_name], result[name] = gaussian_conflation(means, rhos, weights)
    return result
