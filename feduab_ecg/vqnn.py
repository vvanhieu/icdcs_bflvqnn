"""Dense-Angle ECG circuits and their Gaussian FedUAB counterparts."""

from itertools import combinations
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .models import BayesianLinear, GaussianModel, MIN_STD, gaussian_draw, inverse_softplus


class DenseAngleCircuit(nn.Module):
    """Batched ideal statevector for RY/RZ encoding, linear CZ/RZZ and Z/ZZ readout."""

    def __init__(self, qubits: int, layers: int, reupload: bool = True):
        super().__init__()
        self.qubits, self.layers, self.reupload = qubits, layers, reupload
        basis = torch.arange(2 ** qubits)
        bits = (basis[:, None] >> torch.arange(qubits)) & 1
        z = (1 - 2 * bits).float()
        zz = torch.stack([z[:, i] * z[:, j] for i, j in combinations(range(qubits), 2)], dim=1)
        initial = torch.zeros(len(basis))
        initial[0] = 1
        # Circuit constants are reconstructed from the config on checkpoint reload.
        self.register_buffer("initial", initial, persistent=False)
        self.register_buffer("z", z, persistent=False)
        self.register_buffer("nearest_zz", z[:, :-1] * z[:, 1:], persistent=False)
        self.register_buffer("observables", torch.cat((z, zz), dim=1), persistent=False)
        self.register_buffer("cz", (1 - 2 * ((bits[:, :-1] * bits[:, 1:]).sum(dim=1) % 2)).float(), persistent=False)
        self.register_buffer("flips", basis[None, :] ^ (1 << torch.arange(qubits)[:, None]), persistent=False)

    @property
    def output_size(self) -> int:
        return self.observables.shape[1]

    def rotate_y(self, state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        cosine, sine = (0.5 * angles).cos(), (0.5 * angles).sin()
        for wire in range(self.qubits):
            state = cosine[..., wire, None] * state - (
                sine[..., wire, None] * self.z[:, wire] * state.index_select(1, self.flips[wire])
            )
        return state

    def statevector(self, features: torch.Tensor, rotations: torch.Tensor, couplings: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != 2 * self.qubits:
            raise ValueError(f"Dense-Angle Q{self.qubits} needs {2 * self.qubits} inputs per beat.")
        state = self.initial.expand(len(features), -1)
        y_inputs = features[:, 0::2]
        z_input_phase = features[:, 1::2] @ self.z.T
        for layer in range(self.layers):
            phase = rotations[layer, :, 0] @ self.z.T + couplings[layer] @ self.nearest_zz.T
            if layer == 0 or self.reupload:
                state = self.rotate_y(state, y_inputs)
                phase = phase + z_input_phase
            # RZ, CZ and RZZ commute. Fuse them into one diagonal phase application.
            state = state * self.cz * torch.polar(torch.ones_like(phase), -0.5 * phase)
            # End with a mixing gate so the last diagonal block can affect Z/ZZ.
            state = self.rotate_y(state, rotations[layer, :, 1])
        return state

    def forward(self, features: torch.Tensor, rotations: torch.Tensor, couplings: torch.Tensor) -> torch.Tensor:
        state = self.statevector(features, rotations, couplings)
        return (state.real.square() + state.imag.square()) @ self.observables


class DenseAngleVQNN(nn.Module):
    def __init__(self, qubits: int, layers: int, reupload: bool = True, *, circuit: DenseAngleCircuit | None = None):
        super().__init__()
        self.circuit = circuit if circuit is not None else DenseAngleCircuit(qubits, layers, reupload)
        self.rotations = nn.Parameter(torch.empty(layers, qubits, 2).uniform_(-0.1, 0.1))
        self.couplings = nn.Parameter(torch.empty(layers, qubits - 1).uniform_(-0.1, 0.1))
        self.readout = nn.Linear(self.circuit.output_size, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.readout(self.circuit(features, self.rotations, self.couplings))


class GaussianVQNN(GaussianModel):
    def __init__(self, template: DenseAngleVQNN, initial_variance: float, variance_reduction: float):
        super().__init__()
        self.circuit = template.circuit
        self.rotations_mu = nn.Parameter(template.rotations.detach().clone())
        self.couplings_mu = nn.Parameter(template.couplings.detach().clone())
        rho = inverse_softplus(torch.tensor(max(MIN_STD, sqrt(initial_variance)))).item()
        self.rotations_rho = nn.Parameter(torch.full_like(self.rotations_mu, rho))
        self.couplings_rho = nn.Parameter(torch.full_like(self.couplings_mu, rho))
        self.readout = BayesianLinear(template.readout, initial_variance / variance_reduction)

    def draw(self, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
        return (
            gaussian_draw(self.rotations_mu, self.rotations_rho, generator),
            gaussian_draw(self.couplings_mu, self.couplings_rho, generator),
            *self.readout.draw(generator),
        )

    def logits_for_draw(self, features: torch.Tensor, draw: tuple[torch.Tensor, ...]) -> torch.Tensor:
        rotations, couplings, weight, bias = draw
        return F.linear(self.circuit(features, rotations, couplings), weight, bias)

    def forward(self, features: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        return self.logits_for_draw(features, self.draw(generator))
