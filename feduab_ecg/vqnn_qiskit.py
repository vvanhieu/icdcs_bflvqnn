"""Execute the Dense-Angle circuits with Qiskit Aer and differentiate the same gates in PyTorch."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from .vqnn import DenseAngleCircuit

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit_aer import AerSimulator
except ImportError as error:
    raise ValueError("Install Qiskit with uv sync --locked --extra qiskit.") from error


@dataclass(frozen=True)
class ParameterizedCircuit:
    circuit: QuantumCircuit
    inputs: ParameterVector
    rotations: ParameterVector
    couplings: ParameterVector
    layer_circuits: tuple[QuantumCircuit, ...]


def build_circuit(qubits: int, layers: int, reupload: bool = True) -> ParameterizedCircuit:
    inputs = ParameterVector("x", 2 * qubits)
    rotations = ParameterVector("theta", 2 * qubits * layers)
    couplings = ParameterVector("gamma", (qubits - 1) * layers)
    circuit = QuantumCircuit(qubits, name=f"Dense_Angle_Q{qubits}_L{layers}")
    neighbors = list(range(qubits - 1))
    parallel_order = neighbors[::2] + neighbors[1::2]
    blocks = []
    for layer in range(layers):
        block = QuantumCircuit(qubits)
        if layer == 0 or reupload:
            for wire in range(qubits):
                block.ry(inputs[2 * wire], wire)
                block.rz(inputs[2 * wire + 1], wire)
        for wire in range(qubits):
            block.rz(rotations[2 * (layer * qubits + wire)], wire)
        for wire in parallel_order:
            block.cz(wire, wire + 1)
        for wire in parallel_order:
            block.rzz(couplings[layer * (qubits - 1) + wire], wire, wire + 1)
        for wire in range(qubits):
            block.ry(rotations[2 * (layer * qubits + wire) + 1], wire)
        circuit.compose(block, inplace=True)
        blocks.append(block)
    return ParameterizedCircuit(circuit, inputs, rotations, couplings, tuple(blocks))


@lru_cache(maxsize=8)
def simulator(qubits: int, layers: int, reupload: bool, threads: int) -> tuple[AerSimulator, ParameterizedCircuit]:
    parameterized = build_circuit(qubits, layers, reupload)
    parameterized.circuit.save_probabilities(label="basis_probabilities")
    backend = AerSimulator(
        method="statevector", device="CPU", precision="double", shots=1,
        max_parallel_threads=threads, max_parallel_experiments=threads, runtime_parameter_bind_enable=True,
    )
    return backend, parameterized


class QiskitDenseAngleCircuit(DenseAngleCircuit):
    def __init__(self, qubits: int, layers: int, reupload: bool, threads: int):
        super().__init__(qubits, layers, reupload)
        self.threads = threads

    def forward(self, features: torch.Tensor, rotations: torch.Tensor, couplings: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != 2 * self.qubits:
            raise ValueError(f"Dense-Angle Q{self.qubits} needs {2 * self.qubits} inputs per beat.")
        if features.device.type != "cpu":
            raise ValueError("Qiskit Aer execution requires device=cpu.")
        if len(features) == 0:
            return super().forward(features, rotations, couplings)

        backend, parameterized = simulator(self.qubits, self.layers, self.reupload, self.threads)
        batch_size = len(features)
        bindings = {parameter: values for parameter, values in zip(
            parameterized.inputs, features.detach().T.tolist(), strict=True,
        )}
        for parameters, angles in ((parameterized.rotations, rotations), (parameterized.couplings, couplings)):
            bindings.update({parameter: [angle] * batch_size for parameter, angle in zip(
                parameters, angles.detach().flatten().tolist(), strict=True,
            )})
        result = backend.run(parameterized.circuit, parameter_binds=[bindings]).result()
        if not result.success:
            raise ValueError(f"Qiskit Aer circuit evaluation failed. {result.status}")
        probabilities = np.asarray([entry.data.basis_probabilities for entry in result.results])
        expectations = torch.from_numpy(probabilities).to(features.dtype) @ self.observables

        if torch.is_grad_enabled():
            # Take the forward values from Aer and the derivative of the equivalent Torch circuit.
            differentiable = super().forward(features, rotations, couplings)
            return expectations + (differentiable - differentiable.detach())
        return expectations
