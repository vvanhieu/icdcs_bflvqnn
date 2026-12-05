"""Save Qiskit diagrams and parameterized circuits for the ECG VQNN profiles."""

import argparse
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

from .config import VQNN_PROFILES
from .experiment import write_json


def export_circuits(output: Path, profiles: tuple[str, ...]) -> None:
    from .vqnn_qiskit import build_circuit

    import matplotlib
    from qiskit import qpy

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    descriptions = []
    for profile in profiles:
        qubits, layers = VQNN_PROFILES[profile]
        circuit = build_circuit(qubits, layers)
        with (output / f"{profile}.qpy").open("wb") as stream:
            qpy.dump(circuit.circuit, stream)

        angle_count = len(circuit.rotations) + len(circuit.couplings)
        height = 1.95 + layers * (1.2 + 0.40 * qubits)
        figure, axes = plt.subplots(layers, figsize=(13, height))
        figure.subplots_adjust(left=0.039, right=0.965, top=1 - 1.4 / height, bottom=0.65 / height, hspace=0.20)
        figure.text(0.04, 1 - 0.28 / height, f"Q{qubits}–L{layers} Dense-Angle circuit",
                    fontsize=24, weight="bold", color="#13263b", va="top")
        figure.text(0.04, 1 - 0.72 / height,
                    f"{qubits} qubits  ·  {layers} layers  ·  {len(circuit.inputs)} ECG angles  ·  {angle_count} trainable circuit angles",
                    fontsize=12, color="#42566c", va="top")
        for index, (axis, block) in enumerate(zip(axes, circuit.layer_circuits, strict=True)):
            block.draw(output="mpl", ax=axis, style={"name": "iqp", "fontsize": 14, "subfontsize": 10},
                       fold=-1)
            axis.set_anchor("W")
            axis.apply_aspect()
            # The drawer sets font sizes before equal aspect can narrow a subplot.
            scale = axis.get_position().width / axis.get_position(original=True).width
            for label in axis.texts:
                label.set_fontsize(label.get_fontsize() * scale)
            axis.set_title(f"Layer {index + 1}", loc="left", weight="bold", color="#13263b", fontsize=14, pad=5)
        figure.text(0.04, 0.43 / height, "Start in |0⟩ on each wire and read top to bottom. The ECG inputs x repeat in every layer.",
                    fontsize=11, color="#42566c", va="top")
        figure.text(0.04, 0.20 / height, "Readout   Z and ZZ expectations → affine classifier",
                    fontsize=11, color="#13263b", va="top")
        for extension in ("png", "pdf"):
            figure.savefig(output / f"{profile}.{extension}", dpi=180, bbox_inches="tight", pad_inches=0.22)
        plt.close(figure)
        descriptions.append({
            "profile": profile, "qubits": qubits, "layers": layers, "reupload": True,
            "input_angles": len(circuit.inputs), "trainable_circuit_angles": angle_count,
            "parameter_order": {
                "x": "RY and RZ per qubit, interleaved and reused at each layer",
                "theta": "trainable RZ and final RY per qubit, interleaved within each layer",
                "gamma": "trainable RZZ per adjacent pair in each layer",
            },
            "readout": [f"Z{wire}" for wire in range(qubits)]
                       + [f"Z{left}Z{right}" for left, right in combinations(range(qubits), 2)],
            "gate_counts": dict(circuit.circuit.count_ops()),
            "files": [f"{profile}.{extension}" for extension in ("png", "pdf", "qpy")],
        })
        print(f"Saved {profile} diagram and QPY circuit to {output}", flush=True)
    write_json(output / "circuits.json", {"qiskit_version": version("qiskit"), "circuits": descriptions})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=VQNN_PROFILES, help="Export this profile. The default exports both.")
    args = parser.parse_args()
    try:
        export_circuits(args.output_dir.resolve(), (args.profile,) if args.profile else tuple(VQNN_PROFILES))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Circuit export failed. {error}\n")


if __name__ == "__main__":
    main()
