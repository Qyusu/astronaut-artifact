import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutationOverlappingFeatureMapV3ExtendedEntanglement(BaseFeatureMap):
    """Cyclic Permutation Overlapping Feature Map v3 with Extended Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input over 8 layers using overlapping blocks.
    For each layer l (1-indexed):
      - A dynamic offset δ is assigned based on a cyclic rule:
            δ = 7, if l mod 3 = 1
            δ = 3, if l mod 3 = 2
            δ = 5, if l mod 3 = 0
      - The rotation operations are applied in a fixed cyclic order:
            * For l mod 3 = 1: RZ → RX → RY
            * For l mod 3 = 2: RX → RY → RZ
            * For l mod 3 = 0: RY → RZ → RX
      - After rotations, a dual entanglement process is applied:
            1. A ring entangler links each qubit to its adjacent neighbor in a circular fashion.
            2. Extended entanglement couples next-nearest neighbors in a circular fashion.

    Optionally, each δ can be scaled by a fixed constant (scaling_factor) to adjust the sensitivity to the input features.
    The overall unitary transformation is built as the layered product of these operations, and the QSVM kernel
    is computed as the squared magnitude of the inner product between the resulting quantum states.
    """

    def __init__(self, n_qubits: int, reps: int = 8, scaling_factor: float = 1.0) -> None:
        """Initialize the Cyclic Permutation Overlapping Feature Map v3 with Extended Entanglement.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for an 80-dimensional input divided into 8 layers).
            reps (int, optional): Number of layers. Defaults to 8.
            scaling_factor (float, optional): Scaling factor for the dynamic offset δ. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit using cyclic permutation and extended entanglement.

        The 80-dimensional input x is partitioned into 8 layers. For each layer l (1-indexed):
          - A dynamic offset δ is determined based on:
                δ = 7 if l mod 3 = 1
                δ = 3 if l mod 3 = 2
                δ = 5 if l mod 3 = 0
          - The effective offset is computed as: effective_delta = int(round(δ * scaling_factor)).
          - For each qubit q in the layer, the feature index is:
                index = ((l-1) * n_qubits + q + effective_delta) mod 80
          - Rotations are applied based on a fixed cyclic order:
                * For l mod 3 = 1: apply RZ, then RX, then RY
                * For l mod 3 = 2: apply RX, then RY, then RZ
                * For l mod 3 = 0: apply RY, then RZ, then RX
          - After rotations, a dual entanglement is applied:
                1. A ring entangler using CNOT gates connecting each qubit to its adjacent neighbor (with wrap-around).
                2. An extended entangler using CNOT gates connecting next-nearest neighbors (with wrap-around).

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        expected_length = self.n_qubits * self.reps
        if len(x) != expected_length:
            raise ValueError(f"Input x must have length {expected_length}, but got {len(x)}.")

        for layer in range(self.reps):
            # Convert to 1-indexed layer for clarity
            layer_index = layer + 1
            # Determine dynamic offset δ based on layer modulo 3
            if layer_index % 3 == 1:
                delta = 7
                rotations = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                delta = 3
                rotations = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                delta = 5
                rotations = ['RY', 'RZ', 'RX']

            # Apply optional scaling to the offset
            effective_delta = int(round(delta * self.scaling_factor))

            # Apply rotation operations for each qubit in this layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with modulo arithmetic
                feature_index = (layer * self.n_qubits + qubit + effective_delta) % expected_length
                angle = 2 * np.pi * x[feature_index]

                # Apply the three rotations in the fixed cyclic order
                for gate in rotations:
                    if gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])

            # Dual entanglement process
            # 1. Ring entangler: Connect each qubit with its adjacent neighbor (circular connectivity)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # 2. Extended entanglement: Next-nearest neighbor couplings (circular connectivity)
            for qubit in range(self.n_qubits):
                next2 = (qubit + 2) % self.n_qubits
                qml.CNOT(wires=[qubit, next2])
