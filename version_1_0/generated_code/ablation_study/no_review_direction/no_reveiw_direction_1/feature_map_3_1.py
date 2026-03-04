import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicOverlappingTripleCycleFeatureMapV3(BaseFeatureMap):
    """Dynamic Overlapping Triple Cycle Feature Map v3.

    This feature map encodes an 80-dimensional PCA-reduced input into 8 layers. Each layer
    is assigned to a set of qubits (typically 10 qubits) with overlapping feature assignments.
    The dynamic offset for layer l (1-indexed) follows a repeating cycle:
      δ₁ = 3, δ₂ = 5, δ₃ = 7, then repeat.
    The rotation gate order also follows a three-layer cycle:
      - For layers with l ≡ 1 (mod 3): the sequence is RZ → RX → RY
      - For layers with l ≡ 2 (mod 3): the sequence is RX → RY → RZ
      - For layers with l ≡ 0 (mod 3): the sequence is RY → RZ → RX
    After applying the rotations for each layer, a ladder entangler (chain of CNOTs between adjacent qubits)
    is applied to enhance inter-qubit correlations.

    Overall, the unitary transformation U(x) is constructed as:
      U(x) = ∏ₗ [U_E^(l) * U_R^(l)(x, δₗ)]
    and the QSVM kernel is computed via the squared inner product between quantum states.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Dynamic Overlapping Triple Cycle Feature Map v3.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for an 80-dimensional input with 8 layers).
            reps (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit with dynamic overlapping triple cycles.

        The 80-dimensional input x is partitioned into layers. For each layer l (1-indexed):
          - A dynamic offset δₗ is determined as:
              δₗ = 3, if l ≡ 1 (mod 3)
              δₗ = 5, if l ≡ 2 (mod 3)
              δₗ = 7, if l ≡ 0 (mod 3)
          - For each qubit q in the layer, the feature index is computed as:
              index = ((l-1) * n_qubits + q + δₗ) mod 80
          - The rotation operations are applied in a sequence according to the layer type:
              * l ≡ 1 (mod 3): RZ → RX → RY
              * l ≡ 2 (mod 3): RX → RY → RZ
              * l ≡ 0 (mod 3): RY → RZ → RX
          - After the rotations, a ladder entangler is applied using CNOT gates connecting adjacent qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        expected_length = self.n_qubits * self.reps
        if len(x) != expected_length:
            raise ValueError(f"Input x must have length {expected_length}, but got {len(x)}.")

        for layer in range(self.reps):
            # Convert to 1-indexed layer for cycle calculation
            layer_index = layer + 1
            # Determine the dynamic offset δₗ based on a three-layer repeating cycle
            if layer_index % 3 == 1:
                delta = 3
            elif layer_index % 3 == 2:
                delta = 5
            else:  # layer_index % 3 == 0
                delta = 7

            # Determine the rotation gate order for this layer
            if layer_index % 3 == 1:
                # Sequence: RZ -> RX -> RY
                rotations = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                # Sequence: RX -> RY -> RZ
                rotations = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                # Sequence: RY -> RZ -> RX
                rotations = ['RY', 'RZ', 'RX']

            # Apply rotation operations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute feature index with modulo arithmetic 
                feature_index = (layer * self.n_qubits + qubit + delta) % expected_length
                angle = 2 * np.pi * x[feature_index]
                
                # Apply the triple rotation sequence in the determined order
                for gate in rotations:
                    if gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])

            # Apply ladder entanglement: chain of CNOT gates between adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
