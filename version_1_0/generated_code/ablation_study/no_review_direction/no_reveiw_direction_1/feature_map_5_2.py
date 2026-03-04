import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridPrimeOffsetWithExtendedZigzagEntanglementFeatureMapV5(BaseFeatureMap):
    """Hybrid Prime Offset with Extended Zigzag Entanglement Feature Map v5.

    This feature map partitions an 80-dimensional input vector into 8 layers, each encoding 10 features with a
    dynamic prime offset from the sequence [2, 3, 5, 7, 11, 2, 3, 5]. The rotation angles are computed
    as lambda_scaling * 2π * x, ensuring a strictly linear encoding. The rotation order follows a three-layer cycle:
        - l mod 3 == 1: rotations are applied in the order R_y, R_z, R_x
        - l mod 3 == 2: rotations are applied in the order R_z, R_x, R_y
        - l mod 3 == 0: rotations are applied in the order R_x, R_y, R_z
    Entanglement patterns alternate between layers:
        - Odd-numbered layers (l = 1, 3, 5, 7) implement a ladder entangler.
        - Even-numbered layers (l = 2, 4, 6, 8) implement an extended zigzag entangler that connects qubits to their
          next-nearest neighbors in a staggered arrangement.

    The kernel is given by:
      K(x,x') = |<0| ∏ᵢ (U_E^(i) U_R^(i)(x, δᵢ)) |0>|²
    where δᵢ are the prime offsets for each layer.
    """
    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0) -> None:
        """Initialize the Hybrid Prime Offset with Extended Zigzag Entanglement Feature Map v5.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input split into 8 layers).
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for computing rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit with dynamic prime offsets, layered rotation orders, and alternating entanglers.

        The 80-dimensional input vector x is partitioned into 8 layers. For each layer l (1-indexed):
          - A dynamic offset δₗ is chosen from the prime sequence [2, 3, 5, 7, 11, 2, 3, 5].
          - Each qubit in the layer is rotated sequentially, with angles computed as:
                angle = lambda_scaling * 2π * x[((l-1)*10 + q + δₗ) mod 80]
          - The rotation gate order is given by:
                * If l mod 3 == 1: (R_y → R_z → R_x)
                * If l mod 3 == 2: (R_z → R_x → R_y)
                * If l mod 3 == 0: (R_x → R_y → R_z)
          - For entanglement:
                * Odd layers use a ladder entangler.
                * Even layers use an extended zigzag entangler (connecting next-nearest neighbors in a staggered pattern).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.reps  # Expected to be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Define the prime offsets for the 8 layers
        prime_offsets = [2, 3, 5, 7, 11, 2, 3, 5]

        # Iterate over each layer (1-indexed for clarity in formulas)
        for layer in range(self.reps):
            layer_index = layer + 1
            delta = prime_offsets[layer]  # Select the dynamic prime offset for this layer

            # Determine rotation order based on layer index modulo 3
            if layer_index % 3 == 1:
                rotation_order = ['RY', 'RZ', 'RX']
            elif layer_index % 3 == 2:
                rotation_order = ['RZ', 'RX', 'RY']
            else:  # layer_index % 3 == 0
                rotation_order = ['RX', 'RY', 'RZ']

            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = (((layer_index - 1) * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]

                # Apply the three rotations in the specified order
                for gate in rotation_order:
                    if gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])

            # Apply the entanglement block for the current layer
            if layer_index % 2 == 1:
                # Odd layers: Ladder entangler
                # Connect consecutive pairs in two groups to mimic a ladder structure
                for q in range(0, self.n_qubits, 2):
                    if q + 1 < self.n_qubits:
                        qml.CNOT(wires=[q, q + 1])
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
            else:
                # Even layers: Extended zigzag entangler
                # Connect even-indexed qubits with their next even neighbor
                for q in range(0, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
                # Connect odd-indexed qubits with their next odd neighbor
                for q in range(1, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
