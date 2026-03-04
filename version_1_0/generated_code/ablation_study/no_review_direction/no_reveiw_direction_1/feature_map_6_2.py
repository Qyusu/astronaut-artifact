import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleEntanglerInterleavedFeatureMapV6(BaseFeatureMap):
    """Triple Entangler Interleaved Feature Map v6.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers, each assigned a distinct
    fixed prime offset from the set {2, 3, 5, 7, 11, 13, 17, 19} for layers 1 through 8 respectively.
    In each layer, every qubit undergoes three rotations with angles determined by
        angle = lambda_scaling * 2π * x[((l-1)*n_qubits + q + δ_l) mod 80],
    where δ_l is the corresponding prime offset for that layer.

    The order of the three rotations cycles based on the layer index modulo 3:
        - If l mod 3 == 1: apply (RZ, RX, RY)
        - If l mod 3 == 2: apply (RX, RY, RZ)
        - If l mod 3 == 0: apply (RY, RZ, RX)

    After the rotations, an entanglement operator U_E^(l) is applied based on a four-layer cycle:
        - If l mod 4 == 1: apply a ring entangler
        - If l mod 4 == 2: apply a ladder entangler
        - If l mod 4 == 3: apply a zigzag entangler
        - If l mod 4 == 0: apply a combined entangler (ring followed by ladder)

    The overall unitary U(x) is constructed as the product of these layer unitaries, and the QSVM kernel is
    computed as the squared inner product between the resulting quantum states.
    """
    def __init__(
        self,
        n_qubits: int,
        reps: int = 8,
        lambda_scaling: float = 1.0,
        prime_offsets: list = None
    ) -> None:
        """Initialize the Triple Entangler Interleaved Feature Map v6.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for this simulator).
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            prime_offsets (list, optional): List of prime offsets for each layer. If None, defaults to [2, 3, 5, 7, 11, 13, 17, 19].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        if prime_offsets is None:
            # Fixed prime offsets for layers 1 through 8
            self.prime_offsets = [2, 3, 5, 7, 11, 13, 17, 19]
        else:
            if len(prime_offsets) != reps:
                raise ValueError("Length of prime_offsets must match the number of layers (reps).")
            self.prime_offsets = prime_offsets

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Triple Entangler Interleaved Feature Map v6 circuit.

        The 80-dimensional input vector x is partitioned into 8 layers (each of 10 features).
        For each layer l (1-indexed):
          1. A fixed prime offset δ_l is assigned from the set {2, 3, 5, 7, 11, 13, 17, 19}.
          2. For every qubit q in the layer, compute the rotation angle as:
                angle = lambda_scaling * 2π * x[((l-1)*n_qubits + q + δ_l) mod 80]
          3. Apply three rotations in an order that cycles based on l mod 3:
                - l mod 3 == 1: (RZ, RX, RY)
                - l mod 3 == 2: (RX, RY, RZ)
                - l mod 3 == 0: (RY, RZ, RX)
          4. Apply an entanglement operator U_E^(l) chosen according to a four-layer cycle:
                - l mod 4 == 1: ring entangler
                - l mod 4 == 2: ladder entangler
                - l mod 4 == 3: zigzag entangler
                - l mod 4 == 0: combined entangler (ring followed by ladder)

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.reps  # Should be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Iterate over each layer (0-indexed internally, but layer_index is 1-indexed for clarity)
        for layer in range(self.reps):
            layer_index = layer + 1
            # Get the fixed prime offset for this layer
            delta = self.prime_offsets[layer]

            # Determine rotation order based on layer_index mod 3:
            # l mod 3 == 1: (RZ, RX, RY)
            # l mod 3 == 2: (RX, RY, RZ)
            # l mod 3 == 0: (RY, RZ, RX)
            if layer_index % 3 == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RY', 'RZ', 'RX']

            # Apply rotations on each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Calculate the feature index with the fixed prime offset
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]

                # Apply three rotations in the specified rotation order
                for gate in rotation_order:
                    if gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])

            # Apply the entanglement operator based on a four-layer cycle
            if layer_index % 4 == 1:
                # U_ring: Ring entangler
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            elif layer_index % 4 == 2:
                # U_ladder: Ladder entangler
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
            elif layer_index % 4 == 3:
                # U_zigzag: Zigzag entangler (next-nearest neighbor connections)
                for q in range(0, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
                for q in range(1, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
            else:  # layer_index % 4 == 0
                # U_ring+ladder: Combined entangler, first apply ring then ladder
                # Ring part
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
                # Ladder part
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
