import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ExpandedOffsetInterleavedNextNearestEntanglerFeatureMapV5(BaseFeatureMap):
    """Expanded Offset Interleaved Next-Nearest Entangler Feature Map v5.

    This feature map partitions an 80-dimensional input vector into 8 sequential layers mapped onto a 10-qubit circuit.
    Each layer applies three sequential rotations on each qubit with rotation angles computed using a dynamic prime
    offset from the sequence [2, 3, 5, 7, 11, 2, 3, 5] and a fixed scaling parameter (lambda_scaling).

    The rotation order for each layer l (1-indexed) follows a cyclic scheme:
        - If l mod 3 == 1: rotations are applied in the order Rz, Rx, Ry
        - If l mod 3 == 2: rotations are applied in the order Rx, Ry, Rz
        - If l mod 3 == 0: rotations are applied in the order Ry, Rz, Rx

    For entanglement, the design alternates between layers:
        - Odd layers use a hybrid entangler that combines a ring topology (immediate neighbor coupling) with next-nearest
          neighbor couplings.
        - Even layers implement a ladder entangler, coupling consecutive pairs and then adjacent pairs horizontally.

    The final kernel is defined as the squared inner product of the prepared quantum states:
        K(x,x') = |<0| U^(x')† U^(x) |0>|²
    """
    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0) -> None:
        """Initialize the Expanded Offset Interleaved Next-Nearest Entangler Feature Map v5.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input split into 8 layers).
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Fixed scaling parameter for rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit with dynamic prime offsets, cyclic rotation orders, and alternating entanglement patterns.
        
        The 80-dimensional input x is partitioned into 8 overlapping layers. For each layer l (1-indexed):
          - A dynamic offset δₗ is selected from the prime sequence [2, 3, 5, 7, 11, 2, 3, 5].
          - Each qubit in the layer is rotated sequentially with angles computed as:
                angle = lambda_scaling * 2π * x[((l-1)*n_qubits + q + δₗ) mod 80]
          - The three rotations are applied in the order determined by:
                * If l mod 3 == 1: (Rz → Rx → Ry)
                * If l mod 3 == 2: (Rx → Ry → Rz)
                * If l mod 3 == 0: (Ry → Rz → Rx)
          - For odd-numbered layers, a hybrid entangler is applied using:
                * Ring entangler: CNOT gates between each qubit and its immediate neighbor (with cyclic wrap-around).
                * Next-nearest neighbor entangler: CNOT gates between each qubit and the qubit two positions ahead (with wrap-around).
          - For even-numbered layers, a ladder entangler is implemented by:
                * First, entangling consecutive qubit pairs (vertical connections).
                * Then, entangling adjacent pairs horizontally.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.reps  # Expected to be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")
        
        # Define the prime offsets for each of the 8 layers
        prime_offsets = [2, 3, 5, 7, 11, 2, 3, 5]
        
        # Loop over each layer
        for layer in range(self.reps):
            layer_index = layer + 1  # 1-indexed layer
            delta = prime_offsets[layer]
            
            # Determine the rotation order based on the layer index modulo 3
            if layer_index % 3 == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RY', 'RZ', 'RX']
            
            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = ((layer_index - 1) * self.n_qubits + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]
                
                # Apply the three rotations in the specified cyclic order
                for rot in rotation_order:
                    if rot == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif rot == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif rot == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
            
            # Apply the entanglement block for the current layer
            if layer_index % 2 == 1:
                # Odd layers: Hybrid entangler (ring + next-nearest neighbor couplings)
                # Ring entangler: Connect each qubit with its immediate neighbor (cyclic)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
                # Next-nearest neighbor coupling: Connect each qubit with the qubit two positions ahead (cyclic)
                for qubit in range(self.n_qubits):
                    nn_qubit = (qubit + 2) % self.n_qubits
                    qml.CNOT(wires=[qubit, nn_qubit])
            else:
                # Even layers: Ladder entangler
                # First, entangle consecutive pairs (vertical connections)
                for q in range(0, self.n_qubits, 2):
                    if q + 1 < self.n_qubits:
                        qml.CNOT(wires=[q, q + 1])
                # Then, entangle adjacent pairs horizontally
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
