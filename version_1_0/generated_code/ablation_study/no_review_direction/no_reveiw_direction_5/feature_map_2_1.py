import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class PermutedDoubleCZFeatureMap(BaseFeatureMap):
    """Permuted Double-CZ Layer Feature Map.

    In each block, n_qubits PCA-reduced features (default: 10) are encoded using RY rotations
    with angles π*x, followed by two consecutive entangling layers of CZ gates. The first
    entanglement layer applies CZ gates between nearest neighbors in a ring (periodic boundary
    conditions), and the second uses next-nearest neighbor CZ gates. Between consecutive blocks,
    a fixed qubit permutation (e.g. reverse or cyclic) is applied to promote richer global
    correlations. For an 80-dimensional input and n_qubits = 10, 8 blocks are applied sequentially.
    """

    def __init__(self, n_qubits: int, permutation: str = "reverse") -> None:
        """Initialize the Permuted Double-CZ Feature Map.

        Args:
            n_qubits (int): Number of qubits (also determines block size).
            permutation (str, optional): Type of permutation to apply between blocks. Options include
                'reverse' (default) and 'cyclic'. If an unrecognized string is provided, no permutation
                is applied.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.permutation: str = permutation.lower()

    def _apply_permutation(self) -> None:
        """Apply the fixed qubit permutation between blocks based on the selected permutation type.
        
        Supported permutation types:
            - 'reverse': Reverse the order of the qubits using SWAP gates.
            - 'cyclic': Cycle the qubits by one position using a sequence of SWAP gates.
            - Otherwise: No permutation is applied.
        """
        if self.permutation == "reverse":
            # Reverse permutation: swap qubit i with qubit (n_qubits-1-i) for i in [0, n_qubits//2)
            for i in range(self.n_qubits // 2):
                qml.SWAP(wires=[i, self.n_qubits - 1 - i])
        elif self.permutation == "cyclic":
            # Cyclic permutation: perform a series of SWAPs to shift qubits to the left by one
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
        else:
            # If no recognized permutation is specified, do nothing (identity operation)
            pass

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Permuted Double-CZ Layer Feature Map.

        The circuit is composed of multiple blocks. Each block encodes self.n_qubits features using
        RY rotations (angle = π * x_feature), then applies two entanglement layers with CZ gates:
        one for nearest neighbors (in a ring) and one for next-nearest neighbors. Between blocks,
        a fixed qubit permutation is applied.

        Args:
            x (np.ndarray): Input data with shape (80,). The data is assumed to be normalized in [0, 1].
        """
        num_features = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")
        num_blocks = num_features // self.n_qubits

        # Process each block sequentially
        for block in range(num_blocks):
            start_index = block * self.n_qubits
            
            # 1. Feature encoding: apply RY rotations with angle = π * feature value
            for i in range(self.n_qubits):
                feature_index = start_index + i
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # 2. First entanglement layer: CZ gates between nearest neighbors in a ring
            for i in range(self.n_qubits):
                next_i = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # 3. Second entanglement layer: CZ gates between next-nearest neighbors
            for i in range(self.n_qubits):
                next2_i = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_i])
            
            # 4. Apply fixed qubit permutation between blocks (if not the last block)
            if block != num_blocks - 1:
                self._apply_permutation()
