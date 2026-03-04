import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Non-Overlapping Block Rotation Map with Unified CNOT Ladder.

    This feature map takes an 80-dimensional input vector (after PCA reduction) and splits it
    into non-overlapping blocks. For a 10-qubit system, the input is divided into 8 blocks of 10 features each.
    For each block, every feature is individually scaled (by a factor, e.g., 2π) and encoded on the corresponding
    qubit via an RY rotation. After applying the rotation layer for a block, a unified entanglement layer
    in the form of a CNOT ladder is applied across the qubits to capture non-local correlations.

    The overall operation for each block k (with k = 1,...,8 for a 10-qubit system) is:

        (E_CNOT ∘ (⊗_{j=1}^{10} RY(2π * x_{10(k-1)+j})))

    These blocks are applied sequentially, producing a layered feature encoding that is expected to enhance
    discrimination within a QSVM kernel, while keeping circuit depth minimal for NISQ devices.

    Note: This implementation assumes the input x is an 80-dimensional numpy array with values normalized in [0, 1].
    It is designed to be executed on a quantum device with the specified number of qubits (default is 10).
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi) -> None:
        """Initialize the Non-Overlapping Block Rotation Map with Unified CNOT Ladder.

        Args:
            n_qubits (int): Number of qubits. For the canonical implementation, n_qubits should be 10.
            scaling (float, optional): Scaling factor for the RY rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80 features are divided into blocks each of size equal to the number of qubits (n_qubits).
        For a 10-qubit system, there will be 8 blocks (80 / 10 = 8). In each block, the j-th qubit is rotated
        by an angle equal to scaling * x[index], where index = block * n_qubits + j. After the rotation layer
        for each block, a unified CNOT ladder (entangling qubits 0 to n_qubits-1) is applied to capture
        non-local correlations.

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized in the range [0, 1].
        """
        total_features: int = x.shape[0]  # Should be 80
        # Determine the number of blocks based on the number of qubits
        num_blocks: int = total_features // self.n_qubits

        # Loop over each block
        for block in range(num_blocks):
            # For each qubit, apply an RY rotation based on its corresponding feature in the current block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                angle: float = self.scaling * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply a unified entanglement layer: a CNOT ladder across the qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
