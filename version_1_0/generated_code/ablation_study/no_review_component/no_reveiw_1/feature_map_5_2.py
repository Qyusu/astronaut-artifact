import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisNestedBlockRotationWithGlobalHybridEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Axis Nested Block Rotation with Global Hybrid Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into 10 disjoint blocks, each containing 8 features.
    Each block is uniquely encoded on a single qubit. The encoding process is performed in two main stages:
      1. U_{RZ}(x): For each qubit, a series of R_z rotations (with angles equal to 2π times the corresponding feature values) is applied.
      2. Intermediate Nested Entanglement (U_N): 
         - First, entangle qubits within small, predefined subgroups (e.g., pairing adjacent qubits) using CNOT gates to blend local information.
         - Then, apply a ring of CNOT gates to propagate correlations across the full register.
      3. U_{RX}(x): The same blocks are re-encoded using R_x rotations (again with angles 2π times the corresponding feature values), providing a dual-axis representation.
      4. U_{GH}: Finally, a global hybrid entanglement operator is applied, which leverages both CNOT and Controlled-Z (CZ) gates
         in an all-to-all configuration to enable comprehensive global correlation.

    The overall circuit implements the transformation:
      U(x) = U_{GH} · U_{RX}(x) · U_{N} · U_{RZ}(x)
    which is then used to compute the kernel
      K(x, x') = |<0| U†(x') U(x) |0>|².

    Note: This implementation is designed for execution on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int = 10, block_size: int = 8) -> None:
        """Initialize the Dual-Axis Nested Block Rotation with Global Hybrid Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            block_size (int, optional): Number of features per block. For an 80-dimensional input, default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis Nested Block Rotation with Global Hybrid Entanglement Feature Map.

        Args:
            x (np.ndarray): Input data vector of shape (total_features,). For default parameters, this should be (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Stage 1: U_{RZ}(x): Encode each block's features via successive R_z rotations on the corresponding qubit
        for qubit in range(self.n_qubits):
            start_index = qubit * self.block_size
            end_index = start_index + self.block_size
            for feature in x[start_index:end_index]:
                angle = two_pi * feature
                qml.RZ(phi=angle, wires=[qubit])

        # Stage 2: Intermediate Nested Entanglement (U_N)
        # First step: Entangle qubits within small subgroups
        # Here, we use predefined pairs: (0,1), (2,3), (4,5), (6,7), (8,9)
        subgroup_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        for control, target in subgroup_pairs:
            qml.CNOT(wires=[control, target])

        # Second step: Apply a ring of CNOT gates to spread correlations globally
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # Stage 3: U_{RX}(x): Re-encode the same block features via successive R_x rotations
        for qubit in range(self.n_qubits):
            start_index = qubit * self.block_size
            end_index = start_index + self.block_size
            for feature in x[start_index:end_index]:
                angle = two_pi * feature
                qml.RX(phi=angle, wires=[qubit])

        # Stage 4: Global Hybrid Entanglement (U_{GH})
        # Apply an all-to-all entanglement strategy using both CNOT and CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CNOT(wires=[i, j])
                qml.CZ(wires=[i, j])
