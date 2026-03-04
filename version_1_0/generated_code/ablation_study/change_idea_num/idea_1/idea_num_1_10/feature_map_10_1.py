import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class UniformCyclicHybridInterleavedMapV2(BaseFeatureMap):
    """
    Uniform Cyclic Hybrid Interleaved Map V2 feature map.

    This feature map encodes an 80-dimensional PCA-reduced input (sorted by descending eigenvalue magnitude) into a quantum state.
    The input features are uniformly distributed across the qubits so that each qubit is allocated 8 features, which are partitioned
    into 8 sequential blocks. For each block b, a fixed rotation gate is applied with angle π times the normalized feature value.
    The rotation axis follows a uniform cyclic pattern determined by b mod 3:
        - If b mod 3 == 1: use R_x
        - If b mod 3 == 2: use R_y
        - If b mod 3 == 0: use R_z
    That is, block 1 uses R_x, block 2 uses R_y, block 3 uses R_z, block 4 uses R_x, block 5 uses R_y, block 6 uses R_z,
    block 7 uses R_x, and block 8 uses R_y.

    After every rotation block, a hybrid entanglement layer is applied which uniformly executes a nearest-neighbor CZ entanglement
    in a ring topology followed by a fully-connected CZ entanglement layer. Finally, a global fully-connected entanglement
    layer consolidates the quantum state.

    Overall, the circuit is constructed as:
        |Φ(x)⟩ = U_global · (∏_(b=1)^8 (E_hyb · U_rot^(b))) |0⟩^(⊗n)
    where E_hyb combines a nearest-neighbor CZ ring with a fully-connected CZ layer.

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Uniform Cyclic Hybrid Interleaved Map V2 feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Cyclic Hybrid Interleaved Map V2 feature map.

        The 80-dimensional input vector is divided evenly among the qubits (8 features per qubit).
        For each qubit q with features x_{q,1}, ..., x_{q,8}, the encoding is performed in 8 sequential blocks.
        In each block b (1-indexed):
          - A rotation gate R_{α(b)} is applied with angle π*x_{q,b}, where the rotation axis is:
                R_x if b mod 3 == 1,
                R_y if b mod 3 == 2,
                R_z if b mod 3 == 0.
          - Following the rotation, a hybrid entanglement layer is applied which first executes a nearest-neighbor CZ ring
            and then a fully-connected CZ entanglement layer.
        Finally, a global fully-connected entanglement layer is applied across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For a 10-qubit system, expected shape is (80,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        features_per_qubit = 8

        # Helper function to perform the hybrid entanglement layer
        def hybrid_entanglement() -> None:
            # Nearest-neighbor CZ ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Fully-connected CZ entanglement
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # Helper function for the final global entanglement layer
        def global_entanglement() -> None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # Process each of the 8 blocks
        for block in range(8):
            b = block + 1  # Convert to 1-indexed block number
            # Select rotation gate based on cyclic pattern
            if b % 3 == 1:
                rotation_gate = qml.RX
            elif b % 3 == 2:
                rotation_gate = qml.RY
            else:  # b % 3 == 0
                rotation_gate = qml.RZ
            
            # Apply rotation for block b on each qubit
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + block
                angle = np.pi * x[feature_index]
                rotation_gate(phi=angle, wires=[qubit])
            
            # Apply the hybrid entanglement layer after this rotation block
            hybrid_entanglement()
        
        # Apply the final global fully-connected entanglement layer
        global_entanglement()
