import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SimplifiedOctalFullyConnectedMap(BaseFeatureMap):
    """
    Simplified Octal Fully-Connected Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input (sorted by descending eigenvalue magnitudes)
    into a quantum state. The input features are evenly distributed across qubits so that each qubit receives 8
    features. These features are processed in 8 distinct blocks to maximize granularity.

    For each block b (with b = 1, 2, ..., 8), a fixed rotation gate R_{α(b)} is applied with an angle of
    π times the corresponding normalized feature value. The rotation axis follows a cyclic pattern:
      Block 1: R_x
      Block 2: R_y
      Block 3: R_z
      Block 4: R_x
      Block 5: R_y
      Block 6: R_z
      Block 7: R_x
      Block 8: R_y

    To capture correlations, a fully-connected entanglement layer (using CZ gates connecting every pair of qubits)
    is inserted after the first four blocks, and a final fully-connected entanglement layer is applied after
    processing the last four blocks.

    The overall circuit is defined as:
        |Φ(x)⟩ = U_global · (∏_{b=5}^{8} U_rot^(b)) · U_ent · (∏_{b=1}^{4} U_rot^(b)) |0⟩^(⊗n)

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Simplified Octal Fully-Connected Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The 80-dimensional input vector is divided evenly among the qubits (8 features per qubit).
        For each qubit q with features x_{q,1}, …, x_{q,8}, the encoding is performed in 8 blocks.
        For block b, a rotation R_{α(b)} is applied with the angle π*x_{q,b}, where the rotation axis is chosen
        cyclically as:
            Block 1: R_x
            Block 2: R_y
            Block 3: R_z
            Block 4: R_x
            Block 5: R_y
            Block 6: R_z
            Block 7: R_x
            Block 8: R_y

        A fully-connected entanglement layer (U_ent) using CZ gates is applied after the first four blocks, and
        a final fully-connected entanglement layer (U_global) is applied after the last block.

        Args:
            x (np.ndarray): 1D input data array of shape (n_qubits * 8,). For a 10-qubit system, expected shape is (80,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        # Define the rotation gate for each block in order
        # Block 1: R_x, Block 2: R_y, Block 3: R_z, Block 4: R_x, Block 5: R_y, Block 6: R_z, Block 7: R_x, Block 8: R_y
        rotation_gates = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        features_per_qubit = 8

        # Apply rotation blocks 1 to 4
        for block in range(0, 4):
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + block
                angle = np.pi * x[feature_index]
                rotation_gates[block](phi=angle, wires=[qubit])

        # Apply the fully-connected entanglement layer (U_ent) after blocks 1-4
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Apply rotation blocks 5 to 8
        for block in range(4, 8):
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + block
                angle = np.pi * x[feature_index]
                rotation_gates[block](phi=angle, wires=[qubit])

        # Apply the final global fully-connected entanglement layer (U_global)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
