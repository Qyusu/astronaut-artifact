import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class OctalGranularityWithFinalGlobalEntanglement(BaseFeatureMap):
    """
    Octal Granularity with Final Global Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state. The input features,
    assumed to be sorted by descending eigenvalue significance, are evenly distributed among the qubits,
    so that each qubit receives 8 features. These 8 features are partitioned into 8 individual blocks,
    each of which applies a fixed rotation gate. The rotation angle is given by π multiplied by the
    normalized feature value, and the rotation axis follows a cyclic pattern based on the block index:
      Block 1: R_x
      Block 2: R_y
      Block 3: R_z
      Block 4: R_x
      Block 5: R_y
      Block 6: R_z
      Block 7: R_x
      Block 8: R_y

    Between the encoding blocks, entanglement layers are interleaved. These layers alternate between a
    nearest-neighbor CZ ring (capturing local correlations) and a fully-connected CZ topology (capturing
    semi-global correlations). Finally, a global fully-connected entanglement layer is applied to reinforce
    global coherence and higher-order feature interactions.

    The overall circuit is given by:
      |Φ(x)⟩ = U_global * (∏₍b=1₎⁸ U_ent^(b) U_rot^(b)) |0⟩^(⊗n)

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Octal Granularity with Final Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The 80-dimensional input vector is divided evenly among the qubits (8 features per qubit).
        For each qubit q with features x_{q,1}, …, x_{q,8}, the encoding is done over 8 blocks:
          For block b (1 ≤ b ≤ 8):
            - Apply a rotation R_{α(b)} with angle π * x_{q,b}, where the rotation axis α(b) is determined
              cyclically as:
                α(b) = R_x   if b mod 3 == 1
                α(b) = R_y   if b mod 3 == 2
                α(b) = R_z   if b mod 3 == 0
            - Follow the rotation block with an interleaved entanglement layer that alternates between a
              nearest-neighbor CZ ring (for odd-numbered blocks) and a fully-connected CZ topology (for even-numbered blocks).

        After processing all 8 blocks, a final global entanglement layer (fully-connected) is applied.

        Args:
            x (np.ndarray): 1D input data array of shape (n_qubits * 8,). For a 10-qubit system, expected shape is (80,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        # Helper function to select the rotation gate based on block number (1-indexed)
        def get_rotation_gate(block_number: int):
            remainder = block_number % 3
            if remainder == 1:
                return qml.RX
            elif remainder == 2:
                return qml.RY
            else:  # remainder == 0
                return qml.RZ

        # Helper functions for entanglement layers
        def apply_nearest_neighbor_entanglement(n_qubits: int) -> None:
            # Apply CZ gates between each qubit and its neighbor in a ring topology
            for qubit in range(n_qubits):
                next_qubit = (qubit + 1) % n_qubits
                qml.CZ(wires=[qubit, next_qubit])

        def apply_fully_connected_entanglement(n_qubits: int) -> None:
            # Apply CZ gates between every pair of qubits
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    qml.CZ(wires=[i, j])

        # Process each of the 8 blocks
        features_per_qubit = 8
        for block in range(8):
            block_number = block + 1  # 1-indexed block number

            # Apply the rotation for block 'block_number' on each qubit
            rotation_gate = get_rotation_gate(block_number)
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + block
                angle = np.pi * x[feature_index]
                rotation_gate(phi=angle, wires=[qubit])

            # Interleaved entanglement layer after each rotation block
            # Alternate: odd-numbered blocks use nearest-neighbor entanglement, even-numbered use fully-connected
            if block_number % 2 == 1:
                apply_nearest_neighbor_entanglement(self.n_qubits)
            else:
                apply_fully_connected_entanglement(self.n_qubits)

        # Final global entanglement layer (fully-connected)
        apply_fully_connected_entanglement(self.n_qubits)
