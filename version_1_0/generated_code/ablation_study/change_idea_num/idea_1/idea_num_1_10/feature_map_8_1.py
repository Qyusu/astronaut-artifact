import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class FrequentHybridInterleavedMap(BaseFeatureMap):
    """
    Frequent Hybrid Interleaved Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input (sorted by descending eigenvalue magnitudes)
    into a quantum state. The features are evenly distributed across the qubits so that each qubit receives 8
    features which are divided into 8 sequential blocks. For each block b, a fixed rotation gate R_{α(b)} is applied
    with an angle of π times the normalized feature value. The rotation axis cycles deterministically according to
    the pattern:
        Block 1: R_x
        Block 2: R_y
        Block 3: R_z
        Block 4: R_x
        Block 5: R_y
        Block 6: R_z
        Block 7: R_x
        Block 8: R_y

    Immediately following each rotation block from b=1 to b=7, a hybrid entanglement layer is applied. This layer
    first implements a nearest-neighbor CZ ring to capture local correlations, and then supplements it with a
    selective fully-connected CZ operation (linking each even-indexed qubit with its diametrical partner) to enhance
    global interactions. After completing block 8, a final global fully-connected entanglement layer is applied
    to consolidate higher-order correlations.

    Overall, the circuit is constructed as:
        |Φ(x)⟩ = (∏(b=1 to 7) [E_hyb^(b) · U_rot^(b)]) · U_rot^(8) · U_global · |0⟩^(⊗n)

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Frequent Hybrid Interleaved Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit representing the Frequent Hybrid Interleaved Map feature map.

        The 80-dimensional input vector is divided evenly among the qubits (8 features per qubit).
        For each qubit q with features x_{q,1} ... x_{q,8}, the encoding is performed in 8 sequential blocks.
        For each block b, a rotation U_rot^(b) = ⨂ R_{α(b)}(π * x_{q,b}) is applied where the rotation axis cycles
        as follows:
            Block 1: R_x
            Block 2: R_y
            Block 3: R_z
            Block 4: R_x
            Block 5: R_y
            Block 6: R_z
            Block 7: R_x
            Block 8: R_y

        After each of the first 7 rotation blocks, a hybrid entanglement layer E_hyb^(b) is applied which consists
        of a nearest-neighbor CZ ring followed by selective fully-connected CZ gates.

        Finally, after block 8, a global fully-connected entanglement layer U_global is applied to entangle all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For a 10-qubit system, this should be (80,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        # Define the rotation gate for each of the 8 blocks.
        # The cyclic pattern is defined as follows:
        # Block 1: R_x, Block 2: R_y, Block 3: R_z, Block 4: R_x, Block 5: R_y, Block 6: R_z, Block 7: R_x, Block 8: R_y
        rotation_gates = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        features_per_qubit = 8

        # Define hybrid entanglement layer as an inner function
        def hybrid_entanglement() -> None:
            # Nearest-neighbor CZ ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Selectively add fully-connected CZ gates: connect each even-indexed qubit with its diametrical partner
            for qubit in range(self.n_qubits):
                if qubit % 2 == 0:
                    partner = (qubit + self.n_qubits // 2) % self.n_qubits
                    qml.CZ(wires=[qubit, partner])

        # Define global entanglement layer as an inner function
        def global_entanglement() -> None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # Process blocks 1 through 7 with interleaved hybrid entanglement
        for block in range(7):
            # Apply rotation block (U_rot^(b))
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + block
                angle = np.pi * x[feature_index]
                rotation_gates[block](phi=angle, wires=[qubit])
            
            # Apply hybrid entanglement layer (E_hyb^(b))
            hybrid_entanglement()

        # Process block 8 (final rotation block without subsequent hybrid entanglement)
        block = 7
        for qubit in range(self.n_qubits):
            feature_index = qubit * features_per_qubit + block
            angle = np.pi * x[feature_index]
            rotation_gates[block](phi=angle, wires=[qubit])

        # Apply the final global fully-connected entanglement layer (U_global)
        global_entanglement()
