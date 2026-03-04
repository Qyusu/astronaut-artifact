import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class EnhancedClusteredModularDualBridgeEntanglementFeatureMap(BaseFeatureMap):
    """
    Enhanced Clustered Modular with Dual Bridge Entanglement feature map.

    This feature map embeds an 80-dimensional classical input into a 10-qubit quantum state.
    
    The features are split into 10 blocks of 8 features, with each block assigned to one qubit.
    For each qubit, a fixed, non-trainable sequence of rotations is applied:
      - For the j-th rotation in the block (j = 1,...,8):
          - R_z if j is odd
          - R_x if j is even
        with the rotation angle set to π * x, ensuring a linear mapping.
    
    Next, a global Hadamard layer is applied to all qubits to create a balanced superposition.
    The qubits are then divided into two clusters (qubits 1–5 and 6–10, i.e. first half and second half).
    Full intra-cluster entanglement is carried out using an all-to-all configuration of CZ gates within each cluster.
    Finally, dual bridging entanglement is incorporated by applying controlled-Z (CZ) gates between:
      - qubit 3 and qubit 8, and
      - qubit 5 and qubit 6.

    Note: The qubit numbering in the conceptual design is 1-indexed. For implementation with 0-indexed wires,
          the following mapping is used:
            • Qubit 3  → wire 2
            • Qubit 8  → wire 7
            • Qubit 5  → wire 4
            • Qubit 6  → wire 5

    The design is modular and can be adjusted for larger quantum devices, though it is optimized for
    a 10-qubit system.

    Expected input:
      - x: A numpy array of shape (80,), with feature values normalized to [0.0, 1.0].
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Enhanced Clustered Modular with Dual Bridge Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For a standard implementation, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Clustered Modular with Dual Bridge Entanglement feature map.
        
        Steps:
          1. Verify the input vector x has length 8 * n_qubits.
          2. For each qubit i, encode its corresponding block of 8 features [8*i, ..., 8*i+7] using a fixed
             sequence of rotations. The (j+1)-th rotation uses:
                - R_z with angle π*x if (j+1) is odd
                - R_x with angle π*x if (j+1) is even
          3. Apply a global Hadamard gate to every qubit to create a balanced superposition.
          4. Divide the qubits into two clusters:
                - Cluster 1: wires 0 to (n_qubits/2 - 1) (conceptually qubits 1–5)
                - Cluster 2: wires n_qubits/2 to n_qubits-1 (conceptually qubits 6–10)
             and apply full all-to-all CZ entanglement within each cluster.
          5. Apply dual bridging CZ gates between:
                - qubit 3 and qubit 8 (implemented on wires [2, 7])
                - qubit 5 and qubit 6 (implemented on wires [4, 5])
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        total_features: int = x.shape[0]
        required_features: int = 8 * self.n_qubits
        if total_features != required_features:
            raise ValueError(f"Expected input feature vector of length {required_features}, got {total_features}.")

        block_size: int = 8
        # ----------------------- Local Feature Encoding -----------------------
        for qubit in range(self.n_qubits):
            block_start: int = qubit * block_size
            for j in range(block_size):
                angle: float = np.pi * x[block_start + j]
                # Using 1-indexed convention: if (j+1) is odd, apply R_z; if even, apply R_x
                if ((j + 1) % 2) == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # ----------------------- Global Hadamard Layer -----------------------
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # ----------------------- Intra-cluster Entanglement -----------------------
        half: int = self.n_qubits // 2
        cluster1: list = list(range(0, half))         # Conceptual qubits 1–5
        cluster2: list = list(range(half, self.n_qubits)) # Conceptual qubits 6–10

        # All-to-all CZ within cluster1
        for i in range(len(cluster1)):
            for j in range(i + 1, len(cluster1)):
                qml.CZ(wires=[cluster1[i], cluster1[j]])

        # All-to-all CZ within cluster2
        for i in range(len(cluster2)):
            for j in range(i + 1, len(cluster2)):
                qml.CZ(wires=[cluster2[i], cluster2[j]])

        # ----------------------- Dual Bridging Entanglement -----------------------
        # Bridge 1: Connect qubit 3 (1-indexed) → wire 2 with qubit 8 (1-indexed) → wire 7
        qml.CZ(wires=[2, 7])
        # Bridge 2: Connect qubit 5 (1-indexed) → wire 4 with qubit 6 (1-indexed) → wire 5
        qml.CZ(wires=[4, 5])
