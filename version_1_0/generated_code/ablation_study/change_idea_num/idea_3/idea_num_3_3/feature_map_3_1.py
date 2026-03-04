import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class HybridRingTreeFeatureMap(BaseFeatureMap):
    """Hybrid Ring-Tree Feature Map.

    This feature map encodes an 80-dimensional input vector by first partitioning it into 10 blocks (one block per qubit),
    so that each qubit is assigned 8 features. For each qubit j, an 8-step rotation sequence is applied:
      - For the k-th rotation (1 ≤ k ≤ 8), the rotation angle is computed as α multiplied by the corresponding feature
        value, with α being a fixed scaling factor.
      - The rotation type alternates with k: if k is odd, an R_Y gate is applied; if k is even, an R_Z gate is applied.

    After the local encoding, a dual entanglement strategy is implemented:
      1. A ring entanglement layer (U_ring) applies a CNOT gate between each qubit and its nearest neighbor (modulo n_qubits).
      2. A tree entanglement layer (U_tree) then applies a fixed set of CNOT gates based on a precomputed Minimum Spanning Tree (MST)
         connectivity, capturing the most significant global correlations among the PCA features.

    The overall state preparation is given by:
      |Φ(x)⟩ = U_tree U_ring [⊗_{j=1}^{10} (∏_{k=1}^{8} R_{θ_{j,k}}(α · x_{8(j-1)+k}))] |0⟩^(⊗10),
    where θ_{j,k} = Y if k mod 2 = 1 and Z if k mod 2 = 0.

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        alpha (float): Scaling factor for the rotation angles (default is 1.0).
        mst_connections (list[tuple[int, int]]): List of qubit pairs defining the tree entanglement connectivity.
            If not provided, a default MST structure is used.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, mst_connections: list = None) -> None:
        """Initialize the Hybrid Ring-Tree Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha (float): Scaling factor applied to each input feature for computing rotation angles. Default is 1.0.
            mst_connections (list, optional): A list of tuples representing qubit pairs for tree entanglement.
                If None, a default connectivity is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.features_per_qubit: int = 8  # Each qubit encodes 8 features to cover the 80-dimensional input

        # Define default MST connectivity if not provided
        if mst_connections is None:
            # A default tree structure connecting qubits in a balanced way (example structure):
            self.mst_connections = [
                (0, 1),
                (0, 2),
                (1, 3),
                (1, 4),
                (2, 5),
                (2, 6),
                (3, 7),
                (4, 8),
                (6, 9)
            ]
        else:
            self.mst_connections = mst_connections

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Ring-Tree Feature Map.

        The circuit consists of two main stages:
          1. Local encoding: For each qubit, an 8-step sequence of rotations is applied, alternating between R_Y and R_Z gates.
             Each rotation angle is computed as alpha multiplied by the corresponding feature element from the input x.
          2. Dual entanglement:
             - A ring entanglement layer (U_ring) applies a CNOT gate between each qubit and its nearest neighbor.
             - A tree entanglement layer (U_tree) applies a fixed set of CNOT gates as defined by the MST connectivity.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Stage 1: Local encoding via fixed rotations on each qubit
        for j in range(self.n_qubits):
            block_start = j * self.features_per_qubit
            for k in range(self.features_per_qubit):
                angle = self.alpha * x[block_start + k]
                # Determine rotation type based on index (1-indexed): odd -> R_Y, even -> R_Z
                if (k + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])

        # Stage 2: Dual Entanglement Strategy
        # First layer: Ring entanglement (nearest-neighbor CNOTs in a ring topology)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Second layer: Tree entanglement based on MST connectivity
        for connection in self.mst_connections:
            qml.CNOT(wires=list(connection))
