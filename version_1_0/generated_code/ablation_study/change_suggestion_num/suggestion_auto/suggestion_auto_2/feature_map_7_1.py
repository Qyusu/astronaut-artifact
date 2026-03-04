import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RoundRobinInterleavedFeatureMap(BaseFeatureMap):
    """Round-Robin Interleaved Encoding with Ring-Based Local and Global Entanglement Feature Map.
    
    This feature map encodes an 80-dimensional input vector (assumed to be PCA-reduced and normalized)
    onto a set of qubits. The encoding is performed as follows:
      1. Round-Robin Encoding: The 80 features are distributed among the qubits in a round-robin fashion.
         Each qubit q (0-indexed) receives the sequence: x[q], x[q + n_qubits], x[q + 2*n_qubits], ..., x[q + 7*n_qubits].
         Each feature is embedded using a rotation gate with angle π * feature_value.
         The rotation gates follow a cyclic order of axes defined by: 
           - Rx if (rotation_index mod 3) == 1,
           - Ry if (rotation_index mod 3) == 2,
           - Rz if (rotation_index mod 3) == 0,
         where rotation_index = k + 1 for the k-th feature embedded on that qubit.
      2. Ring-Based Local Entanglement: A layer of CNOT gates is applied in a ring configuration,
         connecting qubit 0 -> 1, 1 -> 2, ..., (n_qubits-2) -> (n_qubits-1), and (n_qubits-1) -> 0.
      3. Global Entanglement: A complete graph of CZ gates is applied between every unique pair of qubits, 
         enabling long-range interactions.
    
    Formula (using 1-indexing for rotations):
      |Φ(x)⟩ = U_global · U_local · (⊗₍q=1₎^(n_qubits) ∏₍k=0₎⁷ R_axis(k+1)(π · x[q + n_qubits·k])) |0⟩^(⊗ n_qubits),
      where x denotes the normalized feature values and the rotation axis is defined as above.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Round-Robin Interleaved Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-feature input, typically n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Each qubit will encode 8 features in the round-robin scheme (n_qubits * 8 = total features)
        self.total_features: int = n_qubits * 8

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Round-Robin Interleaved Encoding with entanglement.
        
        The circuit performs the following steps:
          1. Round-Robin Encoding: For each qubit q, sequentially apply 8 rotation gates. The k-th rotation gate (with k from 0 to 7)
             uses the angle π * x[q + n_qubits*k] and the rotation axis is determined by (k+1):
                - Rx if (k+1) mod 3 == 1,
                - Ry if (k+1) mod 3 == 2,
                - Rz if (k+1) mod 3 == 0.
          2. Ring-Based Local Entanglement: Apply CNOT gates in a ring configuration to entangle adjacent qubits.
          3. Global Entanglement: Apply CZ gates between every pair of qubits to establish a complete entanglement pattern.
        
        Args:
            x (np.ndarray): Input data vector of shape (total_features,). For a 10-qubit device, x should have shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")

        # Helper function to apply the appropriate rotation gate based on the rotation index (1-indexed).
        def apply_rotation(angle: float, rotation_index: int, wire: int) -> None:
            if rotation_index % 3 == 1:
                qml.RX(phi=angle, wires=[wire])
            elif rotation_index % 3 == 2:
                qml.RY(phi=angle, wires=[wire])
            else:
                qml.RZ(phi=angle, wires=[wire])

        # Round-Robin Encoding: distribute features across qubits in a round-robin fashion.
        for qubit in range(self.n_qubits):
            for k in range(8):
                feature_index = qubit + self.n_qubits * k  # Round-robin assignment
                angle = np.pi * x[feature_index]
                # Rotation index is (k+1) because k starts at 0.
                rotation_index = k + 1
                apply_rotation(angle, rotation_index, qubit)

        # Ring-Based Local Entanglement: Apply CNOT gates in a ring configuration
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        # Close the ring by connecting the last qubit back to the first
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Global Entanglement: Apply CZ gates between every pair of qubits (complete graph entanglement)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
