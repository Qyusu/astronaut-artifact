import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridInterleavedContiguousFeatureMap(BaseFeatureMap):
    """Hybrid Interleaved and Contiguous Encoding with Ring and Global Entanglement Feature Map.

    This feature map encodes an input vector of features by splitting it into two segments:
      1. Contiguous Encoding: The first segment (first 4*n_qubits features) is divided equally among the qubits.
         Each qubit gets 4 contiguous features (preserving the PCA order), which are encoded sequentially.
      2. Interleaved (Round-Robin) Encoding: The second segment (remaining 4*n_qubits features) is distributed
         in a round-robin fashion so that each qubit receives 4 interleaved features.
    Each feature is embedded via a rotation gate with the rotation angle given by π·x, where the rotation
    axis is chosen cyclically using the following rule:
      - Use RX if (rotation_index mod 3) == 1,
      - Use RY if (rotation_index mod 3) == 2,
      - Use RZ if (rotation_index mod 3) == 0.
    After the encoding, a ring of CNOT gates is applied to achieve local entanglement, and a complete graph of
    CZ gates is used to generate global entanglement between all qubits.

    The overall circuit is constructed as follows:
      |Φ(x)⟩ = U_global · U_local · ⨂[ for each qubit q=0 to n_qubits-1: 
                 (∏_{j=1}^{4} R_axis(j)(π · x_{4*q + j})) · (∏_{k=0}^{3} R_axis(k+5)(π · x_{4*n_qubits + q + k*n_qubits})) ] |0⟩^(⊗ n_qubits)

    Note: For a 10-qubit device, the input vector x must have 80 features.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Hybrid Interleaved and Contiguous Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-feature input, n_qubits should typically be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Each qubit encodes 8 features (4 contiguous + 4 interleaved).
        self.total_features: int = n_qubits * 8

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Interleaved and Contiguous Encoding with Entanglement.
        
        The circuit proceeds by:
          1. Contiguous Encoding: For each qubit, apply 4 rotation gates using 4 contiguous features.
          2. Interleaved Encoding: For each qubit, apply 4 rotation gates using round-robin assigned features from the second segment.
          3. Ring-Based Local Entanglement: Apply CNOT gates in a ring configuration.
          4. Global Entanglement: Apply CZ gates between every pair of qubits.
        
        Args:
            x (np.ndarray): Input data vector with shape (n_qubits * 8,). Expected to be normalized (e.g., [0,1]).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")

        def apply_rotation(angle: float, rotation_index: int, wire: int) -> None:
            """Apply a rotation gate on the given wire based on the rotation index.

            Args:
                angle (float): The rotation angle (in radians).
                rotation_index (int): Determines which rotation gate to use (1-indexed).
                wire (int): The target qubit.
            """
            if rotation_index % 3 == 1:
                qml.RX(phi=angle, wires=[wire])
            elif rotation_index % 3 == 2:
                qml.RY(phi=angle, wires=[wire])
            else:
                qml.RZ(phi=angle, wires=[wire])

        # First Segment: Contiguous Encoding
        # Each qubit q gets 4 contiguous features from index 4*q to 4*q + 3
        for qubit in range(self.n_qubits):
            for j in range(4):
                feature_index = 4 * qubit + j
                angle = np.pi * x[feature_index]
                rotation_index = j + 1  # Rotation indices: 1, 2, 3, 4
                apply_rotation(angle, rotation_index, qubit)

        # Second Segment: Interleaved (Round-Robin) Encoding
        # Starting index for the second segment
        start_index = 4 * self.n_qubits
        for qubit in range(self.n_qubits):
            for k in range(4):
                # For each qubit, feature index = start_index + qubit + k * n_qubits
                feature_index = start_index + qubit + self.n_qubits * k
                angle = np.pi * x[feature_index]
                rotation_index = k + 5  # Rotation indices: 5, 6, 7, 8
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
