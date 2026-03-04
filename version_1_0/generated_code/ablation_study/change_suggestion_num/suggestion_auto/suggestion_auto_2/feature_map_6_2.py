import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridContiguousInterleavedFeatureMap(BaseFeatureMap):
    """Hybrid Contiguous-Interleaved Encoding with Chain Local and Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional input vector (assumed to be PCA-reduced and normalized) across a set of qubits.
    The encoding is performed in two parts:
      1. Contiguous Encoding: The first half (first 4*n_qubits features) is divided into 10 contiguous groups, where each qubit
         receives 4 adjacent features. For example, for a 10-qubit device, qubit 0 encodes features x[0] to x[3], qubit 1 encodes
         features x[4] to x[7], and so on.
      2. Interleaved Encoding: The remaining 4*n_qubits features are distributed across the qubits via a round-robin scheme.
         For a 10-qubit device, qubit 0 receives features x[40], x[50], x[60], x[70]; qubit 1 receives features x[41], x[51], x[61], x[71], etc.

    For every qubit, the features are encoded using rotation gates with angles π·x and the rotation axes follow a cyclic order:
      - For rotation index k, use R_x if k mod 3 == 1, R_y if k mod 3 == 2, and R_z if k mod 3 == 0.

    After feature encoding, a chain-based local entanglement layer is applied using sequential CNOT gates between adjacent qubits,
    followed by a global entanglement layer that applies CZ gates between every pair of qubits. Although the complete graph entanglement
    increases circuit depth, it facilitates broad mixing of features across the device. In practice, additional error mitigation
    strategies such as Bit Flip Tolerance (BFT) may be considered.

    Formula (using 1-indexing for rotations):
      |Φ(x)⟩ = U_global · U_local^(chain) · ⨂(q=1 to 10)[ (∏(j=1)^4 R_axis(j)(π x_(4(q-1)+j))) · (∏(j=1)^4 R_axis(j+4)(π x_(40+q+10(j-1)))) ] |0⟩^(⊗10),
    with axis(k) defined as:
      - R_x if k ≡ 1 (mod 3),
      - R_y if k ≡ 2 (mod 3),
      - R_z if k ≡ 0 (mod 3).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Hybrid Contiguous-Interleaved Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Total number of features is 8 per qubit (4 contiguous + 4 interleaved)
        self.total_features: int = 8 * n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Contiguous-Interleaved Encoding with entanglement.

        The circuit performs the following steps:
          1. Encodes the first 4*n_qubits features contiguously: each qubit q (0-indexed) encodes features x[4*q] to x[4*q + 3]
             using rotation gates with angles π·x and rotation axes determined by a cyclic pattern (Rx, Ry, Rz).
          2. Encodes the remaining 4*n_qubits features in an interleaved manner: for each qubit q, the features used are
             x[4*n_qubits + q + n_qubits*j] for j = 0, 1, 2, 3, again with rotation angles π·x and a cyclic ordering of rotations,
             where the rotation indices for these gates start from 5 (i.e., R_axis(5), R_axis(6), etc.).
          3. Applies a chain local entanglement layer using CNOT gates connecting adjacent qubits.
          4. Applies a global entanglement layer using CZ gates on all unique pairs of qubits.

        Args:
            x (np.ndarray): Input data vector of shape (8 * n_qubits,). For a 10-qubit device, x should have shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")

        # Helper function to apply rotation based on rotation index (1-indexed).
        # Uses the following rule:
        #   - If rotation_index % 3 == 1: apply RX
        #   - If rotation_index % 3 == 2: apply RY
        #   - If rotation_index % 3 == 0: apply RZ
        def apply_rotation(angle: float, rotation_index: int, wire: int) -> None:
            if rotation_index % 3 == 1:
                qml.RX(phi=angle, wires=[wire])
            elif rotation_index % 3 == 2:
                qml.RY(phi=angle, wires=[wire])
            else:
                qml.RZ(phi=angle, wires=[wire])

        # Encode features on each qubit
        for qubit in range(self.n_qubits):
            # 1. Contiguous encoding: each qubit gets 4 adjacent features from the first half
            for i in range(4):
                feature_index = 4 * qubit + i
                angle = np.pi * x[feature_index]
                # For contiguous group, use rotation indices 1, 2, 3, 4
                rotation_index = i + 1
                apply_rotation(angle, rotation_index, qubit)

            # 2. Interleaved encoding: each qubit gets 4 features from the second half using round-robin distribution
            for i in range(4):
                # Compute index: start at 4*n_qubits and then interleaved: qubit + i*n_qubits
                feature_index = 4 * self.n_qubits + qubit + i * self.n_qubits
                angle = np.pi * x[feature_index]
                # For interleaved group, use rotation indices 5, 6, 7, 8
                rotation_index = i + 5
                apply_rotation(angle, rotation_index, qubit)

        # Chain Local Entanglement: apply CNOT gates between adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

        # Global Entanglement: apply CZ gates between every pair of qubits (complete graph entanglement)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
