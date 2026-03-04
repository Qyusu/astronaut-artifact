import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Optimized Calibrated Modular Block Encoding with Intermediate Local Fusion Feature Map.

    This feature map is designed for a 10-qubit system (80 input features) and proceeds as follows:
      1. Partition the 80-dimensional input so that each qubit i (i=0,...,9) receives 8 features.
      2. For each qubit, the 8 features are divided into two mini-blocks of 4 rotations each:
           - The first mini-block (features 0-3) encodes the data using rotations with angles computed as alpha1 * π * x
             and applies an alternating sequence of RZ and RX gates (i.e. RZ, RX, RZ, RX).
      3. A local entanglement layer is then applied in the form of a nearest-neighbor CZ ring (with a periodic bond
         between the last and first qubits), fostering local correlations.
      4. Next, for each qubit, the second mini-block (features 4-7) is encoded with rotations using angles computed as
         alpha2 * π * x and the same alternating gate sequence (RZ, RX, RZ, RX).
      5. Finally, a global entanglement layer is applied, implementing a complete graph of CZ gates across all qubits,
         which integrates quantum information over the entire circuit.

    The overall encoding is given by:
        |Φ(x)⟩ = U_global [ ⨂_(i=1)^(10) ∏_(j=5)^(8) R(axis(j))(alpha2·π · x_(8(i-1)+j)) ] U_local^(ring) [ ⨂_(i=1)^(10) ∏_(j=1)^(4) R(axis(j))(alpha1·π · x_(8(i-1)+j)) ] |0⟩^(⊗10).

    Note: The input feature vector is expected to be normalized and of length 8 * n_qubits (i.e., 80 for n_qubits = 10).
    """
    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0) -> None:
        """Initialize the Optimized Calibrated Modular Block Encoding feature map.

        Args:
            n_qubits (int): The number of qubits (for a 10-qubit simulator, the feature vector should have 80 elements).
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Calibrated Modular Block Encoding with Intermediate Local Fusion.

        The input x is an 80-dimensional vector (for 10 qubits) partitioned so that each qubit gets 8 features.
        For each qubit i (0 to n_qubits-1):
          - The first mini-block encodes features 0-3 using rotations with angles alpha1 * π * x and an alternating sequence of RZ and RX gates.
        A local entanglement layer, implemented as a nearest-neighbor CZ ring, is then applied across all qubits.
        Next, for each qubit, the second mini-block encodes features 4-7 using rotations with angles alpha2 * π * x and the same gate sequence.
        Finally, a global entanglement layer (a complete graph of CZ gates) is applied to integrate the quantum state.

        Args:
            x (np.ndarray): Input feature vector with shape (8 * n_qubits,), e.g., (80,) for a 10-qubit system.
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {x.shape[0]}")

        # First mini-block encoding for each qubit: use first 4 features per qubit
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            for j in range(4):
                feature_index = base_index + j
                angle = self.alpha1 * np.pi * x[feature_index]
                # Alternating sequence: even index -> RZ, odd index -> RX
                if j % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # Local entanglement layer: nearest-neighbor CZ ring (with periodic boundary to form a ring)
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        # Close the ring by connecting the last qubit to the first
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Second mini-block encoding for each qubit: use features 5-8 (indices 4 to 7) per qubit
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            for j in range(4, 8):
                feature_index = base_index + j
                angle = self.alpha2 * np.pi * x[feature_index]
                # Map the local mini-block index (0 to 3) to the alternating sequence
                local_index = j - 4
                if local_index % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # Global entanglement layer: complete graph of CZ gates across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map construction
