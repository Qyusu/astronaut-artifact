import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Piecewise Calibrated Modular Block Encoding with Adaptive Mini-block Scaling Feature Map.

    This feature map implements a modular block encoding strategy for an 80-dimensional PCA-reduced input.
    The input is distributed across qubits such that each qubit is assigned 8 features, which are then split
    into two sequential mini-blocks of 4 features each. For the first mini-block, each feature is embedded
    using a fixed linear rotation scheme (alternating between RZ and RX) with a rotation angle computed as
    alpha1 * π * x. A local entanglement layer, formed by a nearest-neighbor ring of CZ gates, is applied
    immediately after this encoding. Then, the second mini-block encodes the remaining 4 features using
    complementary rotations (alternating between RX and RZ) with angles given by alpha2 * π * x. Finally,
    a global entanglement layer is applied using a complete graph of CZ gates, consolidating the state across
    all qubits.

    The overall circuit is mathematically described as:

      |Φ(x)⟩ = U_global^(final) [ ⨂_{i=1}^{10} E_i^(2) ] U_local^(ring) [ ⨂_{i=1}^{10} E_i^(1) ] |0⟩^(⊗10),

    where for each qubit i (with i = 1,...,10):

      E_i^(1) = ∏_{j=1}^{4} R_{axis(j)}(alpha1 * π * x_{8(i-1)+j})  with the rotation axis chosen as:
                    even j -> RZ, odd j -> RX,
      E_i^(2) = ∏_{j=5}^{8} R_{axis(j)}(alpha2 * π * x_{8(i-1)+j})  with the rotation axis chosen as:
                    even index -> RX, odd index -> RZ.

    Note:
      - The input feature vector x must have exactly n_qubits * 8 features. For an 80-dimensional PCA-reduced input,
        n_qubits should be set to 10.
    """
    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0) -> None:
        """Initialize the Piecewise Calibrated Modular Block Encoding feature map.

        Args:
            n_qubits (int): The number of qubits. Ideally, n_qubits * 8 should equal the input feature dimension (80).
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Piecewise Calibrated Modular Block Encoding with Adaptive Mini-block Scaling.

        The input x is assumed to be a PCA-reduced 80-dimensional vector. It is partitioned into n_qubits groups of 8 features each.
        For each qubit i, the first 4 features (mini-block 1) are embedded using alternating RZ and RX rotations with angles equal to
        alpha1 * π * feature_value, while the remaining 4 features (mini-block 2) are embedded using alternating RX and RZ rotations
        with angles equal to alpha2 * π * feature_value. A local entanglement layer, implemented as a nearest-neighbor ring of CZ gates,
        is applied between the two mini-block encodings, and a final global entanglement layer (complete graph of CZ gates) is applied
        at the end.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits*8,). For a 10-qubit system, the shape should be (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {x.shape[0]}")

        # First Mini-block Encoding: For each qubit, encode the first 4 features using alternating RZ and RX rotations.
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            for j in range(4):
                feature_index = base_index + j
                angle = self.alpha1 * np.pi * x[feature_index]
                # For mini-block 1: even j -> RZ, odd j -> RX
                if j % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # Local Entanglement Layer: Apply a nearest-neighbor ring of CZ gates across all qubits.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits  # wrap-around to form a closed ring
            qml.CZ(wires=[qubit, next_qubit])

        # Second Mini-block Encoding: For each qubit, encode the remaining 4 features using complementary alternating rotations (RX, RZ, ...).
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            for j in range(4):
                feature_index = base_index + 4 + j
                angle = self.alpha2 * np.pi * x[feature_index]
                # For mini-block 2: even j -> RX, odd j -> RZ
                if j % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

        # Final Global Entanglement Layer: Apply a complete graph of CZ gates across all qubits.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map construction
