import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TwoLayerOffsetFeatureMap(BaseFeatureMap):
    """Two-Layer Offset Feature Map with Intermediate Star Entanglement and 1.0π Scaling.

    This feature map encodes an 80-dimensional input vector in two sequential layers over Q qubits (e.g., Q=10).
    The first 40 features are encoded by assigning to each qubit q the features with indices (q+1, q+1+Q, ...)
    following a modulo strategy and applying a fixed cyclic sequence of rotations: RZ, RX, RY with angles π·x.
    A ring entanglement (nearest-neighbor CNOTs) is then applied, followed by an intermediate star entanglement
    (CNOTs from qubit 0 to all others) to promote global phase mixing. The second layer encodes the remaining
    40 features using an offset assignment (offset = Q/2) with the same rotation scheme and scaling, and a final
    ring entanglement consolidates the quantum state.

    Overall unitary is given by:
        U(x) = U_ent^(final) [ ⨂_q U_q^(2)(x) ] U_ent^(star) U_ent^(ring) [ ⨂_q U_q^(1)(x) ],
    where U_q^(1)(x) and U_q^(2)(x) are the single-qubit rotation blocks for layers 1 and 2, respectively.

    Note:
      - The input x is an 80-dimensional vector, with the first 40 features used in layer 1 and the next 40 in layer 2.
      - It is assumed that 40 is evenly divisible by the number of qubits (Q).
      - The rotation gates are applied in a cyclic order of RZ, RX, RY.
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Two-Layer Offset Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            total_features (int, optional): Total number of features (default is 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Each encoding layer processes 40 features; ensure that 40 is evenly divisible by n_qubits
        if 40 % self.n_qubits != 0:
            raise ValueError("40 features must be evenly divisible by the number of qubits.")
        self.n_rotations: int = 40 // self.n_qubits  # number of rotations per qubit per layer

        # Offset for the second layer is defined as Q/2
        self.offset: int = self.n_qubits // 2

        # Scaling factor for rotation angles: 1.0π
        self.scaling: float = 1.0 * np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Two-Layer Offset Feature Map with Intermediate Star Entanglement.

        The circuit is constructed in the following steps:

        1. Layer 1 Rotations:
           For each qubit q (q = 0,..., n_qubits-1) and each rotation index r in [0, n_rotations),
           the feature index is computed as:
               feature_index = (q + 1 + r * n_qubits) - 1 = q + r * n_qubits
           and the corresponding rotation gate is applied based on r mod 3:
               - RZ if r mod 3 == 0
               - RX if r mod 3 == 1
               - RY if r mod 3 == 2
           with rotation angle = π·x[feature_index].

        2. First Entanglement (Ring Entanglement):
           Apply CNOT gates between each qubit and its nearest neighbor (q, (q+1) mod n_qubits).

        3. Intermediate Star Entanglement:
           Apply CNOT from qubit 0 (the designated central qubit) to all other qubits (q = 1, ..., n_qubits-1).
           (A distributed-star variant can be implemented for enhanced noise resilience.)

        4. Layer 2 Rotations:
           For each qubit q and each rotation index r, the feature index is computed using an offset as follows:
               feature_index = (((q + n_qubits/2) mod n_qubits) + 1 + 40 + r * n_qubits) - 1
                             = ((q + offset) mod n_qubits) + 40 + r * n_qubits
           The corresponding rotation gate (following the same cyclic order) is applied with angle = π·x[feature_index].

        5. Final Entanglement (Ring Entanglement):
           A final round of CNOT gates is applied between each qubit and its neighbor.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # ----- Layer 1: Encode the first 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute the feature index for layer 1 (convert 1-indexed formula to 0-indexed)
                feature_index = qubit + r * self.n_qubits  # equivalent to (q+1+r*Q)-1
                angle = self.scaling * x[feature_index]
                # Apply rotation in cyclic order: RZ, RX, RY
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ----- First Entanglement: Ring Entanglement -----
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ----- Intermediate Star Entanglement -----
        # Qubit 0 acts as the central hub to all other qubits
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])

        # ----- Layer 2: Encode the second set of 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute shifted feature index for layer 2 using offset
                feature_index = ((qubit + self.offset) % self.n_qubits) + 40 + r * self.n_qubits
                angle = self.scaling * x[feature_index]
                # Apply rotation using the same cyclic order: RZ, RX, RY
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ----- Final Entanglement: Ring Entanglement -----
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
