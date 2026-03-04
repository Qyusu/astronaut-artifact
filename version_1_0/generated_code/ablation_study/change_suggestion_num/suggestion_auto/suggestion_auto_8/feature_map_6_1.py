import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TwoLayerOffsetFeatureMap(BaseFeatureMap):
    """Two-Layer Offset Feature Map with Inter-Layer Star Entanglement and 0.9π Scaling.

    This feature map divides an 80-dimensional PCA feature vector into two groups of 40 features each.
    For a system with Q qubits (e.g., Q = 10), the first layer encodes the first 40 features using a
    simple modulo assignment. Each qubit applies a series of rotations in the fixed cyclic order
    Rz, Rx, and Ry with angles given by 0.9π · x. A ring entanglement layer (nearest-neighbor CNOT
    gates) is then applied. Next, a star entanglement is implemented where qubit 0 acts as the hub
    and connects via CNOT gates to all other qubits. The second layer encodes the remaining 40
    features using an offset in the modulo assignment (offset O = floor(Q/2)) with the same cyclic
    order and 0.9π scaling. Finally, a concluding ring entanglement layer further stabilizes the
    state.

    Overall unitary:
        U(x) = U_ent^(ring,final) [ ⊗_(q=0)^(Q-1) U_q^(2)(x) ] U_ent^(star) U_ent^(ring,first) [ ⊗_(q=0)^(Q-1) U_q^(1)(x) ]

    Kernel: K(x, x') = |⟨0| U†(x) U(x') |0⟩|².
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Two-Layer Offset Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            total_features (int, optional): Total number of features in the PCA-reduced vector. Must be 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Determine the number of rotations per layer per qubit.
        # With 40 features per layer and n_qubits qubits, we have (40 / n_qubits) rotations per qubit.
        if 40 % n_qubits != 0:
            raise ValueError("40 features must be evenly divisible by the number of qubits.")
        self.n_rotations: int = 40 // n_qubits  # For 10 qubits, this yields 4 rotations per layer.

        # Offset for the second layer (O = floor(n_qubits/2))
        self.offset: int = n_qubits // 2

        # Scaling factor for rotation angles: 0.9π
        self.scaling: float = 0.9 * np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the two-layer offset feature map with inter-layer star entanglement.

        The circuit is constructed in the following steps:
          1. Layer 1 Rotations: For each qubit q, apply n_rotations rotations using features from the first 40
             entries of x. The feature index for rotation r on qubit q is given by:
                 feature_index = q + r * n_qubits
             The rotation angles are computed as: 0.9π * x[feature_index], and the rotation gate is chosen
             in cyclic order: Rz for r % 3 == 0, RX for r % 3 == 1, and RY for r % 3 == 2.

          2. First Ring Entanglement: A ring of CNOT gates connecting each qubit to its neighbor.

          3. Intermediate Star Entanglement: Qubit 0 acts as the hub and connects via CNOT to all other qubits.

          4. Layer 2 Rotations: For each qubit q, apply n_rotations rotations using features from the second block of 40
             entries in x. The feature index is determined using an offset:
                 shifted_index = (q + offset) mod n_qubits
                 feature_index = shifted_index + 40 + r * n_qubits
             The rotations follow the same cyclic gate order with the 0.9π scaling.

          5. Final Ring Entanglement: Another ring of CNOT gates is applied to consolidate the state.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # ----- Layer 1: Encode the first 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                feature_index = qubit + r * self.n_qubits
                angle = self.scaling * x[feature_index]
                # Apply rotation in cyclic order: RZ if r mod 3 == 0, RX if r mod 3 == 1, RY if r mod 3 == 2
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ----- First Ring Entanglement -----
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ----- Intermediate Star Entanglement -----
        # Qubit 0 is the hub and connects to all other qubits
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])

        # ----- Layer 2: Encode the second set of 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute shifted index based on offset
                shifted_index = (qubit + self.offset) % self.n_qubits
                feature_index = shifted_index + 40 + r * self.n_qubits
                angle = self.scaling * x[feature_index]
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ----- Final Ring Entanglement -----
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
