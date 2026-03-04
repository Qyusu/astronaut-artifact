import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TwoLayerOffsetCrossFeatureMap(BaseFeatureMap):
    """Two-Layer Offset Feature Map with Cross-Connected Intermediate Entanglement and 1.1π Scaling.

    This feature map splits an 80-dimensional feature vector into two groups of 40 features each.
    For Q qubits (e.g., Q = 10), the encoding proceeds as follows:
      1. Layer 1 Rotations: For each qubit q, apply a series of rotations using features from the first 40 entries of x.
         The feature index for qubit q and rotation r is computed as:
             feature_index = q + r * Q
         with the rotation angle given by 1.1π * x[feature_index]. The rotations occur in a fixed cyclic order:
             if r mod 3 == 0: RZ
             if r mod 3 == 1: RX
             if r mod 3 == 2: RY

      2. Initial Ring Entanglement: Apply a ring of CNOT gates connecting each qubit to its neighbor (modulo Q).

      3. Intermediate Cross-Connected Entanglement: For each qubit q, apply a CNOT gate entangling qubit q with the qubit
         at position (q + Q/2) mod Q. Here, Q/2 is computed as floor(Q/2) when Q is odd.

      4. Layer 2 Rotations: For each qubit q, encode the second set of 40 features with an offset assignment.
         Compute a shifted index as:
             shifted_index = (q + offset) mod Q, where offset = floor(Q/2),
         and then the feature index is given by:
             feature_index = shifted_index + 40 + r * Q
         with the same cyclic rotation order and a scaling factor of 1.1π.

      5. Final Ring Entanglement: Apply another ring of CNOT gates connecting neighboring qubits to consolidate the state.

    Overall unitary:
        U(x) = U_ring_final [ ⨂_q U_q^(2)(x) ] U_cross [ U_ring_initial [ ⨂_q U_q^(1)(x) ] ].
    Kernel:
        K(x,x') = |<0| U†(x) U(x') |0>|².
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Two-Layer Offset Cross-Connected Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            total_features (int, optional): Total number of features in the PCA-reduced vector. Must be 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Each layer uses 40 features. Ensure 40 features can be evenly mapped to the available qubits.
        if 40 % n_qubits != 0:
            raise ValueError("40 features must be evenly divisible by the number of qubits.")
        self.n_rotations: int = 40 // n_qubits  # Number of rotations per qubit per layer.

        # Offset for the second layer (O = floor(n_qubits/2))
        self.offset: int = n_qubits // 2

        # Scaling factor for rotation angles: 1.1π
        self.scaling: float = 1.1 * np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the two-layer offset feature map with cross-connected intermediate entanglement.

        The circuit is constructed in the following steps:
          1. Layer 1 Rotations: For each qubit q in 0,...,Q-1 and each rotation index r,
             compute the feature index as: feature_index = q + r * Q, and apply the rotation gate in cyclic order (RZ, RX, RY)
             with the angle = 1.1π * x[feature_index].

          2. Initial Ring Entanglement: Apply CNOT gates between qubit q and (q+1) mod Q for all q.

          3. Intermediate Cross-Connected Entanglement: For every qubit q, apply a CNOT gate between qubit q and
             qubit ((q + offset) mod Q).

          4. Layer 2 Rotations: For each qubit q and each rotation index r, compute a shifted index as:
                 shifted_index = (q + offset) mod Q,
             then the feature index is given by: feature_index = shifted_index + 40 + r * Q, and apply the rotation gate
             (chosen in cyclic order as RZ, RX, RY) with angle = 1.1π * x[feature_index].

          5. Final Ring Entanglement: Repeat the ring entanglement by applying CNOT gates between neighboring qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # ----- Layer 1: Encode the first 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                feature_index = qubit + r * self.n_qubits  # 0-indexed assignment for first 40 features
                angle = self.scaling * x[feature_index]
                # Use cyclic order: RZ if r mod 3 == 0, RX if r mod 3 == 1, RY if r mod 3 == 2
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ----- Initial Ring Entanglement -----
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ----- Intermediate Cross-Connected Entanglement -----
        # Each qubit q entangles with the qubit at position (q + offset) mod n_qubits
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + self.offset) % self.n_qubits
            qml.CNOT(wires=[qubit, target_qubit])

        # ----- Layer 2: Encode the second set of 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Use an offset in the assignment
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
