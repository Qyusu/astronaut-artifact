import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed


class PermutationEnhancedDualIntermediateEntanglementFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Dual-Intermediate Entanglement Two-Layer Feature Map with 1.1π Scaling and Alternating Rotation Order.

    This feature map performs a fixed classical permutation on an 80-dimensional input, designed to distribute correlated
    and high-variance features evenly across qubits. The permuted input is split equally into two groups of 40 features.
    In the first layer, a modulo mapping assigns features to qubits and applies rotations in the order Rz, Rx, Ry with
    rotation angles scaled by 1.1π. An intermediate entanglement stage is implemented via a bipartite (pairwise) CNOT
    between neighboring qubits, followed by a ring entanglement linking adjacent qubits. In the second layer, the remaining
    40 features are encoded using an offset (offset = Q/2) with an alternating rotation order (Rx, Rz, Ry) to mitigate
    phase cancellation. A final ring entanglement consolidates the state.

    Overall unitary is given by:
      U(x) = U_ent^(final) [⊗_q U_q^(2)(x)] U_ent^(ring) U_ent^(bip) [⊗_q U_q^(1)(x)],
    where U_q^(1)(x) and U_q^(2)(x) are the single-qubit rotation blocks for layers 1 and 2 respectively.

    The input x is expected to be an 80-dimensional numpy array with values in [0.0, 1.0].
    Note: It is assumed that 40 is exactly divisible by the number of qubits (Q).
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Permutation-Enhanced Dual-Intermediate Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            total_features (int, optional): Total number of features (default 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Ensure that 40 (features per layer) is evenly divisible by the number of qubits
        if 40 % self.n_qubits != 0:
            raise ValueError("40 features per layer must be evenly divisible by the number of qubits.")

        # Number of rotations per qubit per layer
        self.n_rotations: int = 40 // self.n_qubits

        # Offset for the second layer (Q/2)
        if self.n_qubits % 2 != 0:
            raise ValueError("Number of qubits should be even to define an offset of Q/2 for layer 2.")
        self.offset: int = self.n_qubits // 2

        # Scaling for rotation angles: 1.1π
        self.scaling: float = 1.1 * np.pi

        # Compute a fixed permutation on 80 features. Here, as a simple deterministic choice,
        # we interleave even and odd indices to simulate distribution of correlated features.
        self.permutation: np.ndarray = np.concatenate((np.arange(0, total_features, 2),
                                                         np.arange(1, total_features, 2)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation-Enhanced Dual-Intermediate Entanglement Feature Map.

        The circuit operations follow these steps:

        1. Classical Preprocessing & Permutation:
           The 80-dimensional input is rearranged with a fixed permutation (self.permutation) to distribute
           highly correlated and high-variance features evenly.
           The permuted input is split into two groups of 40 features: the first for Layer 1 and the second for Layer 2.

        2. Layer 1 Rotations:
           Each qubit q (q = 0, …, Q-1) undergoes a sequence of rotations based on a modulo mapping:
             - For rotation index r (0 ≤ r < n_rotations), the feature index is computed as:
                   feature_index = q + r * n_qubits
               (indexing within the first 40 permuted features).
             - Rotations are applied in the order:
                   r mod 3 == 0: Rz
                   r mod 3 == 1: Rx
                   r mod 3 == 2: Ry
             - Rotation angle = 1.1π * x_permuted[feature_index].

        3. Intermediate Bipartite Entanglement:
           Pair neighboring qubits by applying CNOT on pairs: (0,1), (2,3), …, (Q-2, Q-1).

        4. Intermediate Ring Entanglement:
           Create a ring connectivity by applying CNOT from each qubit to its neighbor (q to (q+1) mod Q).

        5. Layer 2 Rotations:
           The remaining 40 permuted features are encoded with an offset mapping:
             - For each qubit q and rotation index r (0 ≤ r < n_rotations), compute:
                   feature_index = ((q + offset) mod n_qubits) + 40 + r * n_qubits
             - Rotations are applied in an alternating order:
                   r mod 3 == 0: Rx
                   r mod 3 == 1: Rz
                   r mod 3 == 2: Ry
             - Rotation angle = 1.1π * x_permuted[feature_index].

        6. Final Entanglement:
           A final ring entanglement is applied by rotating CNOT gates between adjacent qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Validate input feature dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # Apply the fixed permutation to the input
        x_permuted = x[self.permutation]

        # ------------------------- Layer 1 Rotations -------------------------
        # Use the first 40 features (indices 0 to 39 in the permuted array)
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                feature_index = qubit + r * self.n_qubits  # within first 40 features
                angle = self.scaling * x_permuted[feature_index]
                # Apply rotations in order: Rz, Rx, Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ---------------- Intermediate Bipartite Entanglement ----------------
        # Pair neighboring qubits: (0,1), (2,3), ...
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[2 * i, 2 * i + 1])

        # ------------------ Intermediate Ring Entanglement -------------------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ------------------------- Layer 2 Rotations -------------------------
        # Use the second 40 features (indices 40 to 79 in the permuted array)
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute feature index for layer 2 with offset mapping
                feature_index = ((qubit + self.offset) % self.n_qubits) + 40 + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]
                # Apply rotations in alternating order: Rx, Rz, Ry
                if r % 3 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ------------------------ Final Ring Entanglement ----------------------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
