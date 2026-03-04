import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedHybridFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Hybrid Entanglement Two-Layer Feature Map with 1.2π Scaling.

    This feature map is designed for an 80-dimensional PCA-reduced feature vector and a Q-qubit quantum system (e.g., Q = 10).
    A fixed permutation P of the features (derived from offline classical correlation analysis) is used to reassign the
    input features. The permuted features are split into two groups of 40 features each. In the first layer, each qubit q
    (q = 0,...,Q-1) is assigned features based on the indices:
        P(q+1 + r·Q)  for r = 0,..., n-1,  where n = 40/Q.
    The rotation gate applied follows a cyclic sequence (RZ, RX, RY) with rotation angle 1.2π·x.

    A hybrid entanglement unitary is then applied which consists of three sequential entanglement layers:
      1. Ring entanglement: applies CNOT between neighboring qubits (q, (q+1) mod Q).
      2. Cross-connected entanglement: applies CNOT between qubit q and (q+Q/2) mod Q.
      3. Star entanglement: applies CNOT from a hub qubit (qubit 0) to every other qubit.

    In the second encoding layer, the remaining 40 features are encoded using an offset (O = Q/2) in the assignment:
        P(((q+Q/2) mod Q)+1+40+r·Q),
    with the same cyclic rotation order and scaling of 1.2π. A final ring entanglement consolidates the quantum state.

    Overall unitary:
        U(x) = U_ent^(ring,final) [ ⨂_q U_q^(2)(x) ] U_ent^(hybrid) [ ⨂_q U_q^(1)(x) ],
    where U_ent^(hybrid) = U_ent^(ring) · U_ent^(cross) · U_ent^(star).

    Note:
      - The permutation P is fixed. For demonstration purposes, here we use a reverse ordering of the features,
        i.e., P = [79, 78, ..., 0] (zero-indexed), which is equivalent to the reverse of [0, 1, ..., 79].
      - It is assumed that the input features are normalized (e.g., scaled to [0, 1]).
      - The number of rotations per layer is n_rotations = 40 / Q. Thus, 40 must be evenly divisible by Q.
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Permutation-Enhanced Hybrid Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            total_features (int, optional): Total number of features (default is 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Each encoding layer uses 40 features; ensure 40 features can be evenly mapped to the available qubits.
        if 40 % self.n_qubits != 0:
            raise ValueError("40 features must be evenly divisible by the number of qubits.")
        self.n_rotations: int = 40 // self.n_qubits  # number of rotations per qubit per layer

        # Offset for the second layer (O = floor(n_qubits/2))
        self.offset: int = self.n_qubits // 2

        # Scaling factor for rotation angles: 1.2π
        self.scaling: float = 1.2 * np.pi

        # Fixed permutation P derived from offline classical correlation analysis.
        # For demonstration, we use a fixed reverse ordering of feature indices [79, 78, ..., 0].
        # This array is zero-indexed, so that P(i) corresponds to the feature x[P(i)] for i in [0, 79].
        self.permutation: np.ndarray = np.arange(self.total_features)[::-1]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the permutation-enhanced hybrid entanglement two-layer feature map.

        The circuit is constructed as follows:
          1. Layer 1 Rotations: For each qubit q and each rotation index r in [0, n_rotations),
             compute the feature index as:
                 perm_index = q + r * n_qubits
             and apply the rotation gate in cyclic order:
                 RZ if r mod 3 == 0,
                 RX if r mod 3 == 1,
                 RY if r mod 3 == 2,
             with rotation angle = 1.2π * x[ P( perm_index ) ].

          2. Hybrid Entanglement: Sequentially apply:
             (a) Ring entanglement: CNOT between each qubit q and (q+1) mod n_qubits.
             (b) Cross-connected entanglement: CNOT between each qubit q and (q + n_qubits/2) mod n_qubits.
             (c) Star entanglement: CNOT from qubit 0 to every other qubit (q = 1, ..., n_qubits-1).

          3. Layer 2 Rotations: For each qubit q and rotation index r,
             compute the shifted permutation index as:
                 perm_index = ((q + offset) mod n_qubits) + 40 + r * n_qubits
             and apply the corresponding rotation gate (cyclic order) with angle = 1.2π * x[ P( perm_index ) ].

          4. Final Ring Entanglement: Apply another round of ring entanglement by applying CNOT gates between neighboring qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # ----- Layer 1: Encode the first 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Calculate the permutation index for the feature in layer 1
                perm_index = qubit + r * self.n_qubits  # This will range from 0 to 39
                feature_value = x[self.permutation[perm_index]]
                angle = self.scaling * feature_value
                # Apply rotation in a cyclic order: RZ, RX, RY
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ----- Hybrid Entanglement -----
        # (a) Ring Entanglement: CNOT between each qubit and its neighbor
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # (b) Cross-Connected Entanglement: CNOT between qubit and (qubit + n_qubits/2) mod n_qubits
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + self.n_qubits // 2) % self.n_qubits
            qml.CNOT(wires=[qubit, target_qubit])

        # (c) Star Entanglement: Qubit 0 acts as hub to all other qubits
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])

        # ----- Layer 2: Encode the second set of 40 features -----
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute shifted index for assignment in layer 2
                shifted_index = (qubit + self.offset) % self.n_qubits
                perm_index = shifted_index + 40 + r * self.n_qubits  # Range from 40 to 79
                feature_value = x[self.permutation[perm_index]]
                angle = self.scaling * feature_value
                # Apply rotation using the same cyclic order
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
