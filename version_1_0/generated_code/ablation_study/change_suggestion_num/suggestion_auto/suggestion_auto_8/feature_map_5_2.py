import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class IntegratedSingleLayerFeatureMap(BaseFeatureMap):
    """Integrated Single-Layer Feature Map with Intermediate Entanglement.

    In this feature map, the complete 80-dimensional feature vector is encoded in a single quantum circuit. 
    For each qubit in a Q-qubit system, two groups of 4 rotations are applied sequentially. 

    Group 1 (first 4 rotations):
      For each qubit q, the rotation angles are computed as:
          θ^(1)_(q, r) = π · x[q + r·Q]   for r = 0,1,2,3
      The rotations are performed in a cyclic order:
          Rz if r mod 3 == 0, Rx if r mod 3 == 1, and Ry if r mod 3 == 2.
      These rotations encode the first 40 features using a modulo assignment.

    An intermediate entanglement layer is then applied using a ring of CNOT gates connecting each qubit to its neighbor.

    Group 2 (next 4 rotations with offset):
      For each qubit q, an offset O = floor(Q/2) is used to shift feature assignment and the rotation angles are computed as:
          θ^(2)_(q, r) = π · x[((q + O) mod Q) + 40 + r·Q]   for r = 0,1,2,3
      The same cyclic ordering of rotations (Rz, Rx, Ry) is used. 

    Finally, a second entanglement layer (a ring of CNOT gates) is applied to further mix the encoded information.

    Overall, the unitary is given by:
      U(x) = U_ent^(final) [ ⊗_(q=0)^(Q-1) ( U_q^(2)(x) · U_ent^(mid) · U_q^(1)(x) ) ],
    where U_ent^(mid) and U_ent^(final) are the intermediate and final entanglement layers respectively.

    The kernel is defined as K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2.
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Integrated Single-Layer Feature Map with Intermediate Entanglement.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            total_features (int, optional): Total number of features. Defaults to 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # This feature map is designed for an 80-dimensional feature vector
        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Each group encodes 40 features equally among the qubits
        if (40 % n_qubits) != 0:
            raise ValueError("40 features must be evenly divisible by the number of qubits.")

        # Number of rotations (per group) per qubit
        self.n_rotations_group: int = 40 // n_qubits  # For 10 qubits, this is 4 rotations per group

        # Offset for the second group (O = floor(n_qubits/2))
        self.offset: int = n_qubits // 2

        # Scaling factor for rotation angles (using standard π scaling)
        self.scaling: float = np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the integrated quantum circuit for encoding an 80-dimensional input vector.

        The circuit applies:
          1. Group 1 rotations: For each qubit, apply 4 rotations using features x[0:40] with a modulo rule.
          2. Intermediate entanglement: A ring of CNOT gates connecting neighboring qubits.
          3. Group 2 rotations: For each qubit, apply 4 rotations using features x[40:80] with an offset assignment.
          4. Final entanglement: Another ring of CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Validate input feature vector length
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # ------------------------------------
        # Group 1: Encode the first 40 features
        # ------------------------------------
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations_group):
                # Feature index: q + r·n_qubits (0-indexed)
                feature_index: int = qubit + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]

                # Apply rotation in cyclic order: RZ if (r mod 3 == 0), RX if (r mod 3 == 1), RY if (r mod 3 == 2)
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ------------------------------------
        # Intermediate Entanglement: Ring of CNOT gates
        # ------------------------------------
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ------------------------------------
        # Group 2: Encode the remaining 40 features with offset
        # ------------------------------------
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations_group):
                # Compute shifted index for feature assignment:
                # For 1-indexing: x[((q+O) mod Q)+1+40+r·Q]
                # For 0-indexing: x[((q+O) mod Q) + 40 + r·n_qubits]
                shifted_index: int = (qubit + self.offset) % self.n_qubits
                feature_index: int = shifted_index + 40 + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]

                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ------------------------------------
        # Final Entanglement: Ring of CNOT gates
        # ------------------------------------
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
