import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Dual-Layer Unified Encoding with Aggregated Local Entanglement feature map.

    This feature map handles 80-dimensional input data (post-PCA) by assigning each qubit an 8-feature patch.
    The patch is encoded in two successive layers. In the first layer, the first 4 features are encoded using a fixed cyclic order
    of rotations: R_x, R_y, R_z, R_x. A non-trainable phase correction gate (PhaseShift) is then applied on each qubit with a fixed
    scaling factor. In the second layer, the remaining 4 features are encoded using a different fixed order: R_y, R_z, R_x, R_y.
    After encoding, an aggregated local entanglement layer (a ring of nearest-neighbor CZ gates) is applied, followed by a
    hierarchical global entanglement layer that couples qubit clusters in a tree-like structure.

    Formula:
      |Φ(x)> = U_global U_local [ ⨂_(q=1)^(n_qubits) ( (∏_(j=5)^8 R_(v_j)(π x^(q)_j)) PhaseShift (∏_(j=1)^4 R_(u_j)(π x^(q)_j) ) ) ] |0>^(⊗n_qubits)
    where (u₁, u₂, u₃, u₄) = (R_x, R_y, R_z, R_x) and (v₁, v₂, v₃, v₄) = (R_y, R_z, R_x, R_y).
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None, phase_correction: float = 0.2) -> None:
        """Initialize the Dual-Layer Unified Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional PCA input, n_qubits should be 10.
            permutation (np.ndarray, optional): A fixed permutation array of length 8*n_qubits to reorder the input features.
                Defaults to the identity permutation if not provided.
            phase_correction (float, optional): Fixed phase correction scaling factor (the correction angle is π * phase_correction).
                Defaults to 0.2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if permutation is None:
            # Default permutation: identity mapping of 0 to 8*n_qubits - 1 (e.g., 80 features for 10 qubits)
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation
        self.phase_correction: float = phase_correction

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for Dual-Layer Unified Encoding with Aggregated Local Entanglement.

        The circuit performs the following steps:
          1. Reorder the 80-dimensional input using a fixed permutation.
          2. Split the permuted input into 10 patches (one per qubit), each containing 8 features.
          3. First encoding layer: For each qubit, encode features 0-3 using rotations in the order R_x, R_y, R_z, R_x (angles = π*x).
          4. Insert a non-trainable phase correction gate (PhaseShift) on each qubit with angle π * phase_correction.
          5. Second encoding layer: For each qubit, encode features 4-7 using rotations in the order R_y, R_z, R_x, R_y (angles = π*x).
          6. Aggregated local entanglement layer: Apply a ring of nearest-neighbor CZ gates across the qubits.
          7. Hierarchical global entanglement layer: Couple qubit clusters in a tree-like structure using CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), for example (80,) for 10 qubits.
        """
        # Step 1: Reorder the input features using the fixed permutation
        x_permuted = x[self.permutation]

        # Step 2: Split the permuted input into patches (8 features per qubit)
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Step 3: First encoding layer for each qubit using features 0-3
        # Rotation order: R_x, R_y, R_z, R_x
        first_layer_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX]
        for q in range(self.n_qubits):
            for i, rotation_gate in enumerate(first_layer_sequence):
                angle = np.pi * patches[q][i]
                rotation_gate(phi=angle, wires=[q])

        # Step 4: Apply non-trainable phase correction gate on each qubit
        for q in range(self.n_qubits):
            correction_angle = np.pi * self.phase_correction
            qml.PhaseShift(phi=correction_angle, wires=[q])

        # Step 5: Second encoding layer for each qubit using features 4-7
        # Rotation order: R_y, R_z, R_x, R_y
        second_layer_sequence = [qml.RY, qml.RZ, qml.RX, qml.RY]
        for q in range(self.n_qubits):
            for j, rotation_gate in enumerate(second_layer_sequence):
                angle = np.pi * patches[q][4 + j]
                rotation_gate(phi=angle, wires=[q])

        # Step 6: Aggregated local entanglement layer: apply a ring of nearest-neighbor CZ gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 7: Hierarchical global entanglement layer using a tree-like structure
        def apply_tree_entanglement(wires: list) -> None:
            """Recursively apply CZ gates in a tree-like structure among the given wires."""
            if len(wires) <= 1:
                return
            # Partition the wires into two halves
            mid = len(wires) // 2
            left = wires[:mid]
            right = wires[mid:]
            # Entangle the two clusters by applying CZ between their first qubits
            qml.CZ(wires=[left[0], right[0]])
            # Recursively entangle within each cluster
            apply_tree_entanglement(left)
            apply_tree_entanglement(right)

        all_wires = list(range(self.n_qubits))
        apply_tree_entanglement(all_wires)