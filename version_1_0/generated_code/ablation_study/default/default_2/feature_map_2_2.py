import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SwapPermutationEnhancedFeatureMap(BaseFeatureMap):
    """Swap-Permutation Enhanced Feature Map.

    This feature map implements a two-round encoding of an 80-dimensional input vector x on a 10-qubit system.
    In the first encoding round, each qubit q (q = 0, ..., 9) is assigned 8 features using the mapping:
        f_{q + 10 * r},  for r = 0,...,7,
    and undergoes rotations with angles π * f in a cyclic pattern [R_x, R_y, R_x, R_y, ...].
    A global entanglement layer U_{ge,1} is then applied, implementing a complete graph of CZ gates among all qubits.
    Next, a fixed swap operator U_{swap} is applied that swaps qubits in the following pairs:
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9)  (corresponding to 1↔6, 2↔7, 3↔8, 4↔9, 5↔10 in 1-indexing).
    In the second encoding round, the same 80 features are re-uploaded with a different cyclic pattern [R_z, R_y, R_z, R_y, ...].
    A final global entanglement layer U_{ge,2} (again, a complete graph of CZ gates) is applied to complete the circuit.

    Overall,
        |Φ(x)⟩ = U_{ge,2} · U_{rot,2}(x) · U_{swap} · U_{ge,1} · U_{rot,1}(x) |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Swap-Permutation Enhanced Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Define the fixed swap pairs corresponding to swapping qubits (1↔6, 2↔7, 3↔8, 4↔9, 5↔10) in 1-indexing.
        # In 0-indexing these become: (0,5), (1,6), (2,7), (3,8), (4,9)
        self.swap_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Swap-Permutation Enhanced Feature Map.

        The mapping is performed as follows:
          1. U_{rot,1}(x): For each qubit q, apply 8 rotations with angle π * f, where the feature is selected
             by f_{q+10*r} for r = 0,...,7. The rotation axis alternates as [R_x, R_y, R_x, R_y, ...].
          2. U_{ge,1}: Apply a global entangling layer using a complete graph of CZ gates.
          3. U_{swap}: Apply the fixed swap operator defined by the swap_pairs to re-map qubits.
          4. U_{rot,2}(x): Re-upload the same 80 features with a different cyclic rotation pattern
             [R_z, R_y, R_z, R_y, ...].
          5. U_{ge,2}: Apply a final global entangling layer using a complete graph of CZ gates.

        Args:
            x (np.ndarray): Input vector with 80 features, each normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # First encoding layer: U_{rot,1}(x)
        # For each qubit q, apply 8 rotations using features f_{q + 10*r} with rotation angles π * f
        # Rotation pattern: [R_x, R_y, R_x, R_y, ...]
        for q in range(self.n_qubits):
            for r in range(8):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

        # First global entanglement layer: U_{ge,1}
        # Apply CZ between every pair of qubits (complete graph entanglement)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Swap operator: U_{swap}
        # Apply the fixed swap operations to re-map qubits
        for (q1, q2) in self.swap_pairs:
            qml.SWAP(wires=[q1, q2])

        # Second encoding layer: U_{rot,2}(x)
        # Re-upload the same features with a different rotation pattern: [R_z, R_y, R_z, R_y, ...]
        for q in range(self.n_qubits):
            for r in range(8):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

        # Second global entanglement layer: U_{ge,2}
        # Apply another complete graph of CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
