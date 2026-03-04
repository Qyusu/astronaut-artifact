import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class InterleavedPauliEncodingGlobalEntanglement(BaseFeatureMap):
    """Interleaved Pauli Encoding with Global Entanglement feature map.

    This feature map partitions the normalized 80-dimensional input into four subsets of 20 features each.
    Instead of a one-to-one mapping, it interleaves features across the quantum register.
    For each subset l (l = 1, 2, 3, 4), it applies a rotation on a qubit with an angle equal to π times the corresponding
    feature value. The feature is chosen using the cyclic mapping rule:
      x_{((q-1) mod 20) + 1 + 20(l-1)}
    where q is interpreted in a cyclic manner over the available qubits. The rotation axis for each gate is cyclically
    chosen from {RX, RY, RZ}. After these rotations, a global entangling layer is applied using a complete graph of
    controlled-Z (CZ) gates across all qubits to uniformly mix the qubit states.

    Formula:
      |Φ(x)⟩ = U_global [ ⊗₍q=1₎ⁿ ( ∏₍l=1₎⁴ R_{axis(l,q)} (π × x_{((q-1) mod 20) + 1 + 20(l-1)}) ) ] |0⟩^(⊗n)
    where the rotation axis is chosen cyclically from {RX, RY, RZ}.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Interleaved Pauli Encoding with Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit corresponding to the feature map.

        The 80-dimensional input is partitioned into four subsets of 20 features each.
        For each subset l (l = 1, 2, 3, 4) and for each feature index j (j = 0 to 19), the corresponding feature
        is assigned to a qubit using a cyclic mapping rule: the target qubit is chosen as j mod n_qubits.
        The rotation applied has an angle equal to π * x[index] and the rotation axis is cyclically chosen from
        {RX, RY, RZ} based on the global order of the rotation. After performing all rotations, a global
        entangling layer is applied using a complete graph of CZ gates over all qubit pairs.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Define the rotation gates cycle
        rotation_gates = [qml.RX, qml.RY, qml.RZ]

        # There are 4 subsets, each with 20 features
        num_subsets = 4
        subset_size = 20

        # Iterate over each subset l (0-indexed corresponds to l+1 in the formula)
        for l in range(num_subsets):
            # For each feature index j in the current subset
            for j in range(subset_size):
                # Compute the overall feature index (0-indexed)
                feature_index = j + subset_size * l
                
                # Determine the target qubit using a cyclic assignment
                wire = (j) % self.n_qubits
                
                # Determine the rotation gate from the cyclic list
                # Global ordering: overall index = j + subset_size * l
                rotation_gate = rotation_gates[(j + subset_size * l) % len(rotation_gates)]
                
                # Compute rotation angle
                angle = np.pi * x[feature_index]
                
                # Apply the rotation gate with the computed angle on the selected wire
                rotation_gate(phi=angle, wires=[wire])

        # Apply a global entangling layer using a complete graph of CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
