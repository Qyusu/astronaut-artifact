import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FixedBlockRotationPermutationEnhancementFeatureMap(BaseFeatureMap):
    """
    Fixed Block Rotation with Shallow Double Repeated Ring Entanglement (+ Permutation Enhancement) Feature Map.

    This feature map encodes an 80-dimensional input vector by partitioning it into groups, each assigned to a qubit.
    For a 10-qubit implementation, the 80 input features are divided into 10 groups of 8 features. For each qubit,
    the assigned 8 features are encoded via alternating RZ and RY rotations, using an angle equal to π times the
    normalized feature value:

        angle = π * x_feature

    After the local rotation layer, a cyclic ring entanglement layer is applied using CNOT gates arranged in a ring
    topology (where each qubit i is connected to qubit (i+1 mod n_qubits)). Then, a fixed permutation operator is
    applied to reorder the qubits in a predetermined manner. In this implementation, we realize the permutation
    by reversing the order of the qubits via SWAP operations. Finally, a second ring entanglement layer is applied,
    resulting in enhanced global correlations between qubits.

    Overall, the operation is given by:

         |Φ(x)⟩ = U_ring · U_perm · U_ring · ( ⊗_{i=1}^{n_qubits} ∏_{j=1}^{group_size} [R_z(π · x_{ij}) R_y(π · x_{ij})] ) |0⟩^{⊗ n_qubits}

    where group_size = 80 / n_qubits. Although the design can be generalized, it is intended to be executed on a
    10-qubit simulator (i.e., 10 groups of 8 features each).
    """

    def __init__(self, n_qubits: int, angle_multiplier: float = np.pi) -> None:
        """Initialize the Fixed Block Rotation with Permutation Enhancement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, a typical value is 10.
            angle_multiplier (float, optional): The constant multiplier for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.angle_multiplier: float = angle_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Fixed Block Rotation with Permutation Enhancement feature map.

        The 80-dimensional input vector is partitioned into groups, each mapped to a corresponding qubit. For each
        feature in the group, the rotation angle is computed as:

            angle = angle_multiplier * x_feature

        Local encoding is completed by applying RZ and RY rotations alternately per feature on the corresponding qubit.
        After the local rotations, a first cyclic ring entanglement layer is applied by performing CNOT gates in a closed loop.
        A fixed permutation operator, implemented here as a reversal of the qubit ordering via SWAP gates, is then
        applied. Finally, a second cyclic ring entanglement layer is used to further mix the qubits.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Ensure that the 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        group_size: int = 80 // self.n_qubits

        # Local feature encoding: apply alternating RZ and RY rotations for each assigned feature
        for qubit in range(self.n_qubits):
            for j in range(group_size):
                feature_index = qubit * group_size + j
                angle = self.angle_multiplier * x[feature_index]
                # Apply RZ rotation with angle = π * feature value
                qml.RZ(phi=angle, wires=[qubit])
                # Apply RY rotation with angle = π * feature value
                qml.RY(phi=angle, wires=[qubit])

        # First cyclic ring entanglement layer: apply CNOT between each qubit and its neighbor (closed ring)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # Permutation enhancement: apply a fixed permutation operator U_perm.
        # Here, we implement U_perm as a reversal of the qubit ordering using SWAP gates.
        for i in range(self.n_qubits // 2):
            j = self.n_qubits - 1 - i
            qml.SWAP(wires=[i, j])

        # Second cyclic ring entanglement layer: apply CNOT in a ring topology again
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
