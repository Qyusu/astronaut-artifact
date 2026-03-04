import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# This feature map implements the Overlapping Block-Rotation with Dual-Layer Entanglement design.
# It partitions an 80-dimensional input into overlapping groups for each qubit, applies sequential R_z and R_y rotations
# whose angles are fixed linear functions of the corresponding input features, and then applies two layers of entanglement:
# first, a cyclic ring entanglement across neighboring qubits via CNOT gates, and second, a star entanglement
# where a central qubit (qubit 0) is entangled with all others.


class SeedFeatureMap(BaseFeatureMap):
    """
    Overlapping Block-Rotation with Dual-Layer Entanglement Feature Map.

    This feature map processes an 80-dimensional input vector by partitioning it into n_qubits overlapping groups.
    For each qubit i, a primary block of features (of length 8 when n_qubits=10) is augmented with additional features
    from adjacent groups (2 extra features from the left for i>0 and 2 extra features from the right for i<n_qubits-1).
    On each qubit, a sequence of R_z and R_y rotations is applied with rotation angles given by fixed scaling
    (using constants alpha and beta) of the corresponding feature values. After the local rotations, a cyclic ring
    entanglement layer (via CNOT gates linking each qubit to its neighbor) is applied followed by a star entanglement
    layer that entangles qubit 0 with all the other qubits.

    The overall circuit is described by the formula:

        |Φ(x)⟩ = U_star · U_ring · ( ⨂_{i=1}^{n_qubits} [∏_{j ∈ G_i} R_z(α · x_j) R_y(β · x_j)] ) |0⟩^(⊗n_qubits),

    where G_i denotes the overlapping feature group for qubit i.
    """

    def __init__(self, n_qubits: int, alpha: float = np.pi, beta: float = np.pi/2) -> None:
        """
        Initialize the Overlapping Block-Rotation with Dual-Layer Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. (For an 80-dimensional input, n_qubits is expected to be 10.)
            alpha (float): Scaling constant for the R_z rotations. Default is pi.
            beta (float): Scaling constant for the R_y rotations. Default is pi/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Overlapping Block-Rotation with Dual-Layer Entanglement feature map.

        The 80-dimensional input is partitioned into overlapping groups. For each qubit i, a primary block of features
        of length (primary_length) is selected and augmented with extra features: two additional features from the previous block
        (if available) and two from the next block (if available). On each qubit, the circuit applies a series of R_z and R_y
        rotations with angles given by alpha*x[j] and beta*x[j] for each feature x[j] in the selected group.
        Finally, a cyclic ring entanglement layer (using CNOT gates between neighboring qubits) and a star entanglement layer
        (entangling qubit 0 with all others) are applied.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80
        # Determine the primary block length per qubit. For example, with 10 qubits, primary_length will be 8.
        primary_length: int = n_features // self.n_qubits

        # Local rotations with overlapping groups
        for i in range(self.n_qubits):
            base_index: int = i * primary_length
            
            # Determine the overlapping group G_i for qubit i
            if i == 0:
                # For the first qubit, no preceding block is available; extend into the next block
                low_index: int = base_index
                high_index: int = min(base_index + primary_length + 2, n_features)
            elif i == self.n_qubits - 1:
                # For the last qubit, extend only into the previous block
                low_index: int = max(base_index - 2, 0)
                high_index: int = base_index + primary_length
            else:
                # For middle qubits, extend into both previous and next blocks
                low_index: int = max(base_index - 2, 0)
                high_index: int = min(base_index + primary_length + 2, n_features)
            
            # Apply R_z and R_y rotations for each feature in the overlapping group
            for j in range(low_index, high_index):
                # First apply R_z rotation with scaled angle
                qml.RZ(phi=self.alpha * float(x[j]), wires=i)
                # Then apply R_y rotation with scaled angle
                qml.RY(phi=self.beta * float(x[j]), wires=i)

        # Apply cyclic ring entanglement: connect each qubit with its immediate neighbor (with a wrap-around)
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])

        # Apply star entanglement: use qubit 0 as the central qubit and entangle it with all other qubits
        for i in range(1, self.n_qubits):
            qml.CNOT(wires=[0, i])
