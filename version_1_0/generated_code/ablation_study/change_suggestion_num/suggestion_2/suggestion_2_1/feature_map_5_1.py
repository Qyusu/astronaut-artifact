import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ReversedLadderTwoStageFeatureMapWithPerQubitRotationPermutations(BaseFeatureMap):
    """
    Reversed Ladder Two-Stage Feature Map with Per-Qubit Rotation Permutations.

    This feature map partitions an 80-dimensional input into 10 blocks (assuming 10 qubits), each with 8 features split into 2 stages of 4 features each.

    Stage 1:
      For qubit q, the rotation sequence is:
        RX(2π * x[q])
        RY(2π * x[q + n_qubits])
        RZ(2π * x[q + 2*n_qubits])
        RX(2π * x[q + 3*n_qubits])
      Then, a standard (ascending) ladder entangler is applied using sequential CNOT gates between adjacent qubits.

    Stage 2:
      For qubit q, a base rotation sequence of (RY, RZ, RX, RY) is cyclically permuted by an offset given by (q mod 4).
      The corresponding rotations are applied with angles:
        2π * x[q + 4*n_qubits]
        2π * x[q + 5*n_qubits]
        2π * x[q + 6*n_qubits]
        2π * x[q + 7*n_qubits]
      Finally, a reversed ladder entangler is applied using CNOT gates in descending order among the qubits.

    The overall encoding unitary is given by:
      U(x) = U_E^(2)(⊗_q U_R2^(q)(x)) · U_E^(1)(⊗_q U_R1^(q)(x))
    where U_E^(1) is a standard ladder and U_E^(2) is a reversed ladder entangler.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Reversed Ladder Two-Stage Feature Map with Per-Qubit Rotation Permutations.

        Args:
            n_qubits (int): Number of qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The input x must be an 80-dimensional numpy array (8 * n_qubits features).
        The features are mapped as follows:
          Stage 1 (features indices 0 to 4*n_qubits - 1):
            RX:  index q
            RY:  index q + n_qubits
            RZ:  index q + 2*n_qubits
            RX:  index q + 3*n_qubits
          Stage 2 (features indices 4*n_qubits to 8*n_qubits - 1):
            The base rotation order is (RY, RZ, RX, RY), which is cyclically permuted based on (q mod 4).
            Rotations are applied with angles from indices:
              4*n_qubits, 5*n_qubits, 6*n_qubits, and 7*n_qubits respectively.

        Raises:
            ValueError: If the input x does not contain 8*n_qubits features.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # --------------------- Stage 1 ---------------------
        # Apply per-qubit fixed rotation sequence: RX, RY, RZ, RX
        for q in range(self.n_qubits):
            angle_rx1 = 2 * np.pi * x[q]
            angle_ry  = 2 * np.pi * x[q + self.n_qubits]
            angle_rz  = 2 * np.pi * x[q + 2 * self.n_qubits]
            angle_rx2 = 2 * np.pi * x[q + 3 * self.n_qubits]

            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])

        # Standard ladder entangler (ascending order): CNOT chain from qubit 0 to qubit n_qubits-1
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # --------------------- Stage 2 ---------------------
        # Define the base rotation operators in order
        base_rotations = [qml.RY, qml.RZ, qml.RX, qml.RY]

        # For each qubit, apply the permuted rotation sequence with feature extraction
        for q in range(self.n_qubits):
            # Determine cyclic permutation offset based on (q mod 4)
            offset = q % 4
            # Permute the base rotations: a cyclic permutation
            permuted_rotations = base_rotations[offset:] + base_rotations[:offset]

            # Compute rotation angles for stage 2
            angle1 = 2 * np.pi * x[q + 4 * self.n_qubits]
            angle2 = 2 * np.pi * x[q + 5 * self.n_qubits]
            angle3 = 2 * np.pi * x[q + 6 * self.n_qubits]
            angle4 = 2 * np.pi * x[q + 7 * self.n_qubits]

            # Apply the rotations according to the permuted order
            permuted_rotations[0](phi=angle1, wires=[q])
            permuted_rotations[1](phi=angle2, wires=[q])
            permuted_rotations[2](phi=angle3, wires=[q])
            permuted_rotations[3](phi=angle4, wires=[q])

        # Reversed ladder entangler (descending order): CNOT chain from qubit n_qubits-1 down to 1
        for q in range(self.n_qubits - 1, 0, -1):
            qml.CNOT(wires=[q, q - 1])
