import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedTwoStageUniformLadderFeatureMap(BaseFeatureMap):
    """
    Simplified Two-Stage Uniform Ladder Feature Map.

    This feature map splits an 80-dimensional normalized input into 10 blocks of 8 features each, one block per qubit.
    Each block is further divided into two stages:

      Stage 1:
        For each qubit q, apply the rotation sequence:
          RX(2π * x[q])
          RY(2π * x[q + n_qubits])
          RZ(2π * x[q + 2*n_qubits])
          RX(2π * x[q + 3*n_qubits])
        Followed by a ladder entangler implemented as a sequential chain of CNOT gates between adjacent qubits.

      Stage 2:
        For each qubit q, apply the rotation sequence:
          RY(2π * x[q + 4*n_qubits])
          RZ(2π * x[q + 5*n_qubits])
          RX(2π * x[q + 6*n_qubits])
          RY(2π * x[q + 7*n_qubits])
        Followed by a second ladder entangler. Optionally, the ladder entangler in Stage 2 can be reversed
        by setting the 'reverse_stage2' hyperparameter to True.

    The overall unitary applied is given by:

      U(x) = U_E^(2)[⊗_q U_R2^(q)(x)] · U_E^(1)[⊗_q U_R1^(q)(x)]

    where U_E^(k) (k = 1,2) is implemented as a chain of CNOT gates connecting adjacent qubits.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        reverse_stage2 (bool, optional): If True, use a reversed ladder entangler in Stage 2. Default is False.
    """

    def __init__(self, n_qubits: int, reverse_stage2: bool = False) -> None:
        """Initialize the Simplified Two-Stage Uniform Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            reverse_stage2 (bool, optional): Flag to use a reversed ladder entangler in Stage 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reverse_stage2: bool = reverse_stage2

    def feature_map(self, x: np.ndarray) -> None:
        """Apply the quantum feature map to the input data x.

        The input x must be an 80-dimensional numpy array, with features organized as follows:
          Stage 1 (first 4 * n_qubits features):
            - RX angle: indices 0 to n_qubits - 1
            - RY angle: indices n_qubits to 2*n_qubits - 1
            - RZ angle: indices 2*n_qubits to 3*n_qubits - 1
            - RX angle: indices 3*n_qubits to 4*n_qubits - 1
          Stage 2 (remaining 4 * n_qubits features):
            - RY angle: indices 4*n_qubits to 5*n_qubits - 1
            - RZ angle: indices 5*n_qubits to 6*n_qubits - 1
            - RX angle: indices 6*n_qubits to 7*n_qubits - 1
            - RY angle: indices 7*n_qubits to 8*n_qubits - 1

        Raises:
            ValueError: If the input array does not have 8*n_qubits features.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # --------------------- Stage 1 ---------------------
        # For each qubit, apply the following rotations:
        # RX(2π * x[q]), RY(2π * x[q + n_qubits]), RZ(2π * x[q + 2*n_qubits]), RX(2π * x[q + 3*n_qubits])
        for q in range(self.n_qubits):
            angle_rx1 = 2 * np.pi * x[q]
            angle_ry  = 2 * np.pi * x[q + self.n_qubits]
            angle_rz  = 2 * np.pi * x[q + 2 * self.n_qubits]
            angle_rx2 = 2 * np.pi * x[q + 3 * self.n_qubits]

            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])

        # Ladder entangler after Stage 1: standard sequential CNOT chain
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # --------------------- Stage 2 ---------------------
        # For each qubit, apply the following rotations:
        # RY(2π * x[q + 4*n_qubits]), RZ(2π * x[q + 5*n_qubits]), RX(2π * x[q + 6*n_qubits]), RY(2π * x[q + 7*n_qubits])
        for q in range(self.n_qubits):
            angle_ry1 = 2 * np.pi * x[q + 4 * self.n_qubits]
            angle_rz  = 2 * np.pi * x[q + 5 * self.n_qubits]
            angle_rx  = 2 * np.pi * x[q + 6 * self.n_qubits]
            angle_ry2 = 2 * np.pi * x[q + 7 * self.n_qubits]

            qml.RY(phi=angle_ry1, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx, wires=[q])
            qml.RY(phi=angle_ry2, wires=[q])

        # Ladder entangler after Stage 2
        if self.reverse_stage2:
            # Reversed ladder: apply CNOT from higher index to lower index
            for q in range(self.n_qubits - 1, 0, -1):
                qml.CNOT(wires=[q, q - 1])
        else:
            # Standard ladder: sequential CNOT chain
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
