import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GlobalUniformOffsetTwoStageLadderFeatureMap(BaseFeatureMap):
    """
    Global Uniform Offset Two-Stage Ladder Feature Map.

    In this feature map, an 80-dimensional PCA-reduced input is evenly allocated across the qubits,
    meaning each of the n_qubits (expected to be 10 for an 80-dimensional input) processes 8 features,
    divided equally into two stages of 4 features each. Unlike other designs that add an offset to only one stage,
    here every rotation in both Stage 1 and Stage 2 is perturbed by adding a uniform constant offset δ to the base angle.

    Stage 1:
        For each qubit q:
            Apply the rotation sequence:
                RX(2π * x[q] + δ),
                RY(2π * x[q+n_qubits] + δ),
                RZ(2π * x[q+2*n_qubits] + δ),
                RX(2π * x[q+3*n_qubits] + δ).
        Then apply a ladder entangler by connecting qubits sequentially with CNOT gates.

    Stage 2:
        For each qubit q:
            Apply the rotation sequence:
                RY(2π * x[q+4*n_qubits] + δ),
                RX(2π * x[q+5*n_qubits] + δ),
                RZ(2π * x[q+6*n_qubits] + δ),
                RY(2π * x[q+7*n_qubits] + δ).
        Followed by another ladder entangler using sequential CNOT gates.

    The overall circuit encodes the input data linearly and non-trainably while the global uniform offset helps break symmetry
    and can potentially enrich the quantum feature space for improved QSVM classification.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10.
        delta (float, optional): The global uniform offset added to each rotation angle. Default is 0.02 radians.
    """

    def __init__(self, n_qubits: int, delta: float = 0.02) -> None:
        """Initialize the Global Uniform Offset Two-Stage Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10.
            delta (float, optional): The constant offset added to each rotation angle. Default is 0.02 radians.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Global Uniform Offset Two-Stage Ladder Feature Map.

        The input x is an 80-dimensional array partitioned evenly among qubits so that each qubit processes 8 features:
            
            Stage 1 features for qubit q:
                x[q], x[q + n_qubits], x[q + 2*n_qubits], x[q + 3*n_qubits]
            Stage 2 features for qubit q:
                x[q + 4*n_qubits], x[q + 5*n_qubits], x[q + 6*n_qubits], x[q + 7*n_qubits]

        For both stages, the base rotation angles (2π times the normalized input) are uniformly perturbed by adding δ.
        After each stage, a ladder entangler is applied by sequentially connecting adjacent qubits with CNOT gates.

        Args:
            x (np.ndarray): Input data as an 80-dimensional array.

        Raises:
            ValueError: if the input data does not have the expected number of features.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ----------- Stage 1: Rotation Sequence with Global Offset -----------
        for q in range(self.n_qubits):
            # Calculate rotation angles with a global offset for Stage 1
            angle_rx1: float = 2 * np.pi * x[q] + self.delta
            angle_ry:  float = 2 * np.pi * x[q + self.n_qubits] + self.delta
            angle_rz:  float = 2 * np.pi * x[q + 2 * self.n_qubits] + self.delta
            angle_rx2: float = 2 * np.pi * x[q + 3 * self.n_qubits] + self.delta

            # Apply the rotation sequence for Stage 1: RX, RY, RZ, RX
            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])

        # Apply the ladder entangler after Stage 1 using sequential CNOT gates
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # ----------- Stage 2: Rotation Sequence with Global Offset -----------
        for q in range(self.n_qubits):
            # Calculate rotation angles with a global offset for Stage 2
            angle_ry_stage2: float = 2 * np.pi * x[q + 4 * self.n_qubits] + self.delta
            angle_rx_stage2: float = 2 * np.pi * x[q + 5 * self.n_qubits] + self.delta
            angle_rz_stage2: float = 2 * np.pi * x[q + 6 * self.n_qubits] + self.delta
            angle_ry2_stage2: float = 2 * np.pi * x[q + 7 * self.n_qubits] + self.delta

            # Apply the rotation sequence for Stage 2: RY, RX, RZ, RY
            qml.RY(phi=angle_ry_stage2, wires=[q])
            qml.RX(phi=angle_rx_stage2, wires=[q])
            qml.RZ(phi=angle_rz_stage2, wires=[q])
            qml.RY(phi=angle_ry2_stage2, wires=[q])

        # Apply the ladder entangler after Stage 2 using sequential CNOT gates
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
