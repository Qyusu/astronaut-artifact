import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformStage2OffsetTwoStageLadderFeatureMap(BaseFeatureMap):
    """
    Uniform Stage-2 Offset Two-Stage Ladder Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced MNIST input among 10 qubits, with each qubit
    receiving 8 features (divided into two stages of 4 features each). 

    Stage 1:
      For each qubit q (0-indexed), apply the rotation sequence:
        RX(2π * x[q]), RY(2π * x[q+10]), RZ(2π * x[q+20]), RX(2π * x[q+30]).
      Then apply a ladder entangler using a sequential chain of CNOT gates connecting qubits 0→1, 1→2, …, 8→9.

    Stage 2:
      For each qubit q, apply the rotation sequence:
        RY(2π * x[q+40] + δ), RX(2π * x[q+50] + δ), RZ(2π * x[q+60] + δ), RY(2π * x[q+70] + δ),
      where δ is a small constant uniform offset (default δ = 0.03 radians) applied to every rotation angle.
      Follow this stage with another ladder entangler sequentially linking adjacent qubits.

    The overall circuit encodes the input data in a non-trainable, linear fashion and bolsters local correlations
    via ladder entanglers after each stage.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        delta (float, optional): Uniform offset added to every rotation angle in Stage 2. Default is 0.03 radians.
    """

    def __init__(self, n_qubits: int, delta: float = 0.03) -> None:
        """Initialize the Uniform Stage-2 Offset Two-Stage Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            delta (float, optional): Uniform offset for Stage 2 rotations. Default is 0.03 radians.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Stage-2 Offset Two-Stage Ladder Feature Map.

        The input array x is expected to be 80-dimensional and partitioned into two sets of features per qubit:
            - Stage 1 features for qubit q: x[q], x[q+10], x[q+20], x[q+30]
            - Stage 2 features for qubit q: x[q+40], x[q+50], x[q+60], x[q+70]

        Stage 1:
            Apply the rotation sequence: RX, RY, RZ, RX with angles 2π * feature value.
            Then, apply a ladder entangler using sequential CNOT gates connecting adjacent qubits.

        Stage 2:
            Apply the rotation sequence: RY, RX, RZ, RY where each rotation angle is computed as 2π * feature value plus a uniform offset δ.
            Finally, apply another ladder entangler with sequential CNOT gates.

        Args:
            x (np.ndarray): Input data as an 80-dimensional array.

        Raises:
            ValueError: If the input data does not contain the expected number of features.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ----------- Stage 1: Fixed rotation sequence -----------
        for q in range(self.n_qubits):
            # Compute rotation angles for Stage 1
            angle_rx_1: float = 2 * np.pi * x[q]
            angle_ry: float   = 2 * np.pi * x[q + self.n_qubits]
            angle_rz: float   = 2 * np.pi * x[q + 2 * self.n_qubits]
            angle_rx_2: float = 2 * np.pi * x[q + 3 * self.n_qubits]

            # Apply rotation sequence: RX, RY, RZ, RX
            qml.RX(phi=angle_rx_1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx_2, wires=[q])

        # Ladder entangler after Stage 1: sequentially connect adjacent qubits with CNOT gates
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # ----------- Stage 2: Rotation sequence with uniform offset -----------
        for q in range(self.n_qubits):
            # Compute rotation angles for Stage 2 with an added uniform offset delta
            angle_ry: float = 2 * np.pi * x[q + 4 * self.n_qubits] + self.delta
            angle_rx: float = 2 * np.pi * x[q + 5 * self.n_qubits] + self.delta
            angle_rz: float = 2 * np.pi * x[q + 6 * self.n_qubits] + self.delta
            angle_ry_2: float = 2 * np.pi * x[q + 7 * self.n_qubits] + self.delta

            # Apply rotation sequence: RY, RX, RZ, RY with uniform offset
            qml.RY(phi=angle_ry, wires=[q])
            qml.RX(phi=angle_rx, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RY(phi=angle_ry_2, wires=[q])

        # Ladder entangler after Stage 2: sequentially connect adjacent qubits with CNOT gates
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
