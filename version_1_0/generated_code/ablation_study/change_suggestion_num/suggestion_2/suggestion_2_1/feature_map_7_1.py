import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CalibratedDualOffsetTwoStageLadderFeatureMap(BaseFeatureMap):
    """
    Calibrated Dual-Offset Two-Stage Ladder Feature Map.

    This feature map partitions an 80-dimensional input into 10 qubits, each receiving 8 features split equally into two stages.

    Stage 1:
      For each qubit q (0-indexed), apply the rotation sequence:
        RX(2π*x[q] + δ₁^(q)), RY(2π*x[q+10] + δ₁^(q)), RZ(2π*x[q+20] + δ₁^(q)), RX(2π*x[q+30] + δ₁^(q))
      where the qubit-specific offset is defined as: δ₁^(q) = 0.1 + 0.01 * q.

    Stage 2:
      For each qubit q, apply the rotation sequence:
        RY(2π*x[q+40] + δ₂^(q)), RX(2π*x[q+50] + δ₂^(q)), RZ(2π*x[q+60] + δ₂^(q)), RY(2π*x[q+70] + δ₂^(q))
      where the qubit-specific offset is defined as: δ₂^(q) = 0.05 + 0.005 * q.

    After each stage, a ladder entangler is applied via sequential CNOT gates connecting adjacent qubits (from qubit 0 to 1 up to qubit 8 to 9).

    The overall kernel is built as the squared inner product between output states of this circuit for different inputs.

    Note: The expected input dimension is 80 (8 * 10) for n_qubits = 10.
    
    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Calibrated Dual-Offset Two-Stage Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Calibrated Dual-Offset Two-Stage Ladder Feature Map.

        The 80-dimensional input x is partitioned as follows:
          - For each qubit q (0-indexed):
            Stage 1 features: x[q], x[q + n_qubits], x[q + 2*n_qubits], x[q + 3*n_qubits]
            Stage 2 features: x[q + 4*n_qubits], x[q + 5*n_qubits], x[q + 6*n_qubits], x[q + 7*n_qubits]

        Stage 1:
          Apply rotations in the order: RX, RY, RZ, RX with angles computed as:
            2π * (feature) + δ₁^(q), where δ₁^(q) = 0.1 + 0.01 * q.
          Followed by a ladder entangler (sequential CNOTs connecting adjacent qubits).

        Stage 2:
          Apply rotations in the order: RY, RX, RZ, RY with angles computed as:
            2π * (feature) + δ₂^(q), where δ₂^(q) = 0.05 + 0.005 * q.
          Followed by another ladder entangler (sequential CNOTs).

        Args:
            x (np.ndarray): Input data of shape (8*n_qubits,), expected to be 80-dimensional for n_qubits = 10.

        Raises:
            ValueError: If the input dimension does not match 8 * n_qubits.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ----------- Stage 1: Calibrated rotations with offset δ₁^(q) -----------
        for q in range(self.n_qubits):
            # Calculate the offset for Stage 1 for qubit q (0-indexed)
            offset1: float = 0.1 + 0.01 * q

            # Compute rotation angles for Stage 1 with calibration
            angle_rx1: float = 2 * np.pi * x[q] + offset1
            angle_ry1: float = 2 * np.pi * x[q + self.n_qubits] + offset1
            angle_rz1: float = 2 * np.pi * x[q + 2 * self.n_qubits] + offset1
            angle_rx2: float = 2 * np.pi * x[q + 3 * self.n_qubits] + offset1

            # Apply Stage 1 rotations: RX, RY, RZ, RX
            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry1, wires=[q])
            qml.RZ(phi=angle_rz1, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])

        # Ladder entangler after Stage 1: sequential CNOT gates
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # ----------- Stage 2: Calibrated rotations with offset δ₂^(q) -----------
        for q in range(self.n_qubits):
            # Calculate the offset for Stage 2 for qubit q (0-indexed)
            offset2: float = 0.05 + 0.005 * q

            # Compute rotation angles for Stage 2 with calibration
            angle_ry2: float = 2 * np.pi * x[q + 4 * self.n_qubits] + offset2
            angle_rx3: float = 2 * np.pi * x[q + 5 * self.n_qubits] + offset2
            angle_rz2: float = 2 * np.pi * x[q + 6 * self.n_qubits] + offset2
            angle_ry3: float = 2 * np.pi * x[q + 7 * self.n_qubits] + offset2

            # Apply Stage 2 rotations: RY, RX, RZ, RY
            qml.RY(phi=angle_ry2, wires=[q])
            qml.RX(phi=angle_rx3, wires=[q])
            qml.RZ(phi=angle_rz2, wires=[q])
            qml.RY(phi=angle_ry3, wires=[q])

        # Ladder entangler after Stage 2: sequential CNOT gates
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
