import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DuoSequenceUniformTwoStageFeatureMap(BaseFeatureMap):
    """
    Duo-Sequence Uniform Two-Stage Feature Map.

    This feature map partitions an 80-dimensional input so that each qubit (typically 10 qubits) receives 8 features,
    divided into two stages of 4 features each.

    Stage 1 (Uniform Sequence):
      For each qubit q (0-indexed), the following rotation sequence is applied:
        RX(2π*x[q]), RY(2π*x[q+10]), RZ(2π*x[q+20]), RX(2π*x[q+30])

    Stage 2 (Alternative Uniform Sequence):
      For each qubit q, the following rotation sequence is applied:
        RY(2π*x[q+40]), RX(2π*x[q+50]), RZ(2π*x[q+60]), RY(2π*x[q+70])

    After each stage, a ladder entangler is applied using sequential CNOT gates connecting adjacent qubits.

    The overall kernel is defined as the squared inner product between output states of this circuit for different inputs.

    Note: The expected input dimension is 8*n_qubits (80 for n_qubits = 10).
    
    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Duo-Sequence Uniform Two-Stage Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Duo-Sequence Uniform Two-Stage Feature Map.

        The 80-dimensional input x is partitioned as follows:
          - For each qubit q (0-indexed):
            Stage 1 features: x[q], x[q+n_qubits], x[q+2*n_qubits], x[q+3*n_qubits]
            Stage 2 features: x[q+4*n_qubits], x[q+5*n_qubits], x[q+6*n_qubits], x[q+7*n_qubits]

        Stage 1:
          Apply rotations in the order: RX, RY, RZ, RX with angles 2π times the corresponding feature values.
          Followed by a ladder entangler built with sequential CNOT gates connecting adjacent qubits.

        Stage 2:
          Apply rotations in the order: RY, RX, RZ, RY with angles 2π times the corresponding feature values.
          Followed by a second ladder entangler using sequential CNOT gates.

        Args:
            x (np.ndarray): Input data of shape (8*n_qubits,), expected to be 80-dimensional for n_qubits=10.

        Raises:
            ValueError: If the input dimension does not match 8*n_qubits.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ----------- Stage 1 -----------
        for q in range(self.n_qubits):
            # Calculate rotation angles for Stage 1
            angle_rx1 = 2 * np.pi * x[q]
            angle_ry1 = 2 * np.pi * x[q + self.n_qubits]
            angle_rz1 = 2 * np.pi * x[q + 2 * self.n_qubits]
            angle_rx2 = 2 * np.pi * x[q + 3 * self.n_qubits]

            # Apply Stage 1 rotations: RX, RY, RZ, RX
            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry1, wires=[q])
            qml.RZ(phi=angle_rz1, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])

        # Ladder entangler after Stage 1: Sequential CNOTs
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # ----------- Stage 2 -----------
        for q in range(self.n_qubits):
            # Calculate rotation angles for Stage 2
            angle_ry2 = 2 * np.pi * x[q + 4 * self.n_qubits]
            angle_rx3 = 2 * np.pi * x[q + 5 * self.n_qubits]
            angle_rz2 = 2 * np.pi * x[q + 6 * self.n_qubits]
            angle_ry3 = 2 * np.pi * x[q + 7 * self.n_qubits]

            # Apply Stage 2 rotations: RY, RX, RZ, RY
            qml.RY(phi=angle_ry2, wires=[q])
            qml.RX(phi=angle_rx3, wires=[q])
            qml.RZ(phi=angle_rz2, wires=[q])
            qml.RY(phi=angle_ry3, wires=[q])

        # Ladder entangler after Stage 2: Sequential CNOTs
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
