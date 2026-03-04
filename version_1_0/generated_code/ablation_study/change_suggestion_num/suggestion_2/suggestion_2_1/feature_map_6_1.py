import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MildShiftUniformTwoStageLadderFeatureMap(BaseFeatureMap):
    """
    Mild Shift Uniform Two-Stage Ladder Feature Map.

    This feature map encodes an 80-dimensional input into a quantum circuit on n_qubits qubits (typically 10).
    Each qubit is responsible for 8 features, divided into two stages of 4 features each.

    Stage 1:
      For each qubit q (0-indexed):
        If q is even:
          Apply rotations RX, RY, RZ, RX with angles:
            angle1 = 2π * x[q]
            angle2 = 2π * x[q + n_qubits]
            angle3 = 2π * x[q + 2*n_qubits]
            angle4 = 2π * x[q + 3*n_qubits]
        If q is odd:
          Apply the same rotation sequence but add a small constant offset δ to each rotation angle.
      A ladder entangler is then applied via sequential CNOT gates connecting qubits 0 to n_qubits-1.

    Stage 2:
      For each qubit q:
        Apply a fixed rotation sequence (without any offset) with angles:
          angle1 = 2π * x[q + 4*n_qubits] (RY)
          angle2 = 2π * x[q + 5*n_qubits] (RZ)
          angle3 = 2π * x[q + 6*n_qubits] (RX)
          angle4 = 2π * x[q + 7*n_qubits] (RY)
      Followed by another ladder entangler implemented as sequential CNOT gates.

    The kernel is defined as the squared inner product between the final states produced by applying this circuit with different inputs.

    Args:
        n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
        delta (float): A small angular offset (in radians) added to rotations for odd-indexed qubits in Stage 1. Default is 0.1.
    """

    def __init__(self, n_qubits: int, delta: float = 0.1) -> None:
        """Initialize the Mild Shift Uniform Two-Stage Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            delta (float): Small angular offset for odd-indexed qubits in Stage 1. Default is 0.1 radians.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Mild Shift Uniform Two-Stage Ladder Feature Map.

        The input x must be an 80-dimensional numpy array. Each qubit q is responsible for 8 features, divided as follows:
          - Stage 1: x[q], x[q + n_qubits], x[q + 2*n_qubits], x[q + 3*n_qubits]
          - Stage 2: x[q + 4*n_qubits], x[q + 5*n_qubits], x[q + 6*n_qubits], x[q + 7*n_qubits]

        Stage 1:
          For each qubit q, apply a rotation sequence:
            * For even-indexed qubits: RX, RY, RZ, RX with angles scaled by 2π from the input features.
            * For odd-indexed qubits: the same rotations but with an additional offset δ added to each angle.
          Then, apply a ladder entangler using sequential CNOT gates connecting adjacent qubits.

        Stage 2:
          For each qubit q, apply a uniform rotation sequence:
            RY, RZ, RX, RY with angles scaled by 2π from the corresponding input features.
          Follow this with another ladder entangler using sequential CNOT gates.

        Raises:
            ValueError: If the input x does not have the expected number of features.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ----------- Stage 1 -----------
        for q in range(self.n_qubits):
            # Apply an offset for odd-indexed qubits
            offset = self.delta if (q % 2 == 1) else 0.0

            # Extract and scale the rotation angles for Stage 1
            angle_rx1 = 2 * np.pi * x[q] + offset
            angle_ry  = 2 * np.pi * x[q + self.n_qubits] + offset
            angle_rz  = 2 * np.pi * x[q + 2 * self.n_qubits] + offset
            angle_rx2 = 2 * np.pi * x[q + 3 * self.n_qubits] + offset

            # Apply the rotation sequence: RX, RY, RZ, RX
            qml.RX(phi=angle_rx1, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx2, wires=[q])

        # Apply ladder entangler for Stage 1: Sequential CNOTs from qubit 0 to qubit n_qubits-1
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # ----------- Stage 2 -----------
        for q in range(self.n_qubits):
            # Extract and scale the rotation angles for Stage 2 (no offset)
            angle_ry2 = 2 * np.pi * x[q + 4 * self.n_qubits]
            angle_rz2 = 2 * np.pi * x[q + 5 * self.n_qubits]
            angle_rx3 = 2 * np.pi * x[q + 6 * self.n_qubits]
            angle_ry3 = 2 * np.pi * x[q + 7 * self.n_qubits]

            # Apply the rotation sequence: RY, RZ, RX, RY
            qml.RY(phi=angle_ry2, wires=[q])
            qml.RZ(phi=angle_rz2, wires=[q])
            qml.RX(phi=angle_rx3, wires=[q])
            qml.RY(phi=angle_ry3, wires=[q])

        # Apply ladder entangler for Stage 2: Sequential CNOTs from qubit 0 to qubit n_qubits-1
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
