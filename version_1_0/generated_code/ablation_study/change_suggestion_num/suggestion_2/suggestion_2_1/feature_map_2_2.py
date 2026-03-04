import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridLadderEntangledRotationFeatureMap(BaseFeatureMap):
    """
    Hybrid Ladder Entangled Rotation Feature Map.

    This feature map partitions an 80-dimensional input into 10 qubits with each qubit receiving 8 features, and performs
    a two-stage reuploading encoding. In the first stage, each qubit encodes four features with a fixed rotation sequence
    R_x, R_y, R_z, R_x. A ladder entangler (CNOTs between adjacent qubits) is applied immediately afterwards. In the second
    stage, the remaining four features are encoded using an alternate rotation sequence R_y, R_z, R_x, R_y, followed by
    a second ladder entangler. This non-trainable, linear encoding maps classical data to the quantum state in a robust
    manner suited for kernel evaluations, defined by:

    U(x) = (⊗_{q=1}^{10} U_{R2}^{(q)}(x)) U_{LE2} (⊗_{q=1}^{10} U_{R1}^{(q)}(x)) U_{LE1}

    where the rotations are applied as:
    U_{R1}^{(q)}(x) = R_x(2π * x_{q}) R_y(2π * x_{10+q}) R_z(2π * x_{20+q}) R_x(2π * x_{30+q})
    U_{R2}^{(q)}(x) = R_y(2π * x_{40+q}) R_z(2π * x_{50+q}) R_x(2π * x_{60+q}) R_y(2π * x_{70+q})
    and the ladder entanglers are defined as:
    U_{LE1} = U_{LE2} = ∏_{q=1}^{9} CNOT(q, q+1).

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input with 8 features per qubit, n_qubits should be 10.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Hybrid Ladder Entangled Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Hybrid Ladder Entangled Rotation Feature Map.

        The input x is an 80-dimensional vector (for 10 qubits, 8 features per qubit) arranged as follows:
          - First 4 features per qubit are used in the first stage rotations: 
              U_{R1}^{(q)}(x) = R_x(2π * x[q]) R_y(2π * x[q + n_qubits])
                                    R_z(2π * x[q + 2*n_qubits]) R_x(2π * x[q + 3*n_qubits])
          - A ladder entangler U_{LE1} is applied: CNOT between adjacent qubits.
          - Next 4 features per qubit are used in the second stage rotations:
              U_{R2}^{(q)}(x) = R_y(2π * x[q + 4*n_qubits]) R_z(2π * x[q + 5*n_qubits])
                                    R_x(2π * x[q + 6*n_qubits]) R_y(2π * x[q + 7*n_qubits])
          - A second ladder entangler U_{LE2} is applied: CNOT between adjacent qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (8 * n_qubits,). Expected length is n_qubits*8 (i.e., 80 for 10 qubits).
        """
        expected_features = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # First stage: Encode first 4 features per qubit
        for qubit in range(self.n_qubits):
            # Each qubit encodes its 4 features as follows:
            # Feature indices: qubit, qubit + n_qubits, qubit + 2*n_qubits, qubit + 3*n_qubits
            angle_rx1 = 2 * np.pi * x[qubit]
            angle_ry1 = 2 * np.pi * x[qubit + self.n_qubits]
            angle_rz1 = 2 * np.pi * x[qubit + 2 * self.n_qubits]
            angle_rx2 = 2 * np.pi * x[qubit + 3 * self.n_qubits]

            qml.RX(phi=angle_rx1, wires=[qubit])
            qml.RY(phi=angle_ry1, wires=[qubit])
            qml.RZ(phi=angle_rz1, wires=[qubit])
            qml.RX(phi=angle_rx2, wires=[qubit])

        # First ladder entangler: Apply CNOT gates sequentially between adjacent qubits
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # Second stage: Encode remaining 4 features per qubit
        for qubit in range(self.n_qubits):
            # Features for second stage: indices: qubit + 4*n_qubits, ..., qubit + 7*n_qubits
            angle_ry2 = 2 * np.pi * x[qubit + 4 * self.n_qubits]
            angle_rz2 = 2 * np.pi * x[qubit + 5 * self.n_qubits]
            angle_rx3 = 2 * np.pi * x[qubit + 6 * self.n_qubits]
            angle_ry3 = 2 * np.pi * x[qubit + 7 * self.n_qubits]

            qml.RY(phi=angle_ry2, wires=[qubit])
            qml.RZ(phi=angle_rz2, wires=[qubit])
            qml.RX(phi=angle_rx3, wires=[qubit])
            qml.RY(phi=angle_ry3, wires=[qubit])

        # Second ladder entangler: Apply another round of CNOT gates sequentially between adjacent qubits
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
