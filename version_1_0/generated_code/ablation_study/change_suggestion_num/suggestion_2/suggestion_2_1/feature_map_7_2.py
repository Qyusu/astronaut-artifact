import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PerturbedDuoSequenceTwoStageLadderFeatureMap(BaseFeatureMap):
    """
    Perturbed Duo-Sequence Two-Stage Ladder Feature Map with Stage 2 Variation.

    This feature map partitions an 80-dimensional input into 10 qubits, each receiving 8 features divided into two stages of 4 features each.

    Stage 1:
      For each qubit q (0-indexed), apply the rotation sequence:
        RX(2π * x[q]), RY(2π * x[q+10]), RZ(2π * x[q+20]), RX(2π * x[q+30])
      which is applied uniformly across all qubits.

    Ladder Entangler after Stage 1:
      Apply sequential CNOT gates connecting adjacent qubits (0→1, 1→2, …, 8→9).

    Stage 2:
      For each qubit q:
        - If q is even (0, 2, 4, ...):
            Apply the rotation sequence: RY(2π * x[q+40]), RX(2π * x[q+50]), RZ(2π * x[q+60]), RY(2π * x[q+70]).
        - If q is odd (1, 3, 5, ...):
            Apply the same sequence but with an additional constant offset δ added to each rotation:
            RY(2π * x[q+40] + δ), RX(2π * x[q+50] + δ), RZ(2π * x[q+60] + δ), RY(2π * x[q+70] + δ).
      Here δ is a small fixed perturbation (default δ = 0.05 radians) to break symmetry.

    Ladder Entangler after Stage 2:
      Again, apply a sequential chain of CNOT gates connecting adjacent qubits.

    The overall circuit embeds the classical data into a quantum state using fixed, non-trainable rotations and entangling operations.
    
    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        delta (float, optional): Perturbation offset applied to odd-indexed qubits in Stage 2. Default is 0.05 radians.
    """

    def __init__(self, n_qubits: int, delta: float = 0.05) -> None:
        """Initialize the Perturbed Duo-Sequence Two-Stage Ladder Feature Map with Stage 2 Variation.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            delta (float, optional): Offset for odd-indexed qubits in Stage 2. Default is 0.05 radians.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Perturbed Duo-Sequence Two-Stage Ladder Feature Map with Stage 2 Variation.

        The 80-dimensional input x is partitioned as follows for each qubit q (0-indexed):
          - Stage 1 features: x[q], x[q + n_qubits], x[q + 2*n_qubits], x[q + 3*n_qubits]
          - Stage 2 features: x[q + 4*n_qubits], x[q + 5*n_qubits], x[q + 6*n_qubits], x[q + 7*n_qubits]

        Stage 1:
          Apply rotations in the order: RX, RY, RZ, RX with angles computed as 2π * feature value.
          Then apply a ladder entangler with sequential CNOT gates.

        Stage 2:
          For even-indexed qubits:
            Apply rotations in the order: RY, RX, RZ, RY with angles computed as 2π * feature value.
          For odd-indexed qubits:
            Apply the same rotation sequence but with an added constant offset δ to each angle.
          Then apply another ladder entangler with sequential CNOT gates.

        Args:
            x (np.ndarray): Input data of shape (8 * n_qubits,), expected to be 80-dimensional for n_qubits = 10.

        Raises:
            ValueError: If the input dimension does not match 8 * n_qubits.
        """
        expected_features: int = self.n_qubits * 8
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ----------- Stage 1: Uniform rotations across all qubits -----------
        for q in range(self.n_qubits):
            # Compute Stage 1 rotation angles for qubit q
            angle_rx: float = 2 * np.pi * x[q]
            angle_ry: float = 2 * np.pi * x[q + self.n_qubits]
            angle_rz: float = 2 * np.pi * x[q + 2 * self.n_qubits]
            angle_rx_2: float = 2 * np.pi * x[q + 3 * self.n_qubits]

            # Apply Stage 1 rotations: RX, RY, RZ, RX
            qml.RX(phi=angle_rx, wires=[q])
            qml.RY(phi=angle_ry, wires=[q])
            qml.RZ(phi=angle_rz, wires=[q])
            qml.RX(phi=angle_rx_2, wires=[q])

        # Ladder entangler after Stage 1: sequential CNOT gates connecting adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # ----------- Stage 2: Rotation sequence with perturbation for odd-indexed qubits -----------
        for q in range(self.n_qubits):
            # Compute Stage 2 rotation angles for qubit q
            angle_ry: float = 2 * np.pi * x[q + 4 * self.n_qubits]
            angle_rx: float = 2 * np.pi * x[q + 5 * self.n_qubits]
            angle_rz: float = 2 * np.pi * x[q + 6 * self.n_qubits]
            angle_ry_2: float = 2 * np.pi * x[q + 7 * self.n_qubits]

            if q % 2 == 0:
                # Even-indexed qubits: no additional offset
                qml.RY(phi=angle_ry, wires=[q])
                qml.RX(phi=angle_rx, wires=[q])
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry_2, wires=[q])
            else:
                # Odd-indexed qubits: apply an extra constant offset delta
                qml.RY(phi=angle_ry + self.delta, wires=[q])
                qml.RX(phi=angle_rx + self.delta, wires=[q])
                qml.RZ(phi=angle_rz + self.delta, wires=[q])
                qml.RY(phi=angle_ry_2 + self.delta, wires=[q])

        # Ladder entangler after Stage 2: sequential CNOT gates connecting adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
