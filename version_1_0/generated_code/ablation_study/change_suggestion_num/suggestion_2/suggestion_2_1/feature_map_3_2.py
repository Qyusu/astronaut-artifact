import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class QuasiUniformTripleReuploadingWithCrossQubitPermutations(BaseFeatureMap):
    """
    Quasi-Uniform Triple Reuploading Feature Map with Cross-Qubit Permutations.

    This feature map assigns each qubit a dedicated block of input features, re-uploaded in three distinct stages.

    Stage 1:
      - Encodes 3 features per qubit from the first 30 dimensions using a cyclic permutation of rotation gates chosen from
        (RX, RY, RZ) based on the qubit index.
      - A ladder entangler (sequential CNOT chain) is applied to couple adjacent qubits.

    Stage 2:
      - Encodes the next 30 dimensions (3 features per qubit) using a rotation sequence variant based on qubit parity:
          Even-indexed qubits use: (RY, RZ, RX)
          Odd-indexed qubits use:  (RZ, RX, RY)
      - A cross entangler is then applied that pairs qubits (e.g., qubit 0 with 1, 2 with 3, etc.)

    Stage 3:
      - Encodes the final 20 dimensions (2 features per qubit) using a two-gate rotation sequence that alternates based on qubit parity:
          Even-indexed qubits use: (RZ, RX)
          Odd-indexed qubits use:  (RX, RZ)
      - A second ladder entangler (sequential CNOT chain) is applied after this stage.

    The overall unitary operation is given by:
      U(x) = U_E^(3) [Â âŠ—_{q=1}^{n_qubits} U_R3^(q)(x)] U_E^(2) [Â âŠ—_{q=1}^{n_qubits} U_R2^(q)(x)] U_E^(1) [Â âŠ—_{q=1}^{n_qubits} U_R1^(q)(x)]

    where the rotation unitaries for qubit q are defined as:
      U_R1^(q)(x) = R_{P1}^{(q)}(2π x_q)      R_{P2}^{(q)}(2π x_{q+n_qubits})      R_{P3}^{(q)}(2π x_{q+2*n_qubits})
      U_R2^(q)(x) = R_{Q1}^{(q)}(2π x_{q+30})   R_{Q2}^{(q)}(2π x_{q+40})      R_{Q3}^{(q)}(2π x_{q+50})
      U_R3^(q)(x) = R_{R1}^{(q)}(2π x_{q+60})   R_{R2}^{(q)}(2π x_{q+70})

    and the entangling operations are defined as:
      U_E^(1): Ladder entangler â€” sequential CNOT chain connecting qubits 0 to n_qubits-1
      U_E^(2): Cross entangler â€” CNOT gates between paired qubits (0 with 1, 2 with 3, etc.)
      U_E^(3): Ladder entangler â€” sequential CNOT chain connecting qubits 0 to n_qubits-1

    Note:
      - The feature map is designed to be independent of n_qubits, but it will be executed on a 10-qubit simulator.
      - The input data x must be an 80-dimensional vector (8 features per qubit for 10 qubits).

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Quasi-Uniform Triple Reuploading Feature Map with Cross-Qubit Permutations.

        Args:
            n_qubits (int): Number of qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Quasi-Uniform Triple Reuploading Feature Map.

        The input x is an 80-dimensional vector arranged as follows:
          Stage 1 (first 30 dimensions):
            - Indices 0 to n_qubits-1:        first rotation angles (2π * x[q])
            - Indices n_qubits to 2*n_qubits-1: second rotation angles (2π * x[q + n_qubits])
            - Indices 2*n_qubits to 3*n_qubits-1: third rotation angles (2π * x[q + 2*n_qubits])
          Stage 2 (next 30 dimensions):
            - Indices 30 to 30+n_qubits-1:      first rotation angles (2π * x[q+30])
            - Indices 40 to 40+n_qubits-1:      second rotation angles (2π * x[q+40])
            - Indices 50 to 50+n_qubits-1:      third rotation angles (2π * x[q+50])
          Stage 3 (final 20 dimensions):
            - Indices 60 to 60+n_qubits-1:      first rotation angles (2π * x[q+60])
            - Indices 70 to 70+n_qubits-1:      second rotation angles (2π * x[q+70])

        Raises:
            ValueError: If the input vector does not have the expected 80 dimensions.
        """
        expected_features: int = self.n_qubits * 8  # 8 features per qubit
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ---------------------- Stage 1 ----------------------
        # Apply 3 rotations per qubit using a cyclic permutation of (RX, RY, RZ) based on qubit index
        stage1_orders = [
            [qml.RX, qml.RY, qml.RZ],
            [qml.RY, qml.RZ, qml.RX],
            [qml.RZ, qml.RX, qml.RY]
        ]
        for qubit in range(self.n_qubits):
            # Compute rotation angles for Stage 1
            angles = [2 * np.pi * x[qubit + i * self.n_qubits] for i in range(3)]
            rotation_order = stage1_orders[qubit % 3]
            rotation_order[0](phi=angles[0], wires=[qubit])
            rotation_order[1](phi=angles[1], wires=[qubit])
            rotation_order[2](phi=angles[2], wires=[qubit])

        # Ladder entangler after Stage 1: sequential CNOT chain
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # ---------------------- Stage 2 ----------------------
        # Apply 3 rotations per qubit with per-qubit ordering variations based on parity
        # Even-indexed qubits use: (RY, RZ, RX)
        # Odd-indexed qubits use:  (RZ, RX, RY)
        for qubit in range(self.n_qubits):
            angle1 = 2 * np.pi * x[30 + qubit]
            angle2 = 2 * np.pi * x[40 + qubit]
            angle3 = 2 * np.pi * x[50 + qubit]
            if qubit % 2 == 0:
                qml.RY(phi=angle1, wires=[qubit])
                qml.RZ(phi=angle2, wires=[qubit])
                qml.RX(phi=angle3, wires=[qubit])
            else:
                qml.RZ(phi=angle1, wires=[qubit])
                qml.RX(phi=angle2, wires=[qubit])
                qml.RY(phi=angle3, wires=[qubit])

        # Cross entangler after Stage 2: pair qubits (0 with 1, 2 with 3, etc.)
        for qubit in range(0, self.n_qubits, 2):
            if qubit + 1 < self.n_qubits:
                qml.CNOT(wires=[qubit, qubit + 1])

        # ---------------------- Stage 3 ----------------------
        # Apply 2 rotations per qubit with alternating orders based on qubit parity
        # Even-indexed qubits use: (RZ, RX)
        # Odd-indexed qubits use:  (RX, RZ)
        for qubit in range(self.n_qubits):
            angle1 = 2 * np.pi * x[60 + qubit]
            angle2 = 2 * np.pi * x[70 + qubit]
            if qubit % 2 == 0:
                qml.RZ(phi=angle1, wires=[qubit])
                qml.RX(phi=angle2, wires=[qubit])
            else:
                qml.RX(phi=angle1, wires=[qubit])
                qml.RZ(phi=angle2, wires=[qubit])

        # Ladder entangler after Stage 3: sequential CNOT chain
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
