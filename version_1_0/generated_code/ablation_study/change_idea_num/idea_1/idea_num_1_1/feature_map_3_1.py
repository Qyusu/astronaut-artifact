import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingTripleAxisHybridFeatureMap(BaseFeatureMap):
    """Overlapping Triple-Axis Hybrid Feature Map.

    This feature map leverages the entire set of 80 input features by segmenting them into four blocks with intentional overlaps.
    Each block applies specific single-qubit rotations with angles determined by scaled input features and is followed by a distinct
    entanglement pattern. The blocks are defined as follows:

    Block 1:
      - Applies three sequential rotations on each qubit: Rz, Ry, and Rx.
      - For qubit j (0-indexed), the rotations use features:
            Rz: 2π * x[j]        (features x₁–x₁₀),
            Ry: 2π * x[j + 10]   (features x₁₁–x₂₀),
            Rx: 2π * x[j + 20]   (features x₂₁–x₃₀).
      - Followed by a star entanglement pattern: CZ between qubit 0 and every other qubit.

    Block 2:
      - Applies two rotations on each qubit: Rz and Ry.
      - For qubit j, the rotations use features:
            Rz: 2π * x[j + 20]   (features x₂₁–x₃₀),
            Ry: 2π * x[j + 30]   (features x₃₁–x₄₀).
      - Followed by fully-connected entanglement: CZ applied on every pair of qubits.

    Block 3:
      - Applies two rotations: Rx followed by Rz.
      - For qubit j, the rotations use features:
            Rx: 2π * x[j + 40]   (features x₄₁–x₅₀),
            Rz: 2π * x[j + 50]   (features x₅₁–x₆₀).
      - Followed by ring entanglement: a cyclic series of CNOT gates connecting qubits in a ring.

    Block 4:
      - Applies two rotations: Ry followed by Rx.
      - For qubit j, the rotations use features:
            Ry: 2π * x[j + 60]   (features x₆₁–x₇₀),
            Rx: 2π * x[j + 70]   (features x₇₁–x₈₀).
      - Followed by pairwise entanglement: CZ is applied on specific pairs (qubits 0-1, 2-3, 4-5, 6-7, and 8-9).

    The overall unitary transformation is given by:
      U(x) = U₄(x) U₃(x) U₂(x) U₁(x),
    where each Uᵣ(x) corresponds to the operations in Block r.

    All rotations use a fixed scaling factor (default 2π) to map the normalized input features to rotation angles.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 4, scaling_factor: float = 2 * np.pi) -> None:
        """Initialize the Overlapping Triple-Axis Hybrid Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_blocks (int, optional): Number of blocks. Fixed to 4 for this feature map. Default is 4.
            scaling_factor (float, optional): Scaling factor to map features to rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = n_blocks
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Triple-Axis Hybrid Feature Map.

        The 80-dimensional input vector x is partitioned into four (possibly overlapping) blocks. For each block, designated rotations
        are applied on every qubit followed by a specific entanglement pattern:

        Block 1 (Features x[0] to x[29]):
          - For each qubit j (0 to 9):
              Rz(2π * x[j]),
              Ry(2π * x[j + 10]),
              Rx(2π * x[j + 20]).
          - Entanglement: Star pattern with CZ between qubit 0 and every other qubit.

        Block 2 (Features x[20] to x[39]):
          - For each qubit j:
              Rz(2π * x[j + 20]),
              Ry(2π * x[j + 30]).
          - Entanglement: Fully-connected pattern with CZ on every pair of qubits.

        Block 3 (Features x[40] to x[59]):
          - For each qubit j:
              Rx(2π * x[j + 40]),
              Rz(2π * x[j + 50]).
          - Entanglement: Ring pattern using CNOT gates connecting qubits in a cyclic manner.

        Block 4 (Features x[60] to x[79]):
          - For each qubit j:
              Ry(2π * x[j + 60]),
              Rx(2π * x[j + 70]).
          - Entanglement: Pairwise pattern with CZ applied on qubit pairs (0,1), (2,3), (4,5), (6,7), and (8,9).

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Block 1: Triple rotation (Rz, Ry, Rx) and star entanglement
        for j in range(self.n_qubits):
            angle_rz = self.scaling_factor * x[j]
            angle_ry = self.scaling_factor * x[j + 10]
            angle_rx = self.scaling_factor * x[j + 20]
            qml.RZ(phi=angle_rz, wires=[j])
            qml.RY(phi=angle_ry, wires=[j])
            qml.RX(phi=angle_rx, wires=[j])

        # Star entanglement: Apply CZ between qubit 0 and every other qubit
        for target in range(1, self.n_qubits):
            qml.CZ(wires=[0, target])

        # Block 2: Double rotation (Rz, Ry) and fully-connected entanglement
        for j in range(self.n_qubits):
            angle_rz = self.scaling_factor * x[j + 20]
            angle_ry = self.scaling_factor * x[j + 30]
            qml.RZ(phi=angle_rz, wires=[j])
            qml.RY(phi=angle_ry, wires=[j])

        # Fully-connected entanglement: Apply CZ on every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Block 3: Double rotation (Rx, Rz) and ring entanglement
        for j in range(self.n_qubits):
            angle_rx = self.scaling_factor * x[j + 40]
            angle_rz = self.scaling_factor * x[j + 50]
            qml.RX(phi=angle_rx, wires=[j])
            qml.RZ(phi=angle_rz, wires=[j])

        # Ring entanglement: Apply CNOT gates in a cyclic ring
        for j in range(self.n_qubits - 1):
            qml.CNOT(wires=[j, j + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Block 4: Double rotation (Ry, Rx) and pairwise entanglement
        for j in range(self.n_qubits):
            angle_ry = self.scaling_factor * x[j + 60]
            angle_rx = self.scaling_factor * x[j + 70]
            qml.RY(phi=angle_ry, wires=[j])
            qml.RX(phi=angle_rx, wires=[j])

        # Pairwise entanglement: Apply CZ on pairs (0,1), (2,3), (4,5), (6,7), and (8,9)
        for j in [0, 2, 4, 6, 8]:
            qml.CZ(wires=[j, j + 1])
