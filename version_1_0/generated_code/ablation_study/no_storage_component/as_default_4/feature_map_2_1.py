import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class HybridTripleAxisMultiEntanglementFeatureMap(BaseFeatureMap):
    """
    Hybrid Triple‐Axis Multi‐Entanglement Feature Map

    This feature map encodes an 80-dimensional input vector into a 10-qubit quantum state through three blocks.
    Blocks 1 and 2 (each containing 30 features) employ a triple‐axis rotation sequence where each qubit
    undergoes an R_z rotation, followed by an R_x and then an R_y rotation. Block 3 (20 features) uses a
    dual‐axis rotation sequence (R_z followed by R_x), assigning two features per qubit.

    After the rotations in each block, a two‐tier entanglement layer is applied:
      1. Local entanglement: a ring of CZ gates connecting adjacent qubits (with wrap-around).
      2. Non‐local entanglement: CZ gates linking each qubit with its partner as defined by (q, (q + n_qubits/2) mod n_qubits).

    The overall circuit is constructed as a sequential product of these three blocks:
      Φ(x) = [Block3] [Block2] [Block1] |0⟩^(⊗10)

    Expected input vector dimension: 8 * n_qubits (default: 80 for 10 qubits).

    Default parameters:
      - n_qubits: 10
      - scaling: π
      - Blocks: 2 triple‐axis blocks and 1 dual‐axis block
    """

    def __init__(self, n_qubits: int = 10, scaling: float = np.pi) -> None:
        """
        Initialize the Hybrid Triple‐Axis Multi‐Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling (float): Fixed non-trainable scaling factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        # Define block configuration
        self.triple_layers: int = 2  # Blocks 1 and 2 use triple-axis rotations (3 features per qubit)
        self.dual_layers: int = 1    # Block 3 uses dual-axis rotations (2 features per qubit)
        self.total_blocks: int = self.triple_layers + self.dual_layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Triple‐Axis Multi‐Entanglement Feature Map.

        The input vector x is expected to have shape (8 * n_qubits,).
        It is partitioned into three blocks as follows:
          - Block 1 (triple-axis): uses the first 3 * n_qubits features (R_z, R_x, R_y per qubit).
          - Block 2 (triple-axis): uses the next 3 * n_qubits features (R_z, R_x, R_y per qubit).
          - Block 3 (dual-axis): uses the final 2 * n_qubits features (R_z, R_x per qubit).

        After the rotation gates in each block, a two-tier entanglement layer is applied:
          1. Local entanglement: Ring of CZ gates acting on adjacent qubits (with a wrap-around gate).
          2. Non-local entanglement: CZ gates connecting each qubit with its partner (q and (q + n_qubits//2) mod n_qubits).

        Args:
            x (np.ndarray): Input data array with shape (8 * n_qubits,). For default parameters, shape should be (80,).

        Raises:
            ValueError: If the input vector x does not match the expected length.
        """
        expected_length = 8 * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # ----- Block 1 and Block 2: Triple-Axis Rotation (R_z, then R_x, then R_y) -----
        for block in range(self.triple_layers):
            block_start = block * 3 * self.n_qubits
            for qubit in range(self.n_qubits):
                # Compute indices for the three features for this qubit in the current block
                index_rz = block_start + 3 * qubit
                index_rx = block_start + 3 * qubit + 1
                index_ry = block_start + 3 * qubit + 2

                # Apply triple-axis rotations in the order: R_z, then R_x, then R_y
                qml.RZ(phi=self.scaling * float(x[index_rz]), wires=[qubit])
                qml.RX(phi=self.scaling * float(x[index_rx]), wires=[qubit])
                qml.RY(phi=self.scaling * float(x[index_ry]), wires=[qubit])

            # Apply two-tier entanglement after the block rotations
            self._apply_entanglement()

        # ----- Block 3: Dual-Axis Rotation (R_z followed by R_x) -----
        block_start = 3 * self.triple_layers * self.n_qubits  # Previous blocks consume 3 * n_qubits each
        for qubit in range(self.n_qubits):
            index_rz = block_start + 2 * qubit
            index_rx = block_start + 2 * qubit + 1

            # Apply dual-axis rotations in the order: R_z, then R_x
            qml.RZ(phi=self.scaling * float(x[index_rz]), wires=[qubit])
            qml.RX(phi=self.scaling * float(x[index_rx]), wires=[qubit])

        # Apply two-tier entanglement after Block 3
        self._apply_entanglement()

    def _apply_entanglement(self) -> None:
        """
        Apply a two-tier entanglement layer:
          1. Local entanglement: A ring of CZ gates connecting adjacent qubits (with wrap-around).
          2. Non-local entanglement: CZ gates connecting each qubit with its partner, defined as (q, (q + n_qubits//2) mod n_qubits).
        """
        # Local entanglement: Ring of CZ gates
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Non-local entanglement: Connect each qubit with its partner to ensure global mixing.
        for qubit in range(self.n_qubits // 2):
            partner = (qubit + self.n_qubits // 2) % self.n_qubits
            qml.CZ(wires=[qubit, partner])
