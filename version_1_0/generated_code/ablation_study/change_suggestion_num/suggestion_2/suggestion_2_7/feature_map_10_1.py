import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CalibratedRawFeatureEncodingMap(BaseFeatureMap):
    """
    Calibrated Raw Feature Encoding Map with Dual-Axis Rotations

    In this design, an 80-dimensional normalized input is partitioned into 8 blocks,
    each containing 10 features. Within each block, every feature drives the encoding on
    a corresponding qubit via two rotations:
      - An RY rotation with an angle = 2π · β · (feature value), where β is a calibration
        factor determined through periodic hardware calibrations.
      - An RZ rotation with a fixed phase offset φ(j) = π/4 + (j-1)·(π/8) for the j-th qubit
        in the block (j = 1, 2, ..., 10).

    Following the encoding, a fixed intra-block CNOT ladder entangles the 10 qubits locally.
    Global correlations are then established for the entire circuit via a two-tier process:
      1. A cyclic CZ ring network entangles the qubits in a closed loop.
      2. A CNOT star configuration aggregates the block-level information by connecting each qubit to a designated hub qubit.

    Although the feature map is conceptually defined on an 80-qubit system (8 blocks × 10 qubits),
    it is executed on a 10-qubit simulator by reusing the qubit register sequentially across blocks.
    """

    def __init__(self, n_qubits: int, beta: float = 1.0, scaling: float = 2 * np.pi,
                 offset: float = np.pi / 4, phase_stride: float = np.pi / 8, hub: int = 0) -> None:
        """
        Initialize the Calibrated Raw Feature Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits in the register (should correspond to the block size, e.g., 10).
            beta (float, optional): Calibration factor for the RY rotations (default: 1.0).
            scaling (float, optional): Scaling factor for the RY rotations (default: 2π).
            offset (float, optional): Base phase offset for the RZ rotations (default: π/4).
            phase_stride (float, optional): Increment of phase per qubit for the RZ rotations (default: π/8).
            hub (int, optional): Designated hub qubit for the CNOT star configuration (default: 0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Calibrated Raw Feature Encoding Map.

        Procedure:
          1. Partition the 80-dimensional input into blocks of length equal to n_qubits (typically 10).
          2. For each block:
             a. Encode each feature onto its corresponding qubit using dual-axis rotations:
                - RY rotation with angle = 2π · β · x
                - RZ rotation with angle = π/4 + (j-1)·(π/8) (with j starting at 1)
             b. Apply an intra-block CNOT ladder to entangle adjacent qubits locally.
          3. Apply global entanglement in two tiers:
             a. A cyclic CZ ring network across all qubits.
             b. A CNOT star configuration that entangles each qubit with the designated hub qubit.

        Args:
            x (np.ndarray): Input data of shape (80,). Must be divisible by n_qubits.
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits

        # Process each block sequentially on the 10-qubit register
        for block in range(num_blocks):
            start_idx: int = block * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            block_features: np.ndarray = x[start_idx:end_idx]

            # Encode the features of the current block onto the qubits using dual-axis rotations
            for qubit in range(self.n_qubits):
                # RY rotation: angle = 2π * β * (feature value)
                angle_ry: float = self.scaling * self.beta * block_features[qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

                # RZ rotation: angle = π/4 + (qubit index)*(π/8)
                # (the first qubit gets π/4 as its phase offset)
                angle_rz: float = self.offset + qubit * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement: Apply a CNOT ladder to connect adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage

        # 1. Apply a cyclic CZ ring network across all qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. Apply a CNOT star configuration using the designated hub qubit
        for qubit in range(self.n_qubits):
            if qubit != self.hub:
                qml.CNOT(wires=[self.hub, qubit])
