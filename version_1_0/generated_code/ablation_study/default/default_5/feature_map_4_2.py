import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RYRZDualAxisBlockEntanglementMap(BaseFeatureMap):
    """RY-RZ Dual-Axis Block Entanglement Map feature map.

    This feature map divides an 80-dimensional PCA-reduced feature vector into 4 sequential blocks of 20 features,
    with each block mapped onto a 10-qubit register. For each block (indexed by l from 0 to 3), every qubit encodes two
    features:
      - An RY rotation is applied with an angle of π multiplied by the feature value (using the first 10 features
        of the block).
      - An RZ rotation is applied with an angle of (π/2) multiplied by the feature value (using the last 10 features
        of the block).

    Following the dual-axis encoding within each block, a cyclic entanglement layer is applied using CZ gates arranged
    in a ring configuration to capture local intra-block correlations. To fuse information across blocks, a selective
    cross-block entanglement layer is introduced by pairing designated qubits (e.g., qubit 0 with qubit 5, 1 with 6, etc.)
    using controlled-phase (CP) gates.

    This non-trainable encoding maintains linearity and is designed for noise resilience on NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4,
                 ry_multiplier: float = np.pi, rz_multiplier: float = np.pi/2,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the RY-RZ Dual-Axis Block Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of blocks (each block encodes 20 features). Defaults to 4 (total 80 features).
            ry_multiplier (float, optional): Multiplier for the RY rotation angle. Defaults to π.
            rz_multiplier (float, optional): Multiplier for the RZ rotation angle. Defaults to π/2.
            cp_phase (float, optional): Phase angle for the controlled-phase (CP) gates in the cross-block entanglement layer.
                                        Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.ry_multiplier: float = ry_multiplier
        self.rz_multiplier: float = rz_multiplier
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the RY-RZ Dual-Axis Block Entanglement Map.

        The input x is expected to be a 1D NumPy array of length (layers * 20), typically 80.

        For each block l (l = 0, 1, 2, 3):
          - For each qubit i (i = 0, ..., 9):
              * Apply an RY rotation with angle = π * x[20*l + i].
              * Apply an RZ rotation with angle = (π/2) * x[20*l + 10 + i].
          - Apply a cyclic entanglement layer: use CZ gates in a ring topology connecting qubit i to qubit (i+1 mod 10).
          - Apply a selective cross-block entanglement layer: pair qubits from the first half with those in the second half
            using controlled-phase gates (e.g., qubit 0 with 5, 1 with 6, etc.).

        Args:
            x (np.ndarray): Input feature vector of length (layers * 20) (typically 80).
        """
        expected_length = self.layers * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        # Process each block
        for l in range(self.layers):
            # Apply dual-axis rotations for each qubit in the block
            for qubit in range(self.n_qubits):
                # RY rotation using feature from index (20*l + qubit)
                ry_index = l * 20 + qubit
                angle_ry = self.ry_multiplier * x[ry_index]
                qml.RY(phi=angle_ry, wires=[qubit])

                # RZ rotation using feature from index (20*l + 10 + qubit)
                rz_index = l * 20 + 10 + qubit
                angle_rz = self.rz_multiplier * x[rz_index]
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Apply cyclic entanglement within the block using CZ gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Apply selective cross-block entanglement using CP gates
            # Pair qubits from the first half with those in the second half (e.g., 0 with 5, 1 with 6, ..., 4 with 9)
            for i in range(self.n_qubits // 2):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
