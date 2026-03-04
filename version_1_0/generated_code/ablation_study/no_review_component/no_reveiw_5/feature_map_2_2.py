import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedDualAxisHierarchicalEntangledFeatureMap(BaseFeatureMap):
    """
    Refined Dual-Axis Hierarchical Entangled Feature Map

    This feature map encodes an 80-dimensional classical input into a quantum state using a hierarchical structure that separates global and local feature interactions.
    The 80 PCA-reduced features are segmented into 4 rounds. In each round, 20 features are used as follows:
      1. The first 10 features are embedded using RZ rotations with angles scaled by 2π on each qubit.
         An all-to-all controlled-phase entanglement (using ControlledPhaseShift) is then applied to mix global correlations.
      2. The next 10 features are encoded via RX rotations (scaled by 2π) on each qubit.
         This is followed by a ring-structured controlled-phase gate layer (using ControlledPhaseShift) to emphasize local connectivity.
    
    This circuit is designed to be non-trainable, using only fixed, linear operations, and is particularly suitable for execution on NISQ devices.
    """

    def __init__(self, n_qubits: int, cp_global: float = np.pi / 4, cp_local: float = np.pi / 4) -> None:
        """
        Initialize the Refined Dual-Axis Hierarchical Entangled Feature Map.

        Args:
            n_qubits (int): Number of qubits for the circuit. Though the design is independent of the number of qubits,
                            it is typically executed on a 10-qubit simulator.
            cp_global (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Default is π/4.
            cp_local (float, optional): Phase angle for the ring-structured controlled-phase entanglement layer. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_global: float = cp_global
        self.cp_local: float = cp_local

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Refined Dual-Axis Hierarchical Entangled Feature Map.
        The input x must be an 80-dimensional array (e.g., PCA-reduced MNIST data).

        For each of the 4 rounds (each with 20 features):
          1. Apply RZ rotations on each qubit with angle = 2π * x[round_start + i] for i in 0...n_qubits-1.
          2. Apply an all-to-all controlled-phase entanglement layer among these qubits using cp_global.
          3. Apply RX rotations on each qubit with angle = 2π * x[round_start + n_qubits + i] for i in 0...n_qubits-1.
          4. Apply a ring-structured controlled-phase entanglement layer among neighboring qubits using cp_local.

        Args:
            x (np.ndarray): 80-dimensional input data sample.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must be of dimension 80, but got {x.shape[0]}")

        n_rounds = 4
        features_per_round = 20  
        scale_factor = 2 * np.pi  # scaling factor for both rotations

        # Process each round sequentially
        for r in range(n_rounds):
            base_idx = r * features_per_round

            # 1. Global feature encoding: RZ rotations using the first 10 features of the round
            for qubit in range(self.n_qubits):
                angle = scale_factor * x[base_idx + qubit]
                qml.RZ(phi=angle, wires=qubit)

            # 2. Global entanglement: All-to-all controlled-phase entanglement using cp_global angle
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_global, wires=[i, j])

            # 3. Local feature encoding: RX rotations using the next 10 features of the round
            for qubit in range(self.n_qubits):
                angle = scale_factor * x[base_idx + self.n_qubits + qubit]
                qml.RX(phi=angle, wires=qubit)

            # 4. Local entanglement: Ring-structured controlled-phase entanglement using cp_local angle
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cp_local, wires=[qubit, next_qubit])
