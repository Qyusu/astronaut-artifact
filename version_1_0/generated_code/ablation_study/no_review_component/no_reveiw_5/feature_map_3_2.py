import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CrossEntangledDualAxisFeatureMap(BaseFeatureMap):
    """
    Cross-Entangled Dual-Axis Feature Map

    This feature map divides the 80-dimensional PCA-reduced data into 4 rounds, each with 2*n_qubits features (typically 20 features for 10 qubits).
    In each round:
      1. The first n_qubits features are encoded via RZ rotations with angles 2π * feature_value.
      2. A bipartite entanglement layer couples predetermined odd-even qubit pairs (e.g., (0,1), (2,3), ...).
      3. The next n_qubits features are encoded using RX rotations with angles 2π * feature_value.
      4. A robust global entanglement layer is applied using an all-to-all controlled-phase (CP) gate network.

    The overall unitary is given by:
      U(x) = ∏₍r=0₎³ [ ⨂₍i=0₎ⁿ⁻¹ RZ(2π * x[2rn_qubits + i]) · (∏₍pairs₎ CP_{pair}) · ⨂₍i=0₎ⁿ⁻¹ RX(2π * x[2rn_qubits + n_qubits + i]) · (∏₍i<j₎ CP_{ij}) ]

    This implementation is designed to be hardware adaptable and maintains a non-trainable, linear encoding of classical features into quantum states.
    """

    def __init__(self, n_qubits: int, cp_pair: float = np.pi/4, cp_global: float = np.pi/4) -> None:
        """
        Initialize the Cross-Entangled Dual-Axis Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, the provided input
                            data requires 2*n_qubits*4 features (e.g. 80 features for 10 qubits).
            cp_pair (float, optional): Phase angle for the bipartite (odd-even) entanglement layer. Default is π/4.
            cp_global (float, optional): Phase angle for the global all-to-all CP entanglement layer. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_pair: float = cp_pair
        self.cp_global: float = cp_global

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Cross-Entangled Dual-Axis Feature Map.

        The circuit applies the following sequence for each round (r = 0,1,2,3):
          1. Encode the first n_qubits features with RZ rotations; angle = 2π * x[index].
          2. Apply a bipartite entanglement layer using ControlledPhaseShift gates on odd-even pairs [(0,1), (2,3), ...].
          3. Encode the next n_qubits features with RX rotations; angle = 2π * x[index].
          4. Apply a global entanglement layer using an all-to-all CP gate network.

        Args:
            x (np.ndarray): Input data vector. Expected dimension is 8 * n_qubits (e.g., 80 for 10 qubits).
        """
        expected_dim = 8 * self.n_qubits
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]} elements.")

        n_rounds = 4
        features_per_round = 2 * self.n_qubits  # first half for RZ, second half for RX

        for r in range(n_rounds):
            base_idx = r * features_per_round

            # Step 1: Encode first n_qubits features using RZ rotations
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * x[base_idx + qubit]
                qml.RZ(phi=angle, wires=qubit)

            # Step 2: Bipartite entanglement layer on odd-even qubit pairs
            # For qubits [0,1], [2,3], ... If n_qubits is odd, the last qubit is skipped.
            for qubit in range(0, self.n_qubits - 1, 2):
                qml.ControlledPhaseShift(phi=self.cp_pair, wires=[qubit, qubit + 1])

            # Step 3: Encode next n_qubits features using RX rotations
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * x[base_idx + self.n_qubits + qubit]
                qml.RX(phi=angle, wires=qubit)

            # Step 4: Global entanglement: all-to-all controlled-phase (CP) network
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_global, wires=[i, j])
