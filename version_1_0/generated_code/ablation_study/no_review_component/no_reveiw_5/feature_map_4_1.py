import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedHybridMultiBasisBlockFeatureMap(BaseFeatureMap):
    """
    Interleaved Hybrid Multi-Basis Block Feature Map

    This feature map first applies a global entanglement layer using an all-to-all controlled-phase (CP) gate network.
    Then, the 80-dimensional input is split into 4 blocks (each of 20 features for a 10-qubit system).
    For each block:
      1. The first 10 features are embedded via RY rotations with angles equal to π * feature_value.
      2. A local bipartite entanglement layer applies CP gates to odd-even qubit pairs (e.g. (0,1), (2,3), ...).
      3. The next 10 features are encoded with RZ rotations using angles of 2π * feature_value.
      4. A cyclic ring entanglement layer applies CP gates between qubit i and qubit i+1 (with the last qubit coupling back to the first).
    After processing all blocks, an interleaving swap operation is applied to mix qubits between blocks (swapping the first half with the second half),
    followed by a final global all-to-all CP entanglement layer.

    The full unitary is given by:
      U(x) = (Global CP) · ∏[Block operations] · S · (Global CP)
    where the block operations and entangling layers are defined as above.
    """

    def __init__(self, n_qubits: int, cp_global: float = np.pi/4, cp_pair: float = np.pi/4, cp_ring: float = np.pi/4) -> None:
        """Initialize the Interleaved Hybrid Multi-Basis Block Feature Map.

        Args:
            n_qubits (int): Number of qubits. For the 80-dimensional input data, n_qubits should be 10.
            cp_global (float, optional): Phase angle for the global all-to-all CP entanglement layers. Default is π/4.
            cp_pair (float, optional): Phase angle for the local bipartite CP entanglement layer. Default is π/4.
            cp_ring (float, optional): Phase angle for the cyclic ring CP entanglement layer. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_global: float = cp_global
        self.cp_pair: float = cp_pair
        self.cp_ring: float = cp_ring

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Hybrid Multi-Basis Block Feature Map.

        This method applies the following steps:
          1. Apply an initial global entanglement layer (all-to-all CP gates).
          2. For each of the 4 blocks (each block with 20 features):
             a. Apply RY rotations on each qubit with angle = π * feature_value (first 10 features).
             b. Apply a local bipartite entanglement layer using CP gates on odd-even qubit pairs [(0,1), (2,3), ...].
             c. Apply RZ rotations on each qubit with angle = 2π * feature_value (next 10 features).
             d. Apply a cyclic ring entanglement layer connecting qubit i with qubit i+1 (modulo n_qubits).
          3. Apply an interleaving swap operation that swaps the first half of the qubits with the second half.
          4. Apply a final global entanglement layer (all-to-all CP gates).

        Args:
            x (np.ndarray): Input data vector with dimension 8 * n_qubits (e.g., 80 for 10 qubits).
        """
        expected_dim = 8 * self.n_qubits
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]} elements.")

        # Step 1: Initial global entanglement layer: all-to-all CP gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_global, wires=[i, j])

        # There are 4 blocks, each with 20 features (for 10 qubits)
        n_blocks = 4
        features_per_block = 2 * self.n_qubits  # 20 features per block for 10 qubits
        
        for r in range(n_blocks):
            base_idx = r * features_per_block

            # a. Encode first 10 features in block via RY rotations; angle = π * x
            for qubit in range(self.n_qubits):
                angle = np.pi * x[base_idx + qubit]
                qml.RY(phi=angle, wires=qubit)

            # b. Local bipartite entanglement: apply CP gates on odd-even pairs
            for qubit in range(0, self.n_qubits - 1, 2):
                qml.ControlledPhaseShift(phi=self.cp_pair, wires=[qubit, qubit + 1])

            # c. Encode next 10 features in block using RZ rotations; angle = 2π * x
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * x[base_idx + self.n_qubits + qubit]
                qml.RZ(phi=angle, wires=qubit)

            # d. Cyclic ring entanglement: apply CP gate between qubit i and i+1, with last qubit coupling to the first
            for i in range(self.n_qubits - 1):
                qml.ControlledPhaseShift(phi=self.cp_ring, wires=[i, i + 1])
            qml.ControlledPhaseShift(phi=self.cp_ring, wires=[self.n_qubits - 1, 0])

        # Step 3: Interleaving swap operation
        # For a 10-qubit system, swap qubits: (0,5), (1,6), (2,7), (3,8), (4,9) to promote cross-block mixing.
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.SWAP(wires=[i, i + half])

        # Step 4: Final global entanglement layer: all-to-all CP gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_global, wires=[i, j])
