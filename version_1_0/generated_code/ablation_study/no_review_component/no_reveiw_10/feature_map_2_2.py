import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Cyclic Global Connectivity Feature Map v2.

    This feature map partitions an 80-dimensional input into 8 layers. In each layer, every one of the 10 qubits
    encodes a unique feature via RX and RZ rotations, with rotation angles computed as linear functions of the feature values.
    After uploading the data through the rotations, a two-phase entanglement block is applied:
      Phase 1: Nearest-neighbor entanglement is achieved by applying CZ gates in a cyclic (ring) topology.
      Phase 2: Global connectivity is fostered by applying additional CZ gates among qubits that are not immediate neighbors,
               using a cyclic offset of 2.

    Note: Although the design is independent of the number of qubits, it is executed on a 10-qubit simulator, and expects
    80 features (10 qubits * 8 layers).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, reps: int = 8) -> None:
        """Initialize the Enhanced Cyclic Global Connectivity Feature Map v2.

        Args:
            n_qubits (int): Number of qubits, should be 10 for the current setup.
            alpha (float, optional): Scaling factor for RX rotations. Default is 0.5.
            beta (float, optional): Scaling factor for RZ rotations. Default is 0.5.
            reps (int, optional): Number of layers (re-uploading iterations). Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Enhanced Cyclic Global Connectivity Feature Map v2.

        The input data (80-dimensional) is cyclically partitioned into 8 layers. In each layer, every one of
        the 10 qubits encodes a unique feature using RX and RZ rotations with rotation angles computed as linear
        functions of the feature values. After the rotations, a two-phase entanglement block is implemented:
          Phase 1: Nearest-neighbor entanglement using CZ gates in a cyclic ring topology.
          Phase 2: Global connectivity is established via additional CZ gates among qubits that are not immediate neighbors
                   (using a cyclic offset of 2).

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        expected_dim = self.n_qubits * self.reps  # 10 qubits * 8 layers = 80 features
        if len(x) != expected_dim:
            raise ValueError(f"Input data dimension {len(x)} does not match expected dimension {expected_dim}.")

        # Loop over each of the 8 layers
        for layer in range(self.reps):
            # For each qubit, apply RX and RZ rotations with parameters based on the corresponding feature
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                feature_value = x[feature_index]
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])

            # Phase 1: Nearest-neighbor entanglement using CZ gates in a cyclic ring
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
            # Close the ring by connecting the last qubit with the first qubit
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Phase 2: Global connectivity entanglement using additional CZ gates among non-adjacent qubits
            # Here, we use an offset of 2 (cyclically) to entangle qubits that are not immediate neighbors.
            added_pairs = set()
            for i in range(self.n_qubits):
                j = (i + 2) % self.n_qubits
                pair = tuple(sorted((i, j)))
                if pair not in added_pairs:
                    qml.CZ(wires=[pair[0], pair[1]])
                    added_pairs.add(pair)
