import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternateDualBranchInterleavedGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Alternate Dual-Branch Interleaved with Global Entanglement feature map.

    This feature map takes an 80-dimensional input vector and splits it into two branches:
      - Branch A: 40 odd-indexed features (interpreted as the 1st, 3rd, 5th, ... when using 1-indexing).
      - Branch B: 40 even-indexed features (interpreted as the 2nd, 4th, 6th, ... when using 1-indexing).
    Each of the 10 qubits encodes 8 features in total (4 from Branch A and 4 from Branch B).

    For each qubit q:
      - Apply branch A rotations in the cyclic order: Rz, Rx, Rz, Rx with angles given by π * feature_value.
      - Apply branch B rotations in the cyclic order: Rx, Rz, Rx, Rz with angles given by π * feature_value.

    After encoding, a complete global entanglement layer is applied by executing controlled-Z (CZ) gates between
    every pair of qubits, followed by a layer of Hadamard gates to create a uniform superposition.

    The circuit structure is modular so that if the number of qubits is changed, the input vector should have a length
    of 8 * n_qubits.

    Expected input:
      x : np.ndarray of shape (8 * n_qubits,) with feature values normalized to [0.0, 1.0].
      For a 10-qubit system, x should have 80 features.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Alternate Dual-Branch Interleaved with Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For example, use 10 for an 80-dimensional input vector.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternate Dual-Branch Interleaved with Global Entanglement feature map.

        Steps:
          1. Verify that the input vector x has the correct length of 8 * n_qubits.
          2. Split x into two branches:
               - Branch A: odd-indexed features (x[0], x[2], x[4], ...).
               - Branch B: even-indexed features (x[1], x[3], x[5], ...).
          3. For each qubit q, assign 4 features from Branch A and 4 features from Branch B:
               - For Branch A, apply rotations in the order: Rz, Rx, Rz, Rx (with angles = π * feature_value).
               - For Branch B, apply rotations in the order: Rx, Rz, Rx, Rz (with angles = π * feature_value).
          4. Apply a complete global entanglement layer by placing a CZ gate between every unique pair of qubits.
          5. Apply a Hadamard gate on each qubit to generate a uniform superposition.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        total_features: int = x.shape[0]
        expected_features: int = 8 * self.n_qubits
        if total_features != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {total_features}.")

        # Split the input vector into Branch A and Branch B
        # Assuming 1-indexed description: Branch A gets the odd-indexed features, and Branch B gets the even-indexed features.
        # In 0-indexed Python, this corresponds to:
        #   - Branch A: x[0], x[2], x[4], ...
        #   - Branch B: x[1], x[3], x[5], ...
        branch_A: np.ndarray = x[0::2]  # 40 features if n_qubits is 10
        branch_B: np.ndarray = x[1::2]  # 40 features if n_qubits is 10

        # Each qubit encodes 4 features from Branch A and 4 features from Branch B
        for qubit in range(self.n_qubits):
            # Determine the slice for branch A and branch B features for this qubit
            start_A: int = qubit * 4
            end_A: int = start_A + 4
            start_B: int = qubit * 4
            end_B: int = start_B + 4
            features_A: np.ndarray = branch_A[start_A:end_A]
            features_B: np.ndarray = branch_B[start_B:end_B]

            # Apply Branch A rotations in the order: Rz, Rx, Rz, Rx
            for idx, feature in enumerate(features_A):
                angle: float = np.pi * feature
                if idx % 2 == 0:  # idx 0 and 2: use Rz
                    qml.RZ(phi=angle, wires=[qubit])
                else:             # idx 1 and 3: use RX
                    qml.RX(phi=angle, wires=[qubit])

            # Apply Branch B rotations in the order: Rx, Rz, Rx, Rz
            for idx, feature in enumerate(features_B):
                angle: float = np.pi * feature
                if idx % 2 == 0:  # idx 0 and 2: use RX
                    qml.RX(phi=angle, wires=[qubit])
                else:             # idx 1 and 3: use RZ
                    qml.RZ(phi=angle, wires=[qubit])

        # Apply complete global entanglement: CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Apply a layer of Hadamard gates on all qubits to create a uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
