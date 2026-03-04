import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class CyclicQuadInterleavedHybridEntanglement(BaseFeatureMap):
    """
    Cyclic Quad-Interleaved Hybrid Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced MNIST input into a quantum state. The input features,
    assumed to be sorted in descending order by their PCA eigenvalue magnitudes, are evenly distributed among the
    qubits such that each qubit receives 8 features. These 8 features are partitioned into four consecutive blocks
    of 2 features each:

      Block 1: Features 1-2 are encoded using a cyclic rotation sequence R_y then R_z.
      Block 2: Features 3-4 are encoded using a cyclic rotation sequence R_z then R_x.
      Block 3: Features 5-6 are encoded using a cyclic rotation sequence R_x then R_y.
      Block 4: Features 7-8 are encoded using a cyclic rotation sequence R_y then R_x.

    Between these rotation blocks, three different entanglement layers are applied:
      U_ent^(1, NN): A nearest-neighbor entanglement layer using CZ gates arranged in a ring topology.
      U_ent^(2, FC): A fully-connected entanglement layer using CZ gates between every pair of qubits.
      U_ent^(3, SWAP): A SWAP network-based entanglement layer that applies SWAP gates in an alternating pattern to mix qubit states.

    The overall circuit is constructed as:

      |Φ(x)⟩ = U_rot^(4) • U_ent^(3, SWAP) • U_rot^(3) • U_ent^(2, FC) • U_rot^(2) • U_ent^(1, NN) • U_rot^(1) |0⟩^(⊗n)

    All rotations are fixed and linear, with rotation angles set to π multiplied by the normalized input feature values.

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the CyclicQuadInterleavedHybridEntanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The 80-dimensional input vector is divided evenly among the qubits (8 features per qubit).
        For each qubit q, the 8 features (sorted by PCA importance) are partitioned into four blocks of 2 features each:
          Block 1 (features 1-2): Apply rotations in the order R_y then R_z.
          Block 2 (features 3-4): Apply rotations in the order R_z then R_x.
          Block 3 (features 5-6): Apply rotations in the order R_x then R_y.
          Block 4 (features 7-8): Apply rotations in the order R_y then R_x.

        Between these rotation blocks, different entanglement layers are applied:
          After Block 1: Nearest-neighbor entanglement (ring topology using CZ gates).
          After Block 2: Fully-connected entanglement (CZ gates between every pair of qubits).
          After Block 3: SWAP network-based entanglement (SWAP gates in an alternating pattern).

        Args:
            x (np.ndarray): 1D input data array of shape (n_qubits * 8,). For a 10-qubit system, expected shape is (80,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        # For each qubit, assign 8 features
        features_per_qubit = 8

        # Block 1: Apply rotations with cyclic order: R_y then R_z using features 0 and 1
        for qubit in range(self.n_qubits):
            base_idx = qubit * features_per_qubit
            # First two features
            f1 = x[base_idx]       
            f2 = x[base_idx + 1]
            qml.RY(phi=np.pi * f1, wires=[qubit])
            qml.RZ(phi=np.pi * f2, wires=[qubit])

        # Entanglement Layer 1: Nearest-neighbor entanglement (ring topology using CZ gates)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # Block 2: Apply rotations with cyclic order: R_z then R_x using features 2 and 3
        for qubit in range(self.n_qubits):
            base_idx = qubit * features_per_qubit
            f3 = x[base_idx + 2]
            f4 = x[base_idx + 3]
            qml.RZ(phi=np.pi * f3, wires=[qubit])
            qml.RX(phi=np.pi * f4, wires=[qubit])

        # Entanglement Layer 2: Fully-connected entanglement using CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Block 3: Apply rotations with cyclic order: R_x then R_y using features 4 and 5
        for qubit in range(self.n_qubits):
            base_idx = qubit * features_per_qubit
            f5 = x[base_idx + 4]
            f6 = x[base_idx + 5]
            qml.RX(phi=np.pi * f5, wires=[qubit])
            qml.RY(phi=np.pi * f6, wires=[qubit])

        # Entanglement Layer 3: SWAP network-based entanglement layer
        # Implement a simple SWAP network by applying SWAP gates in two alternating rounds:
        # First round: even-indexed pairs
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])
        # Second round: odd-indexed pairs
        for i in range(1, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

        # Block 4: Apply rotations with cyclic order: R_y then R_x using features 6 and 7
        for qubit in range(self.n_qubits):
            base_idx = qubit * features_per_qubit
            f7 = x[base_idx + 6]
            f8 = x[base_idx + 7]
            qml.RY(phi=np.pi * f7, wires=[qubit])
            qml.RX(phi=np.pi * f8, wires=[qubit])
