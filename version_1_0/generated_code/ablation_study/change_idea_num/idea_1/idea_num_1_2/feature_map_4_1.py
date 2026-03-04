import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedCovarianceOptimizedDualEntanglerMap(BaseFeatureMap):
    """
    Simplified Covariance-Optimized Dual Entangler Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 qubit-specific groups using a
    simplified covariance-based clustering. For each qubit, the circuit performs the following operations:
      1. An Rx rotation with an angle computed as 2π times the sum of the features in group D^(1) augmented
         by a small ε for numerical stability.
      2. A dual entangling block comprising two layers of IsingZZ (RZZ) gates:
           - Nearest-neighbor entanglement (between qubit i and (i+1) mod n_qubits) using group D^(n).
           - Next-nearest-neighbor entanglement (between qubit i and (i+2) mod n_qubits) using group D^(nn).
      3. A final Ry rotation with an angle computed from the sum of features in group D^(2) (also augmented by ε).

    By default (for n_qubits=10), the 80 input features are split into 10 blocks of 8 features each and partitioned as:
        D^(1): features at indices 8*i and 8*i+1
        D^(n): features at indices 8*i+2 and 8*i+3
        D^(nn): features at indices 8*i+4 and 8*i+5
        D^(2): features at indices 8*i+6 and 8*i+7

    The rotation angles are computed as:
        angle = 2π * (sum(x[j] for j in group) + ε)
    """

    def __init__(self, n_qubits: int = 10, epsilon: float = 1e-6, 
                 d1: list = None, d_n: list = None, d_nn: list = None, d2: list = None) -> None:
        """
        Initialize the Simplified Covariance-Optimized Dual Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): Small regularization constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists, with each sub-list containing the feature indices for the Rx rotation (Group D^(1)) for each qubit.
            d_n (list, optional): List of lists for the nearest-neighbor entangler (Group D^(n)) for each qubit.
            d_nn (list, optional): List of lists for the next-nearest-neighbor entangler (Group D^(nn)) for each qubit.
            d2 (list, optional): List of lists for the Ry rotation (Group D^(2)) for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.epsilon: float = epsilon

        # Set default grouping if not provided. Each qubit gets 8 features from the 80-dimensional input.
        if d1 is None:
            # Group D^(1): first 2 features for each qubit
            self.d1 = [[8 * i + j for j in range(0, 2)] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if d_n is None:
            # Group D^(n): next 2 features (indices 8*i+2, 8*i+3) for nearest-neighbor entanglement
            self.d_n = [[8 * i + j for j in range(2, 4)] for i in range(n_qubits)]
        else:
            self.d_n = d_n

        if d_nn is None:
            # Group D^(nn): following 2 features (indices 8*i+4, 8*i+5) for next-nearest-neighbor entanglement
            self.d_nn = [[8 * i + j for j in range(4, 6)] for i in range(n_qubits)]
        else:
            self.d_nn = d_nn

        if d2 is None:
            # Group D^(2): last 2 features (indices 8*i+6, 8*i+7) for the final Ry rotation
            self.d2 = [[8 * i + j for j in range(6, 8)] for i in range(n_qubits)]
        else:
            self.d2 = d2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Simplified Covariance-Optimized Dual Entangler Map.

        The input x is expected to be a one-dimensional numpy array with length equal to n_qubits * 8 (default 80 for 10 qubits).
        For each qubit i, the rotation angles are computed as:
            angle = 2π * (sum(x[j] for j in group) + ε)
        with groups defined as:
          - D^(1) for the Rx rotation,
          - D^(n) for the nearest-neighbor entangling gate,
          - D^(nn) for the next-nearest-neighbor entangling gate,
          - D^(2) for the Ry rotation.

        The circuit applies the following layers in order:
          1. Rx rotations (first layer) on each qubit.
          2. Dual entangling block using IsingZZ gates:
             - Nearest-neighbor entanglement between qubit i and (i+1) mod n_qubits using group D^(n).
             - Next-nearest-neighbor entanglement between qubit i and (i+2) mod n_qubits using group D^(nn).
          3. Ry rotations (final layer) on each qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits*8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")

        # Layer 1: Apply Rx rotations for each qubit using group D^(1)
        for qubit in range(self.n_qubits):
            group_indices = self.d1[qubit]
            angle_rx = 2 * np.pi * (np.sum(x[group_indices]) + self.epsilon)
            qml.RX(phi=angle_rx, wires=[qubit])

        # Layer 2: Dual entangling block
        for qubit in range(self.n_qubits):
            # Nearest-neighbor entanglement using group D^(n)
            group_indices_n = self.d_n[qubit]
            angle_n = 2 * np.pi * (np.sum(x[group_indices_n]) + self.epsilon)
            neighbor = (qubit + 1) % self.n_qubits
            qml.IsingZZ(phi=angle_n, wires=[qubit, neighbor])
            
            # Next-nearest-neighbor entanglement using group D^(nn)
            group_indices_nn = self.d_nn[qubit]
            angle_nn = 2 * np.pi * (np.sum(x[group_indices_nn]) + self.epsilon)
            nn_neighbor = (qubit + 2) % self.n_qubits
            qml.IsingZZ(phi=angle_nn, wires=[qubit, nn_neighbor])

        # Layer 3: Apply Ry rotations for each qubit using group D^(2)
        for qubit in range(self.n_qubits):
            group_indices = self.d2[qubit]
            angle_ry = 2 * np.pi * (np.sum(x[group_indices]) + self.epsilon)
            qml.RY(phi=angle_ry, wires=[qubit])
