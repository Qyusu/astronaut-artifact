import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicCovarianceOptimizedDualEntanglerMap(BaseFeatureMap):
    """
    Dynamic Covariance-Optimized Dual Entangler Map feature map.

    This feature map dynamically assigns groups of features to qubits based on covariance optimization.
    Each qubit is assumed to be allocated a block of 8 features (when n_qubits=10, the total input dimension is 80),
    which is further partitioned into four groups used in different circuit layers:
      - Group D^(1): features used for the initial Rx rotation.
      - Group D^(n): features used for the nearest-neighbor entangling RZZ gate.
      - Group D^(nn): features used for the next-nearest-neighbor entangling RZZ gate.
      - Group D^(2): features used for the final Ry rotation.

    For each qubit i, the rotation angle for a given gate is computed as:
      angle = 2π * (sum(x[j] for j in group) / (normalization_factor + ε))
    where the normalization_factor is computed from training data statistics and ε is a small constant to ensure
    numerical stability.

    The circuit is constructed in three layers:
      1. A layer of Rx rotations on each qubit using group D^(1).
      2. An entangling layer applying both nearest-neighbor and next-nearest-neighbor RZZ (IsingZZ) gates:
         - Nearest-neighbor RZZ between qubit i and (i+1) mod n_qubits using group D^(n).
         - Next-nearest-neighbor RZZ between qubit i and (i+2) mod n_qubits using group D^(nn).
      3. A layer of Ry rotations on each qubit using group D^(2).
    """

    def __init__(self, n_qubits: int = 10, epsilon: float = 1e-6,
                 d1: list = None, dn: list = None, dnn: list = None, d2: list = None,
                 norm1: list = None, norm_n: list = None, norm_nnn: list = None, norm2: list = None) -> None:
        """
        Initialize the Dynamic Covariance-Optimized Dual Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): A small regularization constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists containing feature indices for the Rx rotation (Group D^(1)) for each qubit.
            dn (list, optional): List of lists containing feature indices for the nearest-neighbor entangling gate (Group D^(n)) for each qubit.
            dnn (list, optional): List of lists containing feature indices for the next-nearest-neighbor entangling gate (Group D^(nn)) for each qubit.
            d2 (list, optional): List of lists containing feature indices for the Ry rotation (Group D^(2)) for each qubit.
            norm1 (list, optional): Normalization factors for Group D^(1) for each qubit.
            norm_n (list, optional): Normalization factors for Group D^(n) for each qubit.
            norm_nnn (list, optional): Normalization factors for Group D^(nn) for each qubit.
            norm2 (list, optional): Normalization factors for Group D^(2) for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.epsilon: float = epsilon

        # Define default dynamic groups if not provided, assuming 8 features per qubit.
        # For qubit i, features are taken from indices 8*i to 8*i+7.
        # Partition each block into 4 groups of 2 features each:
        #   Group D^(1): indices 8*i, 8*i+1
        #   Group D^(n): indices 8*i+2, 8*i+3
        #   Group D^(nn): indices 8*i+4, 8*i+5
        #   Group D^(2): indices 8*i+6, 8*i+7
        if d1 is None:
            self.d1 = [[8 * i + j for j in range(0, 2)] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if dn is None:
            self.dn = [[8 * i + j for j in range(2, 4)] for i in range(n_qubits)]
        else:
            self.dn = dn

        if dnn is None:
            self.dnn = [[8 * i + j for j in range(4, 6)] for i in range(n_qubits)]
        else:
            self.dnn = dnn

        if d2 is None:
            self.d2 = [[8 * i + j for j in range(6, 8)] for i in range(n_qubits)]
        else:
            self.d2 = d2

        # Set default normalization factors to 1.0 for each qubit if not provided
        if norm1 is None:
            self.norm1 = [1.0 for _ in range(n_qubits)]
        else:
            self.norm1 = norm1

        if norm_n is None:
            self.norm_n = [1.0 for _ in range(n_qubits)]
        else:
            self.norm_n = norm_n

        if norm_nnn is None:
            self.norm_nnn = [1.0 for _ in range(n_qubits)]
        else:
            self.norm_nnn = norm_nnn

        if norm2 is None:
            self.norm2 = [1.0 for _ in range(n_qubits)]
        else:
            self.norm2 = norm2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dynamic Covariance-Optimized Dual Entangler Map.

        The input x should be a one-dimensional numpy array with a length equal to n_qubits * 8 (default 80 when n_qubits=10).
        The features are partitioned into groups for different circuit layers:
          - Group D^(1) for the initial Rx rotations.
          - Group D^(n) for nearest-neighbor entangling via RZZ (IsingZZ) gates.
          - Group D^(nn) for next-nearest-neighbor entangling via RZZ (IsingZZ) gates.
          - Group D^(2) for the final Ry rotations.

        For each qubit i, the rotation angle is computed as:
            angle = 2π * (sum(x[j] for j in group) / (normalization_factor + ε))

        Args:
            x (np.ndarray): Input feature vector. Expected shape is (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")

        # Layer 1: Apply Rx rotations on each qubit using Group D^(1)
        for qubit in range(self.n_qubits):
            indices = self.d1[qubit]
            group_sum = np.sum(x[indices])
            angle_rx = 2 * np.pi * (group_sum / (self.norm1[qubit] + self.epsilon))
            qml.RX(phi=angle_rx, wires=[qubit])

        # Layer 2: Entangling layers
        for qubit in range(self.n_qubits):
            # Nearest-neighbor entangling: RZZ gate between qubit and (qubit+1)%n_qubits using Group D^(n)
            indices_nn = self.dn[qubit]
            group_sum_nn = np.sum(x[indices_nn])
            angle_nn = 2 * np.pi * (group_sum_nn / (self.norm_n[qubit] + self.epsilon))
            next_qubit = (qubit + 1) % self.n_qubits
            qml.IsingZZ(phi=angle_nn, wires=[qubit, next_qubit])

            # Next-nearest-neighbor entangling: RZZ gate between qubit and (qubit+2)%n_qubits using Group D^(nn)
            indices_nnn = self.dnn[qubit]
            group_sum_nnn = np.sum(x[indices_nnn])
            angle_nnn = 2 * np.pi * (group_sum_nnn / (self.norm_nnn[qubit] + self.epsilon))
            next_next_qubit = (qubit + 2) % self.n_qubits
            qml.IsingZZ(phi=angle_nnn, wires=[qubit, next_next_qubit])

        # Layer 3: Apply Ry rotations on each qubit using Group D^(2)
        for qubit in range(self.n_qubits):
            indices = self.d2[qubit]
            group_sum = np.sum(x[indices])
            angle_ry = 2 * np.pi * (group_sum / (self.norm2[qubit] + self.epsilon))
            qml.RY(phi=angle_ry, wires=[qubit])
