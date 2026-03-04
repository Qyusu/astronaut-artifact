import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AverageNormalizedCRZDualEntanglerMap(BaseFeatureMap):
    """
    Average-Normalized CRZ Dual Entangler Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 qubit-specific groups using
    covariance analysis. For each qubit i, the input features are divided into four groups:
      - D^(1): for the initial Rx rotation.
      - D^(n): for the nearest-neighbor entanglement via CRZ gates.
      - D^(nn): for the next-nearest-neighbor entanglement via CRZ gates.
      - D^(2): for the final Ry rotation.

    The rotation angles for each gate are computed as follows:
      angle = 2π · ( (Σ (w_j * x_j))/(Σ w_j) + ε )
    where the summation is taken over the features in the corresponding group, and ε is a small constant
    added for numerical stability. When the weights (w_j) are set to unity, this operation computes a simple
    arithmetic mean of the features in the group.

    By default, for n_qubits = 10, the 80 features are divided into 10 blocks of 8 features each and partitioned as:
      - D^(1): indices 8*i, 8*i+1
      - D^(n): indices 8*i+2, 8*i+3
      - D^(nn): indices 8*i+4, 8*i+5
      - D^(2): indices 8*i+6, 8*i+7

    The circuit applies these operations in the following order:
      1. An initial layer of Rx rotations using the D^(1) groups.
      2. A dual entangling block applying CRZ gates:
            - Nearest-neighbor CRZ between qubit i and (i+1) mod n_qubits using D^(n).
            - Next-nearest-neighbor CRZ between qubit i and (i+2) mod n_qubits using D^(nn).
      3. A final layer of Ry rotations using the D^(2) groups.

    All operations use an average-normalization (weighted average) where default weights are unity unless
    specified otherwise.
    """
    
    def __init__(self, n_qubits: int = 10,
                 epsilon: float = 1e-6,
                 d1: list = None,
                 d2: list = None,
                 d_n: list = None,
                 d_nn: list = None,
                 w1: list = None,
                 w2: list = None,
                 w_n: list = None,
                 w_nn: list = None) -> None:
        """
        Initialize the Average-Normalized CRZ Dual Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists containing feature indices for the Rx rotation (Group D^(1)) for each qubit.
            d2 (list, optional): List of lists containing feature indices for the Ry rotation (Group D^(2)) for each qubit.
            d_n (list, optional): List of lists containing feature indices for the nearest-neighbor CRZ gate (Group D^(n)) for each qubit.
            d_nn (list, optional): List of lists containing feature indices for the next-nearest-neighbor CRZ gate (Group D^(nn)) for each qubit.
            w1 (list, optional): List of weight lists for Group D^(1) for each qubit. Default is all ones.
            w2 (list, optional): List of weight lists for Group D^(2) for each qubit. Default is all ones.
            w_n (list, optional): List of weight lists for Group D^(n) for each qubit. Default is all ones.
            w_nn (list, optional): List of weight lists for Group D^(nn) for each qubit. Default is all ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.epsilon = epsilon

        # Default grouping: partition 80 features into 10 blocks of 8 features each
        if d1 is None:
            # Group D^(1): first 2 features for each qubit
            self.d1 = [[8 * i + j for j in range(0, 2)] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if d_n is None:
            # Group D^(n): next 2 features for nearest-neighbor entanglement
            self.d_n = [[8 * i + j for j in range(2, 4)] for i in range(n_qubits)]
        else:
            self.d_n = d_n

        if d_nn is None:
            # Group D^(nn): following 2 features for next-nearest-neighbor entanglement
            self.d_nn = [[8 * i + j for j in range(4, 6)] for i in range(n_qubits)]
        else:
            self.d_nn = d_nn

        if d2 is None:
            # Group D^(2): last 2 features for the Ry rotation
            self.d2 = [[8 * i + j for j in range(6, 8)] for i in range(n_qubits)]
        else:
            self.d2 = d2

        # Default weights: if not provided, set all weights to 1.0 for each feature in the corresponding group
        if w1 is None:
            self.w1 = [[1.0 for _ in group] for group in self.d1]
        else:
            self.w1 = w1

        if w_n is None:
            self.w_n = [[1.0 for _ in group] for group in self.d_n]
        else:
            self.w_n = w_n

        if w_nn is None:
            self.w_nn = [[1.0 for _ in group] for group in self.d_nn]
        else:
            self.w_nn = w_nn

        if w2 is None:
            self.w2 = [[1.0 for _ in group] for group in self.d2]
        else:
            self.w2 = w2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Average-Normalized CRZ Dual Entangler Map feature map.

        The input x should be a one-dimensional numpy array with length equal to n_qubits * 8 (default 80 for 10 qubits).
        For each qubit, the rotation angles are computed using an average (or covariance-weighted average) of the
        assigned features for each group, with a small constant ε added for numerical stability.

        The rotations are applied as follows:
          1. Initial Rx rotations using features from group D^(1):
               angle = 2π * ( (Σ_{j∈D^(1)} (w_j^(1) * x_j))/(Σ_{j∈D^(1)} w_j^(1)) + ε )
          2. Dual entangling block using CRZ gates:
               - Nearest-neighbor CRZ between qubit i and (i+1) with angle computed from group D^(n)
               - Next-nearest-neighbor CRZ between qubit i and (i+2) with angle computed from group D^(nn)
          3. Final Ry rotations using features from group D^(2):
               angle = 2π * ( (Σ_{j∈D^(2)} (w_j^(2) * x_j))/(Σ_{j∈D^(2)} w_j^(2)) + ε )

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")

        # Helper function to compute weighted average
        def weighted_average(indices, weights):
            weighted_sum = sum(x[idx] * wt for idx, wt in zip(indices, weights))
            total_weight = sum(weights)
            return weighted_sum / total_weight if total_weight != 0 else 0

        # Layer 1: Initial Rx rotations using group D^(1)
        for qubit in range(self.n_qubits):
            avg_val = weighted_average(self.d1[qubit], self.w1[qubit])
            angle_rx = 2 * np.pi * (avg_val + self.epsilon)
            qml.RX(phi=angle_rx, wires=[qubit])

        # Layer 2: Dual entangling block using CRZ gates
        for qubit in range(self.n_qubits):
            # Nearest-neighbor CRZ gate between qubit and (qubit+1) mod n_qubits using group D^(n)
            avg_n = weighted_average(self.d_n[qubit], self.w_n[qubit])
            angle_crz_n = 2 * np.pi * (avg_n + self.epsilon)
            neighbor = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=angle_crz_n, wires=[qubit, neighbor])
            
            # Next-nearest-neighbor CRZ gate between qubit and (qubit+2) mod n_qubits using group D^(nn)
            avg_nn = weighted_average(self.d_nn[qubit], self.w_nn[qubit])
            angle_crz_nn = 2 * np.pi * (avg_nn + self.epsilon)
            nn_neighbor = (qubit + 2) % self.n_qubits
            qml.CRZ(phi=angle_crz_nn, wires=[qubit, nn_neighbor])

        # Layer 3: Final Ry rotations using group D^(2)
        for qubit in range(self.n_qubits):
            avg_val = weighted_average(self.d2[qubit], self.w2[qubit])
            angle_ry = 2 * np.pi * (avg_val + self.epsilon)
            qml.RY(phi=angle_ry, wires=[qubit])
