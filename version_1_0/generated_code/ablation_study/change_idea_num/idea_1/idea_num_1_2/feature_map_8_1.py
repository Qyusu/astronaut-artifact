import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StandardizedUniformRZZDualEntanglerMap(BaseFeatureMap):
    """
    Standardized Uniform RZZ Dual Entangler Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced MNIST input into 10 qubit-specific groups via covariance analysis,
    ensuring that highly correlated features are grouped together. Each qubit is initially encoded with an Rx rotation,
    where the rotation angle is computed as:
        angle = 2π * ((1/|D^(1)_i|) ∑_{j ∈ D^(1)_i} x_j + ε),
    with an added small constant ε for numerical stability.

    Next, a dual entangling block is applied. For each qubit i, two RZZ (IsingZZ) gates are applied:
      - A nearest-neighbor gate connecting qubit i and (i+1) mod n_qubits with rotation angle:
            angle = 2π * ((1/|D^(n)_i|) ∑_{j ∈ D^(n)_i} x_j + ε).
      - A next-nearest-neighbor gate connecting qubit i and (i+2) mod n_qubits with rotation angle:
            angle = 2π * ((1/|D^(nn)_i|) ∑_{j ∈ D^(nn)_i} x_j + ε).

    Finally, a concluding Ry rotation is applied for each qubit with angle:
            angle = 2π * ((1/|D^(2)_i|) ∑_{j ∈ D^(2)_i} x_j + ε).

    By default for n_qubits = 10 (80-dimensional input), the features are partitioned as follows:
      - D^(1): indices 8*i, 8*i+1
      - D^(n): indices 8*i+2, 8*i+3
      - D^(nn): indices 8*i+4, 8*i+5
      - D^(2): indices 8*i+6, 8*i+7
    An optional normalization by the group size (i.e. averaging) standardizes the rotation angles across qubits.
    """

    def __init__(self, n_qubits: int = 10, epsilon: float = 1e-6,
                 d1: list = None, d_n: list = None,
                 d_nn: list = None, d2: list = None) -> None:
        """
        Initialize the Standardized Uniform RZZ Dual Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists containing feature indices for the initial Rx rotation (Group D^(1)) for each qubit.
            d_n (list, optional): List of lists containing feature indices for the nearest-neighbor entangler (Group D^(n)) for each qubit.
            d_nn (list, optional): List of lists containing feature indices for the next-nearest-neighbor entangler (Group D^(nn)) for each qubit.
            d2 (list, optional): List of lists containing feature indices for the final Ry rotation (Group D^(2)) for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.epsilon: float = epsilon

        # Default grouping: partition 80 features into 10 blocks of 8 features each
        if d1 is None:
            # Group D^(1): features at indices 8*i and 8*i+1
            self.d1 = [[8 * i + j for j in range(0, 2)] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if d_n is None:
            # Group D^(n): features at indices 8*i+2 and 8*i+3
            self.d_n = [[8 * i + j for j in range(2, 4)] for i in range(n_qubits)]
        else:
            self.d_n = d_n

        if d_nn is None:
            # Group D^(nn): features at indices 8*i+4 and 8*i+5
            self.d_nn = [[8 * i + j for j in range(4, 6)] for i in range(n_qubits)]
        else:
            self.d_nn = d_nn

        if d2 is None:
            # Group D^(2): features at indices 8*i+6 and 8*i+7
            self.d2 = [[8 * i + j for j in range(6, 8)] for i in range(n_qubits)]
        else:
            self.d2 = d2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Standardized Uniform RZZ Dual Entangler Map feature map.

        The input x is expected to be a one-dimensional numpy array with length equal to n_qubits * 8 (default 80 for 10 qubits).
        For each qubit i, the rotation angles are computed by averaging the features in the designated group and adding ε,
        then scaling by 2π. The circuit applies the following layers sequentially:
          1. An initial layer of Rx rotations using group D^(1):
             angle = 2π * ((Σ_{j ∈ D^(1)_i} x_j / |D^(1)_i|) + ε).
          2. A dual entangling block where for each qubit i:
             - A nearest-neighbor RZZ gate is applied between qubit i and (i+1) mod n_qubits using group D^(n):
               angle = 2π * ((Σ_{j ∈ D^(n)_i} x_j / |D^(n)_i|) + ε).
             - A next-nearest-neighbor RZZ gate is applied between qubit i and (i+2) mod n_qubits using group D^(nn):
               angle = 2π * ((Σ_{j ∈ D^(nn)_i} x_j / |D^(nn)_i|) + ε).
          3. A final layer of Ry rotations using group D^(2):
             angle = 2π * ((Σ_{j ∈ D^(2)_i} x_j / |D^(2)_i|) + ε).

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim: int = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")
        
        # Layer 1: Apply initial Rx rotations for each qubit using group D^(1)
        for i in range(self.n_qubits):
            indices = self.d1[i]
            group_sum = np.sum(x[indices])
            group_mean = group_sum / len(indices)
            angle_rx = 2 * np.pi * (group_mean + self.epsilon)
            qml.RX(phi=angle_rx, wires=[i])
        
        # Layer 2: Dual entangling block with RZZ gates
        for i in range(self.n_qubits):
            # Nearest-neighbor RZZ between qubit i and (i+1) mod n_qubits using group D^(n)
            indices_n = self.d_n[i]
            group_sum_n = np.sum(x[indices_n])
            group_mean_n = group_sum_n / len(indices_n)
            angle_n = 2 * np.pi * (group_mean_n + self.epsilon)
            neighbor = (i + 1) % self.n_qubits
            qml.IsingZZ(phi=angle_n, wires=[i, neighbor])
            
            # Next-nearest-neighbor RZZ between qubit i and (i+2) mod n_qubits using group D^(nn)
            indices_nn = self.d_nn[i]
            group_sum_nn = np.sum(x[indices_nn])
            group_mean_nn = group_sum_nn / len(indices_nn)
            angle_nn = 2 * np.pi * (group_mean_nn + self.epsilon)
            nn_neighbor = (i + 2) % self.n_qubits
            qml.IsingZZ(phi=angle_nn, wires=[i, nn_neighbor])
        
        # Layer 3: Apply final Ry rotations for each qubit using group D^(2)
        for i in range(self.n_qubits):
            indices = self.d2[i]
            group_sum = np.sum(x[indices])
            group_mean = group_sum / len(indices)
            angle_ry = 2 * np.pi * (group_mean + self.epsilon)
            qml.RY(phi=angle_ry, wires=[i])
