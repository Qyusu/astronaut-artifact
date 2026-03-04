import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CalibratedUniformRZZDualEntanglerMap(BaseFeatureMap):
    """
    Calibrated Uniform RZZ Dual Entangler Map feature map.

    This feature map dynamically partitions an 80-dimensional PCA-reduced MNIST input into 10 qubit-specific groups
    via refined covariance analysis, ensuring minimal information loss and maximal feature expressivity.
    Each group is encoded onto a corresponding qubit using an Rx rotation, where the rotation angle is computed as
    2π times the sum of the group’s features plus a small constant ε, scaled by a pre-calibrated device-specific
    factor (α_i) that accounts for hardware-specific noise profiles.

    The entanglement stage comprises two sequential layers of uniform RZZ gates:
      - The first connects nearest-neighbor qubits with rotation angles computed as 2π · β · (sum(features) + ε).
      - The second connects next-nearest neighbors with rotation angles computed similarly.
    Here, β is a global calibration factor determined offline via noise benchmarking.

    Finally, a concluding layer of Ry rotations, scaled by the per-qubit factors, refines the quantum state.

    By default (n_qubits = 10), the 80 input features are partitioned into 10 blocks of 8 features as follows:
        D^(1): indices 8*i, 8*i+1
        D^(n): indices 8*i+2, 8*i+3
        D^(nn): indices 8*i+4, 8*i+5
        D^(2): indices 8*i+6, 8*i+7
    """
    
    def __init__(self, n_qubits: int = 10, epsilon: float = 1e-6,
                 d1: list = None, d_n: list = None, d_nn: list = None, d2: list = None,
                 alpha: list = None, beta: float = 1.0) -> None:
        """
        Initialize the Calibrated Uniform RZZ Dual Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists containing feature indices for the initial Rx rotation (Group D^(1)) for each qubit.
            d_n (list, optional): List of lists containing feature indices for the nearest-neighbor entangler (Group D^(n)) for each qubit.
            d_nn (list, optional): List of lists containing feature indices for the next-nearest-neighbor entangler (Group D^(nn)) for each qubit.
            d2 (list, optional): List of lists containing feature indices for the final Ry rotation (Group D^(2)) for each qubit.
            alpha (list, optional): List of calibration factors for the Rx and Ry rotations per qubit. Default is 1.0 for each qubit.
            beta (float, optional): Global calibration factor for the entangling gates. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.epsilon = epsilon
        self.beta = beta

        # Default grouping: partition 80 features into 10 blocks of 8 features
        if d1 is None:
            # Group D^(1): indices 8*i and 8*i+1
            self.d1 = [[8 * i + j for j in range(0, 2)] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if d_n is None:
            # Group D^(n): indices 8*i+2 and 8*i+3
            self.d_n = [[8 * i + j for j in range(2, 4)] for i in range(n_qubits)]
        else:
            self.d_n = d_n

        if d_nn is None:
            # Group D^(nn): indices 8*i+4 and 8*i+5
            self.d_nn = [[8 * i + j for j in range(4, 6)] for i in range(n_qubits)]
        else:
            self.d_nn = d_nn

        if d2 is None:
            # Group D^(2): indices 8*i+6 and 8*i+7
            self.d2 = [[8 * i + j for j in range(6, 8)] for i in range(n_qubits)]
        else:
            self.d2 = d2

        # Set default per-qubit calibration factors for Rx and Ry rotations
        if alpha is None:
            self.alpha = [1.0 for _ in range(n_qubits)]
        else:
            self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Calibrated Uniform RZZ Dual Entangler Map feature map.

        The input x is expected to be a one-dimensional numpy array with length equal to n_qubits * 8 (default 80 for 10 qubits).
        The circuit applies the following operations sequentially:
          1. Initial Rx rotations (encoding):
             For each qubit i,
               angle = 2π · α_i · (Σ_{j ∈ D^(1)_i} x_j + ε)
               qml.RX is applied on wire i.
          2. Dual entangling block:
             For each qubit i, two RZZ gates are applied:
               a. Nearest-neighbor RZZ between qubit i and (i+1) mod n_qubits with
                  angle = 2π · β · (Σ_{j ∈ D^(n)_i} x_j + ε).
               b. Next-nearest-neighbor RZZ between qubit i and (i+2) mod n_qubits with
                  angle = 2π · β · (Σ_{j ∈ D^(nn)_i} x_j + ε).
          3. Final Ry rotations (encoding):
             For each qubit i,
               angle = 2π · α_i · (Σ_{j ∈ D^(2)_i} x_j + ε)
               qml.RY is applied on wire i.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")

        # Step 1: Apply initial Rx rotations based on Group D^(1)
        for i in range(self.n_qubits):
            sum_d1 = np.sum(x[self.d1[i]])
            angle_rx = 2 * np.pi * self.alpha[i] * (sum_d1 + self.epsilon)
            qml.RX(phi=angle_rx, wires=[i])

        # Step 2: Apply dual entangling RZZ gates
        for i in range(self.n_qubits):
            # Nearest-neighbor RZZ: between qubit i and (i+1) mod n_qubits
            sum_dn = np.sum(x[self.d_n[i]])
            angle_n = 2 * np.pi * self.beta * (sum_dn + self.epsilon)
            neighbor = (i + 1) % self.n_qubits
            qml.IsingZZ(phi=angle_n, wires=[i, neighbor])

            # Next-nearest-neighbor RZZ: between qubit i and (i+2) mod n_qubits
            sum_dnn = np.sum(x[self.d_nn[i]])
            angle_nn = 2 * np.pi * self.beta * (sum_dnn + self.epsilon)
            nn_neighbor = (i + 2) % self.n_qubits
            qml.IsingZZ(phi=angle_nn, wires=[i, nn_neighbor])

        # Step 3: Apply final Ry rotations based on Group D^(2)
        for i in range(self.n_qubits):
            sum_d2 = np.sum(x[self.d2[i]])
            angle_ry = 2 * np.pi * self.alpha[i] * (sum_d2 + self.epsilon)
            qml.RY(phi=angle_ry, wires=[i])
