import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformSumRZZDualEntanglerMap(BaseFeatureMap):
    """
    Uniform Sum RZZ Dual Entangler Map feature map.

    This feature map partitions an 80-dimensional normalized input into 10 groups using covariance analysis,
    grouping statistically correlated features together. For each qubit i, the operations are as follows:
      1. An Rx rotation is applied with an angle computed as
             angle = α_i * (2π * Σ_{j ∈ D^(1)_i} x_j + ε),
         where α_i is a fixed, non-trainable scaling factor (device-specific).

      2. A dual-layer entangling block with RZZ gates (implemented via the qml.IsingZZ gate):
           - Nearest-neighbor entanglement: an RZZ gate between qubit i and (i+1) mod n_qubits with
               angle = β_i * (2π * Σ_{j ∈ D^(n)_i} x_j + ε),
             where β_i is a device-specific scaling factor.

           - Next-nearest-neighbor entanglement: an RZZ gate between qubit i and (i+2) mod n_qubits with
               angle = γ_i * (2π * Σ_{j ∈ D^(nn)_i} x_j + ε),
             where γ_i is a device-specific scaling factor.

      3. A final Ry rotation is applied with an angle computed as
             angle = δ_i * (2π * Σ_{j ∈ D^(2)_i} x_j + ε),
         where δ_i is a device-specific scaling factor.

    By default (for n_qubits = 10), the 80 input features are partitioned into 10 blocks of 8 features as follows:
      - D^(1): indices 8*i, 8*i+1
      - D^(n): indices 8*i+2, 8*i+3
      - D^(nn): indices 8*i+4, 8*i+5
      - D^(2): indices 8*i+6, 8*i+7

    This non-trainable, linear encoding with hardware-aware scaling is designed for robustness on NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, epsilon: float = 1e-6,
                 d1: list = None, d_n: list = None, d_nn: list = None, d2: list = None,
                 alpha: list = None, beta: list = None, gamma: list = None, delta: list = None) -> None:
        """
        Initialize the Uniform Sum RZZ Dual Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists containing feature indices for the Rx rotation (Group D^(1)) for each qubit.
            d_n (list, optional): List of lists containing feature indices for the nearest-neighbor entangler (Group D^(n)).
            d_nn (list, optional): List of lists containing feature indices for the next-nearest-neighbor entangler (Group D^(nn)).
            d2 (list, optional): List of lists containing feature indices for the Ry rotation (Group D^(2)) for each qubit.
            alpha (list, optional): List of scaling factors α for the Rx rotations. Default is 1.0 for each qubit.
            beta (list, optional): List of scaling factors β for the nearest-neighbor RZZ gates. Default is 1.0 for each qubit.
            gamma (list, optional): List of scaling factors γ for the next-nearest-neighbor RZZ gates. Default is 1.0 for each qubit.
            delta (list, optional): List of scaling factors δ for the Ry rotations. Default is 1.0 for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.epsilon = epsilon

        # Default grouping: partition 80 features into 10 blocks of 8 features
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

        # Default scaling factors: if not provided, use 1.0 for each qubit
        if alpha is None:
            self.alpha = [1.0 for _ in range(n_qubits)]
        else:
            self.alpha = alpha

        if beta is None:
            self.beta = [1.0 for _ in range(n_qubits)]
        else:
            self.beta = beta

        if gamma is None:
            self.gamma = [1.0 for _ in range(n_qubits)]
        else:
            self.gamma = gamma

        if delta is None:
            self.delta = [1.0 for _ in range(n_qubits)]
        else:
            self.delta = delta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Uniform Sum RZZ Dual Entangler Map feature map.

        The input x is expected to be a one-dimensional numpy array with length equal to n_qubits * 8 (default 80 for 10 qubits).
        For each qubit, the rotation angles are computed as follows:
          - Rx rotation (initial encoding):
                angle = α_i * (2π * Σ_{j ∈ D^(1)_i} x_j + ε)

          - Nearest-neighbor RZZ gate (entangling):
                angle = β_i * (2π * Σ_{j ∈ D^(n)_i} x_j + ε)
                applied between qubit i and (i+1) mod n_qubits

          - Next-nearest-neighbor RZZ gate (entangling):
                angle = γ_i * (2π * Σ_{j ∈ D^(nn)_i} x_j + ε)
                applied between qubit i and (i+2) mod n_qubits

          - Ry rotation (final encoding):
                angle = δ_i * (2π * Σ_{j ∈ D^(2)_i} x_j + ε)

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")

        # Layer 1: Apply Rx rotations on each qubit using group D^(1)
        for qubit in range(self.n_qubits):
            sum_d1 = np.sum(x[self.d1[qubit]])
            angle_rx = self.alpha[qubit] * (2 * np.pi * sum_d1 + self.epsilon)
            qml.RX(phi=angle_rx, wires=[qubit])

        # Layer 2: Dual entangling block using RZZ gates (implemented via qml.IsingZZ)
        for qubit in range(self.n_qubits):
            # Nearest-neighbor RZZ gate: between qubit i and (i+1) mod n_qubits using group D^(n)
            sum_dn = np.sum(x[self.d_n[qubit]])
            angle_rzz_n = self.beta[qubit] * (2 * np.pi * sum_dn + self.epsilon)
            neighbor = (qubit + 1) % self.n_qubits
            qml.IsingZZ(phi=angle_rzz_n, wires=[qubit, neighbor])
            
            # Next-nearest-neighbor RZZ gate: between qubit i and (i+2) mod n_qubits using group D^(nn)
            sum_dnn = np.sum(x[self.d_nn[qubit]])
            angle_rzz_nn = self.gamma[qubit] * (2 * np.pi * sum_dnn + self.epsilon)
            nn_neighbor = (qubit + 2) % self.n_qubits
            qml.IsingZZ(phi=angle_rzz_nn, wires=[qubit, nn_neighbor])

        # Layer 3: Apply Ry rotations on each qubit using group D^(2)
        for qubit in range(self.n_qubits):
            sum_d2 = np.sum(x[self.d2[qubit]])
            angle_ry = self.delta[qubit] * (2 * np.pi * sum_d2 + self.epsilon)
            qml.RY(phi=angle_ry, wires=[qubit])
