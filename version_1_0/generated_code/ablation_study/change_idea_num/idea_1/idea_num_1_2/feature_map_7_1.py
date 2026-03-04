import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridCalibratedDualEntanglerMap(BaseFeatureMap):
    """
    Hybrid Calibrated Dual Entangler Map feature map.

    This feature map segments an 80-dimensional PCA-reduced input into 10 qubit-specific groups using refined
    covariance analysis, with adjustments based on device noise profiles and trace distance metrics. Each qubit
    is initially encoded via an Rx rotation with an angle computed as:
        angle_rx = 2π · α_i · (sum(x_j for j in D^(1)_i) + ε),
    where α_i are device-specific calibration factors obtained via noise benchmarking.

    The entangling stage is composed of two layers:
      - Nearest-neighbor entangler: For each qubit i, a gate connects qubit i and qubit (i+1) mod n_qubits. For
        even-indexed qubits (i mod 2 == 0) the gate is an RZZ (implemented via qml.IsingZZ), and for odd-indexed
        qubits it is a CRZ (qml.CRZ). The rotation angle is computed as:
            angle_n = 2π · κ · (sum(x_j for j in D^(n)_i) + ε),
        where κ is a fixed calibration factor.
      - Next-nearest-neighbor entangler: For each qubit i, an RZZ gate connects qubit i and qubit (i+2) mod n_qubits with
        angle:
            angle_nn = 2π · κ · (sum(x_j for j in D^(nn)_i) + ε).

    Finally, a layer of Ry rotations is applied for final encoding with angles:
        angle_ry = 2π · α_i · (sum(x_j for j in D^(2)_i) + ε).

    The default grouping (for n_qubits = 10) partitions the 80 input features into 10 blocks of 8 features:
        D^(1): indices 8*i, 8*i+1
        D^(n): indices 8*i+2, 8*i+3
        D^(nn): indices 8*i+4, 8*i+5
        D^(2): indices 8*i+6, 8*i+7

    The circuit applies the gates in the following order:
      1. Initial Rx rotations (encoding).
      2. Dual entangler block (nearest-neighbor with alternating gate types, and next-nearest-neighbor).
      3. Final Ry rotations (encoding).
    """

    def __init__(self, n_qubits: int = 10, epsilon: float = 1e-6,
                 d1: list = None, d_n: list = None, d_nn: list = None, d2: list = None,
                 alpha: list = None, kappa: float = 1.0) -> None:
        """
        Initialize the Hybrid Calibrated Dual Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists containing feature indices for the initial Rx rotation (Group D^(1)) for each qubit.
            d_n (list, optional): List of lists containing feature indices for the nearest-neighbor entangler (Group D^(n)) for each qubit.
            d_nn (list, optional): List of lists containing feature indices for the next-nearest-neighbor entangler (Group D^(nn)) for each qubit.
            d2 (list, optional): List of lists containing feature indices for the final Ry rotation (Group D^(2)) for each qubit.
            alpha (list, optional): List of calibration factors α for the Rx/Ry rotations for each qubit. Default is 1.0 for each qubit.
            kappa (float, optional): Fixed calibration factor for the entangling gates. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.epsilon = epsilon
        self.kappa = kappa

        # Default grouping: Partition 80 features into 10 blocks of 8 features
        if d1 is None:
            # Group D^(1): indices 8*i, 8*i+1
            self.d1 = [[8 * i + j for j in range(0, 2)] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if d_n is None:
            # Group D^(n): indices 8*i+2, 8*i+3
            self.d_n = [[8 * i + j for j in range(2, 4)] for i in range(n_qubits)]
        else:
            self.d_n = d_n

        if d_nn is None:
            # Group D^(nn): indices 8*i+4, 8*i+5
            self.d_nn = [[8 * i + j for j in range(4, 6)] for i in range(n_qubits)]
        else:
            self.d_nn = d_nn

        if d2 is None:
            # Group D^(2): indices 8*i+6, 8*i+7
            self.d2 = [[8 * i + j for j in range(6, 8)] for i in range(n_qubits)]
        else:
            self.d2 = d2

        # Default calibration factors for Rx and Ry rotations
        if alpha is None:
            self.alpha = [1.0 for _ in range(n_qubits)]
        else:
            self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Calibrated Dual Entangler Map feature map.

        The input x should be a one-dimensional numpy array with length equal to n_qubits * 8 (default 80 for 10 qubits).
        The circuit applies the following sequence of operations:
          1. Initial Rx rotations: For each qubit i, apply
                 qml.RX(phi = 2π · α_i · (Σ_{j ∈ D^(1)_i} x_j + ε), wires = [i]).
          2. Dual entangler block:
                 a. For each qubit i, apply a nearest-neighbor gate connecting qubit i and (i+1) mod n_qubits:
                    - If i is even, use qml.IsingZZ with angle = 2π · κ · (Σ_{j ∈ D^(n)_i} x_j + ε).
                    - If i is odd, use qml.CRZ with the same angle.
                 b. For each qubit i, apply a next-nearest-neighbor entangler using qml.IsingZZ between qubit i and (i+2) mod n_qubits with
                    angle = 2π · κ · (Σ_{j ∈ D^(nn)_i} x_j + ε).
          3. Final Ry rotations: For each qubit i, apply
                 qml.RY(phi = 2π · α_i · (Σ_{j ∈ D^(2)_i} x_j + ε), wires = [i]).

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")

        # Step 1: Apply initial Rx rotations for each qubit using group D^(1)
        for i in range(self.n_qubits):
            angle_rx = 2 * np.pi * self.alpha[i] * (np.sum(x[self.d1[i]]) + self.epsilon)
            qml.RX(phi=angle_rx, wires=[i])

        # Step 2: Dual entangler block
        for i in range(self.n_qubits):
            # Nearest-neighbor entangler between qubit i and (i+1) mod n_qubits
            sum_n = np.sum(x[self.d_n[i]])
            angle_n = 2 * np.pi * self.kappa * (sum_n + self.epsilon)
            neighbor = (i + 1) % self.n_qubits
            if i % 2 == 0:
                # Even-indexed qubits use RZZ
                qml.IsingZZ(phi=angle_n, wires=[i, neighbor])
            else:
                # Odd-indexed qubits use CRZ
                qml.CRZ(phi=angle_n, wires=[i, neighbor])

            # Next-nearest-neighbor entangler between qubit i and (i+2) mod n_qubits, using RZZ
            sum_nn = np.sum(x[self.d_nn[i]])
            angle_nn = 2 * np.pi * self.kappa * (sum_nn + self.epsilon)
            nn_neighbor = (i + 2) % self.n_qubits
            qml.IsingZZ(phi=angle_nn, wires=[i, nn_neighbor])

        # Step 3: Apply final Ry rotations for each qubit using group D^(2)
        for i in range(self.n_qubits):
            angle_ry = 2 * np.pi * self.alpha[i] * (np.sum(x[self.d2[i]]) + self.epsilon)
            qml.RY(phi=angle_ry, wires=[i])
