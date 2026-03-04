import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedDoubleBlockOverlapFeatureMap(BaseFeatureMap):
    """Simplified Double-Block Overlap Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by segmenting it into two overlapping blocks:
      - Block A: features 0 to 49
      - Block B: features 30 to 79
    The intentional overlap (features 30 to 49) reinforces encoding at the boundary regions to capture critical inter-feature
    correlations. Each feature i is mapped to a qubit based on the rule: q = i mod 10, ensuring an even distribution across
    the 10-qubit register. The encoding applies a fixed rotation gate with an angle computed as θ = 1.1 · π · x_i, where
    x_i is the normalized feature, and the rotation axis is chosen cyclically from {RZ, RX, RY} according to i mod 3
    (i.e., RZ for i mod 3 = 0, RX for i mod 3 = 1, and RY for i mod 3 = 2).

    After encoding Block A, a global entanglement layer is applied in the form of a ring of CNOT gates connecting qubits
    0 through 9 in a cyclic fashion. Finally, Block B is encoded. The overall unitary is given by:

      U(x) = U_B(x) · U_ent · U_A(x)

    and the kernel is defined as:

      K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.1 * np.pi, block_a: tuple = None, block_b: tuple = None) -> None:
        """Initialize the Simplified Double-Block Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.1 · π.
            block_a (tuple, optional): Tuple (start, end) defining feature indices for Block A. Default is (0, 49).
            block_b (tuple, optional): Tuple (start, end) defining feature indices for Block B. Default is (30, 79).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        self.block_a: tuple = block_a if block_a is not None else (0, 49)
        self.block_b: tuple = block_b if block_b is not None else (30, 79)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Double-Block Overlap Feature Map.

        The input vector x is expected to have 80 features. The circuit is constructed by sequentially applying:
          1. Block A rotations: For each feature index i in [block_a_start, block_a_end], apply a rotation gate
             with angle θ = theta_scale * x[i] on qubit q = i mod n_qubits. The rotation axis is chosen cyclically
             from {RZ, RX, RY} based on i mod 3.
          2. Global entanglement layer: A ring of CNOT gates performing CNOT(q, (q+1) mod n_qubits) for q = 0,...,n_qubits-1.
          3. Block B rotations: Similarly, for each feature index i in [block_b_start, block_b_end], apply the corresponding rotation.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}")

        # Block A: Process features from block_a[0] to block_a[1] (inclusive)
        for i in range(self.block_a[0], self.block_a[1] + 1):
            qubit = i % self.n_qubits
            angle = self.theta_scale * x[i]
            # Select rotation axis based on i mod 3
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

        # Global entanglement layer: Ring of CNOT gates
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Block B: Process features from block_b[0] to block_b[1] (inclusive)
        for i in range(self.block_b[0], self.block_b[1] + 1):
            qubit = i % self.n_qubits
            angle = self.theta_scale * x[i]
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])
