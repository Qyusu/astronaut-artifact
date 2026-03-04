import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Correlation Block Map feature map.

    This feature map encodes an 80-dimensional input by grouping features into blocks (one block per qubit).
    For each block, an RY gate followed by an RZ gate is applied to encode amplitude and phase information,
    respectively. The rotation angles are computed as fixed linear combinations of the block's features using
    predetermined coefficients (alpha for RY and beta for RZ), scaled by factors s_y and s_z. Following the
    local encoding, a hybrid entanglement layer is applied which combines a hardware-aware ring pattern of
    nearest-neighbor entanglement (via CRZ gates) with additional non-local connections (via CZ gates).
    This layered structure is repeated L times to build a quantum state that robustly captures both local
    and global correlations among the features.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5,
                 entangle_angle: float = 0.3, alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Adaptive Correlation Block Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the RY rotation angles. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the RZ rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed angle for the entangling gates in the entanglement layer. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for RY rotations.
                                           Defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for RZ rotations.
                                          Defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.L: int = L
        self.s_y: float = s_y
        self.s_z: float = s_z
        self.entangle_angle: float = entangle_angle

        # Determine block size (number of features per qubit).
        # For a 10-qubit device and 80 features, each block contains 8 features by default.
        if 80 % n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {n_qubits} qubits.")
        self.block_size: int = 80 // n_qubits

        # Initialize coefficients for the rotations
        if alpha is None:
            self.alpha: np.ndarray = np.ones(80)
        else:
            if alpha.shape != (80,):
                raise ValueError("alpha must be a 1D numpy array with shape (80,)")
            self.alpha = alpha

        if beta is None:
            self.beta: np.ndarray = np.ones(80)
        else:
            if beta.shape != (80,):
                raise ValueError("beta must be a 1D numpy array with shape (80,)")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Adaptive Correlation Block Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is partitioned into blocks (one per qubit).
        For each block:
          - Compute the RY rotation angle as: s_y * (sum over block of (alpha * feature)).
          - Compute the RZ rotation angle as: s_z * (sum over block of (beta * feature)).
          - Apply RY followed by RZ on the corresponding qubit.
        Following the local encoding, a hybrid entanglement layer is added:
          - A hardware-aware ring-pattern entanglement using CRZ gates between nearest neighbors.
          - Additional non-local entanglement using CZ gates connecting qubits across the circuit (e.g., qubit i with i + n_qubits/2).
        This process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")

        # Repeat the encoding and entanglement process for L layers
        for layer in range(self.L):
            # Local encoding: apply rotations for each block mapped to a qubit
            for block in range(self.n_qubits):
                start = block * self.block_size
                end = start + self.block_size
                block_features = x[start:end]
                
                # Compute rotation angles using the fixed coefficients scaled by s_y and s_z
                angle_y: float = self.s_y * np.dot(self.alpha[start:end], block_features)
                angle_z: float = self.s_z * np.dot(self.beta[start:end], block_features)
                
                # Apply RY and RZ rotations on the qubit corresponding to the block
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Hybrid entanglement layer
            # 1. Hardware-aware ring-pattern nearest-neighbor entanglement using CRZ gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[i, next_qubit])
            
            # 2. Additional non-local entanglement via CZ gates
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    qml.CZ(wires=[i, i + half])
            else:
                half = self.n_qubits // 2
                for i in range(self.n_qubits):
                    j = (i + half) % self.n_qubits
                    if i < j:
                        qml.CZ(wires=[i, j])
