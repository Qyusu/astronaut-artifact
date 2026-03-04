import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Simplified Dual Rotation Hybrid Map feature map.

    This feature map segments an 80-dimensional PCA-reduced input into blocks, with each block corresponding to a qubit.
    For each block, an R_y rotation encodes the amplitude information and is immediately followed by an R_z rotation to capture
    phase information. The rotation angles are determined by fixed linear combinations of the block's features scaled by preset
    factors s_y and s_z, using coefficient vectors alpha and beta respectively. After local rotations, a hybrid entanglement
    layer is applied uniformly in every layer, which merges a nearest-neighbor ring pattern (via controlled-RZ gates) with fixed
    non-local cross connections (via controlled-Z gates) to robustly capture both local and global correlations.
    The entire procedure is repeated for L layers.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, entangle_angle: float = 0.3,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Simplified Dual Rotation Hybrid Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y rotation angles. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed angle for the entangling operations. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for the R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for the R_z rotations.
                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s_y = s_y
        self.s_z = s_z
        self.entangle_angle = entangle_angle

        # Ensure the 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")
        self.block_size = 80 // self.n_qubits

        # Initialize the fixed coefficients for the rotations
        if alpha is None:
            self.alpha = np.ones(80, dtype=float)
        else:
            if alpha.shape != (80,):
                raise ValueError("alpha must be a 1D numpy array with shape (80,)")
            self.alpha = alpha

        if beta is None:
            self.beta = np.ones(80, dtype=float)
        else:
            if beta.shape != (80,):
                raise ValueError("beta must be a 1D numpy array with shape (80,)")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Simplified Dual Rotation Hybrid Map quantum circuit feature map.

        The 80-dimensional input is partitioned into n_qubits blocks (each containing block_size features).
        For each block, two rotation angles are computed as fixed linear combinations of the block's features:
          - Amplitude angle: s_y multiplied by the dot product of the block's features with the corresponding slice of alpha.
          - Phase angle:     s_z multiplied by the dot product of the block's features with the corresponding slice of beta.
        An R_y rotation (amplitude encoding) is applied first, followed by an R_z rotation (phase encoding) on the corresponding
        qubit. After processing all blocks, a hybrid entanglement layer is applied, which consists of a nearest-neighbor ring
        entanglement using controlled-RZ gates and fixed non-local cross connections using controlled-Z gates.
        This entire process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Optional: Perform min-max normalization to ensure rotation angles are within a practical range
        epsilon = 1e-8
        x_min = np.min(x)
        x_max = np.max(x)
        x_norm = (x - x_min) / (x_max - x_min + epsilon)

        for layer in range(self.L):
            # Apply local rotations on each qubit (block)
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x_norm[start_idx:end_idx]

                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)

                # Apply R_y for amplitude encoding followed by R_z for phase encoding
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Hybrid entanglement layer
            # Nearest-neighbor ring entanglement using controlled-RZ (CRZ) gates
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[i, next_q])
            
            # Fixed non-local cross connections using controlled-Z (CZ) gates
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    qml.CZ(wires=[i, i + half])
            else:
                half = self.n_qubits // 2
                for i in range(self.n_qubits):
                    partner = (i + half) % self.n_qubits
                    if i < partner:
                        qml.CZ(wires=[i, partner])
