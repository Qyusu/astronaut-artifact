import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Conditional Triple Rotation Hybrid Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input into blocks of correlated features.
    For each block (mapped to a qubit), an R_y rotation is applied first to encode amplitude information using
    a fixed linear combination of the block's features scaled by s_y, followed by an R_z rotation for phase
    encoding with scaling factor s_z. Then, a decision rule based on the block's median absolute deviation
    (MAD) is used: if MAD exceeds a threshold T, an additional R_x rotation (scaled by s_x and computed
    via a fixed linear combination with coefficients gamma) is applied. Otherwise, only the R_y and R_z rotations
    are executed. After local encoding on all qubits, a uniform hybrid entanglement layer is applied that
    merges a nearest-neighbor ring (using controlled-RZ gates) with fixed non-local cross connections
    (using controlled-Z gates). This entire procedure is repeated for L layers.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, s_x: float = 0.5,
                 T: float = 0.1, entangle_angle: float = 0.3,
                 alpha: np.ndarray = None, beta: np.ndarray = None, gamma: np.ndarray = None) -> None:
        """Initialize the Conditional Triple Rotation Hybrid Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y rotations (amplitude encoding). Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z rotations (phase encoding). Defaults to 0.5.
            s_x (float, optional): Scaling factor for the R_x rotation (additional encoding) when MAD > T. Defaults to 0.5.
            T (float, optional): Threshold for the median absolute deviation (MAD) to decide on applying R_x. Defaults to 0.1.
            entangle_angle (float, optional): Fixed angle used in the entanglement operations. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) for fixed coefficients in R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) for fixed coefficients in R_z rotations.\n                                         If None, defaults to an array of ones.
            gamma (np.ndarray, optional): 1D array of shape (80,) for fixed coefficients in R_x rotations.
                                          If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s_y = s_y
        self.s_z = s_z
        self.s_x = s_x
        self.T = T
        self.entangle_angle = entangle_angle

        # Ensure that 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")
        self.block_size = 80 // self.n_qubits

        # Initialize fixed coefficient vectors for the rotations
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

        if gamma is None:
            self.gamma = np.ones(80, dtype=float)
        else:
            if gamma.shape != (80,):
                raise ValueError("gamma must be a 1D numpy array with shape (80,)")
            self.gamma = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Conditional Triple Rotation Hybrid Map quantum circuit feature map.

        The 80-dimensional input x is partitioned into blocks (each mapped to a qubit). For each block:
          1. Compute the amplitude angle: angle_y = s_y * dot(alpha_block, x_block) and apply an R_y rotation.
          2. Compute the phase angle: angle_z = s_z * dot(beta_block, x_block) and apply an R_z rotation.
          3. Compute the median absolute deviation (MAD) of the block's features.
             If MAD > T, compute angle_x = s_x * dot(gamma_block, x_block) and apply an R_x rotation.
          4. After processing all blocks, apply a hybrid entanglement layer that combines a
             nearest-neighbor ring (using CRZ gates) with fixed non-local cross connections (using CZ gates).
        This entire procedure is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Repeat the encoding and entanglement process for L layers
        for layer in range(self.L):
            # Local encoding for each block/qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]
                
                # Compute rotation angles
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)
                
                # Apply R_y rotation for amplitude encoding
                qml.RY(phi=angle_y, wires=block)
                
                # Apply R_z rotation for phase encoding
                qml.RZ(phi=angle_z, wires=block)
                
                # Compute median absolute deviation (MAD) for the current block
                median_val = np.median(block_features)
                mad = np.median(np.abs(block_features - median_val))
                
                # If MAD exceeds the threshold T, apply an additional R_x rotation
                if mad > self.T:
                    angle_x = self.s_x * np.dot(self.gamma[start_idx:end_idx], block_features)
                    qml.RX(phi=angle_x, wires=block)
            
            # Hybrid entanglement layer
            # Step 1: Nearest-neighbor ring entanglement using controlled-RZ (CRZ) gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[i, next_qubit])
            
            # Step 2: Fixed non-local cross connections using controlled-Z (CZ) gates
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
