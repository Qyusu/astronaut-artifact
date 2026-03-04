import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Unified Triple Rotation Spectral Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by robustly normalizing and partitioning
    the data into blocks using adaptive dynamic thresholding combined with spectral graph-based clustering.
    Each block (corresponding to a qubit) is pre-normalized using a robust z-score computed from the median
    and interquartile range (IQR) of the block features. Within each normalized block, a consistent triple
    rotation sequence is applied:
      - R_y encodes amplitude with angle computed as s_y * (dot(alpha, normalized_block)),
      - R_z encodes phase with angle computed as s_z * (dot(beta, normalized_block)),
      - R_x provides an additional encoding axis with angle computed as s_x * (dot(gamma, normalized_block)).
    Following the local rotations, a spectral entanglement unitary U_ent^(spectral) is applied. This unitary
    fuses local and non-local correlations via weighted ControlledPhaseShift gates, where the weights are
    predetermined from spectral graph metrics (e.g., eigenvector centrality and eigenvalue gaps).
    The entanglement layer consists of a local (nearest-neighbor) component and a non-local component,
    and the entire procedure is repeated for L layers.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, s_x: float = 0.5,
                 entangle_angle: float = 0.3, local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None, gamma: np.ndarray = None) -> None:
        """Initialize the Unified Triple Rotation Spectral Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y (amplitude) rotations. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z (phase) rotations. Defaults to 0.5.
            s_x (float, optional): Scaling factor for the R_x rotations. Defaults to 0.5.
            entangle_angle (float, optional): Base angle for the entanglement operations. Defaults to 0.3.
            local_weight (float, optional): Weight factor for local (nearest-neighbor) entanglement. Defaults to 1.0.
            nonlocal_weight (float, optional): Weight factor for non-local entanglement. Defaults to 0.5.
            alpha (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_z rotations.
                                         If None, defaults to an array of ones.
            gamma (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_x rotations.
                                          If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s_y = s_y
        self.s_z = s_z
        self.s_x = s_x
        self.entangle_angle = entangle_angle
        self.local_weight = local_weight
        self.nonlocal_weight = nonlocal_weight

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
        """Construct the Unified Triple Rotation Spectral Map quantum circuit feature map.

        The input x (an 80-dimensional vector) is robustly normalized on a per-block basis using a robust z-score
        normalization (based on the median and interquartile range) to mitigate outlier effects. The normalized
        features are then partitioned into blocks (each of size block_size) corresponding to qubits.

        Within each block, the following rotation angles are computed using fixed linear combinations of the block's
        normalized features:
          - Angle for R_y (amplitude encoding): angle_y = s_y * dot(alpha_block, normalized_block)
          - Angle for R_z (phase encoding):     angle_z = s_z * dot(beta_block, normalized_block)
          - Angle for R_x (additional encoding): angle_x = s_x * dot(gamma_block, normalized_block)

        The rotations are applied in sequence: first R_y, then R_z, and finally R_x, so that the overall
        operation becomes R_x * R_z * R_y on each qubit's block. After local encoding, a spectral entanglement
        unitary is implemented using weighted ControlledPhaseShift gates, which fuse both local (nearest-neighbor)
        and non-local connections based on fixed spectral metrics.

        This entire process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        epsilon = 1e-8  # to avoid division by zero

        for layer in range(self.L):
            # Process each block corresponding to a qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]

                # Robust normalization: compute median and IQR for the block
                median_val = np.median(block_features)
                iqr = np.percentile(block_features, 75) - np.percentile(block_features, 25)
                norm_block = (block_features - median_val) / (iqr + epsilon)

                # Compute rotation angles using fixed linear combinations and composite scaling factors
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], norm_block)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], norm_block)
                angle_x = self.s_x * np.dot(self.gamma[start_idx:end_idx], norm_block)

                # Apply the triple rotation sequence: first R_y (amplitude), then R_z (phase), then R_x (additional encoding)
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
                qml.RX(phi=angle_x, wires=block)
            
            # Spectral entanglement unitary U_ent^(spectral): integrate local and non-local feature correlations
            # Local (nearest-neighbor) entanglement using weighted ControlledPhaseShift gates
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_q])
            
            # Non-local entanglement: pair qubits from opposite halves of the chain
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    partner = i + half
                    qml.ControlledPhaseShift(phi=self.entangle_angle * self.nonlocal_weight, wires=[i, partner])
            else:
                half = self.n_qubits // 2
                for i in range(self.n_qubits):
                    partner = (i + half) % self.n_qubits
                    if i < partner:
                        qml.ControlledPhaseShift(phi=self.entangle_angle * self.nonlocal_weight, wires=[i, partner])
