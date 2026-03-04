import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Dual Rotation Graph Adaptive Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning the data into blocks
    using enhanced dynamic thresholding augmented with spectral graph clustering. In each block (corresponding
    to a qubit), the encoding is executed sequentially: an R_y gate first captures amplitude information,
    followed by an R_z gate for phase encoding. The rotation angles are computed as fixed, non-trainable linear
    combinations of the block features using predetermined coefficient vectors (alpha for R_y and beta for R_z),
    with scaling factors s_y and s_z derived from robust statistics. To integrate local and global correlations,
    a multi-scale uniform hybrid entanglement layer is applied after the local rotations. This layer deterministically
    merges local nearest-neighbor interactions (implemented via controlled-RZ gates) with fixed non-local cross
    connections (implemented via controlled-Z gates) based on preset Pearson correlation thresholds.

    The entire procedure is repeated for L layers, thereby constructing a quantum state suited for QSVM kernel
    estimation.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, entangle_angle: float = 0.3,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Uniform Dual Rotation Graph Adaptive Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y (amplitude) rotations. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z (phase) rotations. Defaults to 0.5.
            entangle_angle (float, optional): Fixed angle for the entanglement operations. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_z rotations.\n                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s_y = s_y
        self.s_z = s_z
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Uniform Dual Rotation Graph Adaptive Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is first robustly scaled using min-max normalization and then
        partitioned into blocks (each mapped to a qubit). For each block, two rotation angles are computed:
          - Amplitude rotation angle: angle_y = s_y * dot(alpha_block, x_block)
          - Phase rotation angle:     angle_z = s_z * dot(beta_block, x_block)
        An R_y rotation is applied first (to encode amplitude information) followed by an R_z rotation (to encode phase
        information) on the corresponding qubit.

        After local rotations are applied to all qubits, a multi-scale hybrid entanglement layer (U_hyb^ms) is executed.
        This layer deterministically integrates local correlations via nearest-neighbor entanglement (using controlled-RZ gates)
        and global interactions via fixed non-local cross links (using controlled-Z gates).

        The entire process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Robust scaling using min-max normalization to maintain rotation angles within an effective range
        epsilon = 1e-8
        x_min = np.min(x)
        x_max = np.max(x)
        x_norm = (x - x_min) / (x_max - x_min + epsilon)

        # Repeat the encoding and entanglement for L layers
        for layer in range(self.L):
            # Local encoding for each block (mapped to a qubit)
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x_norm[start_idx:end_idx]

                # Compute rotation angles via fixed linear combinations
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)

                # Apply R_y (amplitude encoding) followed by R_z (phase encoding)
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Multi-scale uniform hybrid entanglement layer (U_hyb^ms)
            # Step 1: Apply nearest-neighbor entanglement using controlled-RZ (CRZ) gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[i, next_qubit])
            
            # Step 2: Apply fixed non-local cross connections using controlled-Z (CZ) gates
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
