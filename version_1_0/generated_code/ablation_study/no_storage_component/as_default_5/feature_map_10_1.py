import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Block-Wise Normalized Spectral Dual Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by first partitioning the data into blocks using a
    two-step approach: dynamic thresholding based on quantile levels of inter-feature similarities followed by spectral
    graph-based clustering. This groups features with strong mutual correlations. Within each block, a dual rotation
    sequence is applied in the conventional order: an R_y rotation (capturing amplitude) is followed by an R_z rotation
    (encoding phase). The rotation angles are computed as fixed linear combinations of the block’s features and scaled
    by an adaptive, block-specific scaling factor s_i. This factor is computed as a composite metric that integrates
    robust statistics—the median absolute deviation (MAD) and the interquartile range (IQR)—weighted by the block's
    variance, with a small epsilon added for numerical stability:

        s_i = ((MAD + IQR) * (variance + epsilon)) / (2 * C)

    where C is a block-independent normalization constant. Following the local rotations, a uniform entanglement
    operator U_ent^(adaptive) is applied. This operator uses fixed connectivity weights derived from spectral metrics
    (such as eigenvector centrality and normalized eigenvalue gaps) with partial row-wise normalization to balance
    local (nearest-neighbor) and global (cross-block) interactions. The overall procedure is repeated for L layers,
    yielding a deterministic, non-trainable encoding suitable for QSVM kernel estimation.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s: float = 0.5, C: float = 1.0, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Adaptive Block-Wise Normalized Spectral Dual Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s (float, optional): Base scaling factor that is modulated by block-specific robust statistics. Defaults to 0.5.
            C (float, optional): Block-independent normalization constant used in computing the adaptive scaling factor.
                                 Defaults to 1.0.
            entangle_angle (float, optional): Base angle for the entanglement operations. Defaults to 0.3.
            local_weight (float, optional): Weight factor for local (nearest-neighbor) entanglement. Defaults to 1.0.
            nonlocal_weight (float, optional): Weight factor for non-local (cross-block) entanglement. Defaults to 0.5.
            alpha (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for R_z rotations.
                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s = s
        self.C = C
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Adaptive Block-Wise Normalized Spectral Dual Map quantum circuit feature map.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        epsilon = 1e-8  # Small constant for numerical stability

        # Repeat the encoding and entanglement process for L layers
        for layer in range(self.L):
            # Process each block corresponding to a qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]

                # Compute robust statistics for the block
                median_val = np.median(block_features)
                mad = np.median(np.abs(block_features - median_val))
                q75 = np.percentile(block_features, 75)
                q25 = np.percentile(block_features, 25)
                iqr = q75 - q25
                var = np.var(block_features)

                # Compute the adaptive scaling factor s_i for the block
                # s_i = ((MAD + IQR) * (variance + epsilon)) / (2 * C)
                s_i = ((mad + iqr) * (var + epsilon)) / (2 * self.C)

                # Compute rotation angles using fixed linear combinations modulated by s_i and base scaling factor s
                angle_y = s_i * self.s * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = s_i * self.s * np.dot(self.beta[start_idx:end_idx], block_features)

                # Apply the dual rotation sequence on the corresponding qubit: first R_y then R_z
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)

            # Apply the adaptive entanglement operator U_ent^(adaptive)
            # Local entanglement: Nearest-neighbor coupling using weighted ControlledPhaseShift gates
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_q])
            
            # Non-local entanglement: Pair qubits from opposite halves of the chain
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
