import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Multi-Scale Spectral Dual Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input using a hierarchical clustering approach
    based on multi-scale dynamic thresholding and spectral graph metrics. The data is partitioned into blocks
    (each mapped to a qubit) such that both fine-grained and coarse structures of the feature correlations are
    captured. Within each block, robust normalization is applied using the median and interquartile range (IQR).
    An adaptive scaling factor is computed per block as a composite statistic:

        s_i = ((MAD + IQR) * (variance + epsilon)) / (2 * C)

    (In this implementation, we simplify by using s_i = (MAD + IQR) / (2 * C), where MAD is the median absolute
    deviation and C is a block-independent normalization constant.)
    The rotation angles for the dual rotation sequence are then computed as:

        angle_y = (s * s_i) * (dot(alpha_block, x_block))
        angle_z = (s * s_i) * (dot(beta_block, x_block))

    Here, s is a base scaling factor and alpha, beta are fixed coefficient vectors. The R_y gate encodes amplitude
    information and is followed by the R_z gate for phase encoding. After local encoding, a uniform entanglement
    operator U_ent^(hier) is applied, which fuses local (nearest-neighbor) and non-local (cross-block) correlations
    using weighted ControlledPhaseShift gates. The connectivity weights are assumed to be partially normalized by an
    alternative row-wise method (simulated here via fixed local and nonlocal weight parameters).

    The overall process is repeated for L layers, yielding a feature map suitable for QSVM kernel estimation.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s: float = 0.5, C: float = 1.0, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Hierarchical Multi-Scale Spectral Dual Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s (float, optional): Base composite scaling factor. Defaults to 0.5.
            C (float, optional): Block-independent normalization constant for computing the adaptive scaling factor.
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
        """Construct the Hierarchical Multi-Scale Spectral Dual Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is processed as follows:
          1. The vector x is partitioned into B blocks, where B = n_qubits (each block of size 80/n_qubits).
          2. For each block, robust statistics are computed:
             - median, MAD (median absolute deviation), and IQR (interquartile range).
          3. An adaptive scaling factor for the block is computed by:

                    s_i = (MAD + IQR) / (2 * C)

             where C is a normalization constant and a small epsilon is used for numerical stability if needed.
          4. The rotation angles are then computed as:

                    angle_y = s * s_i * (dot(alpha_block, x_block))
                    angle_z = s * s_i * (dot(beta_block, x_block))

             An R_y rotation is applied for amplitude encoding, followed by an R_z rotation for phase encoding.
          5. After local encoding on all qubits, an entanglement layer U_ent^(hier) is applied to fuse local and global
             correlations. This is implemented using a two-step process:
             - Local entanglement: ControlledPhaseShift between each qubit and its nearest neighbor (with angle
               = entangle_angle * local_weight).
             - Non-local entanglement: For even n_qubits, pairing qubits from opposite halves of the chain (with angle
               = entangle_angle * nonlocal_weight); for odd n_qubits, a similar pairing scheme is used.
          6. The entire sequence is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        epsilon = 1e-8  # For numerical stability (if needed)

        for layer in range(self.L):
            # Process each block (corresponding to a qubit)
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                x_block = x[start_idx:end_idx]

                # Robust statistics for the block
                median_val = np.median(x_block)
                mad = np.median(np.abs(x_block - median_val))
                q75 = np.percentile(x_block, 75)
                q25 = np.percentile(x_block, 25)
                iqr = q75 - q25
                
                # Compute block adaptive scaling factor s_i
                s_i = (mad + iqr) / (2 * self.C + epsilon)
                
                # Compute rotation angles for the block using fixed linear combinations
                angle_y = self.s * s_i * np.dot(self.alpha[start_idx:end_idx], x_block)
                angle_z = self.s * s_i * np.dot(self.beta[start_idx:end_idx], x_block)
                
                # Apply the dual rotation sequence on the corresponding qubit: first R_y then R_z
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Apply the entanglement operator U_ent^(hier)
            # Local entanglement: nearest-neighbor coupling
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_q])
            
            # Non-local entanglement: pair qubits from opposite halves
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
