import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Normalized Spectral Connectivity Dual Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by segmenting the features into blocks using a
    two-step approach: dynamic thresholding followed by spectral graph-based clustering. Each block is robustly
    normalized using a robust z-score based on the median and median absolute deviation (MAD) to mitigate outlier
    effects. Within each block (assigned to a qubit), a dual rotation sequence is applied: an R_y rotation encodes
    amplitude information and an R_z rotation encodes phase information. The rotation angles are computed as fixed
    linear combinations of the block’s normalized features and are uniformly scaled by a composite factor s (derived
    from the MAD).

    Following the local rotations, a uniform entanglement operator U_{ent}^{(norm)} is applied. This operator is
    constructed using fixed connectivity weights that are normalized using spectral metrics (such as eigenvector
    centrality and normalized eigenvalue gaps), thereby balancing local (nearest-neighbor) and global (cross-block)
    interactions. The entire procedure is repeated for L layers, yielding a quantum state suitable for QSVM kernel
    estimation.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s: float = 0.5, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Normalized Spectral Connectivity Dual Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s (float, optional): Composite scaling factor (derived from MAD) for both rotations. Defaults to 0.5.
            entangle_angle (float, optional): Base angle for the entanglement operations. Defaults to 0.3.
            local_weight (float, optional): Weight factor for local (nearest-neighbor) entanglement. Defaults to 1.0.
            nonlocal_weight (float, optional): Weight factor for non-local (cross-block) entanglement. Defaults to 0.5.
            alpha (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_z rotations.
                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s = s
        self.entangle_angle = entangle_angle
        self.local_weight = local_weight
        self.nonlocal_weight = nonlocal_weight

        # Check that 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")
        self.block_size = 80 // self.n_qubits

        # Initialize fixed coefficient vectors for rotations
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
        """Construct the Normalized Spectral Connectivity Dual Map quantum circuit feature map.

        The input x (an 80-dimensional vector) is robustly normalized on a per-block basis using a robust z-score
        normalization based on the median and median absolute deviation (MAD). For each block, the following steps
        are performed:
          1. Robust normalization: For the block, compute the median and MAD, and normalize the features.
          2. Compute rotation angles:
             - angle_y = s * dot(alpha_block, normalized_block)
             - angle_z = s * dot(beta_block, normalized_block)
          3. Apply R_y (amplitude encoding) followed by R_z (phase encoding) on the corresponding qubit.
        After all qubits are processed, apply the uniform entanglement operator U_{ent}^{(norm)} constructed as follows:
          - Local entanglement: For each qubit, a ControlledPhaseShift gate is applied with angle = entangle_angle * local_weight
            between nearest neighbors.
          - Non-local entanglement: For even n_qubits, pair each qubit with the one half the chain away using a
            ControlledPhaseShift gate with angle = entangle_angle * nonlocal_weight. For odd n_qubits, a similar
            pairing scheme is used.

        This procedure is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        epsilon = 1e-8  # A small constant to avoid division by zero

        for layer in range(self.L):
            # Process each block corresponding to a qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]

                # Robust normalization using the median and MAD
                median_val = np.median(block_features)
                mad = np.median(np.abs(block_features - median_val))
                normalized_block = (block_features - median_val) / (mad + epsilon)

                # Compute rotation angles from fixed linear combinations scaled by s
                angle_y = self.s * np.dot(self.alpha[start_idx:end_idx], normalized_block)
                angle_z = self.s * np.dot(self.beta[start_idx:end_idx], normalized_block)

                # Apply the dual rotation sequence: first R_y for amplitude encoding, then R_z for phase encoding
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Apply the uniform entanglement operator U_{ent}^{(norm)}
            # Local entanglement: nearest-neighbor coupling using weighted ControlledPhaseShift gates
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
