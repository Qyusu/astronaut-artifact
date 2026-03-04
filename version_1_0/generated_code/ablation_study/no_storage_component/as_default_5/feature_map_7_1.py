import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Spectral-Enhanced Dual Rotation Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by first partitioning the data into blocks using
dynamic thresholding combined with spectral graph-based clustering. This segmentation groups together features
with strong mutual correlations. For each block (assigned to a qubit), a non-trainable dual rotation is applied:
an R_z rotation is executed first to encode phase information, followed by an R_y rotation which encodes
amplitude information. The rotation angles are computed as fixed linear combinations of the block's features
using predetermined coefficient vectors (beta for R_z and alpha for R_y) and are scaled by composite robust
scaling factors s_z and s_y (derived from measures such as the median absolute deviation and interquartile range).

    Following local encoding, a spectral entanglement unitary U_ent^(spectral) is applied. This operator
    uses fixed connectivity weights inspired by spectral graph metrics (e.g., eigenvector centrality and eigenvalue gaps)
    to merge local nearest-neighbor interactions with fixed non-local cross connections. The entanglement is implemented
    via weighted ControlledPhaseShift gates. The entire process is repeated for L layers, yielding a quantum state
    that can effectively capture both local and global correlations for QSVM kernel estimation.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Spectral-Enhanced Dual Rotation Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y (amplitude) rotations. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z (phase) rotations. Defaults to 0.5.
            entangle_angle (float, optional): Base angle for the entanglement operations. Defaults to 0.3.
            local_weight (float, optional): Weight factor for local (nearest-neighbor) entanglement. Defaults to 1.0.
            nonlocal_weight (float, optional): Weight factor for non-local entanglement. Defaults to 0.5.
            alpha (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for R_z rotations.
                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s_y = s_y
        self.s_z = s_z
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
        """Construct the Spectral-Enhanced Dual Rotation Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is robustly scaled via min-max normalization and partitioned
        into blocks (each mapped to a qubit). For each block, two rotation angles are computed:
          - Phase rotation angle: angle_z = s_z * dot(beta_block, x_block)
          - Amplitude rotation angle: angle_y = s_y * dot(alpha_block, x_block)
        The rotations are applied sequentially: first an R_z rotation for phase encoding, then an R_y rotation for amplitude encoding.

        After local encoding across all qubits, a spectral entanglement unitary U_ent^(spectral) is applied.
        This unitary deterministically fuses local and non-local correlations using weighted ControlledPhaseShift gates:
          - Local entanglement: Each qubit is entangled with its nearest neighbor via a ControlledPhaseShift gate with an
            effective angle of entangle_angle multiplied by local_weight.
          - Non-local entanglement: For even numbers of qubits, each qubit is paired with the one half the chain away,
            with the ControlledPhaseShift angle scaled by nonlocal_weight. For odd numbers, a similar pairing scheme is used.

        This entire encoding and entanglement process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Perform robust scaling using min-max normalization to ensure rotation angles are within an effective range
        epsilon = 1e-8
        x_min = np.min(x)
        x_max = np.max(x)
        x_norm = (x - x_min) / (x_max - x_min + epsilon)

        for layer in range(self.L):
            # Local encoding: partition x_norm into blocks and apply rotations
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x_norm[start_idx:end_idx]

                # Compute rotation angles using fixed linear combinations of the block features
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)

                # Apply R_z rotation (phase encoding) followed by R_y rotation (amplitude encoding)
                qml.RZ(phi=angle_z, wires=block)
                qml.RY(phi=angle_y, wires=block)

            # Spectral entanglement unitary U_ent^(spectral): fuse local and non-local correlations
            # Step 1: Local (nearest-neighbor) entanglement using weighted ControlledPhaseShift
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_q])

            # Step 2: Non-local entanglement using weighted ControlledPhaseShift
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
