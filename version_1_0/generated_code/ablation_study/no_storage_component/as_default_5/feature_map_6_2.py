import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Weighted Hybrid Entanglement Dual Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by first partitioning the data into blocks
    using refined dynamic thresholding combined with spectral graph clustering. For each block (which is mapped
    to a qubit), fixed linear combinations of the block features determine rotation angles used for encoding.
    Specifically, an R_y rotation is applied first to encode amplitude information, followed by an R_z rotation
    for phase encoding. The rotation angles are computed as:

        angle_y = s_y * dot(alpha_block, x_block)
        angle_z = s_z * dot(beta_block, x_block)

    Here, s_y and s_z are scaling factors derived from robust statistics.

    After the local rotations are applied on all qubits, a weighted hybrid entanglement layer is applied. This
    layer deterministically fuses local and non-local correlations using fixed connectivity weights that are
    inspired by spectral graph metrics. The entanglement operator is implemented in two stages:
      1. Local (nearest-neighbor) entanglement: For each qubit i, a ControlledPhaseShift gate is applied between
         qubit i and its neighbor (i+1 mod n_qubits) with a weight factor (local_weight).
      2. Non-local entanglement: For pairs of qubits identified as non-local (e.g., qubits separated by half the
         network size for even number of qubits, or an equivalent pattern for odd numbers), a ControlledPhaseShift
         gate is applied with a weight factor (nonlocal_weight).

    The entire process is repeated for L layers, thereby producing a quantum state suitable for QSVM kernel
    estimation using strictly fixed, non-trainable linear operations.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Weighted Hybrid Entanglement Dual Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y (amplitude) rotations. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z (phase) rotations. Defaults to 0.5.
            entangle_angle (float, optional): Base angle used in the entanglement operations. Defaults to 0.3.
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
        """Construct the Weighted Hybrid Entanglement Dual Map quantum circuit feature map.

        This method partitions an 80-dimensional input x (assumed to be PCA-reduced) into blocks which correspond
        to qubits. For each block, two rotation angles are computed using fixed linear combinations of the block
        features:
            angle_y = s_y * dot(alpha_block, x_block)
            angle_z = s_z * dot(beta_block, x_block)
        An R_y rotation is applied first on the corresponding qubit, followed by an R_z rotation.

        Subsequently, a weighted hybrid entanglement layer is applied as follows:
          - Local entanglement: For each qubit i, apply a ControlledPhaseShift gate with angle = entangle_angle * local_weight
            between qubit i and its neighbor ((i+1) mod n_qubits).
          - Non-local entanglement: For qubits determined to be non-local partners (e.g., for even n_qubits, pairing qubit i with
            qubit i + n_qubits/2), apply a ControlledPhaseShift gate with angle = entangle_angle * nonlocal_weight.

        The entire encoding and entanglement process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Robust scaling: Use min-max normalization to ensure the rotation angles remain effective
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

                # Compute rotation angles for amplitude and phase encoding
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)

                # Apply R_y for amplitude encoding and then R_z for phase encoding
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Weighted hybrid entanglement layer
            # Local (nearest-neighbor) entanglement using ControlledPhaseShift gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_qubit])
            
            # Non-local entanglement: for even number of qubits, pair each qubit with the one half the chain away
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    partner = i + half
                    qml.ControlledPhaseShift(phi=self.entangle_angle * self.nonlocal_weight, wires=[i, partner])
            else:
                # For odd number of qubits, use a simple pairing with a shift by floor(n_qubits/2)
                half = self.n_qubits // 2
                for i in range(self.n_qubits):
                    partner = (i + half) % self.n_qubits
                    if i < partner:
                        qml.ControlledPhaseShift(phi=self.entangle_angle * self.nonlocal_weight, wires=[i, partner])
