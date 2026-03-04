import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Refined Graph-Adaptive Dual Rotation Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by grouping features into blocks via graph-adaptive
    segmentation. In each block (assigned to a qubit), two rotations are applied sequentially: an R_y rotation that
    encodes amplitude information and an R_z rotation that encodes phase information. The rotation angles are computed
    as the product of fixed scaling factors (s_y and s_z) and the dot product of the block's features with predetermined
    coefficient vectors (alpha for R_y and beta for R_z). After local encoding, a uniform hybrid entanglement
    layer (U_hyb) is applied, which combines a nearest-neighbor ring entanglement using controlled-RZ gates with fixed
    non-local cross connections using controlled-Z gates, inspired by small-world network architectures. This layered
    procedure, repeated L times, yields a quantum state suitable for quantum kernel estimation in QSVM classification.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, entangle_angle: float = 0.3,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Refined Graph-Adaptive Dual Rotation Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y (amplitude) rotation angles. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z (phase) rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed angle for the entanglement operations. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for R_z rotations.\n                                         If None, defaults to an array of ones.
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

        # Initialize the fixed coefficient vectors for the rotations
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
        """Construct the Refined Graph-Adaptive Dual Rotation Map quantum circuit feature map.

        The 80-dimensional input x is partitioned into blocks, each corresponding to a qubit. For each block, two
        rotation angles are computed as follows:
          - Amplitude angle: angle_y = s_y * dot(alpha_block, x_block)
          - Phase angle:     angle_z = s_z * dot(beta_block, x_block)
        An R_y rotation (for amplitude encoding) is applied first, followed by an R_z rotation (for phase encoding).
        After local encoding on all qubits, a uniform hybrid entanglement layer (U_hyb) is applied, which consists of:
          1. A nearest-neighbor ring entanglement implemented via controlled-RZ (CRZ) gates.
          2. Fixed non-local cross connections using controlled-Z (CZ) gates to integrate global correlations.
        This complete procedure is repeated over L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Repeat the encoding and entanglement process for L layers
        for layer in range(self.L):
            # Local encoding: for each qubit (block) apply R_y followed by R_z rotations
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]
                
                # Compute rotation angles using fixed coefficients and scaling factors
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)
                
                # Apply R_y for amplitude encoding and then R_z for phase encoding
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Uniform hybrid entanglement layer (U_hyb)
            # Step 1: Nearest-neighbor ring entanglement using controlled-RZ (CRZ) gates
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[i, next_q])
            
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
