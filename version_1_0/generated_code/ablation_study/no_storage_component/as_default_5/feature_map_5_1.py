import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Reordered Robust Scaling Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by first segmenting the data into
    blocks of correlated features. For each block, the rotation sequence is intentionally reversed compared
    to traditional orders: an R_z rotation is applied first (with an angle computed as a fixed linear
    combination of the block's features scaled by s_z), followed by an R_y rotation (with its angle computed
    using a separate coefficient vector scaled by s_y). After the local rotations, a hybrid entanglement
    layer is applied, which merges a nearest-neighbor ring entanglement (via controlled-RZ gates) with fixed
    non-local cross connections (via controlled-Z gates). This robust and fixed linear encoding is repeated
    over L layers, yielding a quantum state optimized for QSVM classification in noisy hardware.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, entangle_angle: float = 0.3,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Reordered Robust Scaling Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y rotation angles. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed rotation angle used in the entanglement operations. Defaults to 0.3.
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
        """Construct the Reordered Robust Scaling Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is first partitioned into blocks, each corresponding to a qubit.
        For each block, two rotation angles are computed as fixed linear combinations of the block's features:
          - The phase angle is computed as: angle_z = s_z * dot(beta_block, x_block)
          - The amplitude angle is computed as: angle_y = s_y * dot(alpha_block, x_block)
        In a twist to traditional ordering, the R_z rotation is applied first followed by the R_y rotation.
        After local encoding on all qubits, a hybrid entanglement layer is applied which merges a nearest-neighbor
        ring entanglement (via controlled-RZ gates) with fixed non-local cross connections (via controlled-Z gates).
        This entire procedure is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Optional robust scaling: here, we apply min-max normalization to ensure angles remain in an effective range
        epsilon = 1e-8
        x_min = np.min(x)
        x_max = np.max(x)
        x_norm = (x - x_min) / (x_max - x_min + epsilon)

        for layer in range(self.L):
            # Local encoding: for each qubit/block, apply rotations in reversed order: R_z then R_y
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x_norm[start_idx:end_idx]

                # Compute rotation angles for the block
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                
                # Apply the rotations in reversed order: first R_z (phase encoding), then R_y (amplitude encoding)
                qml.RZ(phi=angle_z, wires=block)
                qml.RY(phi=angle_y, wires=block)
            
            # Hybrid entanglement layer (U_hyb^(tuned))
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
