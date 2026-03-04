import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Triple-Axis Graph-Adaptive Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by segmenting it into blocks and applying
    three successive rotations on each qubit. For each block (assigned to a qubit), an R_y rotation is applied
    to capture amplitude information, followed by an R_z rotation to encode phase details, and then an R_x
    rotation is performed to provide an additional layer of feature encoding. The rotation angles are computed
    as fixed linear combinations of the block's features with predetermined coefficients, scaled by factors s_y,
    s_z, and s_x respectively. After the local encoding, a hybrid entanglement layer is applied that
    first uses a nearest-neighbor ring connectivity (via controlled-RZ gates) and then incorporates fixed non-local
    connections (via controlled-Z gates) to capture long-range correlations. This layered procedure is repeated
    L times to construct a complex quantum state suitable for QSVM classification.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, s_x: float = 0.5,
                 entangle_angle: float = 0.3, alpha: np.ndarray = None, beta: np.ndarray = None, gamma: np.ndarray = None) -> None:
        """Initialize the Triple-Axis Graph-Adaptive Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y (amplitude) rotation angles. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z (phase) rotation angles. Defaults to 0.5.
            s_x (float, optional): Scaling factor for the R_x (additional encoding) rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed angle for the entangling gates. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_z rotations.\n                                         If None, defaults to an array of ones.
            gamma (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_x rotations.
                                          If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.L: int = L
        self.s_y: float = s_y
        self.s_z: float = s_z
        self.s_x: float = s_x
        self.entangle_angle: float = entangle_angle

        # Ensure that 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")
        self.block_size: int = 80 // self.n_qubits

        # Initialize fixed coefficients for the rotations
        if alpha is None:
            self.alpha: np.ndarray = np.ones(80, dtype=float)
        else:
            if alpha.shape != (80,):
                raise ValueError("alpha must be a 1D numpy array with shape (80,)")
            self.alpha = alpha

        if beta is None:
            self.beta: np.ndarray = np.ones(80, dtype=float)
        else:
            if beta.shape != (80,):
                raise ValueError("beta must be a 1D numpy array with shape (80,)")
            self.beta = beta

        if gamma is None:
            self.gamma: np.ndarray = np.ones(80, dtype=float)
        else:
            if gamma.shape != (80,):
                raise ValueError("gamma must be a 1D numpy array with shape (80,)")
            self.gamma = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Triple-Axis Graph-Adaptive Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is segmented into blocks, each corresponding to a qubit.
        For each block, three successive rotations are applied in the following order:
         1. R_y rotation: encodes amplitude information using the fixed coefficients alpha scaled by s_y.
         2. R_z rotation: encodes phase information using the fixed coefficients beta scaled by s_z.
         3. R_x rotation: provides an extra encoding layer using the fixed coefficients gamma scaled by s_x.
        After the local rotations, a hybrid entanglement layer is applied:
         - A nearest-neighbor ring entanglement is implemented via controlled-RZ (CRZ) gates between adjacent qubits.
         - Fixed non-local entanglement is established using controlled-Z (CZ) gates between distant qubits.
        This entire process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        # Repeat the encoding and entanglement process for L layers
        for layer in range(self.L):
            # Local encoding: apply three rotations for each block/qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]

                # Compute rotation angles as fixed linear combinations of block features
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)
                angle_x = self.s_x * np.dot(self.gamma[start_idx:end_idx], block_features)

                # Apply rotations on the qubit corresponding to the current block
                # Order: R_y (amplitude) -> R_z (phase) -> R_x (additional encoding)
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
                qml.RX(phi=angle_x, wires=block)
            
            # Hybrid entanglement layer
            # Stage 1: Nearest-neighbor ring entanglement using controlled-RZ (CRZ) gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[i, next_qubit])
            
            # Stage 2: Additional non-local entanglement using controlled-Z (CZ) gates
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
