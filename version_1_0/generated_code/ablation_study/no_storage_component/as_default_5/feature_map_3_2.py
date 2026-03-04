import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Alternating Entanglement Triple-Axis Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by segmenting it into blocks and applying
    three successive rotations on each qubit: an initial R_y rotation for amplitude encoding, a subsequent R_z
    rotation for phase encoding, and a final R_x rotation for additional feature transformation. The rotation
    angles for each block are computed as fixed linear combinations of the block's features with predetermined
    coefficient vectors (alpha for R_y, beta for R_z, and gamma for R_x) and scaling factors (s_y, s_z, and s_x).
    An alternating entanglement strategy is then employed across layers: in odd-numbered layers (1-indexed),
    a nearest-neighbor ring (using CRZ gates) is applied, while in even-numbered layers a star connectivity
    pattern (using CZ gates with a central qubit) is used. This layered alternating strategy reinforces both
    local and global correlations, enhancing the quantum state for QSVM classification.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, s_x: float = 0.5,
                 entangle_angle: float = 0.3, alpha: np.ndarray = None, beta: np.ndarray = None, gamma: np.ndarray = None) -> None:
        """Initialize the Alternating Entanglement Triple-Axis Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s_y (float, optional): Scaling factor for the R_y rotation angles. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the R_z rotation angles. Defaults to 0.5.
            s_x (float, optional): Scaling factor for the R_x rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed angle for the entangling gates. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) for R_y coefficients. Defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) for R_z coefficients. Defaults to an array of ones.
            gamma (np.ndarray, optional): 1D array of shape (80,) for R_x coefficients. Defaults to an array of ones.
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
        
        # Initialize fixed coefficients for rotations if not provided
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
        """Construct the Alternating Entanglement Triple-Axis Map quantum circuit feature map.

        The procedure is as follows:
          1. Normalize the 80-dimensional input using min-max normalization to align with hardware dynamic range.
          2. Partition the input into blocks (each block corresponds to a qubit).
          3. For each block, compute three rotation angles as fixed linear combinations of the block's features:
             - Amplitude angle: angle_y = s_y * dot(alpha_block, x_block)
             - Phase angle:     angle_z = s_z * dot(beta_block, x_block)
             - Extra encoding:  angle_x = s_x * dot(gamma_block, x_block)
             Then apply the rotations sequentially: R_y, then R_z, and finally R_x on the corresponding qubit.
          4. Apply an entanglement layer that alternates with each circuit layer:
             - If the (1-indexed) layer number is odd, apply a nearest-neighbor ring entanglement using CRZ gates.
             - If the layer number is even, apply a star connectivity pattern by entangling the central qubit with all others using CZ gates.
          5. Repeat the encoding and entanglement for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")
            
        # Normalize the input using min-max normalization
        epsilon = 1e-8
        x_min = np.min(x)
        x_max = np.max(x)
        x_norm = (x - x_min) / (x_max - x_min + epsilon)
        
        # Loop over the L layers
        for layer in range(self.L):
            # Local encoding: apply three rotations on each qubit (block)
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x_norm[start_idx:end_idx]
                
                # Compute rotation angles using fixed coefficients and scaling factors
                angle_y = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)
                angle_x = self.s_x * np.dot(self.gamma[start_idx:end_idx], block_features)
                
                # Apply rotations: first R_y, then R_z, then R_x
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
                qml.RX(phi=angle_x, wires=block)
            
            # Entanglement layer: alternate the connectivity pattern based on the layer number
            # Use 1-indexed layer number for determining the pattern
            if (layer + 1) % 2 == 1:
                # Odd-numbered layer: use nearest-neighbor ring entanglement via CRZ gates
                for i in range(self.n_qubits):
                    next_qubit = (i + 1) % self.n_qubits
                    qml.CRZ(phi=self.entangle_angle, wires=[i, next_qubit])
            else:
                # Even-numbered layer: use star connectivity pattern; choose qubit 0 as the central qubit
                for i in range(1, self.n_qubits):
                    qml.CZ(wires=[0, i])
