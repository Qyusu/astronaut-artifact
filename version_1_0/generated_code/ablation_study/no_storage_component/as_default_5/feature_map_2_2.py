import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Multi-Axis Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by segmenting it into blocks corresponding
    to the available qubits. For each block, the data is normalized and encoded via a dual rotation sequence:
    an RY rotation (amplitude encoding) followed by an RZ rotation (phase encoding). The rotation angles
    are computed as fixed linear combinations of the block's features using predetermined coefficient vectors
    (alpha for RY and beta for RZ), scaled by factors s_y and s_z respectively. Following the local encoding,
    a two-stage entanglement mechanism is applied. Initially, a ring-based nearest-neighbor entanglement is
    implemented with controlled-RZ gates, followed by a secondary non-local entanglement stage using controlled-Z
    gates to establish global correlations. This layered sequence is repeated L times to produce a complex
    quantum interference pattern useful for QSVM classification.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s_y: float = 0.5, s_z: float = 0.5, 
                 entangle_angle: float = 0.3, alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Hybrid Multi-Axis Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers to repeat the encoding-entanglement sequence. Defaults to 2.
            s_y (float, optional): Scaling factor for the RY (amplitude) rotation angles. Defaults to 0.5.
            s_z (float, optional): Scaling factor for the RZ (phase) rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed rotation angle for the entangling controlled-RZ gates. Defaults to 0.3.
            alpha (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for the RY rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) containing fixed coefficients for the RZ rotations.
                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.L: int = L
        self.s_y: float = s_y
        self.s_z: float = s_z
        self.entangle_angle: float = entangle_angle
        
        # Check that 80 features can be evenly divided among the qubits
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Hybrid Multi-Axis Map quantum circuit feature map.

        Steps:
          1. Normalize the input data to ensure rotation angles lie within optimal dynamic ranges.
          2. Partition the 80-dimensional input into blocks (each corresponding to a qubit).
          3. For each block, compute two rotation angles as fixed linear combinations of the block's features:
             - amplitude angle = s_y * sum(alpha_j * x_j) for j in the block
             - phase angle    = s_z * sum(beta_j * x_j) for j in the block
             Then apply an RY rotation followed by an RZ rotation on the corresponding qubit.
          4. Apply a two-stage entanglement mechanism:
             a. First, nearest-neighbor ring entanglement using controlled-RZ (CRZ) gates between adjacent qubits.
             b. Second, non-local entanglement using controlled-Z (CZ) gates connecting distant qubits.
          5. Repeat the encoding and entanglement for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Verify input dimension
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")
        
        # Normalize the input using min-max normalization
        x_min = np.min(x)
        x_max = np.max(x)
        epsilon = 1e-8
        x_norm = (x - x_min) / (x_max - x_min + epsilon)
        
        # Repeat the local encoding and entanglement layers L times
        for layer in range(self.L):
            # Local encoding: for each qubit (block) apply RY then RZ rotations
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x_norm[start_idx:end_idx]
                
                # Compute the rotation angles for amplitude and phase encoding
                angle_y: float = self.s_y * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z: float = self.s_z * np.dot(self.beta[start_idx:end_idx], block_features)
                
                # Apply RY (amplitude encoding) followed by RZ (phase encoding) on the corresponding qubit
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Entanglement stage - Two-stage mechanism
            # Stage 1: Nearest-neighbor ring entanglement using controlled-RZ (CRZ) gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[i, next_qubit])
            
            # Stage 2: Non-local entanglement using controlled-Z (CZ) gates
            # For even number of qubits, connect each qubit with the one half-way around the ring
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    qml.CZ(wires=[i, i + half])
            else:
                # For odd number of qubits, use a simple non-local pattern
                half = self.n_qubits // 2
                for i in range(self.n_qubits):
                    j = (i + half) % self.n_qubits
                    if i < j:
                        qml.CZ(wires=[i, j])
