import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Simplified Spectral Dual Rotation Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning the data into blocks using
    dynamic thresholding combined with spectral graph-based clustering. Each block—inspired by the significant
    correlations identified in the feature graph—is robustly normalized using a z-score based on the block's
    median and interquartile range. Then a dual rotation sequence is applied: an R_y rotation encodes amplitude
    information followed by an R_z rotation that encodes phase. The rotation angles are computed as fixed linear
    combinations of the block's normalized features and are uniformly scaled by a composite factor s (derived from
    robust statistics like the MAD). After local rotations on all qubits, a uniform hybrid entanglement layer
    U_hyb^(norm) is applied using weighted ControlledPhaseShift gates that merge local (nearest-neighbor) and
    non-local correlations based on fixed spectral metrics. This entire procedure is repeated for L layers, yielding
    a quantum state optimized for QSVM kernel estimation.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s: float = 0.5, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Simplified Spectral Dual Rotation Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s (float, optional): Composite scaling factor (derived from MAD) for both rotations. Defaults to 0.5.
            entangle_angle (float, optional): Base angle for the entanglement operations. Defaults to 0.3.
            local_weight (float, optional): Weight factor for local (nearest-neighbor) entanglement. Defaults to 1.0.
            nonlocal_weight (float, optional): Weight factor for non-local entanglement. Defaults to 0.5.
            alpha (np.ndarray, optional): 1D array of shape (80,) for fixed coefficients in R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) for fixed coefficients in R_z rotations.\n                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s = s
        self.entangle_angle = entangle_angle
        self.local_weight = local_weight
        self.nonlocal_weight = nonlocal_weight
        
        # Ensure that 80 features can be evenly partitioned among the qubits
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
        """Construct the Simplified Spectral Dual Rotation Map quantum circuit feature map.

        The input x (an 80-dimensional vector) is robustly normalized on a per-block basis using a robust z-score
        normalization (based on the median and interquartile range) to mitigate outlier effects. The normalized
        block features are then used to compute rotation angles as:
            angle_y = s * dot(alpha_block, normalized_block)
            angle_z = s * dot(beta_block, normalized_block)
        An R_y rotation (amplitude encoding) is applied followed by an R_z rotation (phase encoding) on each qubit.
        After local encoding, a uniform hybrid entanglement layer U_hyb^(norm) is applied which fuses local and
        non-local correlations using weighted ControlledPhaseShift gates.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")
        
        epsilon = 1e-8  # To avoid division by zero in normalization

        for layer in range(self.L):
            # Process each block corresponding to a qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]
                
                # Robust normalization using median and IQR (Interquartile Range)
                median_val = np.median(block_features)
                q75 = np.percentile(block_features, 75)
                q25 = np.percentile(block_features, 25)
                iqr = q75 - q25
                normalized_block = (block_features - median_val) / (iqr + epsilon)
                
                # Compute rotation angles using fixed linear combinations scaled by s
                angle_y = self.s * np.dot(self.alpha[start_idx:end_idx], normalized_block)
                angle_z = self.s * np.dot(self.beta[start_idx:end_idx], normalized_block)
                
                # Apply the dual rotation sequence on the corresponding qubit:
                # First R_y (amplitude encoding) then R_z (phase encoding)
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Uniform hybrid entanglement layer U_hyb^(norm)
            # Local entanglement: nearest-neighbor coupling using weighted ControlledPhaseShift
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_q])
            
            # Non-local entanglement: fixed pairing based on chain halves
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
