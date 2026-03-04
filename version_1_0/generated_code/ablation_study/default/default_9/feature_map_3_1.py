import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Variance-Scaled Local Block Encoding with Interleaved Entanglement feature map.
    
    This feature map partitions an 80-dimensional PCA-reduced input vector into 10 independent groups of 8 features each.
    For each qubit, the rotation angles for the RY and RZ gates are computed as fixed linear functions of the corresponding
    features using scaling constants α and β. These constants can be chosen based on statistical measures (such as variance
    or range) of each feature group. After applying the local rotations on each qubit, an entanglement block is applied
    that first creates a cyclic ring of CNOT gates connecting adjacent qubits (i to i+1 mod 10) and then a long-range
    entanglement layer linking qubits with an offset of 3 (i to i+3 mod 10). The entire block is repeated for L layers
    to enhance the expressivity of the quantum kernel.
    
    The overall circuit is given by:
        |Φ(x)⟩ = (∏ₗ₌₁ᴸ [ E_long^(3) · E_ring · ⨂₍q₌₁₎¹⁰ ∏₍j₌₁₎⁸ ( R_z(β₍q,j₎ · x₍8(q-1)+j₎) R_y(α₍q,j₎ · x₍8(q-1)+j₎) ) ]) |0⟩^⊗10
    where
        E_ring   = ∏₍q₌₁₎¹⁰ CNOT(q, (q+1) mod 10)
        E_long^(3) = ∏₍q₌₁₎¹⁰ CNOT(q, (q+3) mod 10)
    """
    
    def __init__(self, n_qubits: int = 10, n_layers: int = 1, 
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Variance-Scaled Local Block Encoding with Interleaved Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, 10 is expected. Default is 10.
            n_layers (int, optional): Number of layers (repetitions) of the local rotation and entanglement blocks. Default is 1.
            alpha (np.ndarray, optional): Scaling factor matrix for RY rotations with shape (n_qubits, 8).
                                          If None, a default matrix with all entries set to π is used.
            beta (np.ndarray, optional): Scaling factor matrix for RZ rotations with shape (n_qubits, 8).
                                         If None, a default matrix with all entries set to π is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        
        # Initialize scaling factor matrices if not provided
        if alpha is None:
            self.alpha = np.pi * np.ones((n_qubits, 8))
        else:
            if alpha.shape != (n_qubits, 8):
                raise ValueError(f"alpha must have shape (n_qubits, 8), but got {alpha.shape}")
            self.alpha = alpha
        
        if beta is None:
            self.beta = np.pi * np.ones((n_qubits, 8))
        else:
            if beta.shape != (n_qubits, 8):
                raise ValueError(f"beta must have shape (n_qubits, 8), but got {beta.shape}")
            self.beta = beta
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input vector x is expected to have 80 features. It is split into 10 groups of 8 features each, where the
        j-th feature for qubit q is given by x[8*q + j] (0-indexed). For each qubit, a sequence of rotations is applied:
          - R_z with angle = beta[q, j] * x[8*q + j]
          - R_y with angle = alpha[q, j] * x[8*q + j]
        After the local rotations, two entanglement layers are applied:
          1. A cyclic ring entanglement (E_ring): CNOT gates connecting each qubit to its neighbor (q to (q+1) mod n_qubits).
          2. A long-range entanglement (E_long^(3)): CNOT gates connecting each qubit to the qubit at an offset of 3 (q to (q+3) mod n_qubits).
        These blocks are repeated for each layer (n_layers).
        
        Args:
            x (np.ndarray): Input data vector with 80 features.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}.")
        
        # Repeat the local encoding and entanglement for the specified number of layers
        for _ in range(self.n_layers):
            # Apply local rotations for each qubit
            for q in range(self.n_qubits):
                base_idx = 8 * q
                for j in range(8):
                    feature_value = x[base_idx + j]
                    # Compute rotation angles using the fixed scaling factors for the current feature
                    angle_rz = self.beta[q, j] * feature_value
                    angle_ry = self.alpha[q, j] * feature_value
                    # Apply R_z followed by R_y rotation on qubit q
                    qml.RZ(phi=angle_rz, wires=[q])
                    qml.RY(phi=angle_ry, wires=[q])
            
            # Apply cyclic ring entanglement: connect each qubit q with (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Apply long-range entanglement with offset 3: connect each qubit q with (q+3) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 3) % self.n_qubits
                qml.CNOT(wires=[q, target])
