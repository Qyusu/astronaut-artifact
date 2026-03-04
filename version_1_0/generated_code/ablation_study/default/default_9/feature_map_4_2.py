import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Layered Alternating Rotation with Composite Entanglement Variation feature map.
    
    This feature map partitions an 80-dimensional PCA-reduced input vector into 10 non-overlapping groups of 8 features each,
    with each group exclusively assigned to a single qubit. For each qubit q (0-indexed), the features x[8*q] to x[8*q+7]
    are used to compute rotation angles. The local rotation sequence alternates with the layer:
      - For odd layers (1-indexed odd): apply R_y followed by R_z for each feature.
      - For even layers (1-indexed even): apply R_z followed by R_y for each feature.
    The rotation angles are computed as:
          angle = scaling_factor * feature_value,
    where the scaling factors are provided in two fixed, non-trainable matrices: alpha for R_y and beta for R_z, both of shape
    (n_qubits, 8). 
    
    After the local rotations in each layer, a composite entanglement block is applied. This block is composed of:
      1. A cyclic ring entanglement via CNOT gates connecting qubit q to (q+1) mod n_qubits,
      2. An offset entanglement via CNOT gates connecting qubit q to (q+3) mod n_qubits,
      3. A diametrical entanglement via CNOT gates connecting qubit q to (q+5) mod n_qubits.
    
    The overall circuit is constructed as:
       |Φ(x)⟩ = (∏ₗ₌₁ᴸ [ E_comp · (⊗₍q₌₁₎¹⁰ Uₗ^(q)) ]) |0⟩^(⊗10),
    where Uₗ^(q) is defined by the alternating rotation order in layer l, and E_comp is the composite entanglement block.
    
    An optional calibration step between layers can be added for error mitigation, though it is not implemented here.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 1, 
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Layered Alternating Rotation with Composite Entanglement Variation feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers of the encoding and entanglement blocks. Default is 1.
            alpha (np.ndarray, optional): Fixed scaling factor matrix for R_y rotations with shape (n_qubits, 8).
                                          If None, defaults to a matrix with all entries equal to π.
            beta (np.ndarray, optional): Fixed scaling factor matrix for R_z rotations with shape (n_qubits, 8).
                                         If None, defaults to a matrix with all entries equal to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Validate or initialize the scaling factor matrices
        if alpha is None:
            self.alpha = np.pi * np.ones((n_qubits, 8))
        else:
            if alpha.shape != (n_qubits, 8):
                raise ValueError(f"alpha must have shape ({n_qubits}, 8), got {alpha.shape}")
            self.alpha = alpha
        
        if beta is None:
            self.beta = np.pi * np.ones((n_qubits, 8))
        else:
            if beta.shape != (n_qubits, 8):
                raise ValueError(f"beta must have shape ({n_qubits}, 8), got {beta.shape}")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using layered alternating rotation and composite entanglement.
        
        The input vector x is assumed to be 80-dimensional. It is divided into 10 groups of 8 features each.
        For each layer l (0-indexed), the following steps are executed:
          1. For each qubit q (0 to n_qubits-1):
             - For each feature j from 0 to 7, compute the feature value at index (8*q + j).
             - If the layer is odd (layer+1 is odd): apply R_y using alpha[q,j] * feature, then R_z using beta[q,j] * feature.
             - If the layer is even (layer+1 is even): apply R_z first, then R_y.
          2. After local rotations, apply the composite entanglement block:
             - Cyclic ring: for each qubit q, apply CNOT from q to (q+1) mod n_qubits
             - Offset entanglement: for each qubit q, apply CNOT from q to (q+3) mod n_qubits
             - Diametrical entanglement: for each qubit q, apply CNOT from q to (q+5) mod n_qubits
        
        Args:
            x (np.ndarray): Input data vector with 80 features.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}.")
        
        # Repeat the whole block for each layer
        for layer in range(self.n_layers):
            # Local rotations for each qubit
            for q in range(self.n_qubits):
                base_idx = 8 * q
                for j in range(8):
                    feature_value = x[base_idx + j]
                    # Determine rotation order based on layer index (1-indexed for odd/even check)
                    if (layer + 1) % 2 == 1:
                        # Odd layer: R_y then R_z
                        angle_ry = self.alpha[q, j] * feature_value
                        angle_rz = self.beta[q, j] * feature_value
                        qml.RY(phi=angle_ry, wires=[q])
                        qml.RZ(phi=angle_rz, wires=[q])
                    else:
                        # Even layer: R_z then R_y
                        angle_rz = self.beta[q, j] * feature_value
                        angle_ry = self.alpha[q, j] * feature_value
                        qml.RZ(phi=angle_rz, wires=[q])
                        qml.RY(phi=angle_ry, wires=[q])
            
            # Apply composite entanglement block E_comp
            # 1. Cyclic ring entanglement: CNOT from each qubit q to (q+1) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # 2. Offset entanglement: CNOT from each qubit q to (q+3) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 3) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # 3. Diametrical entanglement: CNOT from each qubit q to (q+5) mod n_qubits
            for q in range(self.n_qubits):
                target = (q + 5) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Optional: Insert calibration or error mitigation steps between layers if needed
