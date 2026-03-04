import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Layer-Differentiated Entanglement with Adaptive Scaling feature map.
    
    This feature map partitions an 80-dimensional PCA-reduced input vector into 10 independent groups of 8 features each.
    For each qubit, the 8 features are used to compute rotation angles for a sequence of rotations, where for each feature
    the rotation angles are calculated as fixed linear functions using scaling parameters:
      - R_z is applied with angle = beta[q, j] * x[8*q + j]
      - R_y is applied with angle = alpha[q, j] * x[8*q + j]
    The scaling factors (alpha and beta) are fixed non-trainable parameters determined from precomputed statistical
    properties of the data.
    
    The entanglement strategy alternates between layers:
      - For odd-numbered layers (l = 1, 3, ...), a cyclic ring entanglement is applied via CNOT gates connecting qubit q
        and qubit (q+1) mod n_qubits.
      - For even-numbered layers (l = 2, 4, ...), a long-range entanglement is applied via CNOT gates connecting qubit q
        and qubit (q + long_range_offset) mod n_qubits, where long_range_offset is a fixed parameter (default 3).
    
    The overall circuit is given by:
      |Φ(x)⟩ = (∏_{l=1}^{L} Uₗ) |0⟩^(⊗ n_qubits),
    where Uₗ alternates between the two entanglement patterns after local rotations.
    """
    
    def __init__(self, n_qubits: int = 10, n_layers: int = 1,
                 alpha: np.ndarray = None, beta: np.ndarray = None,
                 long_range_offset: int = 3) -> None:
        """Initialize the Layer-Differentiated Entanglement with Adaptive Scaling feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, default is 10.
            n_layers (int, optional): Number of layers (repetitions) of the encoding and entanglement blocks. Default is 1.
            alpha (np.ndarray, optional): Scaling factor matrix for R_y rotations with shape (n_qubits, 8).
                                          If None, a default matrix with all entries equal to π is used.
            beta (np.ndarray, optional): Scaling factor matrix for R_z rotations with shape (n_qubits, 8).
                                         If None, a default matrix with all entries equal to π is used.
            long_range_offset (int, optional): Offset for long-range entanglement in even layers. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.long_range_offset = long_range_offset
        
        # Initialize scaling factor matrices with default values if not provided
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
        """Construct the quantum circuit for the feature map.
        
        The input vector x is assumed to be 80-dimensional and is partitioned into 10 groups of 8 features each.
        For each qubit q, the rotation angles are computed as follows:
          angle_rz = beta[q, j] * x[8*q + j]
          angle_ry = alpha[q, j] * x[8*q + j]
        The rotations are applied in the order R_z then R_y.
        
        After the local rotations, an entanglement layer is applied according to the layer number:
          - For odd layers (l odd): a cyclic ring entanglement using CNOT gates from qubit q to (q+1) mod n_qubits.
          - For even layers (l even): a long-range entanglement using CNOT gates from qubit q to (q + long_range_offset) mod n_qubits.
        
        Args:
            x (np.ndarray): Input data vector with 80 features.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}.")
        
        # Repeat the encoding and entanglement for each layer
        for layer in range(self.n_layers):
            # Apply local rotations for each qubit
            for q in range(self.n_qubits):
                base_idx = 8 * q
                for j in range(8):
                    feature_value = x[base_idx + j]
                    angle_rz = self.beta[q, j] * feature_value
                    angle_ry = self.alpha[q, j] * feature_value
                    qml.RZ(phi=angle_rz, wires=[q])
                    qml.RY(phi=angle_ry, wires=[q])
            
            # Apply entanglement based on the layer number (1-indexed)
            if (layer + 1) % 2 == 1:
                # Odd layer: cyclic ring entanglement (E_ring)
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
            else:
                # Even layer: long-range entanglement (E_long^(3)) with a fixed offset
                for q in range(self.n_qubits):
                    target = (q + self.long_range_offset) % self.n_qubits
                    qml.CNOT(wires=[q, target])
