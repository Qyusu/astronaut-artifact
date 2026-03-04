import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class ReorderedDualAxisMapWithRYPostProcessing(BaseFeatureMap):
    """Reordered Dual-Axis Map with R_y Post-Processing.

    This feature map implements a quantum encoding scheme for an 80-dimensional PCA-reduced feature vector.
    The input is first normalized using z-score normalization. The normalized vector is then segmented into 4 layers, each
    containing 20 features which are mapped onto a 10-qubit register. Within each layer, a fixed data-aware reordering
    (based on precomputed feature correlations) is applied so that each qubit receives a pair of highly correlated features.
    For each qubit, the first reordered feature is encoded via an R_z rotation and the second via an R_x rotation (both scaled
    by π·α). Additionally, an R_y rotation is applied with an angle determined by π·β times a weighted linear combination of
    the paired features. The weights for the combination are precomputed (e.g., from feature variances) and provided as an
    input parameter. Finally, a cyclic ring of CNOT gates is used to entangle neighboring qubits within each layer,
    promoting local feature mixing.
    
    The overall unitary transformation is given by:
      |Φ(x)⟩ = ∏(l=1 to 4)[ U_ring^(l) ( ⊗(j=1 to 10) {
                    R_y(π·β * (w_{2j-1}·~x_{p(2j-1)}^(l) + w_{2j}·~x_{p(2j)}^(l)))
                    R_x(π·α * ~x_{p(2j)}^(l))
                    R_z(π·α * ~x_{p(2j-1)}^(l))
                 } ) ] |0⟩,
    where ~x denotes the z-score normalized feature values, p denotes a fixed reordering of features, and w are the
    precomputed weights for the R_y post-processing rotation.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the R_z and R_x rotations. Defaults to 1.0.
        beta (float, optional): Scaling factor for the R_y post-processing rotation. Defaults to 1.0.
        weights (Optional[np.ndarray], optional): A 1D NumPy array of length 2*n_qubits containing the weights for the
            linear combination in the R_y rotation. Defaults to None, in which case a vector of ones is used.
        permutation (Optional[np.ndarray], optional): A 1D NumPy array of length 2*n_qubits specifying the fixed reordering
            of features within each layer. Defaults to None, in which case the identity permutation is used.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, beta: float = 1.0,
                 weights: Optional[np.ndarray] = None, permutation: Optional[np.ndarray] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

        # Each layer encodes 2 features per qubit, total features per layer = 2 * n_qubits
        expected_length: int = 2 * self.n_qubits
        if weights is None:
            self.weights = np.ones(expected_length)
        else:
            if len(weights) != expected_length:
                raise ValueError(f"weights must have length {expected_length}, got {len(weights)}")
            self.weights = weights

        if permutation is None:
            self.permutation = np.arange(expected_length)
        else:
            if len(permutation) != expected_length:
                raise ValueError(f"permutation must have length {expected_length}, got {len(permutation)}")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Reordered Dual-Axis Map with R_y Post-Processing.
        
        The input x is a 1D NumPy array of 80 PCA-reduced features. The features are first normalized using z-score
        normalization. They are then divided into 4 layers (each with 20 features), and within each layer, a fixed reordering
        is applied based on precomputed correlations. For each qubit in a layer (10 qubits per layer), the following operations
        are performed:
          - R_y rotation with angle = π * beta * (w[2*j] * feature1 + w[2*j+1] * feature2),
          - R_x rotation with angle = π * alpha * feature2,
          - R_z rotation with angle = π * alpha * feature1,
        where feature1 and feature2 are the reordered and normalized features assigned to that qubit.
        Finally, a cyclic ring entanglement is applied using CNOT gates between neighboring qubits.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features: int = 80
        if len(x) != total_features:
            raise ValueError(f"Input feature vector length must be {total_features}, but got {len(x)}.")
        
        # Perform z-score normalization on the entire feature vector
        mean = np.mean(x)
        std = np.std(x)
        if std < 1e-8:
            std = 1e-8
        x_norm = (x - mean) / std
        
        features_per_layer: int = 2 * self.n_qubits  # 20 features per layer
        num_layers: int = total_features // features_per_layer  # Should be 4

        # Process each layer sequentially
        for layer in range(num_layers):
            # Extract the block corresponding to the current layer
            start_idx = layer * features_per_layer
            end_idx = start_idx + features_per_layer
            layer_features = x_norm[start_idx:end_idx]
            
            # Apply fixed reordering based on precomputed permutation
            reordered_features = layer_features[self.permutation]
            
            # Encode each qubit with its corresponding pair of features
            for qubit in range(self.n_qubits):
                # For qubit j, use features at positions 2*j and 2*j+1 in the reordered block
                feature1 = reordered_features[2 * qubit]     # For R_z
                feature2 = reordered_features[2 * qubit + 1] # For R_x
                
                # Compute rotation angles
                angle_rz = np.pi * self.alpha * feature1
                angle_rx = np.pi * self.alpha * feature2
                weighted_sum = self.weights[2 * qubit] * feature1 + self.weights[2 * qubit + 1] * feature2
                angle_ry = np.pi * self.beta * weighted_sum
                
                # Apply the rotations in the order: R_y, then R_x, then R_z
                qml.RY(phi=angle_ry, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
                qml.RZ(phi=angle_rz, wires=qubit)
            
            # Apply intra-layer cyclic ring entanglement via CNOT gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
