import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class HybridEnrichedMapWithPostRYAndSelectiveGlobalCZ(BaseFeatureMap):
    """Hybrid Enriched Map with Post-R_y and Selective Global CZ.

    This feature map partitions an 80-dimensional input into 4 layers, each corresponding to a 10-qubit register.
    Before encoding, the input is normalized using z-score normalization. Within each layer, a fixed data-aware
    reordering (based on a provided permutation) groups highly correlated features. Each qubit encodes a pair of
    features as follows:
      - The first feature is encoded via an R_z rotation with an angle = π · α · feature.
      - The second feature is encoded via an R_x rotation with an angle = π · α · feature.
      - A post-processing R_y rotation is applied with an angle = π · β multiplied by a linear combination
        of the two features. This combination can be a simple average or a weighted sum using provided weights.

    After local encoding, intra-layer entanglement is introduced using a cyclic ring of CNOT gates. Finally, a
    selective global entanglement stage employs fixed CZ gates to connect qubits across adjacent layers;
    however, only those qubit pairs whose precomputed covariance exceeds a specified threshold are interconnected.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the R_z and R_x rotations. Defaults to 1.0.
        beta (float, optional): Scaling factor for the post-R_y rotation. Defaults to 1.0.
        weights (Optional[np.ndarray], optional): A numpy array of shape (n_qubits, 2) containing weights for
            the linear combination used in the R_y rotation. If None, a uniform average (0.5, 0.5) is used. Defaults to None.
        permutation (Optional[np.ndarray], optional): A 1D numpy array of length 2*n_qubits that specifies the fixed
            reordering of features within each layer. Defaults to None (identity permutation).
        cov_threshold (float, optional): Covariance threshold for applying selective global CZ entanglement.
            Only inter-layer qubit pairs with covariance greater than this threshold are connected. Defaults to 0.0.
        covariance_matrices (Optional[List[np.ndarray]], optional): A list of three precomputed covariance matrices,
            each of shape (n_qubits, n_qubits), corresponding to inter-layer connections between layers 1-2, 2-3, and 3-4.
            If None, zero matrices are used (resulting in no global entanglement). Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, beta: float = 1.0,
                 weights: Optional[np.ndarray] = None,
                 permutation: Optional[np.ndarray] = None,
                 cov_threshold: float = 0.0,
                 covariance_matrices: Optional[List[np.ndarray]] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.beta = beta
        self.cov_threshold = cov_threshold

        # Expected number of features per layer is 2 * n_qubits
        expected_len = 2 * self.n_qubits
        if weights is None:
            # Default to equal weighting (i.e., simple average)
            self.weights = np.full((self.n_qubits, 2), 0.5)
        else:
            if weights.shape != (self.n_qubits, 2):
                raise ValueError(f"weights must have shape ({self.n_qubits}, 2), but got {weights.shape}.")
            self.weights = weights

        if permutation is None:
            self.permutation = np.arange(expected_len)
        else:
            if permutation.shape[0] != expected_len:
                raise ValueError(f"permutation must have length {expected_len}, but got {permutation.shape[0]}.")
            self.permutation = permutation

        if covariance_matrices is None:
            # Default to zero matrices (no global entanglement if covariances do not exceed the threshold)
            self.cov_mats = [np.zeros((self.n_qubits, self.n_qubits)) for _ in range(3)]
        else:
            if not isinstance(covariance_matrices, list) or len(covariance_matrices) != 3:
                raise ValueError("covariance_matrices must be a list of 3 numpy arrays.")
            for cov in covariance_matrices:
                if cov.shape != (self.n_qubits, self.n_qubits):
                    raise ValueError(f"Each covariance matrix must have shape ({self.n_qubits}, {self.n_qubits}).")
            self.cov_mats = covariance_matrices

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Enriched Map with Post-R_y and Selective Global CZ.
        
        The input x is a 1D numpy array of 80 features. It is first normalized via z-score normalization.
        The normalized features are divided uniformly into 4 layers (each with 2*n_qubits features) and then reordered
        according to the provided permutation. For each qubit in a layer (indexed by j from 0 to n_qubits-1):
          - The first reordered feature is encoded via R_z with an angle = π * alpha * feature.
          - The second reordered feature is encoded via R_x with an angle = π * alpha * feature.
          - A post-processing R_y rotation is applied with an angle = π * beta * (w[j,0]*feature1 + w[j,1]*feature2).
        After the local encoding, a cyclic ring of CNOT gates is applied to entangle neighboring qubits.
        Finally, for each pair of adjacent layers (except the last), selective global entanglement is applied:
        for each qubit pair (j, k), a CZ gate is applied if the corresponding covariance (from the precomputed
        covariance matrix) exceeds the threshold.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = 4 * 2 * self.n_qubits  # 4 layers, each with 2*n_qubits features
        if len(x) != total_features:
            raise ValueError(f"Input feature vector length must be {total_features}, but got {len(x)}.")

        # Pre-encoding z-score normalization
        mean = np.mean(x)
        std = np.std(x)
        if std < 1e-8:
            std = 1e-8
        x_norm = (x - mean) / std

        features_per_layer = 2 * self.n_qubits  # e.g., 20 for 10 qubits
        num_layers = 4

        # Process each layer sequentially
        for layer in range(num_layers):
            start = layer * features_per_layer
            end = start + features_per_layer
            layer_features = x_norm[start:end]  # shape: (2*n_qubits,)
            
            # Apply fixed, data-aware reordering
            reordered = layer_features[self.permutation]
            
            # Local encoding for each qubit in the layer
            for qubit in range(self.n_qubits):
                idx1 = 2 * qubit      # Feature for R_z rotation
                idx2 = 2 * qubit + 1  # Feature for R_x rotation
                feature1 = reordered[idx1]
                feature2 = reordered[idx2]

                angle_rz = np.pi * self.alpha * feature1
                angle_rx = np.pi * self.alpha * feature2
                # Compute the post-processing value; using weighted sum (or simple average if weights are 0.5 each)
                combined = self.weights[qubit, 0] * feature1 + self.weights[qubit, 1] * feature2
                angle_ry = np.pi * self.beta * combined

                # Apply the fixed rotation sequence: R_z, then R_x, then R_y
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
                qml.RY(phi=angle_ry, wires=qubit)
            
            # Intra-layer cyclic ring entanglement using CNOT gates
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Selective global entanglement between this layer and the next (if not the last layer)
            if layer < num_layers - 1:
                cov_mat = self.cov_mats[layer]  # covariance matrix for connection between layer l and l+1
                for j in range(self.n_qubits):
                    for k in range(self.n_qubits):
                        if cov_mat[j, k] > self.cov_threshold:
                            qml.CZ(wires=[j, k])
