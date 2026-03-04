import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class CovarianceGuidedGloballyEntangledDualAxisMap(BaseFeatureMap):
    """Covariance-Guided Globally Entangled Dual-Axis Map.

    This feature map segregates an 80-dimensional feature vector into 4 layers, each corresponding to a 10-qubit
    register. Prior to encoding, the input vector is normalized via z-score normalization. Within each layer, a fixed
    reordering (based on precomputed feature correlations) is applied so that highly correlated features are paired.
    For each qubit, two features (a pair) are used: the first is encoded via an RZ gate and the second via an RX
    gate, with rotation angles given by π·α times the corresponding normalized feature values.
    A cyclic ring entanglement block (using CNOT gates) is applied within each layer to enhance local correlations.
    To capture long-range dependencies, a selective global entanglement stage is executed between consecutive
    layers. For each inter-layer connection (between layer l and layer l+1, for l = 1,2,3), fixed CZ gates are applied
    between qubits if the precomputed covariance between the encoded features (taken from the RZ rotation) exceeds a
    configurable threshold δ. The covariance matrices should be provided as a list of three numpy arrays, each of shape
    (n_qubits, n_qubits), corresponding to the connections between layers 1-2, 2-3, and 3-4 respectively.

    The overall circuit is as follows:
      |Φ(x)⟩ = U_global [ ∏_{l=1}^{4} ( U_ring^(l) ( ⊗_{j=1}^{10} [ RZ(π·α·x_p(2j-1)^(l))  RX(π·α·x_p(2j)^(l)) ] ) ) ] |0⟩,
      where U_global = ∏_{l=1}^{3} ∏_{(j,k) ∈ C_l(δ)} CZ(q_j^(l), q_k^(l+1)), and
      C_l(δ) = { (j,k) | Cov(f_j^(l), f_k^(l+1)) > δ }.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
        delta (float, optional): Covariance threshold for applying global CZ gates. Defaults to 0.0.
        covariance_matrices (Optional[List[np.ndarray]], optional): A list of three precomputed covariance matrices
            (each of shape (n_qubits, n_qubits)) for inter-layer entanglement. If None, defaults to zero matrices,
            resulting in no global entanglement. Defaults to None.
        permutation (Optional[np.ndarray], optional): A 1D numpy array of length 2*n_qubits specifying the fixed reordering
            of features within each layer. Defaults to None, in which case the identity permutation is used.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, delta: float = 0.0,
                 covariance_matrices: Optional[List[np.ndarray]] = None,
                 permutation: Optional[np.ndarray] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.delta: float = delta

        # Each layer uses 2 features per qubit, so total features per layer = 2 * n_qubits
        expected_length = 2 * self.n_qubits
        if permutation is None:
            # Identity permutation
            self.permutation = np.arange(expected_length)
        else:
            if len(permutation) != expected_length:
                raise ValueError(f"permutation must have length {expected_length}, got {len(permutation)}")
            self.permutation = permutation

        # Expecting covariance_matrices to be a list of three matrices for inter-layer links
        if covariance_matrices is None:
            # Default to zero matrices (no global entanglement will be applied if delta > 0)
            self.cov_mats = [np.zeros((self.n_qubits, self.n_qubits)) for _ in range(3)]
        else:
            if not isinstance(covariance_matrices, list) or len(covariance_matrices) != 3:
                raise ValueError("covariance_matrices must be a list of three numpy arrays.")
            for cov in covariance_matrices:
                if cov.shape != (self.n_qubits, self.n_qubits):
                    raise ValueError(f"Each covariance matrix must have shape ({self.n_qubits}, {self.n_qubits}).")
            self.cov_mats = covariance_matrices

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Covariance-Guided Globally Entangled Dual-Axis Map.
        
        The input x is a 1D numpy array of 80 features. It is first normalized via z-score normalization.
        The normalized features are divided into 4 layers (each with 2*n_qubits features) and reordered using the
        precomputed permutation. In each layer, for each qubit j (j = 0,...,n_qubits-1), the first feature (after
        reordering) is encoded via RZ and the second via RX, with angles computed as π * alpha * feature.
        A cyclic ring entanglement block (using CNOT gates) is applied within each layer.
        Then, for each consecutive pair of layers (l and l+1 for l = 0,1,2), fixed CZ gates are applied between qubits
        j in layer l and qubits k in layer l+1 if the corresponding covariance from the precomputed matrix exceeds delta.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = 4 * 2 * self.n_qubits  # 4 layers, each with 2*n_qubits features
        if len(x) != total_features:
            raise ValueError(f"Input feature vector length must be {total_features}, but got {len(x)}.")
        
        # Z-score normalization
        mean = np.mean(x)
        std = np.std(x)
        if std < 1e-8:
            std = 1e-8
        x_norm = (x - mean) / std
        
        features_per_layer = 2 * self.n_qubits  # 20 features per layer for n_qubits=10
        num_layers = 4
        
        # Process each layer
        for layer in range(num_layers):
            start_idx = layer * features_per_layer
            end_idx = start_idx + features_per_layer
            layer_features = x_norm[start_idx:end_idx]
            
            # Apply the fixed reordering
            reordered_features = layer_features[self.permutation]
            
            # Local encoding: for each qubit, apply RZ using the first feature and RX using the second
            for qubit in range(self.n_qubits):
                # Determine indices in the reordered block
                idx_rz = 2 * qubit       # Feature for RZ (representative feature for covariance)
                idx_rx = 2 * qubit + 1   # Feature for RX
                
                angle_rz = np.pi * self.alpha * reordered_features[idx_rz]
                angle_rx = np.pi * self.alpha * reordered_features[idx_rx]
                
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Intra-layer cyclic ring entanglement
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Apply global entanglement between current layer and next layer (if not the last layer)
            if layer < num_layers - 1:
                # Use the corresponding precomputed covariance matrix
                cov_mat = self.cov_mats[layer]
                for j in range(self.n_qubits):
                    for k in range(self.n_qubits):
                        if cov_mat[j, k] > self.delta:
                            qml.CZ(wires=[j, k])
