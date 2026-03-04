import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StandardizedDataInformedPairingMap(BaseFeatureMap):
    """Standardized Data-Informed Pairing Map.

    In this feature map the input 80-dimensional PCA-reduced feature vector is first pre-processed via min-max scaling
    to ensure the features lie within a bounded range. Then, using a fixed sorting based on a predetermined criterion
    (for example, ranking by variance), the normalized features are re-ordered in a stable manner. The sorted vector
    is divided uniformly into 4 layers, each controlling a 10-qubit subsystem (i.e. 20 features per layer, 2 features per qubit).
    Within each layer, features are paired sequentially according to the sorted order. For each qubit the first feature
    of the pair is encoded using an R_z rotation (with an angle given by π·α times its normalized value) and the second
    feature is encoded using an R_x rotation with the same scaling factor. After the local encoding, a cyclic ring of
    CNOT gates is applied to entangle neighboring qubits within the layer.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the rotation angles. Each rotation angle is computed as π * alpha * feature.
                                   Defaults to 1.0.
        sorting_indices (Optional[np.ndarray], optional): A 1D numpy array of length 4*2*n_qubits (typically 80) specifying
            the fixed ordering of features after normalization. If None, the identity ordering is used. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, sorting_indices: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.total_features = 4 * 2 * self.n_qubits  # Expected total features, typically 80
        if sorting_indices is None:
            # Default to identity permutation
            self.sorting_indices = np.arange(self.total_features)
        else:
            if len(sorting_indices) != self.total_features:
                raise ValueError(f"sorting_indices must have length {self.total_features}, but got {len(sorting_indices)}")
            self.sorting_indices = sorting_indices

    def feature_map(self, x: np.ndarray) -> None:
        """Apply the standardized data-informed pairing feature map.
        
        This method first applies min-max normalization to the input feature vector x, then reorders the normalized
        features according to a fixed sorting index. The ordered vector is partitioned into 4 layers, each with 20 features.
        For each layer and for each qubit (of the 10 qubits per layer), the pair of features is encoded via an R_z rotation
        (using the first feature) followed by an R_x rotation (using the second feature), with rotation angles scaled by π·α.
        Finally, a cyclic ring of CNOT gates interconnects the neighboring qubits within each layer.
        
        Args:
            x (np.ndarray): A 1D numpy array of 80 normalized (or raw) features.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Min-max normalization: scale features to [0, 1]
        min_val = np.min(x)
        max_val = np.max(x)
        if np.isclose(max_val, min_val):
            x_norm = np.zeros_like(x)
        else:
            x_norm = (x - min_val) / (max_val - min_val)
        
        # Apply fixed sorting based on the provided sorting indices
        x_sorted = x_norm[self.sorting_indices]
        
        # Divide the sorted vector into 4 layers, each with 2*n_qubits features
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # e.g., 20 features per layer for 10 qubits
        
        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # For each qubit, assign a pair of features in a fixed sequential pairing
            # Using 1-indexed formula: for layer l (l=1,...,4) and qubit j (j=1,...,10):
            #   R_z uses feature at position: 2*((l-1)*n_qubits + j) - 1
            #   R_x uses feature at position: 2*((l-1)*n_qubits + j)
            # Converting to 0-indexed: let k = layer*n_qubits + (j+1), then:
            #   idx_rz = 2*k - 2
            #   idx_rx = 2*k - 1
            for qubit in range(self.n_qubits):
                k = layer * self.n_qubits + (qubit + 1)
                idx_rz = 2 * k - 2
                idx_rx = 2 * k - 1
                angle_rz = np.pi * self.alpha * x_sorted[idx_rz]
                angle_rx = np.pi * self.alpha * x_sorted[idx_rx]
                
                # Apply R_z first then R_x (note: in quantum circuits, gates are applied right-to-left)
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Intra-layer cyclic ring entanglement: apply CNOTs between each qubit and its neighbor (with wrap-around)
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
