import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class VarianceOrderedStandardCyclicMap(BaseFeatureMap):
    """Variance-Ordered Standard Cyclic Map.

    This feature map implements a non-trainable, linear encoding of an 80-dimensional PCA-reduced feature vector.
    Initially, the 80 features are sorted according to a fixed, variance-based criterion to yield a consistent ordering.
    The sorted features are then uniformly divided into 4 layers, with each layer corresponding to a 10-qubit subsystem
    (i.e., each layer contains 20 features, or 2 features per qubit in sequential order).
    For each qubit in a given layer, the first feature in its pair is encoded via an Rz rotation and the second via an Rx
    rotation, with the rotation angles computed as π·α times the (normalized) feature values. Finally, a cyclic ring
    entanglement block is applied within each layer, where each qubit is consecutively connected to its neighbor via
    a CNOT gate (using wrap-around), ensuring robust local mixing without inducing excessive global entanglement.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the rotation angles. Each rotation angle is computed as π * alpha * feature_value.
                                   Defaults to 1.0.
        sorting_indices (np.ndarray, optional): A 1D numpy array of length 80 that defines the fixed variance-based sorted order
                                                  of the features. If None, the identity ordering is used. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, sorting_indices: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.total_features = 4 * 2 * self.n_qubits  # Expected total features: 4 layers * 2 features per qubit
        if sorting_indices is None:
            # Default to identity ordering if no sorting order is provided
            self.sorting_indices = np.arange(self.total_features)
        else:
            if len(sorting_indices) != self.total_features:
                raise ValueError(f"sorting_indices must have length {self.total_features}, but got {len(sorting_indices)}")
            self.sorting_indices = sorting_indices

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Ordered Standard Cyclic Map.
        
        The input vector x is expected to be a 1D numpy array with 80 features.
        A min-max normalization is applied to scale features to [0, 1] to ensure effective rotation angles.
        The normalized features are then reordered according to the fixed variance-based sorted order
        (defined by self.sorting_indices) and evenly divided into 4 layers. In each layer, every qubit encodes a pair of features:
          - The first feature is encoded with an Rz rotation (angle = π * alpha * feature),
          - The second feature is encoded with an Rx rotation (angle = π * alpha * feature).
        Finally, a cyclic ring entanglement block (CNOT gates connecting neighboring qubits with wrap-around) is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Min-max normalization to scale features to [0, 1]
        x_min = np.min(x)
        x_max = np.max(x)
        if np.isclose(x_max, x_min):
            x_norm = np.zeros_like(x)
        else:
            x_norm = (x - x_min) / (x_max - x_min)
        
        # Apply the fixed variance-based sorted order
        x_sorted = x_norm[self.sorting_indices]
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding on each qubit
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature of the pair
                idx_rx = base_offset + 2 * qubit + 1   # Second feature of the pair
                angle_rz = np.pi * self.alpha * x_sorted[idx_rz]
                angle_rx = np.pi * self.alpha * x_sorted[idx_rx]
                # Encode: first feature with Rz, second with Rx
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Intra-layer cyclic ring entanglement: connect each qubit to its immediate neighbor (with wrap-around)
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
