import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class VarianceBasedPairingWithStandardRingEntanglement(BaseFeatureMap):
    """Variance-Based Pairing with Standard Ring Entanglement.

    This feature map first pre-processes an 80-dimensional PCA-reduced vector by applying min-max normalization
    to strictly bound the feature values. Next, a fixed sorting (for example, ranking the features by their variance)
    is applied to the normalized vector. The sorted vector is uniformly divided into 4 layers, each of which is
    mapped to a 10-qubit subsystem (with 20 features per layer, i.e. 2 features per qubit).
    Within each layer, each qubit sequentially encodes a pair of features: the first feature is encoded via an Rz
    rotation with an angle of π·α times its normalized value, and the second is encoded via an Rx rotation with
    the same scaling factor. Following the local encoding, a cyclic ring entanglement block is implemented using
    CNOT gates connecting each qubit to its immediate neighbor (with wrap-around), thereby facilitating robust
    local mixing while preserving the variance-based pairing order.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the rotation angles. Each angle is computed as π * alpha * feature_value.
                                   Defaults to 1.0.
        sorting_indices (Optional[np.ndarray], optional): A 1D numpy array of length 80 specifying the fixed, variance-based
                                   sorted order of the features. If None, the identity ordering is used.
                                   Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, sorting_indices: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.total_features = 4 * 2 * self.n_qubits  # 4 layers * 2 features per qubit, typically 80
        if sorting_indices is None:
            # Use identity ordering if no sorting is provided
            self.sorting_indices = np.arange(self.total_features)
        else:
            if len(sorting_indices) != self.total_features:
                raise ValueError(f"sorting_indices must have length {self.total_features}, but got {len(sorting_indices)}")
            self.sorting_indices = sorting_indices

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Based Pairing with Standard Ring Entanglement map.
        
        The input 80-dimensional vector x is first normalized using min-max scaling, then reordered according to a fixed
        variance-based criterion (provided via sorting_indices). The ordered feature vector is then split into 4 layers,
        each with 20 features. In each layer, every qubit (of the 10-qubit register) encodes a pair of features by applying:
          - An Rz rotation with an angle = π * alpha * (first feature), and
          - An Rx rotation with an angle = π * alpha * (second feature).
        After local encoding, a cyclic ring entanglement is applied by connecting each qubit to its subsequent neighbor
        (with wrap-around).
        
        Args:
            x (np.ndarray): A 1D numpy array of length 80 representing the PCA-reduced features.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")

        # Min-max normalization: scale features to [0, 1]
        x_min = np.min(x)
        x_max = np.max(x)
        if np.isclose(x_max, x_min):
            x_norm = np.zeros_like(x)
        else:
            x_norm = (x - x_min) / (x_max - x_min)

        # Apply fixed, variance-based sorting using the provided indices
        x_sorted = x_norm[self.sorting_indices]

        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer

        # Process each of the 4 layers sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # For each qubit in the layer, assign successive pairs of features
            for qubit in range(self.n_qubits):
                # Determine paired indices for the current qubit
                # For 0-indexing: first paired feature index: 2*(layer*n_qubits + qubit)
                # second paired feature index: 2*(layer*n_qubits + qubit) + 1
                idx_rz = base_offset + 2 * qubit       
                idx_rx = base_offset + 2 * qubit + 1   
                angle_rz = np.pi * self.alpha * x_sorted[idx_rz]
                angle_rx = np.pi * self.alpha * x_sorted[idx_rx]

                # Encode the pair: first using Rz then using Rx
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)

            # Apply intra-layer cyclic ring entanglement: connect each qubit to its immediate neighbor
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
