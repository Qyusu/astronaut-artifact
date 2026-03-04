import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithVarianceAwareOrderingAndRingCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Variance-Aware Ordering and Ring CZ Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 features are uniformly divided into 4 layers, with each layer handling 20 features. For each layer, a
    non-trainable, variance-aware permutation function is applied to reorder the 20 features so that high-variance
    features (determined offline) are evenly distributed. Within the layer, the first 10 permuted features are used
    to perform RX rotations (with rotation angles computed as scaling_factor * feature, where scaling_factor defaults
    to π) and the next 10 permuted features are used to perform RY rotations. Following these rotations, a ring
    entanglement is applied using CZ gates, in which each qubit j is entangled with qubit (j+1 mod n_qubits), with
    the last qubit connecting back to the first to form a closed loop. The resulting quantum kernel is given by
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Factor to scale the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Variance-Aware Ordering and Ring CZ Entanglement.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def _variance_permutation(self, block_features: np.ndarray) -> np.ndarray:
        """Compute a variance-aware permutation for a block of features.

        This helper function takes an array of 20 features and returns a permutation of indices (0 to 19) that
        interleaves the highest and lowest ranked features. The ranking is assumed to be based on feature variance
        computed offline, and here we simulate it by sorting the features in descending order and then interleaving
        the largest and smallest indices to achieve an even distribution.

        Args:
            block_features (np.ndarray): 1D array of 20 feature values for the current layer.

        Returns:
            np.ndarray: An array of permuted indices for reordering the features.
        """
        # Sort indices in descending order (simulate high variance by high value)
        sorted_indices = np.argsort(-block_features)
        permuted = []
        left = 0
        right = len(sorted_indices) - 1
        while left <= right:
            if left == right:
                permuted.append(sorted_indices[left])
            else:
                permuted.append(sorted_indices[left])
                permuted.append(sorted_indices[right])
            left += 1
            right -= 1
        return np.array(permuted)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Variance-Aware Ordering and Ring CZ Entanglement.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        If the features are not normalized to [0, 1], a normalization step is applied. For each layer:
          1. A block of 20 features is extracted and reordered via a variance-aware permutation function.
          2. The first 10 permuted features are used to apply RX rotations on the 10 qubits.
          3. The next 10 permuted features are used to apply RY rotations on the 10 qubits.
          4. A ring entanglement is applied by using CZ gates to entangle qubit j with qubit (j+1 mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization to ensure features lie in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Extract 20 features for the current layer
            block_features = x[base_index:base_index + self.n_qubits * 2]  # 20 features
            # Compute the variance-aware permutation for the block
            perm = self._variance_permutation(block_features)

            # Apply RX and RY rotations according to the permutation
            for qubit in range(self.n_qubits):
                # RX rotation using the feature from the first half of the permuted block
                angle_rx = self.scaling_factor * block_features[int(perm[qubit])]
                qml.RX(phi=angle_rx, wires=[qubit])

            for qubit in range(self.n_qubits):
                # RY rotation using the feature from the second half of the permuted block
                angle_ry = self.scaling_factor * block_features[int(perm[self.n_qubits + qubit])]
                qml.RY(phi=angle_ry, wires=[qubit])

            # Apply ring entanglement using CZ gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
