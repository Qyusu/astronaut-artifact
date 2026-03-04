import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridBiaxialFeatureMap(BaseFeatureMap):
    """Hybrid Biaxial Feature Map with Intermediate Entanglement.

    This feature map encodes an 80-dimensional input (obtained via PCA) into a quantum circuit over 10 qubits. The input
    is segmented into 4 layers (blocks), each handling 20 features. For each layer, a variance-aware permutation function
    reorganizes the 20 features so as to distribute high-variance (informative) features evenly across the qubits.

    Within each layer, the following operations are performed:
      1. Each qubit undergoes an RX rotation parameterized by π times a permuted feature from the first half of the 20 features.
      2. A fixed pairwise entanglement block is applied using CNOT gates (entangling qubits in pairs),
         inducing early-stage correlations.
      3. Each qubit then undergoes an RY rotation parameterized by π times a permuted feature from the second half of the 20 features.
      4. A global entanglement layer arranged in a star topology is applied, where a central qubit (qubit 0) is entangled with all other qubits.

    The overall unitary is given by:
        U(x) = ∏_{l=0}^{3} [ E_final^(l) · ( ⊗_{j=0}^{9} R_y(π · x_{π(l, j+10)}) ) · E_mid^(l) · ( ⊗_{j=0}^{9} R_x(π · x_{π(l, j)}) ) ],
    where π(l,·) represents the variance-aware permutation for layer l, and the kernel is defined as
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|^2.

    Hyperparameters:
      - n_qubits: Number of qubits in the circuit (default: 10).
      - scaling_factor: Factor to scale the input features for rotation angles (default: π).
      - num_layers: Number of layers/blocks (default: 4, so that 4 * 20 = 80 features are used).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Hybrid Biaxial Feature Map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def _variance_permutation(self, block_features: np.ndarray) -> np.ndarray:
        """Compute a variance-aware permutation for a block of features.

        This helper function takes an array of features (of length 20) and returns a permutation
        (an array of indices from 0 to 19) such that high-valued features (used as a proxy for high variance)
        are distributed evenly across the positions.

        The algorithm sorts the indices in descending order and then interleaves the highest and lowest
        values to achieve a balanced layout.

        Args:
            block_features (np.ndarray): 1D array of 20 feature values for a layer.

        Returns:
            np.ndarray: An array of indices representing the permuted order.
        """
        # Get indices sorted by descending order (using feature value as a proxy for variance)
        sorted_indices = np.argsort(-block_features)
        permuted = []
        left = 0
        right = len(sorted_indices) - 1
        # Interleave highest and lowest values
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
        """Create the quantum circuit for the Hybrid Biaxial Feature Map with Intermediate Entanglement.

        The 80-dimensional input feature vector is divided into 4 layers, each utilizing 20 features.
        For each layer:
          1. A variance-aware permutation reorders the 20 features.
          2. The first 10 permuted features are encoded via RX rotations (with angle = scaling_factor * feature).
          3. A mid-layer entanglement is applied using pairwise CNOT gates.
          4. The next 10 permuted features are encoded via RY rotations (with angle = scaling_factor * feature).
          5. A final global entanglement stage arranged in a star topology (using qubit 0 as the hub) is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Total features required
        required_length = self.num_layers * self.n_qubits * 2
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        for layer in range(self.num_layers):
            # Extract the 20 features for this layer
            block_start = layer * self.n_qubits * 2
            block_features = x[block_start:block_start + self.n_qubits * 2]  # 20 features

            # Apply a variance-aware permutation to the block
            perm = self._variance_permutation(block_features)
            # Partition the permuted indices: first half for RX and second half for RY rotations
            rx_indices = perm[:self.n_qubits]
            ry_indices = perm[self.n_qubits:]

            # First, apply RX rotations on each qubit using the permuted features (first 10)
            for qubit in range(self.n_qubits):
                feature_idx = rx_indices[qubit]
                angle = self.scaling_factor * block_features[feature_idx]
                qml.RX(phi=angle, wires=[qubit])

            # Apply intermediate pairwise entanglement using CNOT gates (e.g., pair qubit 0 with 1, 2 with 3, etc.)
            for qubit in range(0, self.n_qubits, 2):
                if qubit + 1 < self.n_qubits:
                    qml.CNOT(wires=[qubit, qubit + 1])

            # Then, apply RY rotations on each qubit using the remaining permuted features (last 10)
            for qubit in range(self.n_qubits):
                feature_idx = ry_indices[qubit]
                angle = self.scaling_factor * block_features[feature_idx]
                qml.RY(phi=angle, wires=[qubit])

            # Apply final global entanglement in a star topology: use qubit 0 as the hub
            for qubit in range(1, self.n_qubits):
                qml.CNOT(wires=[0, qubit])
