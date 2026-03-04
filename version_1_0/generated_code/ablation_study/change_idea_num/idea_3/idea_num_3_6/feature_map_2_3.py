import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiStageBiaxialFeatureMap(BaseFeatureMap):
    """Multi-Stage Biaxial Feature Map with Dual-Stage Entanglement.

    This feature map encodes an 80-dimensional input vector into a quantum circuit over 10 qubits by dividing
    the input into 4 layers (blocks) of 20 features each. In each layer, the encoding is performed in two stages per qubit:
      1. In the first stage, an Rx rotation is applied to each qubit with an angle set to (scaling_factor * feature),
         where the feature values are chosen according to a variance-aware permutation for balanced representation.
      2. Next, an intermediate entanglement stage (implemented as a ring entanglement using CNOT gates) mixes the
         partially encoded state and captures local correlations.
      3. Then, an Ry rotation is applied to each qubit with an angle set to (scaling_factor * feature) using a second
         set of features from the variance-aware ordering.
      4. Finally, a global entanglement stage using a star topology (with qubit 0 as the hub) is applied to capture
         comprehensive inter-qubit correlations.

    The overall unitary is given by:
      U(x) = \prod_{l=0}^{3} \Big[ E_{final}^{(l)} \cdot \Big( \bigotimes_{j=0}^{9} R_y(\pi\, x_{\pi(l, j+10)}) \Big) 
             \cdot E_{inter}^{(l)} \cdot \Big( \bigotimes_{j=0}^{9} R_x(\pi\, x_{\pi(l, j)}) \Big) \Big],
    where x_{\pi(l, \cdot)} denotes the variance-aware permutation of the 20 features in layer l, and the kernel is
      K(x,x') = |⟨Φ(x)|Φ(x')⟩|^2.

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Factor to scale rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, so that 4 * 20 = 80 features are used).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Multi-Stage Biaxial Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def _variance_permutation(self, block_features: np.ndarray) -> np.ndarray:
        """Compute a variance-aware permutation for a block of features.

        This helper function takes an array of features (of length 20) and returns a permutation of indices
        (ranging from 0 to 19) that interleaves the highest and lowest valued features to distribute
        high-variance information evenly across the two stages.

        Args:
            block_features (np.ndarray): 1D array of 20 feature values for a given layer.

        Returns:
            np.ndarray: Array of permuted indices based on the feature values.
        """
        # Sort indices based on feature values in descending order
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
        """Create the quantum circuit for the Multi-Stage Biaxial Feature Map with Dual-Stage Entanglement.

        The input feature vector (80-dimensional) is divided into 4 layers, each with 20 features. For each layer:
          1. A variance-aware permutation is computed to order the 20 features.
          2. The first 10 permuted features are used in the first stage by applying RX rotations (with angles = scaling_factor * feature).
          3. An intermediate entanglement stage (ring entanglement using CNOT gates) is applied to mix the encoded state.
          4. The next 10 permuted features are used in the second stage by applying RY rotations (with angles = scaling_factor * feature).
          5. A final entanglement stage (star topology with qubit 0 as hub) is applied to globally couple the qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Ensure the input vector has the required number of features
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Process each layer
        for layer in range(self.num_layers):
            # Extract the block of 20 features for this layer
            start = layer * self.n_qubits * 2
            end = start + self.n_qubits * 2
            block_features = x[start:end]  # This block contains 20 features

            # Compute variance-aware permutation for the current block
            perm = self._variance_permutation(block_features)
            # First half for RX rotations, second half for RY rotations
            rx_indices = perm[:self.n_qubits]
            ry_indices = perm[self.n_qubits:]

            # Stage 1: Apply RX rotations on each qubit using selected features
            for qubit in range(self.n_qubits):
                feature_idx = int(rx_indices[qubit])
                angle_rx = self.scaling_factor * block_features[feature_idx]
                qml.RX(phi=angle_rx, wires=[qubit])

            # Intermediate entanglement stage: Apply ring entanglement using CNOT gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Stage 2: Apply RY rotations on each qubit using the remaining selected features
            for qubit in range(self.n_qubits):
                feature_idx = int(ry_indices[qubit])
                angle_ry = self.scaling_factor * block_features[feature_idx]
                qml.RY(phi=angle_ry, wires=[qubit])

            # Final entanglement stage: Apply star topology using qubit 0 as the central hub
            for qubit in range(1, self.n_qubits):
                qml.CNOT(wires=[0, qubit])
