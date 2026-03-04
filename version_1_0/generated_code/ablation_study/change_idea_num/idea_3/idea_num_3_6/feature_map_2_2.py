import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingTopologyBiaxialFeatureMap(BaseFeatureMap):
    """Alternating Topology Biaxial Feature Map with Distributed Feature Assignment.

    This feature map encodes an 80-dimensional input vector into a quantum circuit over 10 qubits.
    The 80 features are partitioned into 4 layers (blocks) of 20 features each. For each layer, a precomputed
    variance-based permutation is applied to the 20 features so that high-variance (informative) features
    are uniformly distributed. Then, for every qubit in a layer:
      - An RX rotation is applied using one feature (from the first 10 positions of the permuted block).
      - An RY rotation is applied immediately after using another feature (from the last 10 positions).
    Following the single-qubit rotations, an entanglement layer is applied that alternates its topology
    based on the layer index:
      - For even layers (l = 0, 2, ...): a pairwise CNOT entanglement is applied between adjacent qubits.
      - For odd layers (l = 1, 3, ...): a star topology is used where qubit 0 acts as a hub and is entangled
        with all other qubits.

    The overall unitary is given by:
      U(x) = \prod_{l=0}^{3} \Big[ E_{alt}^{(l)} \cdot \bigotimes_{j=0}^{9} \Big( R_y(\pi\, x_{\pi(l, j+10)})\, R_x(\pi\, x_{\pi(l, j)}) \Big) \Big],
    where E_{alt}^{(l)} depends on the layer index, and the kernel is defined as
      K(x,x') = |⟨Φ(x)|Φ(x')⟩|^2.

    Hyperparameters:
      - n_qubits: Number of qubits (default: 10).
      - scaling_factor: Factor to scale the rotation angles (default: π).
      - num_layers: Number of layers/blocks (default: 4, corresponding to 80 features overall).
    """
    
    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Alternating Topology Biaxial Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, so that 4 * 20 = 80 features are used).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def _variance_permutation(self, block_features: np.ndarray) -> np.ndarray:
        """Compute a variance-aware permutation for a block of features.

        This helper function takes an array of features (of length 20) and returns a permutation
        (an array of indices from 0 to 19) by sorting the indices based on feature values in descending order,
        then interleaving the highest and lowest indices to distribute high-variance features evenly.

        Args:
            block_features (np.ndarray): 1D array of 20 feature values for a given layer.

        Returns:
            np.ndarray: An array of indices representing the permuted order.
        """
        sorted_indices = np.argsort(-block_features)  # Sort indices in descending order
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
        """Create the quantum circuit for the Alternating Topology Biaxial Feature Map.

        The input feature vector (80-dimensional) is assumed to be normalized. It is partitioned into 4 layers,
        each of which uses 20 features. For each layer:
          1. A variance-based permutation is computed to redistribute the 20 features.
          2. Each qubit undergoes an RX rotation using one feature (from the first half of the permuted indices),
             followed by an RY rotation using another feature (from the second half).
          3. An entanglement layer is applied: for even-indexed layers, a pairwise CNOT
             entanglement couples adjacent qubits; for odd-indexed layers, a star topology entangles qubit 0
             with all other qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Optional normalization: ensure features are in [0, 1].
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        for layer in range(self.num_layers):
            # Extract 20 features for the current layer
            start = layer * self.n_qubits * 2
            end = start + self.n_qubits * 2
            block_features = x[start:end]  # This block has 20 features
            
            # Compute the variance-based permutation for the block
            perm = self._variance_permutation(block_features)
            # Divide the permuted indices into two groups:
            # First 10 indices for RX rotations and next 10 indices for RY rotations
            rx_indices = perm[:self.n_qubits]
            ry_indices = perm[self.n_qubits:]
            
            # Apply single-qubit rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                # RX rotation using feature assigned from the first half
                angle_rx = self.scaling_factor * block_features[int(rx_indices[qubit])]
                qml.RX(phi=angle_rx, wires=[qubit])
                
                # Immediately apply RY rotation using feature assigned from the second half
                angle_ry = self.scaling_factor * block_features[int(ry_indices[qubit])]
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply the alternating entanglement layer based on the layer index
            if layer % 2 == 0:
                # Even layer: use a pairwise CNOT entanglement (coupling adjacent qubits)
                for qubit in range(0, self.n_qubits, 2):
                    if qubit + 1 < self.n_qubits:
                        qml.CNOT(wires=[qubit, qubit + 1])
            else:
                # Odd layer: use a star topology with qubit 0 as the central hub
                for qubit in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, qubit])
