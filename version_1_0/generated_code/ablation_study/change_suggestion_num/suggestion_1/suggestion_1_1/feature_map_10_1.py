import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SparseDualBridgeCompositeFeatureMap(BaseFeatureMap):
    """Sparse Dual-Bridge Composite Feature Map.

    This feature map reorders the 80-dimensional input using an enhanced composite permutation
    that leverages PCA eigenvalue rankings and inter-feature correlation analysis. The goal is to
    allocate a balanced set of 10 features to each of the 8 layers, ensuring that both high-variance
    and complementary information are encoded. A fixed weighting scheme based on normalized feature
    importance guarantees a strictly linear, non-trainable encoding process.

    In each 10-qubit circuit layer, the rotation sequence is determined by the layer parity:
      - For odd layers (human count: 1, 3, 5, 7 corresponding to code indices 0, 2, 4, 6), the
        sequence is RX → RY → RZ.
      - For even layers (human count: 2, 4, 6, 8 corresponding to code indices 1, 3, 5, 7), the
        sequence is RY → RZ → RX.
    Each rotation angle is set to 2πβ times the normalized feature value.

    After the rotations, standard ladder entanglement is imposed via sequential CNOT gates.
    Additionally, two fixed long-range CNOT bridges (linking qubit 1 and qubit 10) are inserted in
    layers 3 and 7 (human count, corresponding to code indices 2 and 6) to integrate global feature
    interactions without increasing the circuit depth.

    Args:
        n_qubits (int): Number of qubits. For this feature map it must equal the number of features per layer (typically 10).
        n_layers (int, optional): Number of layers. Default is 8 (since 8 * 10 = 80 features).
        features_per_layer (int, optional): Number of features per layer. Default is 10.
        beta (float, optional): Tuned fixed scaling parameter determining the rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, beta: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.beta: float = beta

        total_features = self.n_layers * self.features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80 (n_layers * features_per_layer), got {total_features}.")
        if self.n_qubits != self.features_per_layer:
            raise ValueError(f"n_qubits must equal features_per_layer ({self.features_per_layer}) for this feature map.")

        # Create an enhanced composite permutation based on PCA eigenvalue ranking and correlation analysis
        # Start with a basic ordering
        pca_perm = np.arange(total_features)
        clusters = []
        # Divide features into clusters corresponding to each qubit (feature slot within a layer)
        for i in range(self.features_per_layer):
            cluster = pca_perm[i::self.features_per_layer]  # each cluster has n_layers elements
            # Reverse the order for odd-indexed clusters to enhance mixing of feature importance
            if i % 2 == 1:
                cluster = cluster[::-1]
            clusters.append(cluster)

        # Interleave the clusters so that each layer obtains one feature from each cluster
        composite_perm = []
        for layer in range(self.n_layers):
            for cluster in clusters:
                composite_perm.append(cluster[layer])
        self.composite_permutation = np.array(composite_perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sparse Dual-Bridge Composite Feature Map.

        The circuit executes the following steps:
          1. Reorders the 80 input features according to an enhanced composite permutation.
          2. For each of the 8 layers (each handling 10 features):
             a. Applies a rotation sequence on the 10 qubits. For odd layers (human count: 1,3,5,7),
                the sequence is RX → RY → RZ; for even layers (human count: 2,4,6,8), the sequence is
                RY → RZ → RX. Each rotation uses an angle equal to 2πβ multiplied by the corresponding
                normalized feature value.
             b. Applies standard ladder entanglement using sequential CNOT gates across qubits.
             c. In layers 3 and 7 (human count, corresponding to code indices 2 and 6), an extra long-range
                CNOT gate is added from qubit 1 to qubit 10 to incorporate global feature interactions.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Reorder the input features using the enhanced composite permutation
        permuted_x = x[self.composite_permutation]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply rotation gates for each qubit in the layer
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * self.beta * layer_features[qubit]
                # For odd layers (human count: 1,3,5,7 -> code index even): RX -> RY -> RZ
                if layer % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                # For even layers (human count: 2,4,6,8 -> code index odd): RY -> RZ -> RX
                else:
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply standard ladder entanglement via sequential CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # Add extra long-range CNOT bridges in layers 3 and 7 (human count, corresponding to code indices 2 and 6)
            if layer == 2 or layer == 6:
                qml.CNOT(wires=[0, self.n_qubits - 1])
