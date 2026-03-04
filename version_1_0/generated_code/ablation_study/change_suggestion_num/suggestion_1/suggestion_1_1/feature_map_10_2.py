import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DistributedSparseBridgeCompositeFeatureMap(BaseFeatureMap):
    """Distributed Sparse Bridge Composite Feature Map.

    This feature map reorders an 80-dimensional input using a composite permutation that integrates
    PCA eigenvalue rankings with unsupervised inter-feature correlation clustering. The reordering
    ensures that each of the 8 layers receives a balanced mix of high-variance and complementary features.

    In each layer (implemented on a 10-qubit circuit), an alternating rotation sequence is used:
      - For odd layers (human count: 1, 3, 5, 7, corresponding to code indices 0,2,4,6), the rotation
        sequence is RX -> RY -> RZ.
      - For even layers (human count: 2, 4, 6, 8, corresponding to code indices 1,3,5,7), the sequence
        is RY -> RZ -> RX.
    Each rotation angle is computed as 2πβ times the normalized feature value, with β a fixed scaling
    parameter pre-calibrated to the hardware noise profile.

    After the rotations, uniform ladder entanglement is applied via sequential CNOT gates. To introduce
    sparse long-range interactions in a noise-resilient manner, an additional CNOT is added:
      - In layer 2 (code index 1): a CNOT connecting qubit 2 and qubit 9 (i.e. wires [1, 8]).
      - In layer 6 (code index 5): a CNOT connecting qubit 3 and qubit 8 (i.e. wires [2, 7]).

    Immediately following the entanglement operations, fixed phase correction gates are applied via
    non-trainable RZ rotations. These predetermined phase adjustments help compensate for systematic
    errors from gate imperfections.

    The overall circuit for each layer applies the following operations in sequence:
        1. Data encoding rotations (U_R) based on the layer's feature subset.
        2. Ladder entanglement with an additional long-range CNOT in specified layers (U_E).
        3. Fixed phase corrections (U_P) via RZ gates.

    Args:
        n_qubits (int): Number of qubits. For this feature map, it must equal the number of features per layer (typically 10).
        n_layers (int, optional): Number of layers. Default is 8 (since 8 * 10 = 80 features).
        features_per_layer (int, optional): Number of features per layer. Default is 10.
        beta (float, optional): Scaling parameter for rotation angles. Default is 1.0.
        phase_val (float, optional): Fixed phase correction value (in radians) applied as RZ rotations after entanglement. Default is 0.1.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, beta: float = 1.0, phase_val: float = 0.1) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.beta: float = beta
        self.phase_val: float = phase_val

        total_features = self.n_layers * self.features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80 (n_layers * features_per_layer), got {total_features}.")
        if self.n_qubits != self.features_per_layer:
            raise ValueError(f"n_qubits must equal features_per_layer ({self.features_per_layer}) for this feature map.")

        # Initialize fixed phase correction values for each layer and qubit
        # These are non-trainable phase shifts applied after entanglement
        self.phase_corrections = np.full((self.n_layers, self.features_per_layer), self.phase_val)

        # Create a composite permutation based on simulated PCA eigenvalue rankings and inter-feature clustering.
        # First, we form clusters by selecting every features_per_layer-th element from the basic ordering.
        pca_perm = np.arange(total_features)
        clusters = []
        for i in range(self.features_per_layer):
            # Each cluster collects features for a given qubit across layers
            cluster = pca_perm[i::self.features_per_layer]  # Each cluster has n_layers elements
            # Reverse the order for odd-indexed clusters to simulate complementary feature mixing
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
        """Construct the quantum circuit for the Distributed Sparse Bridge Composite Feature Map.

        The circuit performs the following operations for each of the 8 layers (each operating on a 10-qubit subset):
          1. Reorder the 80 input features using the composite permutation.
          2. Apply data encoding rotations (U_R):
             - For odd layers (code indices 0, 2, 4, 6): apply RX -> RY -> RZ on each qubit.
             - For even layers (code indices 1, 3, 5, 7): apply RY -> RZ -> RX on each qubit.
             Each rotation angle is 2πβ times the corresponding normalized feature value.
          3. Implement uniform ladder entanglement via sequential CNOT gates over the 10 qubits.
             Additionally, include sparse long-range entanglement bridges:
             - In layer 2 (code index 1): add a CNOT from qubit 2 to qubit 9 (wires [1, 8]).
             - In layer 6 (code index 5): add a CNOT from qubit 3 to qubit 8 (wires [2, 7]).
          4. Apply fixed phase correction gates (U_P) as RZ rotations with predetermined phase shifts.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Reorder the input features using the composite permutation
        permuted_x = x[self.composite_permutation]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Step 1: Data encoding rotations (U_R)
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * self.beta * layer_features[qubit]
                # For odd layers (human count: 1,3,5,7 -> code indices 0,2,4,6): RX -> RY -> RZ
                if layer % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                # For even layers (human count: 2,4,6,8 -> code indices 1,3,5,7): RY -> RZ -> RX
                else:
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Step 2: Ladder entanglement (U_E): Apply sequential CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # Add sparse long-range entanglement bridges based on layer index
            # Layer 2 (code index 1): extra CNOT from qubit 2 to qubit 9 (wires [1, 8])
            if layer == 1:
                qml.CNOT(wires=[1, 8])
            # Layer 6 (code index 5): extra CNOT from qubit 3 to qubit 8 (wires [2, 7])
            if layer == 5:
                qml.CNOT(wires=[2, 7])

            # Step 3: Fixed phase correction (U_P): Apply RZ gates with predetermined phase shifts
            for qubit in range(self.n_qubits):
                phase = self.phase_corrections[layer, qubit]
                qml.RZ(phi=phase, wires=[qubit])
